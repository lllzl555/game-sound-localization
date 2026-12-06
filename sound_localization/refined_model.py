"""Deployable calibrated continuous estimator selected by the refinement study."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from .continuous import ContinuousConfig, HorizontalHRTF
from .features import AnalysisConfig, FeatureExtractor
from .files import ROOT
from .refinement import ProfileModel, apply_lateral_gain, observe


class RefinedLocalizer:
    def __init__(self, hrtf, config, spectral_weight, lateral_gain, mode="activity", metadata=None):
        if not math.isfinite(spectral_weight) or not 0 <= spectral_weight <= 1:
            raise ValueError("频谱权重无效")
        if not math.isfinite(lateral_gain) or not .75 <= lateral_gain <= 1.35:
            raise ValueError("侧向校准增益无效")
        if mode not in {"activity", "onset"}:
            raise ValueError("活动窗口模式无效")
        self.hrtf, self.config = hrtf, config
        self.spectral_weight, self.lateral_gain, self.mode = spectral_weight, lateral_gain, mode
        self.profile_model = ProfileModel(hrtf, config.coarse_step_deg)
        self.metadata = metadata or {}

    @classmethod
    def load(cls, path: Path):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("schema_version") != 1 or saved.get("algorithm") != "spectral_continuous_hrtf_calibrated":
            raise ValueError("不是受支持的连续改进模型")
        spec = saved["config"].copy()
        spec["features"] = AnalysisConfig(**spec["features"])
        config = ContinuousConfig(**spec)
        sofa = ROOT / "data/hrtf" / Path(saved["model_file"]).name
        if not sofa.is_file() or hashlib.sha256(sofa.read_bytes()).hexdigest() != saved["model_sha256"]:
            raise ValueError("改进模型依赖的 HRTF 不存在或哈希不同，请按来源下载同一文件")
        hrtf = HorizontalHRTF.from_sofa(sofa, saved["sample_rate"], config.features.sizes(saved["sample_rate"])[2])
        return cls(hrtf, config, saved["spectral_weight"], saved["lateral_gain"], saved["mode"], saved)

    def predict(self, frames):
        if sum(frame.usable for frame in frames) < 5:
            return {"azimuth_deg": None, "azimuth_rad": None, "status": "insufficient_audio",
                    "accepted": False, "candidates": [], "valid_windows": sum(f.usable for f in frames)}
        try:
            observation = observe(frames, self.hrtf.freqs, self.mode, self.config)
        except ValueError as exc:
            if str(exc) != "有效空间特征不足":
                raise
            return {"azimuth_deg": None, "azimuth_rad": None, "status": "insufficient_spatial_information",
                    "accepted": False, "candidates": [], "valid_windows": sum(f.usable for f in frames)}
        prediction = self.profile_model.predict(observation, self.spectral_weight)
        angle = float(apply_lateral_gain(prediction["angle"], self.lateral_gain))
        alternate = prediction["back"] if prediction["front_loss"] <= prediction["back_loss"] else prediction["front"]
        better, worse = sorted((prediction["front_loss"], prediction["back_loss"]))
        margin = (worse - better) / max(worse, 1e-12)
        status = ("poor_fit" if prediction["loss"] > self.config.max_residual else
                  "ambiguous" if margin < self.config.min_relative_margin else "ok")
        return {"azimuth_deg": angle, "azimuth_rad": math.radians(angle), "elevation_rad": None,
                "status": status, "accepted": status == "ok", "raw_model_angle_deg": prediction["angle"],
                "fit_loss": prediction["loss"], "margin_score_not_probability": margin,
                "alternative_deg": float(apply_lateral_gain(alternate, self.lateral_gain)),
                "candidates": [{"azimuth_deg": float(apply_lateral_gain(prediction[branch], self.lateral_gain)),
                                "loss": prediction[branch + "_loss"]} for branch in ("front", "back")],
                "observation": observation.info, "profile_raw_angles_deg": self.profile_model.angles.tolist(),
                "profile_calibrated_angles_deg": apply_lateral_gain(self.profile_model.angles, self.lateral_gain).tolist(),
                "profile_loss": prediction["profile"], "valid_windows": sum(f.usable for f in frames),
                "algorithm": "spectral_continuous_hrtf_calibrated", "model": self.metadata,
                "quality_note": "margin 是模型内评分，不是概率；精度仍受参考角误差及场景差异影响。"}


class RefinedStream:
    def __init__(self, localizer, history_ms=1000, update_ms=200, *, pose_provider=None):
        self.localizer = localizer
        self.extractor = FeatureExtractor(localizer.hrtf.sample_rate, localizer.config.features)
        self.history = deque(maxlen=max(5, round(history_ms / localizer.config.features.hop_ms)))
        self.period = max(1, round(update_ms / localizer.config.features.hop_ms))
        self.count, self.segment = 0, None
        self.pose_provider = pose_provider
        self.pose_generation = None

    def _frame_pose(self, frame, block):
        if self.pose_provider is None or block.audio_time_ns is None or "timestamp_error" in block.flags:
            return None, True
        rate = self.localizer.hrtf.sample_rate
        lag = self.extractor.total_frames / rate - frame.row["end_s"]
        end = block.audio_time_ns + round((block.frames / rate - lag) * 1e9)
        window_ns = round(self.localizer.config.features.window_ms * 1e6)
        poses = [self.pose_provider(stamp) for stamp in (end - window_ns, end - window_ns // 2, end)]
        if any(pose is None for pose in poses):
            return None, True
        stable = (len({pose.generation for pose in poses}) == 1 and
                  max(pose.yaw_deg for pose in poses) - min(pose.yaw_deg for pose in poses) <= 2)
        return poses[1], stable

    def push(self, block):
        rows = []
        for frame in self.extractor.push(block):
            if frame.row["segment"] != self.segment:
                self.history.clear()
                self.count = 0
            self.segment = frame.row["segment"]
            pose, stable = self._frame_pose(frame, block)
            generation = pose.generation if pose is not None else None
            if generation != self.pose_generation:
                self.history.clear()
                self.count = 0
            self.pose_generation = generation
            if not stable:
                # Preserve the last result's original expiry while the UI turns
                # it using mouse yaw. Do not mix rapidly rotating audio windows.
                self.history.clear()
                self.count = 0
                continue
            if pose is not None:
                frame.row.update(mouse_yaw_deg=pose.yaw_deg, mouse_yaw_generation=pose.generation)
                keep = 0
                for old in reversed(self.history):
                    if (old.row.get("mouse_yaw_generation") != pose.generation or
                            abs(old.row["mouse_yaw_deg"] - pose.yaw_deg) > 2):
                        break
                    keep += 1
                for _ in range(len(self.history) - keep):
                    self.history.popleft()
            self.history.append(frame)
            self.count += 1
            if self.count >= self.period:
                row = self.localizer.predict(list(self.history))
                if pose is not None:
                    usable = [old for old in self.history if old.usable]
                    row.update(yaw_generation=pose.generation,
                               yaw_reference_deg=(sum(old.row["mouse_yaw_deg"] for old in usable) / len(usable)
                                                  if usable else pose.yaw_deg))
                row.update(end_s=frame.row["end_s"], audio_time_ns=frame.row["audio_time_ns"], segment=self.segment)
                rows.append(row)
                self.count = 0
        return rows
