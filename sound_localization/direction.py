from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np

from .features import AnalysisConfig, FeatureExtractor, FeatureFrame, angular_error, wrap_angle
from sound_capture.model import AudioBlock


@dataclass
class DirectionModel:
    sample_rate: int
    config: AnalysisConfig
    angles: np.ndarray
    steering: np.ndarray  # [direction, frequency, ear], unit norm per frequency
    weights: np.ndarray  # shared reliable frequency support across directions
    metadata: dict

    def validate(self):
        if self.sample_rate < 1000 or len(self.angles) < 2:
            raise ValueError("模型至少需要两个不同方向和有效采样率")
        bins = self.config.sizes(self.sample_rate)[2] // 2 + 1
        if (self.angles.ndim != 1 or self.steering.shape != (len(self.angles), bins, 2)
                or self.weights.shape != (bins,)):
            raise ValueError("模型数组尺寸不一致")
        if not all(np.all(np.isfinite(x)) for x in (self.angles, self.steering, self.weights)):
            raise ValueError("模型包含非有限数值")
        if (np.any(self.weights < 0) or np.sum(self.weights) <= 0
                or np.any(self.angles < -math.pi) or np.any(self.angles >= math.pi)
                or len(np.unique(self.angles)) != len(self.angles)):
            raise ValueError("模型方向或频段权重无效")
        norms = np.sum(np.abs(self.steering[:, self.weights > 0]) ** 2, axis=-1)
        if not np.allclose(norms, 1, atol=1e-4):
            raise ValueError("模型空间向量没有归一化")

    def save(self, path: Path):
        self.validate()
        if path.suffix.lower() != ".npz":
            raise ValueError("标定模型请使用 .npz 扩展名")
        path.parent.mkdir(parents=True, exist_ok=True)
        header = {"schema_version": 1, "algorithm": "binaural_projection_dictionary",
                  "sample_rate": self.sample_rate, "config": asdict(self.config),
                  "metadata": self.metadata}
        with path.open("xb") as output:
            np.savez_compressed(output, header=json.dumps(header, ensure_ascii=False),
                                angles=self.angles, steering=self.steering, weights=self.weights)

    @classmethod
    def load(cls, path: Path) -> DirectionModel:
        with np.load(path, allow_pickle=False) as saved:
            header = json.loads(str(saved["header"]))
            if header.get("schema_version") != 1 or header.get("algorithm") != "binaural_projection_dictionary":
                raise ValueError("不支持的标定模型版本")
            model = cls(header["sample_rate"], AnalysisConfig(**header["config"]),
                        saved["angles"].copy(), saved["steering"].copy(),
                        saved["weights"].copy(), header["metadata"])
        model.validate()
        return model

    def residuals(self, spectrum: np.ndarray) -> np.ndarray:
        power = np.sum(np.abs(spectrum) ** 2, axis=1)
        projection = np.abs(np.einsum("kfc,fc->kf", self.steering.conj(), spectrum, optimize=True)) ** 2
        residual = np.maximum(power[None, :] - projection, 0)
        denom = float(np.sum(self.weights * power))
        if denom <= 1e-24:
            return np.ones(len(self.angles))
        return np.clip(np.sum(self.weights[None, :] * residual, axis=1) / denom, 0, 1)


class DirectionTracker:
    """Causal score smoothing. Scores are heuristic fit/margin, not probabilities."""

    def __init__(self, model: DirectionModel):
        model.validate()
        self.model = model
        self.previous_segment = None
        self.smoothed = None
        self.last_end_s = None

    def update(self, frame: FeatureFrame) -> dict:
        row = frame.row.copy()
        row.update(azimuth_rad=None, azimuth_deg=None, elevation_rad=None,
                   confidence_score=None, fit_residual=None, candidates=[])
        if row["segment"] != self.previous_segment or not frame.usable:
            self.smoothed = None
        self.previous_segment = row["segment"]
        if not frame.usable:
            self.last_end_s = row["end_s"]
            return row
        current = self.model.residuals(frame.spectrum)
        cfg = self.model.config
        elapsed = (row["end_s"] - self.last_end_s) * 1000 if self.last_end_s is not None else cfg.hop_ms
        alpha = 1 - math.exp(-max(elapsed, 0) / cfg.smoothing_ms) if cfg.smoothing_ms else 1
        self.smoothed = current if self.smoothed is None else (1 - alpha) * self.smoothed + alpha * current
        self.last_end_s = row["end_s"]
        scores = self.smoothed
        order = np.argsort(scores)
        best = int(order[0])
        alternatives = [int(i) for i in order[1:]
                        if angular_error(float(self.model.angles[i]), float(self.model.angles[best]))
                        >= math.radians(cfg.alternative_separation_deg)]
        second = alternatives[0] if alternatives else int(order[1])
        margin = float((scores[second] - scores[best]) / max(float(scores[second]), 1e-12))
        row["confidence_score"] = margin
        row["fit_residual"] = float(scores[best])
        row["candidates"] = [
            {"azimuth_rad": float(self.model.angles[i]),
             "azimuth_deg": math.degrees(float(self.model.angles[i])), "residual": float(scores[i])}
            for i in order[:3]
        ]
        if scores[best] > cfg.max_residual:
            row["status"] = "out_of_model"
        elif margin < cfg.min_margin:
            row["status"] = "ambiguous"
        else:
            row["status"] = "located"
            row["azimuth_rad"] = wrap_angle(float(self.model.angles[best]))
            row["azimuth_deg"] = math.degrees(row["azimuth_rad"])
        return row


class StreamingLocalizer:
    """The same processor for file replay and live CaptureSession.on_block.

    One instance belongs to one stream/worker. push() returns only complete
    causal windows and is not thread-safe; callers own queueing and publication.
    """

    def __init__(self, sample_rate: int, model: DirectionModel | None = None,
                 config: AnalysisConfig | None = None):
        self.config = config or (model.config if model else AnalysisConfig())
        if model and (sample_rate != model.sample_rate or self.config != model.config):
            raise ValueError("音频采样率/配置与模型不一致")
        self.extractor = FeatureExtractor(sample_rate, self.config)
        self.tracker = DirectionTracker(model) if model else None

    def push(self, block: AudioBlock) -> list[dict]:
        result = []
        for frame in self.extractor.push(block):
            result.append(self.tracker.update(frame) if self.tracker else {
                **frame.row, "azimuth_rad": None, "azimuth_deg": None,
                "elevation_rad": None, "confidence_score": None,
                "fit_residual": None, "candidates": [],
            })
        return result
