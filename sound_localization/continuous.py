"""Continuous horizontal DOA from public SOFA HRTFs, without angle labels.

Gardner & Martin (1995), HRTF measurements of a KEMAR, JASA 97, 3907–3908.
Projection principle: Gerhard et al., ICA 2019, paper 000694.
HRIR peaks are time-aligned before circular interpolation; interpolated delays
are restored as frequency-dependent phase. A global scan initializes bounded
continuous minimization, so output angles are not restricted to the scan grid.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import hashlib
import math
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import resample_poly

from sound_capture.model import AudioBlock
from .features import AnalysisConfig, FeatureExtractor, FeatureFrame, angular_error, wrap_angle


@dataclass(frozen=True)
class ContinuousConfig:
    features: AnalysisConfig = field(default_factory=lambda: AnalysisConfig(low_hz=200, high_hz=12000))
    coarse_step_deg: float = 2
    optimizer_tolerance_deg: float = .01
    activity_rise_db: float = 6
    floor_quantile: float = .2
    min_active_windows: int = 5
    max_residual: float = .35
    min_relative_margin: float = .08
    alternative_separation_deg: float = 30
    max_profile_width_deg: float = 30

    def __post_init__(self):
        numbers = (self.coarse_step_deg, self.optimizer_tolerance_deg, self.activity_rise_db,
                   self.floor_quantile, self.max_residual, self.min_relative_margin,
                   self.alternative_separation_deg, self.max_profile_width_deg)
        if not all(math.isfinite(x) for x in numbers):
            raise ValueError("连续估计参数必须为有限值")
        if not 0 < self.optimizer_tolerance_deg < self.coarse_step_deg <= 10:
            raise ValueError("需满足 0 < 优化容差 < 初始搜索步长 <= 10°")
        if not 0 < self.floor_quantile < .5 or self.activity_rise_db < 0 or self.min_active_windows < 1:
            raise ValueError("活动窗口参数无效")
        if not 0 < self.max_residual <= 1 or not 0 <= self.min_relative_margin <= 1:
            raise ValueError("拟合质量阈值无效")
        if not 0 < self.alternative_separation_deg <= 180 or self.max_profile_width_deg <= 0:
            raise ValueError("角度诊断参数无效")


def _text(value):
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)


class HorizontalHRTF:
    """Time-aligned circular HRIR interpolation in front=0, right-positive coordinates."""

    def __init__(self, angles_deg: np.ndarray, impulse_responses: np.ndarray,
                 sample_rate: int, nfft: int, delays_seconds=None, metadata=None):
        angles = (np.asarray(angles_deg, dtype=float) + 180) % 360 - 180
        ir = np.asarray(impulse_responses, dtype=float)
        if (ir.ndim != 3 or ir.shape[:2] != (len(angles), 2) or len(angles) < 4
                or not np.all(np.isfinite(ir)) or not np.all(np.isfinite(angles))):
            raise ValueError("HRTF 必须含至少四个方向的有限双耳脉冲响应")
        if sample_rate < 1000 or nfft < ir.shape[-1]:
            raise ValueError("采样率无效或 FFT 短于 HRTF")
        order = np.argsort(angles)
        self.angles = angles[order]
        if np.any(np.diff(self.angles) < 1e-6):
            raise ValueError("HRTF 方向重复")
        gaps = np.diff(np.r_[self.angles, self.angles[0] + 360])
        if np.max(gaps) > 45 + 1e-6:
            raise ValueError("水平 HRTF 未覆盖完整圆周，或方向间距超过 45°")
        self.sample_rate, self.nfft = sample_rate, nfft
        self.freqs = np.fft.rfftfreq(nfft, 1 / sample_rate)
        ir = ir[order]
        peak = np.argmax(np.abs(ir), axis=-1)
        fraction = np.zeros_like(peak, dtype=float)
        for i in range(len(angles)):
            for ear in range(2):
                index = peak[i, ear]
                if 0 < index < ir.shape[-1] - 1:
                    a, b, c = np.abs(ir[i, ear, index - 1:index + 2])
                    denom = a - 2 * b + c
                    if abs(denom) > 1e-20:
                        fraction[i, ear] = np.clip(.5 * (a - c) / denom, -.5, .5)
        peak_seconds = (peak + fraction) / sample_rate
        extra_delay = np.zeros_like(peak_seconds) if delays_seconds is None else np.asarray(delays_seconds)[order]
        if extra_delay.shape != peak_seconds.shape or not np.all(np.isfinite(extra_delay)):
            raise ValueError("SOFA 延时数组无效")
        self.delays = peak_seconds + extra_delay
        spectrum = np.fft.rfft(ir, n=nfft, axis=-1).transpose(0, 2, 1)
        self.aligned = spectrum * np.exp(2j * np.pi * self.freqs[None, :, None] * peak_seconds[:, None, :])
        self._extended_angles = np.r_[self.angles[-1] - 360, self.angles, self.angles[0] + 360]
        self._extended_aligned = np.concatenate((self.aligned[-1:], self.aligned, self.aligned[:1]))
        self._extended_delays = np.concatenate((self.delays[-1:], self.delays, self.delays[:1]))
        self.metadata = metadata or {}
        self.metadata.update(native_horizontal_angles=len(angles),
                             native_min_gap_deg=float(np.min(gaps)), native_max_gap_deg=float(np.max(gaps)),
                             interpolation="time_aligned_complex_HRIR_with_restored_fractional_delays",
                             coordinates="front=0, left negative, right positive, rear=-pi")

    @classmethod
    def from_sofa(cls, path: Path, sample_rate: int = 48000, nfft: int = 2048):
        with h5py.File(path, "r") as sofa:
            if _text(sofa.attrs.get("SOFAConventions", "")) != "SimpleFreeFieldHRIR":
                raise ValueError("本版只读取 SimpleFreeFieldHRIR SOFA")
            positions = sofa["SourcePosition"][...]
            if _text(sofa["SourcePosition"].attrs.get("Type", "")) != "spherical":
                raise ValueError("本版需要球坐标 SourcePosition")
            rates = sofa["Data.SamplingRate"][...].reshape(-1)
            if len(rates) != 1 or not np.isfinite(rates[0]) or rates[0] <= 0:
                raise ValueError("SOFA 采样率必须为单一有效值")
            original_rate = round(float(rates[0]))
            horizontal = np.abs(positions[:, 1]) < .01
            ir = sofa["Data.IR"][...][horizontal]
            receiver = sofa["ReceiverPosition"][...]
            if receiver.shape[0] != 2 or receiver[0, 1].reshape(-1)[0] <= receiver[1, 1].reshape(-1)[0]:
                raise ValueError("SOFA 接收器必须按左耳、右耳排序")
            raw_delays = sofa["Data.Delay"][...] if "Data.Delay" in sofa else np.zeros((1, 2))
            if raw_delays.shape == (1, 2):
                raw_delays = np.repeat(raw_delays, len(positions), axis=0)
            if raw_delays.shape != (len(positions), 2):
                raise ValueError("不支持该 SOFA Data.Delay 尺寸")
            delays = raw_delays[horizontal] / original_rate  # SOFA Data.Delay is in samples.
            if original_rate != sample_rate:
                divisor = math.gcd(original_rate, sample_rate)
                ir = resample_poly(ir, sample_rate // divisor, original_rate // divisor, axis=-1)
            metadata = {k: _text(sofa.attrs.get(k, "")) for k in
                        ("DatabaseName", "ListenerShortName", "License", "References")}
        metadata.update(sofa_file=str(path.resolve()), sofa_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        original_sample_rate=original_rate, sample_rate=sample_rate,
                        input_angle_labels_used=False, assumed_elevation_deg=0)
        # SOFA positive azimuth is left; project convention is right-positive.
        return cls(-positions[horizontal, 0], ir, sample_rate, nfft, delays, metadata)

    def transfer(self, angles_deg) -> np.ndarray:
        angles = np.atleast_1d(np.asarray(angles_deg, dtype=float))
        if not np.all(np.isfinite(angles)):
            raise ValueError("查询方向必须为有限值")
        angles = (angles + 180) % 360 - 180
        right = np.searchsorted(self._extended_angles, angles, side="right")
        right = np.clip(right, 1, len(self._extended_angles) - 1)
        left = right - 1
        t = (angles - self._extended_angles[left]) / (self._extended_angles[right] - self._extended_angles[left])
        aligned = (1 - t[:, None, None]) * self._extended_aligned[left] + t[:, None, None] * self._extended_aligned[right]
        delays = (1 - t[:, None]) * self._extended_delays[left] + t[:, None] * self._extended_delays[right]
        return aligned * np.exp(-2j * np.pi * self.freqs[None, :, None] * delays[:, None, :])

    def steering(self, angles_deg) -> np.ndarray:
        h = self.transfer(angles_deg)
        return h / np.sqrt(np.maximum(np.sum(np.abs(h) ** 2, axis=-1, keepdims=True), 1e-30))

    def transfer_samples(self, angles_deg, frequency_indices):
        """Paired angle/frequency queries without building the full frequency grid.

        Broadcasting is supported; output shape is the broadcast shape + (2,).
        The interpolation and restored delays match transfer() exactly.
        """
        angles, indices = np.asarray(angles_deg, float), np.asarray(frequency_indices)
        if (not np.all(np.isfinite(angles)) or indices.dtype.kind not in 'iu' or
                np.any(indices < 0) or np.any(indices >= len(self.freqs))):
            raise ValueError('角度或频率索引无效')
        angles, indices = np.broadcast_arrays((angles + 180) % 360 - 180, indices)
        right = np.clip(np.searchsorted(self._extended_angles, angles, side='right'), 1, len(self._extended_angles) - 1)
        left = right - 1
        t = (angles - self._extended_angles[left]) / (self._extended_angles[right] - self._extended_angles[left])
        aligned = ((1 - t[..., None]) * self._extended_aligned[left, indices] +
                   t[..., None] * self._extended_aligned[right, indices])
        delay = (1 - t[..., None]) * self._extended_delays[left] + t[..., None] * self._extended_delays[right]
        return aligned * np.exp(-2j * np.pi * self.freqs[indices][..., None] * delay)


class ContinuousEstimator:
    """Label-free, stationary-azimuth covariance projection plus continuous refinement."""

    def __init__(self, hrtf: HorizontalHRTF, config: ContinuousConfig | None = None):
        self.hrtf = hrtf
        self.config = config or ContinuousConfig()
        if hrtf.nfft != self.config.features.sizes(hrtf.sample_rate)[2]:
            raise ValueError("HRTF FFT 与分析配置不一致")
        count = math.ceil(360 / self.config.coarse_step_deg)
        self.coarse_angles = np.linspace(-180, 180, count, endpoint=False)
        self.coarse_step = 360 / count
        q = hrtf.steering(self.coarse_angles)
        self._left = np.abs(q[:, :, 0]) ** 2
        self._right = np.abs(q[:, :, 1]) ** 2
        self._cross = np.conj(q[:, :, 0]) * q[:, :, 1]

    def estimate(self, frames: list[FeatureFrame]) -> dict:
        valid = [frame for frame in frames if frame.usable]
        base = {"azimuth_deg": None, "azimuth_rad": None, "elevation_rad": None,
                "status": "insufficient_audio", "accepted": False, "total_windows": len(frames),
                "valid_windows": len(valid), "active_windows": 0, "candidates": []}
        if len(valid) < self.config.min_active_windows:
            return base
        spectra = np.stack([frame.spectrum for frame in valid])
        energy = np.array([(10 ** (frame.row["rms_l_dbfs"] / 10) +
                            10 ** (frame.row["rms_r_dbfs"] / 10)) / 2 for frame in valid])
        floor = float(np.quantile(energy, self.config.floor_quantile))
        gate = max(10 ** (self.config.features.min_dbfs / 10), floor * 10 ** (self.config.activity_rise_db / 10))
        active = energy >= gate
        activity_mode = "above_audio_derived_floor"
        if np.count_nonzero(active) < self.config.min_active_windows:
            # A steady source has no quiet baseline; do not subtract the source.
            active = np.ones(len(valid), dtype=bool)
            activity_mode = "steady_signal_all_valid_windows"
        y = spectra[active]
        covariance = np.einsum("tfc,tfd->fcd", y, y.conj(), optimize=True) / len(y)
        trace = np.maximum(np.trace(covariance, axis1=1, axis2=2).real, 1e-30)
        coherence = np.clip(np.abs(covariance[:, 0, 1]) ** 2 /
                            np.maximum(covariance[:, 0, 0].real * covariance[:, 1, 1].real, 1e-30), 0, 1)
        if activity_mode == "above_audio_derived_floor":
            quiet = spectra[energy <= floor]
            noise_power = np.mean(np.sum(np.abs(quiet) ** 2, axis=-1), axis=0)
            snr_weight = np.clip(1 - noise_power / trace, 0, 1)
        else:
            snr_weight = np.ones_like(trace)
        frequencies = self.hrtf.freqs
        mask = ((frequencies >= self.config.features.low_hz) &
                (frequencies <= self.config.features.high_hz) & (trace >= np.max(trace) * 1e-5))
        weights = coherence * snr_weight * mask
        # Equal octave contribution prevents strong low-frequency source spectra
        # from drowning out high-frequency directional differences.
        octave = np.floor(np.log2(np.maximum(frequencies, 1) / self.config.features.low_hz)).astype(int)
        for band in np.unique(octave[mask]):
            selected = mask & (octave == band)
            weights[selected] /= max(int(np.count_nonzero(selected)), 1)
        if np.sum(weights) < 1e-8 or np.count_nonzero(weights > 1e-8) < 4:
            base["status"] = "insufficient_spatial_information"
            return base
        weights /= np.sum(weights)
        normalized = covariance / trace[:, None, None]
        weighted_left = normalized[:, 0, 0].real * weights
        weighted_right = normalized[:, 1, 1].real * weights
        weighted_cross = normalized[:, 0, 1] * weights
        losses = np.clip(1 - (self._left @ weighted_left + self._right @ weighted_right +
                              2 * (self._cross @ weighted_cross).real), 0, 1)

        def loss(angle):
            q = self.hrtf.steering([angle])[0]
            projection = (np.abs(q[:, 0]) ** 2 * weighted_left + np.abs(q[:, 1]) ** 2 * weighted_right +
                          2 * (np.conj(q[:, 0]) * weighted_cross * q[:, 1]).real)
            return float(np.clip(1 - np.sum(projection), 0, 1))

        local = [i for i in range(len(losses)) if losses[i] <= losses[i - 1]
                 and losses[i] <= losses[(i + 1) % len(losses)]]
        local = sorted(local, key=lambda i: losses[i])[:12]
        candidates = []
        for index in local:
            center = self.coarse_angles[index]
            optimum = minimize_scalar(loss, bounds=(center - self.coarse_step, center + self.coarse_step),
                                      method="bounded", options={"xatol": self.config.optimizer_tolerance_deg})
            angle = math.degrees(wrap_angle(math.radians(float(optimum.x))))
            candidate = {"azimuth_deg": angle, "azimuth_rad": math.radians(angle),
                         "residual": loss(angle)}
            if not any(math.degrees(angular_error(candidate["azimuth_rad"], old["azimuth_rad"])) < .1 for old in candidates):
                candidates.append(candidate)
        candidates.sort(key=lambda c: c["residual"])
        if not candidates or float(np.ptp(losses)) < 1e-8:
            base["status"] = "insufficient_spatial_information"
            return base
        best = candidates[0]
        alternatives = [c for c in candidates[1:] if math.degrees(angular_error(c["azimuth_rad"], best["azimuth_rad"]))
                        >= self.config.alternative_separation_deg]
        # If no secondary minimum exists, compare the best sufficiently distant
        # part of the full circular profile instead of fabricating confidence.
        far = np.array([math.degrees(angular_error(math.radians(a), best["azimuth_rad"]))
                        >= self.config.alternative_separation_deg for a in self.coarse_angles])
        second_loss = alternatives[0]["residual"] if alternatives else float(np.min(losses[far]))
        margin = max(0., (second_loss - best["residual"]) / max(second_loss, 1e-12))
        close = losses <= best["residual"] + max(.005, .1 * best["residual"])
        index = int(np.argmin([angular_error(math.radians(a), best["azimuth_rad"]) for a in self.coarse_angles]))
        width = 0
        for direction in (-1, 1):
            for step in range(1, len(losses) // 2 + 1):
                if not close[(index + direction * step) % len(losses)]:
                    break
                width += self.coarse_step
        if best["residual"] > self.config.max_residual:
            status = "poor_fit"
        elif margin < self.config.min_relative_margin:
            status = "ambiguous"
        elif width > self.config.max_profile_width_deg:
            status = "broad_minimum"
        else:
            status = "ok"
        return {**base, **{k: best[k] for k in ("azimuth_deg", "azimuth_rad")},
                "status": status, "accepted": status == "ok", "fit_residual": best["residual"],
                "relative_margin_score": margin, "near_minimum_width_deg": width,
                "active_windows": int(np.count_nonzero(active)), "activity_mode": activity_mode,
                "activity_threshold_dbfs": 10 * math.log10(max(gate, 1e-24)),
                "weighted_coherence": float(np.sum(coherence * weights)),
                "active_weighted_frequency_bins": int(np.count_nonzero(weights)),
                "candidates": candidates[:5], "profile_angles_deg": self.coarse_angles.tolist(),
                "profile_residuals": losses.tolist(), "config": asdict(self.config),
                "quality_note": "最优角度为模型拟合值；margin/谷宽为启发式诊断，不是概率或置信区间。"}


class ContinuousStream:
    """Bounded rolling AudioBlock interface; no labels or recording paths needed."""

    def __init__(self, estimator: ContinuousEstimator, history_ms=1000, update_ms=200):
        self.estimator = estimator
        self.extractor = FeatureExtractor(estimator.hrtf.sample_rate, estimator.config.features)
        self.history = deque(maxlen=max(5, round(history_ms / estimator.config.features.hop_ms)))
        self.update_frames = max(1, round(update_ms / estimator.config.features.hop_ms))
        self.since_update = 0
        self.previous_segment = None

    def push(self, block: AudioBlock) -> list[dict]:
        output = []
        for frame in self.extractor.push(block):
            if frame.row["segment"] != self.previous_segment:
                self.history.clear()
                self.since_update = 0
            self.previous_segment = frame.row["segment"]
            self.history.append(frame)
            self.since_update += 1
            if self.since_update >= self.update_frames:
                result = self.estimator.estimate(list(self.history))
                result.update(end_s=frame.row["end_s"], audio_time_ns=frame.row["audio_time_ns"], segment=frame.row["segment"])
                output.append(result)
                self.since_update = 0
        return output
