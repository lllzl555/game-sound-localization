from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np

from sound_capture.model import AudioBlock, AudioFormat

BOUNDARIES = {"discontinuity", "queue_gap", "clock_gap"}
BANDS = ((80, 250), (250, 500), (500, 1000), (1000, 2000),
         (2000, 4000), (4000, 8000), (8000, 16000))


def wrap_angle(value: float) -> float:
    return (value + math.pi) % (2 * math.pi) - math.pi


def angular_error(a: float, b: float) -> float:
    return abs(wrap_angle(a - b))


@dataclass(frozen=True)
class AnalysisConfig:
    window_ms: float = 40
    hop_ms: float = 10
    min_dbfs: float = -65
    max_delay_ms: float = 1.5
    low_hz: float = 80
    high_hz: float = 16000
    smoothing_ms: float = 80
    max_residual: float = .35
    min_margin: float = .08
    alternative_separation_deg: float = 30

    def __post_init__(self):
        if not all(math.isfinite(x) for x in asdict(self).values()):
            raise ValueError("算法参数必须为有限数值")
        if not 0 < self.hop_ms <= self.window_ms <= 1000:
            raise ValueError("需满足 0 < 步进 <= 分析窗 <= 1000 ms")
        if not 0 < self.low_hz < self.high_hz or self.max_delay_ms <= 0:
            raise ValueError("频段或互相关延时范围无效")
        if not 0 <= self.min_margin <= 1 or not 0 < self.max_residual <= 1:
            raise ValueError("匹配阈值需在 0 到 1 范围内")
        if self.smoothing_ms < 0 or not 0 < self.alternative_separation_deg <= 180:
            raise ValueError("平滑时长或候选方向间隔无效")

    def sizes(self, rate: int) -> tuple[int, int, int]:
        window = max(8, round(rate * self.window_ms / 1000))
        hop = max(1, round(rate * self.hop_ms / 1000))
        return window, hop, 1 << (window - 1).bit_length()


@dataclass
class FeatureFrame:
    row: dict
    spectrum: np.ndarray  # [frequency, L/R], retains phase
    usable: bool


class FeatureExtractor:
    """Causal STFT, independent of packet sizes. Never joins across gaps.

    start_s/end_s use concatenated file/sample offsets, including for session
    recordings. stream_start_frame and audio_time_ns preserve the source clock.
    push() consumes read-only AudioBlocks and never modifies their sample arrays.
    """

    def __init__(self, sample_rate: int, config: AnalysisConfig | None = None):
        if not isinstance(sample_rate, int) or sample_rate < 1000:
            raise ValueError("采样率必须是至少 1000 Hz 的整数")
        self.config = config or AnalysisConfig()
        self.sample_rate = sample_rate
        self.window, self.hop, self.nfft = self.config.sizes(sample_rate)
        self.freqs = np.fft.rfftfreq(self.nfft, 1 / sample_rate)
        self.frequency_mask = ((self.freqs >= self.config.low_hz) &
                               (self.freqs <= self.config.high_hz))
        if not np.any(self.frequency_mask):
            raise ValueError("采样率过低，分析频段内没有频点")
        self.taper = np.hanning(self.window)
        self.buffer = np.empty((0, 2), dtype=np.float64)
        self.total_frames = 0
        self.file_start = 0
        self.stream_start = 0
        self.clock_start = None
        self.previous_end = None
        self.previous_format: AudioFormat | None = None
        self.previous_clock_valid = None
        self.segment = -1
        self.resets = 0
        self.boundary_flags: tuple[str, ...] = ()

    def push(self, block: AudioBlock) -> list[FeatureFrame]:
        if block.format.channels != 2:
            raise ValueError("方位分析需要原始双声道录音；单声道或多声道请勿直接复制/降混后定位")
        if block.format.sample_rate != self.sample_rate:
            raise ValueError("采样率变化，请用新采样率重新创建分析器")
        source_clock = (block.original_audio_time_ns if block.original_audio_time_ns is not None
                        else block.audio_time_ns)
        if "timestamp_error" in block.flags:
            source_clock = None
        boundary = (block.format != self.previous_format or
                    self.previous_end != block.start_frame or
                    (self.previous_format is not None and
                     (source_clock is not None) != self.previous_clock_valid) or
                    bool(BOUNDARIES.intersection(block.flags)))
        if boundary:
            if self.previous_format is not None:
                self.resets += 1
            self.buffer = np.empty((0, 2), dtype=np.float64)
            self.file_start = self.total_frames
            self.stream_start = block.start_frame
            self.clock_start = source_clock
            self.segment += 1
            self.boundary_flags = block.flags
        self.previous_format = block.format
        self.previous_clock_valid = source_clock is not None
        self.previous_end = block.start_frame + block.frames
        self.total_frames += block.frames
        self.buffer = np.concatenate((self.buffer, block.samples.astype(np.float64)), axis=0)
        output = []
        while len(self.buffer) >= self.window:
            output.append(self._extract(self.buffer[:self.window]))
            self.buffer = self.buffer[self.hop:]
            self.file_start += self.hop
            self.stream_start += self.hop
            if self.clock_start is not None:
                self.clock_start += round(self.hop * 1e9 / self.sample_rate)
            self.boundary_flags = ()
        return output

    def _extract(self, samples: np.ndarray) -> FeatureFrame:
        valid = bool(np.all(np.isfinite(samples)))
        x = np.nan_to_num(samples, nan=0, posinf=0, neginf=0)
        powers = np.mean(x * x, axis=0)
        total = float(np.sum(powers))
        rms_db = 10 * np.log10(np.maximum(powers, 1e-24))
        mid = float(np.mean(((x[:, 0] + x[:, 1]) / 2) ** 2))
        side = float(np.mean(((x[:, 0] - x[:, 1]) / 2) ** 2))
        centered = x - np.mean(x, axis=0)
        norm = float(np.sqrt(np.sum(centered[:, 0] ** 2) * np.sum(centered[:, 1] ** 2)))
        corr = float(np.sum(centered[:, 0] * centered[:, 1]) / norm) if norm > 1e-24 else None
        spectrum = np.fft.rfft(x * self.taper[:, None], n=self.nfft, axis=0)
        usable = valid and 10 * math.log10(max(total / 2, 1e-24)) >= self.config.min_dbfs
        row = {
            "start_s": self.file_start / self.sample_rate,
            "end_s": (self.file_start + self.window) / self.sample_rate,
            "stream_start_frame": self.stream_start, "audio_time_ns": self.clock_start,
            "segment": self.segment, "flags": ";".join(self.boundary_flags),
            "rms_l_dbfs": float(rms_db[0]), "rms_r_dbfs": float(rms_db[1]),
            "ild_r_minus_l_db": float(rms_db[1] - rms_db[0]),
            "lr_correlation": corr,
            "mid_energy_fraction": mid / (total / 2) if total > 1e-24 else None,
            "side_energy_fraction": side / (total / 2) if total > 1e-24 else None,
            "gcc_delay_us": None, "status": "uncalibrated" if usable else
                ("silent" if valid else "invalid_audio"),
        }
        if usable:
            # Positive delay means L lags R, i.e. R leads L. This is a signal
            # convention, not an angle or proof of a real propagation delay.
            cross = spectrum[:, 0] * np.conj(spectrum[:, 1])
            gcc = np.fft.irfft(cross / np.maximum(np.abs(cross), max(float(np.max(np.abs(cross))) * 1e-6, 1e-24)), n=self.nfft)
            limit = min(round(self.config.max_delay_ms * self.sample_rate / 1000), self.nfft // 2 - 1)
            lags = np.arange(-limit, limit + 1)
            values = gcc[lags % self.nfft]
            index = int(np.argmax(values))
            lag = float(lags[index])
            if 0 < index < len(values) - 1:
                a, b, c = values[index - 1:index + 2]
                denom = a - 2 * b + c
                if abs(denom) > 1e-20:
                    lag += float(np.clip(.5 * (a - c) / denom, -.5, .5))
            row["gcc_delay_us"] = lag * 1e6 / self.sample_rate
        for low, high in BANDS:
            mask = (self.freqs >= low) & (self.freqs < high)
            y = spectrum[mask]
            p = np.sum(np.abs(y) ** 2, axis=0)
            energy = float(np.sum(p))
            prefix = f"band_{low}_{high}"
            row[prefix + "_ild_db"] = (float(10 * np.log10(max(p[1], 1e-24) / max(p[0], 1e-24)))
                                             if usable and energy > 1e-18 else None)
            # Phase of the summed band cross-spectrum, not a delay conversion.
            row[prefix + "_ipd_rad"] = (float(np.angle(np.sum(y[:, 1] * np.conj(y[:, 0]))))
                                              if usable and energy > 1e-18 else None)
        return FeatureFrame(row, spectrum, usable)


class SignalStatistics:
    def __init__(self):
        self.frames = 0
        self.sum = np.zeros(2)
        self.square = np.zeros(2)
        self.cross = 0.
        self.peak = np.zeros(2)
        self.nonfinite = 0
        self.clipped = 0

    def update(self, samples: np.ndarray):
        self.nonfinite += int(np.count_nonzero(~np.isfinite(samples)))
        x = np.nan_to_num(samples.astype(np.float64), nan=0, posinf=0, neginf=0)
        self.frames += len(x)
        self.sum += np.sum(x, axis=0)
        self.square += np.sum(x * x, axis=0)
        self.cross += float(np.sum(x[:, 0] * x[:, 1]))
        if len(x):
            self.peak = np.maximum(self.peak, np.max(np.abs(x), axis=0))
        self.clipped += int(np.count_nonzero(np.abs(x) >= 1))

    def summary(self) -> dict:
        n = max(self.frames, 1)
        p = self.square / n
        centered = np.maximum(self.square - self.sum ** 2 / n, 0)
        norm = float(np.sqrt(np.prod(centered)))
        total = float(np.sum(self.square))
        side = float(np.clip((total - 2 * self.cross) / (2 * total), 0, 1)) if total > 1e-24 else None
        return {
            "frames": self.frames,
            "rms_dbfs": (10 * np.log10(np.maximum(p, 1e-24))).tolist(),
            "peak_dbfs": (20 * np.log10(np.maximum(self.peak, 1e-12))).tolist(),
            "lr_correlation": (float(np.clip((self.cross - float(np.prod(self.sum)) / n) / norm, -1, 1)) if norm > 1e-24 else None),
            "mid_energy_fraction": 1 - side if side is not None else None,
            "side_energy_fraction": side,
            "side_vs_input_db": 10 * math.log10(max(side, 1e-24)) if side is not None else None,
            "nonfinite_samples": self.nonfinite, "clipped_samples": self.clipped,
        }
