"""Explicit capture/playback clocks and non-extrapolating offline yaw history."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import json
import math
from numbers import Real
from pathlib import Path


@dataclass(frozen=True)
class PoseSample:
    time_ns: int
    yaw_deg: float | None
    generation: int
    valid: bool


@dataclass(frozen=True)
class PoseSpan:
    yaw_deg: float
    generation: int
    min_yaw_deg: float
    max_yaw_deg: float


class PoseTimeline:
    """Heartbeat samples in capture QPC ns; yaw must be unwrapped.

    Interpolation requires valid bracketing points in one generation and a
    bounded gap. Focus/pause/calibration invalidity cannot be bridged.
    """
    def __init__(self, samples, *, max_gap_ns=50_000_000):
        if not isinstance(max_gap_ns, int) or max_gap_ns <= 0:
            raise ValueError('朝向最大采样间隔无效')
        self.samples = tuple(samples)
        for i, sample in enumerate(self.samples):
            if (not isinstance(sample.time_ns, int) or isinstance(sample.time_ns, bool) or sample.time_ns < 0 or
                    not isinstance(sample.generation, int) or isinstance(sample.generation, bool) or sample.generation < 0 or not isinstance(sample.valid, bool) or
                    (sample.valid and (not isinstance(sample.yaw_deg, Real) or isinstance(sample.yaw_deg, bool) or not math.isfinite(sample.yaw_deg))) or
                    (i and sample.time_ns <= self.samples[i - 1].time_ns)):
                raise ValueError('朝向样本必须有限、严格按时间递增并声明有效状态')
        self.times = tuple(p.time_ns for p in self.samples)
        self.max_gap_ns = max_gap_ns

    @classmethod
    def from_jsonl(cls, path, *, max_gap_ns=50_000_000):
        with Path(path).open(encoding='utf-8-sig') as stream:
            line = next(stream, None)
            if line is None:
                raise ValueError('朝向日志为空')
            header = json.loads(line)
            if (header.get('schema_version') != 1 or header.get('type') != 'header' or
                    header.get('clock_domain') != 'capture_qpc_ns' or header.get('yaw_mode') != 'unwrapped'):
                raise ValueError('朝向日志必须声明原始采集QPC时钟和未回绕角度')
            points = []
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get('type') != 'pose':
                    raise ValueError('朝向日志行类型无效')
                points.append(PoseSample(row['time_ns'], row.get('yaw_deg'), row['generation'], row['valid']))
        return cls(points, max_gap_ns=max_gap_ns)

    def _at(self, stamp):
        if not self.times or stamp < self.times[0] or stamp > self.times[-1]:
            return None
        right = bisect_left(self.times, stamp)
        if self.times[right] == stamp:
            point = self.samples[right]
            return (point.yaw_deg, point.generation) if point.valid else None
        a, b = self.samples[right - 1:right + 1]
        if not a.valid or not b.valid or a.generation != b.generation or b.time_ns - a.time_ns > self.max_gap_ns:
            return None
        t = (stamp - a.time_ns) / (b.time_ns - a.time_ns)
        return a.yaw_deg + t * (b.yaw_deg - a.yaw_deg), a.generation

    def pose_window(self, start_ns, end_ns):
        if start_ns > end_ns:
            raise ValueError('朝向窗口起止时间无效')
        start, middle, end = (self._at(t) for t in (start_ns, (start_ns + end_ns) // 2, end_ns))
        if start is None or middle is None or end is None or len({p[1] for p in (start, middle, end)}) != 1:
            return None
        left, right = bisect_right(self.times, start_ns) - 1, bisect_left(self.times, end_ns)
        relevant = self.samples[left:right + 1]
        if (any(not p.valid or p.generation != middle[1] for p in relevant) or
                any(b.time_ns - a.time_ns > self.max_gap_ns for a, b in zip(relevant, relevant[1:]))):
            return None
        yaws = [start[0], middle[0], end[0]] + [p.yaw_deg for p in relevant if start_ns <= p.time_ns <= end_ns]
        return PoseSpan(middle[0], middle[1], min(yaws), max(yaws))


@dataclass(frozen=True)
class AlignedPose:
    status: str
    yaw_deg: float | None = None
    generation: int | None = None
    yaw_span_deg: float | None = None
    audio_start_ns: int | None = None
    audio_end_exclusive_ns: int | None = None
    pose_start_ns: int | None = None
    pose_end_ns: int | None = None

    @property
    def valid(self):
        return self.status == 'ok'


def align_feature_pose(frame, block, total_received_frames, pose_window, *, clock_domain='capture', pose_offset_ns=0, max_turn_deg=2.):
    """Align one newly completed STFT window to a matching pose-clock provider.

    capture: use original recording QPC during replay, live audio QPC otherwise.
    playback: explicitly use the new replay/live QPC. Receive time is never used.
    Offset is added to the pose query; negative values query an earlier pose.
    """
    if clock_domain not in ('capture', 'playback') or not isinstance(pose_offset_ns, int) or not math.isfinite(max_turn_deg) or max_turn_deg <= 0:
        raise ValueError('朝向时钟、偏移或窗内转角参数无效')
    if 'timestamp_error' in block.flags:
        return AlignedPose('invalid_audio_clock')
    if clock_domain == 'capture':
        clock = block.original_audio_time_ns
        if clock is None and 'replay' not in block.flags:
            clock = block.audio_time_ns
    else:
        clock = block.audio_time_ns
    if clock is None:
        return AlignedPose('missing_audio_clock')
    rate = block.format.sample_rate
    first = round(frame.row['start_s'] * rate)
    last_exclusive = round(frame.row['end_s'] * rate)
    if not (0 <= first < last_exclusive <= total_received_frames and last_exclusive > total_received_frames - block.frames):
        raise ValueError('分析窗不属于本次新收到的音频')
    lag = total_received_frames - last_exclusive
    start = clock + round((block.frames - lag - (last_exclusive - first)) * 1e9 / rate)
    end = clock + round((block.frames - lag) * 1e9 / rate)
    pose_start = start + pose_offset_ns
    pose_end = clock + round((block.frames - lag - 1) * 1e9 / rate) + pose_offset_ns
    span = pose_window(pose_start, pose_end)
    fields = dict(audio_start_ns=start, audio_end_exclusive_ns=end, pose_start_ns=pose_start, pose_end_ns=pose_end)
    if span is None:
        return AlignedPose('pose_unavailable', **fields)
    if (not all(math.isfinite(v) for v in (span.yaw_deg, span.min_yaw_deg, span.max_yaw_deg)) or
            span.min_yaw_deg > span.max_yaw_deg):
        return AlignedPose('invalid_pose', **fields)
    turn = span.max_yaw_deg - span.min_yaw_deg
    return AlignedPose('ok' if turn <= max_turn_deg else 'turning_too_fast', span.yaw_deg, span.generation, turn, **fields)
