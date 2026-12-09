"""Clocked, calibrated mouse yaw; no desktop or game dependencies."""
from __future__ import annotations

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
import time

DEFAULT_CALIBRATION = Path(__file__).resolve().parents[1] / "settings/mouse_turn.json"


@dataclass(frozen=True, slots=True)
class YawPose:
    yaw_deg: float
    generation: int


@dataclass(frozen=True, slots=True)
class YawWindowPose:
    yaw_deg: float
    generation: int
    min_yaw_deg: float
    max_yaw_deg: float


def validate_gain(gain):
    if not isinstance(gain, (int, float)) or not math.isfinite(gain) or not 1e-6 <= abs(gain) <= 1:
        raise ValueError("鼠标转角比例无效，请重新标定")
    return float(gain)


def load_gain(path=DEFAULT_CALIBRATION):
    path = Path(path)
    if not path.exists():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != 1:
        raise ValueError("鼠标标定文件版本不受支持")
    return validate_gain(value.get("degrees_per_count"))


def save_gain(gain, path=DEFAULT_CALIBRATION):
    value = {"schema_version": 1, "degrees_per_count": validate_gain(gain)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class MouseYaw:
    def __init__(self, gain=None, *, clock=time.perf_counter_ns):
        self._clock = clock
        self._lock = threading.RLock()
        self.gain = None if gain is None else validate_gain(gain)
        self.target_pid = None
        self.enabled, self.paused, self.active = True, False, False
        self.generation, self.counts = 0, 0
        self._history = deque(maxlen=65536)
        self.calibrating, self.calibration_ready, self.calibration_counts = False, False, 0

    def _reset(self, stamp):
        if self._history:
            stamp = max(stamp, self._history[-1][0])
        self.generation += 1
        self.counts = 0
        self._history.clear()
        self._history.append((stamp, 0))

    def set_target(self, pid):
        with self._lock:
            if pid != self.target_pid:
                self.target_pid, self.active = pid, False
                self.calibrating = self.calibration_ready = False
                self._reset(self._clock())

    def set_enabled(self, enabled):
        with self._lock:
            if self.enabled != enabled:
                self.enabled, self.active = enabled, False
                self._reset(self._clock())

    def toggle_pause(self):
        with self._lock:
            self.paused, self.active = not self.paused, False
            self._reset(self._clock())

    def observe_foreground(self, pid, stamp=None):
        stamp = self._clock() if stamp is None else stamp
        with self._lock:
            active = self.enabled and not self.paused and self.target_pid is not None and pid == self.target_pid
            if active != self.active:
                self.active = active
                self._reset(stamp)

    def feed(self, dx, foreground_pid, stamp=None):
        stamp = self._clock() if stamp is None else stamp
        with self._lock:
            if self._history and stamp < self._history[-1][0]:
                return
            self.observe_foreground(foreground_pid, stamp)
            if foreground_pid != self.target_pid or self.target_pid is None:
                return
            if self.calibrating:
                self.calibration_counts += int(dx)
            if not self.active or self.gain is None or self.calibrating or self.calibration_ready:
                return
            # Some devices send button-only packets; they do not add samples.
            if dx:
                self.counts += int(dx)
                self._history.append((stamp, self.counts))
                while len(self._history) > 2 and self._history[1][0] < stamp - 8_000_000_000:
                    self._history.popleft()

    def pose_at(self, stamp):
        with self._lock:
            if (not self.active or self.gain is None or self.calibrating or self.calibration_ready or
                    not self._history or stamp < self._history[0][0]):
                return None
            index = bisect_right(self._history, stamp, key=lambda item: item[0])
            left = self._history[max(0, index - 1)]
            counts = float(left[1])
            if index < len(self._history):
                right = self._history[index]
                # Do not invent gradual motion across a long idle period.
                if 0 < right[0] - left[0] <= 20_000_000:
                    counts += (right[1] - left[1]) * (stamp - left[0]) / (right[0] - left[0])
            return YawPose(counts * self.gain, self.generation)

    def pose_window(self, start_ns, end_ns):
        """Use all retained raw-input samples, including brief turn reversals."""
        if start_ns > end_ns:
            raise ValueError('朝向窗口起止时间无效')
        with self._lock:
            if end_ns > self._clock():
                return None
            start = self.pose_at(start_ns)
            middle = self.pose_at((start_ns + end_ns) // 2)
            end = self.pose_at(end_ns)
            if start is None or middle is None or end is None or len({p.generation for p in (start, middle, end)}) != 1:
                return None
            yaws = [start.yaw_deg, middle.yaw_deg, end.yaw_deg]
            yaws.extend(counts * self.gain for stamp, counts in self._history if start_ns <= stamp <= end_ns)
            return YawWindowPose(middle.yaw_deg, middle.generation, min(yaws), max(yaws))

    def pose_events(self, start_ns, end_ns):
        """Raw cumulative-yaw knots strictly inside a valid same-epoch span."""
        if start_ns > end_ns:
            raise ValueError('朝向事件区间无效')
        with self._lock:
            if end_ns > self._clock() or self.pose_at(start_ns) is None or self.pose_at(end_ns) is None:
                return None
            left = bisect_right(self._history, start_ns, key=lambda item: item[0])
            right = bisect_right(self._history, end_ns - 1, key=lambda item: item[0])
            knots = {}
            for index in range(left, right):
                stamp, counts = self._history[index]
                knots[stamp] = YawPose(counts * self.gain, self.generation)
            return list(knots.items())

    def toggle_calibration(self):
        with self._lock:
            if self.target_pid is None:
                raise ValueError("请先选择游戏进程")
            if self.calibrating:
                self.calibrating, self.calibration_ready = False, True
            else:
                self.calibration_counts = 0
                self.calibrating, self.calibration_ready = True, False
            self._reset(self._clock())

    def calibration_gain(self, known_turn_deg):
        with self._lock:
            if self.calibrating or not self.calibration_ready or abs(self.calibration_counts) < 100:
                raise ValueError("请先完成标定，至少需要 100 个有效水平输入计数")
            if not math.isfinite(known_turn_deg) or not 10 <= abs(known_turn_deg) <= 1440:
                raise ValueError("请输入已转过的角度，例如向右一圈为 360°")
            return validate_gain(known_turn_deg / self.calibration_counts)

    def apply_calibration(self, known_turn_deg):
        with self._lock:
            gain = self.calibration_gain(known_turn_deg)
            self.gain = gain
            self.calibration_ready = False
            self._reset(self._clock())
            return gain

    def cancel_calibration(self):
        with self._lock:
            self.calibrating = self.calibration_ready = False
            self._reset(self._clock())

    def snapshot(self):
        with self._lock:
            return {"gain": self.gain, "active": self.active, "enabled": self.enabled, "paused": self.paused,
                    "generation": self.generation, "yaw_deg": self.counts * (self.gain or 0),
                    "calibrating": self.calibrating, "calibration_ready": self.calibration_ready,
                    "calibration_counts": self.calibration_counts, "target_pid": self.target_pid}

    def compensate(self, result, now_ns):
        """Always start from a fresh audio result; never subtract yaw twice."""
        with self._lock:
            if not self.enabled or self.gain is None or result.get("status") not in {"ok", "ambiguous", "poor_fit"}:
                return result
            pose = self.pose_at(now_ns)
            reference = result.get("yaw_reference_deg")
            if pose is None or reference is None or result.get("yaw_generation") != pose.generation:
                return {**result, "status": "buffering", "accepted": False, "azimuth_deg": None}
            angle = result.get("azimuth_deg")
            if angle is None:
                return result
            delta = pose.yaw_deg - reference
            return {**result, "audio_azimuth_deg": angle, "yaw_compensation_deg": delta,
                    "azimuth_deg": (angle - delta + 180) % 360 - 180}
