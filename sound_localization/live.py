"""Bounded inference worker; submit() is a fast CaptureSession consumer."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import logging
import queue
import threading
import time

from sound_capture.model import AudioBlock

LOG = logging.getLogger(__name__)
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models/refined_continuous_20261206.json"


class LiveDirectionWorker:
    def __init__(self, model_path=DEFAULT_MODEL, *, stream_factory=None, pose_provider=None):
        self.model_path = Path(model_path)
        self._stream_factory = stream_factory
        self.pose_provider = pose_provider
        self._queue: queue.Queue[AudioBlock] = queue.Queue(maxsize=12)
        self._stop = threading.Event()
        self.finished = threading.Event()
        self._lock = threading.Lock()
        self._result = {"status": "loading", "accepted": False, "azimuth_deg": None}
        self._drops = 0
        self._thread = threading.Thread(target=self._run, name="direction-inference", daemon=True)

    def start(self):
        self._thread.start()

    def submit(self, block: AudioBlock):
        if self._stop.is_set() or self.finished.is_set():
            return
        try:
            self._queue.put_nowait(block)
        except queue.Full:
            # Keep recent audio rather than allowing seconds of visual backlog.
            removed = 0
            while True:
                try:
                    self._queue.get_nowait()
                    removed += 1
                except queue.Empty:
                    break
            with self._lock:
                self._drops += removed
            self._queue.put_nowait(replace(block, flags=block.flags + ("queue_gap",)))

    def stop(self):
        self._stop.set()
        self._publish(status="stopped")

    def snapshot(self):
        with self._lock:
            return {**self._result, "inference_drops": self._drops}

    def _publish(self, **values):
        with self._lock:
            self._result = {"accepted": False, "azimuth_deg": None,
                            **({"status": "stopped"} if self._stop.is_set() else values)}

    def _run(self):
        try:
            if self._stream_factory is None:
                from .refined_model import RefinedLocalizer, RefinedStream
                localizer = RefinedLocalizer.load(self.model_path)
                def current_pose(stamp):
                    provider = self.pose_provider
                    return provider(stamp) if provider is not None else None
                factory = lambda: RefinedStream(localizer, pose_provider=current_pose)
                rate = localizer.hrtf.sample_rate
            else:
                factory, rate = self._stream_factory, 48000
            stream = factory()
            self._publish(status="buffering")
            previous_end, previous_format = None, None
            while not self._stop.is_set():
                try:
                    block = self._queue.get(timeout=.05)
                except queue.Empty:
                    continue
                if block.format.channels != 2 or block.format.sample_rate != rate:
                    raise ValueError(f"实时标尺需要 {rate} Hz 原始双声道；当前为 {block.format.sample_rate} Hz / {block.format.channels} 声道")
                queued_ms = (time.perf_counter_ns() - block.received_time_ns) / 1e6
                if queued_ms > 250:
                    with self._lock:
                        self._drops += 1
                    stream = factory()
                    previous_end = None
                    self._publish(status="buffering")
                    continue
                boundary = (previous_format != block.format or previous_end != block.start_frame or
                            bool({"discontinuity", "clock_gap", "queue_gap", "timestamp_error"}.intersection(block.flags)))
                if boundary:
                    stream = factory()
                    self._publish(status="buffering")
                previous_end, previous_format = block.start_frame + block.frames, block.format
                begin = time.perf_counter_ns()
                rows = stream.push(block)
                completed = time.perf_counter_ns()
                for row in rows:
                    if self._stop.is_set():
                        break
                    lag_s = max(0., stream.extractor.total_frames / rate - row["end_s"])
                    source_end = (None if block.audio_time_ns is None or "timestamp_error" in block.flags else
                                  block.audio_time_ns + round((block.frames / rate - lag_s) * 1e9))
                    # The feature extractor preserves ORIGINAL recording clocks
                    # during replay. Use the block's current replay clock instead.
                    fresh = source_end if source_end is not None else block.received_time_ns
                    recent = any(f.usable and f.row["end_s"] >= row["end_s"] - .2 for f in stream.history)
                    status = row["status"] if recent else "silent"
                    self._publish(status=status, accepted=row.get("accepted", False) and recent,
                                  azimuth_deg=row.get("azimuth_deg") if recent else None,
                                  freshness_time_ns=fresh, source_end_time_ns=source_end,
                                  completed_time_ns=completed, end_s=row["end_s"],
                                  inference_ms=(completed - begin) / 1e6, queue_ms=max(0., queued_ms),
                                  **{key: row[key] for key in ("yaw_generation", "yaw_reference_deg") if key in row})
        except Exception as exc:
            LOG.exception("Live direction worker failed")
            self._publish(status="error", error=str(exc))
        finally:
            self.finished.set()
