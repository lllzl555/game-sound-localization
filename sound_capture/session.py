from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import logging
from pathlib import Path
import queue
import threading
import time
import traceback

import numpy as np

from .model import AudioBlock, AudioFormat, BlockAssembler
from .recording import SessionRecorder
from .replay import replay_blocks

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceConfig:
    mode: str
    value: str
    label: str
    output_root: Path
    save: bool = True
    hrtf: str = "未确认"
    notes: str = ""


class CaptureSession:
    """Acquisition -> bounded processing queue -> shared monitor/replay interface.

    subscribe accepts a fast AudioBlock consumer on the processing thread. Heavy
    future inference belongs in its own bounded worker. Disk capture is fed
    BEFORE the analysis queue so discarded stale UI/analysis data remains saved.
    """

    def __init__(self, config: SourceConfig, on_block=None):
        self.config = config
        self.on_block = on_block
        self.stop_event = threading.Event()
        self.finished = threading.Event()
        self._analysis_done = threading.Event()
        self._queue: queue.Queue[AudioBlock] = queue.Queue(maxsize=8)
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="wasapi-acquisition", daemon=True)
        self._analysis_thread = threading.Thread(target=self._analyze, name="audio-processing", daemon=True)
        self.recorder: SessionRecorder | None = None
        self.directory: Path | None = None
        self.error: str | None = None
        self.started = time.perf_counter_ns()
        self._last_receive = 0
        self._history: deque[AudioBlock] = deque(maxlen=120)
        self._ages: deque[float] = deque(maxlen=1000)
        self._metrics = {
            "state": "正在启动", "format": None, "packets": 0, "frames": 0,
            "discontinuities": 0, "timestamp_errors": 0, "analysis_drops": 0,
            "peak_db": [], "rms_db": [], "correlation": None,
            "clipped_samples": 0, "nonfinite_samples": 0,
            "last_frame": None, "last_audio_time_ns": None,
            "packet_age_ms": None, "queue_ms": 0.0, "processing_ms": 0.0,
            "plot": None, "directory": None,
        }

    @property
    def running(self) -> bool:
        return self._thread.is_alive()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def wait(self, timeout: float | None = None) -> bool:
        return self.finished.wait(timeout)

    def snapshot(self) -> dict:
        with self._lock:
            result = self._metrics.copy()
            result["elapsed_seconds"] = (time.perf_counter_ns() - self.started) / 1e9
            result["idle_seconds"] = ((time.perf_counter_ns() - self._last_receive) / 1e9
                                      if self._last_receive else result["elapsed_seconds"])
            result["error"] = self.error
            ages = list(self._ages)
        result["age_p50_ms"] = float(np.percentile(ages, 50)) if ages else None
        result["age_p95_ms"] = float(np.percentile(ages, 95)) if ages else None
        return result

    def mark(self, azimuth: str, event: str, note: str = "") -> bool:
        with self._lock:
            frame, clock = self._metrics["last_frame"], self._metrics["last_audio_time_ns"]
        if not self.recorder or self.finished.is_set() or self.stop_event.is_set():
            return False
        return self.recorder.mark(frame, clock, azimuth, event, note)

    def _prepare(self, fmt: AudioFormat) -> None:
        with self._lock:
            self._metrics.update(format=fmt.to_dict(), state="等待音频")
        if self.config.save:
            self.recorder = SessionRecorder(
                self.config.output_root, fmt,
                {"mode": self.config.mode, "value": self.config.value, "label": self.config.label},
                {"hrtf": self.config.hrtf, "notes": self.config.notes,
                 "processing_window_ms": 40, "processing_hop_ms": 10},
            )
            self.directory = self.recorder.directory
            with self._lock:
                self._metrics["directory"] = str(self.directory)
        self._analysis_thread.start()

    def _publish(self, native: AudioBlock, assembler: BlockAssembler) -> None:
        with self._lock:
            self._metrics["packets"] += 1
            self._metrics["frames"] += native.frames
            self._metrics["last_frame"] = native.start_frame
            self._metrics["last_audio_time_ns"] = native.audio_time_ns
            self._metrics["discontinuities"] += int(bool({"discontinuity", "clock_gap"}.intersection(native.flags)))
            self._metrics["timestamp_errors"] += int("timestamp_error" in native.flags)
            self._metrics["state"] = "回放中" if self.config.mode == "replay" else "采集中"
            self._last_receive = native.received_time_ns
        if self.recorder:
            self.recorder.submit(native)
        for block in assembler.push(native):
            self._enqueue(block)

    def _enqueue(self, block: AudioBlock) -> None:
        try:
            self._queue.put_nowait(block)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            with self._lock:
                self._metrics["analysis_drops"] += 1
            self._queue.put_nowait(replace(block, flags=block.flags + ("queue_gap",)))

    def _run(self) -> None:
        assembler = BlockAssembler(10)
        try:
            if self.config.mode == "replay":
                prepared = False
                for block in replay_blocks(Path(self.config.value), self.stop_event):
                    if not prepared:
                        self._prepare(block.format)
                        prepared = True
                    self._publish(block, assembler)
                if not prepared:
                    raise ValueError("录音文件中没有可读取的音频")
            else:
                from .wasapi import WasapiSource
                kwargs = ({"pid": int(self.config.value)} if self.config.mode == "process"
                          else {"device_id": self.config.value or None})
                with WasapiSource(**kwargs) as source:
                    self._prepare(source.format)
                    while not self.stop_event.is_set():
                        for block in source.read(100):
                            self._publish(block, assembler)
                        if self.recorder and self.recorder.error:
                            raise RuntimeError(f"录音写入失败：{self.recorder.error}")
        except EOFError as exc:
            LOG.info("Capture finished: %s", exc)
        except BaseException as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            LOG.error("Capture session failed\n%s", traceback.format_exc())
        finally:
            if self._analysis_thread.is_alive():
                for block in assembler.flush():
                    self._enqueue(block)
                self._analysis_done.set()
                self._analysis_thread.join(timeout=5)
                if self._analysis_thread.is_alive():
                    self.error = self.error or "音频处理线程未能按时停止"
            if self.recorder:
                try:
                    statistics = self.snapshot()
                    statistics.pop("plot", None)
                    statistics["state"] = "发生错误" if self.error else "已停止"
                    self.recorder.close(error=self.error, statistics=statistics)
                except BaseException as exc:
                    self.error = self.error or str(exc)
                    LOG.exception("Cannot finalize recording")
            with self._lock:
                self._metrics["state"] = "发生错误" if self.error else "已停止"
            self.finished.set()

    def _analyze(self) -> None:
        try:
            previous_end = None
            previous_format = None
            while not self._analysis_done.is_set() or not self._queue.empty():
                try:
                    block = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                begin = time.perf_counter_ns()
                queue_ms = max(0.0, (begin - block.received_time_ns) / 1e6)
                if queue_ms > 100 and not self._analysis_done.is_set():
                    with self._lock:
                        self._metrics["analysis_drops"] += 1
                    continue
                if (block.format != previous_format or
                        (previous_end is not None and block.start_frame != previous_end) or
                        {"discontinuity", "queue_gap", "clock_gap"}.intersection(block.flags)):
                    self._history.clear()
                previous_end = block.start_frame + block.frames
                previous_format = block.format
                self._history.append(block)
                # Only the most recent 40 ms are used for the level/correlation preview.
                count = max(1, round(block.format.sample_rate * .04))
                pieces, accumulated = [], 0
                for item in reversed(self._history):
                    pieces.append(item.samples)
                    accumulated += item.frames
                    if accumulated >= count:
                        break
                window = np.concatenate(list(reversed(pieces)), axis=0)[-count:]
                finite = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)
                rms = np.sqrt(np.mean(finite.astype(np.float64) ** 2, axis=0))
                peak = np.max(np.abs(finite), axis=0)
                rms_db = (20 * np.log10(np.maximum(rms, 1e-6))).tolist()
                peak_db = (20 * np.log10(np.maximum(peak, 1e-6))).tolist()
                correlation = None
                if block.format.channels >= 2 and np.min(rms[:2]) > 1e-5:
                    centered = finite[:, :2] - np.mean(finite[:, :2], axis=0)
                    norm = np.sqrt(np.sum(centered[:, 0] ** 2) * np.sum(centered[:, 1] ** 2))
                    if norm > 1e-12:
                        correlation = float(np.sum(centered[:, 0] * centered[:, 1]) / norm)
                if self.on_block:
                    self.on_block(block)
                age = ((time.perf_counter_ns() - block.audio_time_ns) / 1e6
                       if block.audio_time_ns is not None else None)
                # Signed values are retained; a clock anomaly must not look like zero latency.
                with self._lock:
                    if age is not None:
                        self._ages.append(age)
                    self._metrics.update(
                        rms_db=rms_db, peak_db=peak_db, correlation=correlation,
                        packet_age_ms=age, queue_ms=queue_ms,
                        processing_ms=(time.perf_counter_ns() - begin) / 1e6,
                        plot=finite[::max(1, len(finite) // 500)].copy(),
                    )
                    self._metrics["clipped_samples"] += int(np.count_nonzero(np.abs(block.samples) >= 1.0))
                    self._metrics["nonfinite_samples"] += int(np.count_nonzero(~np.isfinite(block.samples)))
        except BaseException as exc:
            self.error = f"处理线程失败：{exc}"
            self.stop_event.set()
            LOG.exception("Processing worker failed")
