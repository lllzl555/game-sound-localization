from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import queue
import threading
import time
import uuid

import soundfile as sf

from . import __version__
from .model import AudioBlock, AudioFormat


def now_iso() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class SessionRecorder:
    """A bounded, separate disk worker. Overflow is an explicit session error."""

    def __init__(self, root: Path, fmt: AudioFormat, source: dict, settings: dict):
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
        self.directory = root / f"{stamp}_{uuid.uuid4().hex[:6]}"
        self.directory.mkdir(parents=True, exist_ok=False)
        self.format = fmt
        self.info = {
            "schema_version": 1, "app_version": __version__, "started_at": now_iso(),
            "source": source, "format": fmt.to_dict(), "settings": settings,
            "file_encoding": "WAV/RF64 IEEE_FLOAT 32-bit", "complete": False,
            "audio_clock": "WASAPI QPC, nanoseconds; null when TIMESTAMP_ERROR",
            "receive_clock": "Python perf_counter_ns (QPC on Windows)",
            "stream_positions": ("Process: cumulative received frames. Endpoint: native device frames minus initial position. "
                                 "Original native packet position and WAV file offset are stored separately."),
            "gap_policy": "WAV concatenates received samples without padding; clocks, gaps and boundaries remain in packets.jsonl",
            "analysis_block_ms": 10,
        }
        write_json(self.directory / "session.json", self.info)
        self._queue: queue.Queue[AudioBlock] = queue.Queue(maxsize=512)
        self._stop = threading.Event()
        self.error: BaseException | None = None
        self.frames = self.packet_count = self.gap_frames = 0
        self._event_lock = threading.Lock()
        self._events = (self.directory / "events.csv").open("w", newline="", encoding="utf-8-sig")
        self._csv = csv.writer(self._events)
        self._csv.writerow(["marked_at", "stream_frame", "audio_time_ns", "azimuth_deg", "event_type", "note"])
        self._events.flush()
        self._thread = threading.Thread(target=self._run, name="audio-disk-writer", daemon=True)
        self._thread.start()

    def submit(self, block: AudioBlock) -> None:
        if self.error:
            raise RuntimeError(f"录音写入失败：{self.error}") from self.error
        try:
            self._queue.put_nowait(block)
        except queue.Full as exc:
            raise RuntimeError("磁盘写入队列已满；本次录音已停止，请检查磁盘或缩短录音") from exc

    def mark(self, frame: int | None, audio_time_ns: int | None,
             azimuth: str, event: str, note: str = "") -> bool:
        with self._event_lock:
            if self._events.closed:
                return False
            self._csv.writerow([now_iso(), frame, audio_time_ns, azimuth, event, note])
            self._events.flush()
            return True

    def _run(self) -> None:
        try:
            previous_end = None
            last_flush = time.monotonic()
            with sf.SoundFile(self.directory / "audio.wav", "w", samplerate=self.format.sample_rate,
                              channels=self.format.channels, format="RF64", subtype="FLOAT") as audio, \
                    (self.directory / "packets.jsonl").open("w", encoding="utf-8") as packets:
                while not self._stop.is_set() or not self._queue.empty():
                    try:
                        block = self._queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if block.format != self.format:
                        raise ValueError("采集格式发生改变，请重新开始一段录音")
                    gap = 0 if previous_end is None else block.start_frame - previous_end
                    row = {
                        "file_start_frame": self.frames, "stream_start_frame": block.start_frame,
                        "frames": block.frames, "audio_time_ns": block.audio_time_ns,
                        "received_time_ns": block.received_time_ns, "sequence": block.sequence,
                        "flags": list(block.flags), "gap_frames": gap,
                        "native_packet_device_position": block.native_packet_device_position,
                    }
                    if block.original_audio_time_ns is not None:
                        row["original_audio_time_ns"] = block.original_audio_time_ns
                    audio.write(block.samples)
                    packets.write(json.dumps(row, separators=(",", ":")) + "\n")
                    self.frames += block.frames
                    self.packet_count += 1
                    self.gap_frames += max(gap, 0)
                    previous_end = block.start_frame + block.frames
                    if time.monotonic() - last_flush > 1:
                        audio.flush()
                        packets.flush()
                        last_flush = time.monotonic()
        except BaseException as exc:
            self.error = exc

    def close(self, *, error: str | None = None, statistics: dict | None = None) -> None:
        self._stop.set()
        self._thread.join(timeout=15)
        if self._thread.is_alive():
            raise RuntimeError("录音文件仍在写入；请等待磁盘恢复")
        with self._event_lock:
            self._events.close()
        self.info.update(
            stopped_at=now_iso(), complete=not (error or self.error),
            error=error or (str(self.error) if self.error else None), frames=self.frames,
            duration_seconds=self.frames / self.format.sample_rate,
            packets=self.packet_count, missing_stream_frames=self.gap_frames,
            statistics=statistics or {},
        )
        write_json(self.directory / "session.json", self.info)
        if self.error:
            raise RuntimeError(f"录音保存失败：{self.error}") from self.error
