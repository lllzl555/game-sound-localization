from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import threading
import time

import soundfile as sf

from .model import AudioBlock, AudioFormat


def replay_blocks(path: Path, stop: threading.Event, realtime: bool = True):
    """Same blocks as acquisition; no audio is played to speakers.

    Session recordings keep native positions/gaps and original QPC times in a
    sidecar. Replay uses a new monotonic playback clock, explicitly flagged.
    Generic WAV files use a continuous file timeline.
    """
    with sf.SoundFile(path) as audio:
        layout = ("FL", "FR") if audio.channels == 2 else tuple(f"CH{i+1}" for i in range(audio.channels))
        fmt = AudioFormat(audio.samplerate, audio.channels, layout, f"file:{audio.subtype}")
        session_path = path.parent / "session.json"
        sidecar = path.parent / "packets.jsonl"
        use_sidecar = path.name == "audio.wav" and sidecar.exists() and session_path.exists()
        if use_sidecar:
            metadata = json.loads(session_path.read_text(encoding="utf-8"))
            saved_format = metadata["format"]
            if saved_format["sample_rate"] != audio.samplerate or saved_format["channels"] != audio.channels:
                raise ValueError("WAV 与 session.json 的格式不一致")
            fmt = AudioFormat(audio.samplerate, audio.channels, tuple(saved_format["channel_layout"]),
                              saved_format["source_sample_type"], saved_format.get("channel_mask"))
        begin = time.perf_counter_ns()
        first_audio_time = None
        file_frame = 0
        source = sidecar.open(encoding="utf-8") if use_sidecar else None
        try:
            while not stop.is_set():
                if source:
                    line = source.readline()
                    if not line:
                        if audio.tell() != len(audio):
                            raise ValueError("音频包索引不完整")
                        break
                    row = json.loads(line)
                    if row["file_start_frame"] != file_frame:
                        raise ValueError("音频包索引与 WAV 偏移不一致")
                    count = row["frames"]
                    position = row["stream_start_frame"]
                    original_time = row.get("audio_time_ns")
                    flags = tuple(row.get("flags", ())) + ("replay",)
                else:
                    count = max(1, round(audio.samplerate / 100))
                    position, original_time, flags = file_frame, None, ("replay",)
                data = audio.read(count, dtype="float32", always_2d=True)
                if not len(data):
                    if source:
                        raise ValueError("WAV 内容短于音频包索引")
                    break
                if source and len(data) != count:
                    raise ValueError("WAV 最后一个包不完整")
                if original_time is not None:
                    if first_audio_time is None:
                        first_audio_time = original_time - round(file_frame * 1e9 / audio.samplerate)
                    elapsed = max(0, original_time - first_audio_time)
                else:
                    elapsed = round(file_frame * 1e9 / audio.samplerate)
                scheduled = begin + elapsed
                if realtime and stop.wait(max(0, (scheduled - time.perf_counter_ns()) / 1e9)):
                    break
                yield AudioBlock(data, fmt, position, scheduled if realtime else None,
                                 time.perf_counter_ns(), flags=flags,
                                 original_audio_time_ns=original_time,
                                 native_packet_device_position=(row.get("native_packet_device_position") if source else None))
                file_frame += len(data)
        finally:
            if source:
                source.close()
