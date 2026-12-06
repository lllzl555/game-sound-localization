"""Actual Windows integration checks on a virtual endpoint, without changing routing."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import capture_system_or_process_audio as cspa
import numpy as np
import soundfile as sf

from sound_capture.session import CaptureSession, SourceConfig


def wait_for(test, seconds=12):
    deadline = time.monotonic() + seconds
    while not test():
        if time.monotonic() > deadline:
            raise TimeoutError("Integration test timed out")
        time.sleep(.02)


def emitter(folder: Path, name: str, device: str, frequency: int, seconds: float):
    ready, start = folder / f"{name}.ready", folder / f"{name}.start"
    process = subprocess.Popen([
        sys.executable, str(ROOT / "tools" / "render_probe.py"), "--device-id", device,
        "--start-signal", str(start), "--ready-signal", str(ready),
        "--frequency", str(frequency), "--seconds", str(seconds),
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), cwd=ROOT)
    try:
        wait_for(lambda: ready.exists() or process.poll() is not None)
        if process.poll() is not None:
            raise RuntimeError(process.communicate()[1])
    except BaseException:
        process.terminate()
        process.communicate(timeout=5)
        raise
    return process, start


def peak_near(spectrum, frequency, rate, samples):
    frequencies = np.fft.rfftfreq(samples, 1 / rate)
    return float(np.max(spectrum[np.abs(frequencies - frequency) < 5]))


def main():
    folder = ROOT / "test-results" / f"native_{time.strftime('%Y%m%d_%H%M%S')}"
    folder.mkdir(parents=True, exist_ok=False)
    before = cspa.default_output_device_id()
    device = next((item for item in cspa.output_devices() if "VB-Audio Cable A" in (item.name or "")), None)
    if device is None:
        raise RuntimeError("An installed VB-Audio Cable A endpoint is required for this controlled test")
    workers = []
    sessions = []
    try:
        target, target_start = emitter(folder, "target", device.device_id, 440, 3)
        workers.append(target)
        other, other_start = emitter(folder, "other", device.device_id, 1300, 3)
        workers.append(other)
        blocks = []
        process_session = CaptureSession(SourceConfig("process", str(target.pid), "controlled-440Hz",
                                                       folder, save=True, hrtf="不适用", notes="Controlled native integration test"), blocks.append)
        sessions.append(process_session)
        process_session.start()
        wait_for(lambda: process_session.snapshot()["format"] is not None or process_session.finished.is_set())
        if process_session.error:
            raise RuntimeError(process_session.error)
        target_start.touch()
        other_start.touch()
        for worker in workers:
            worker.wait(timeout=10)
            if worker.returncode:
                raise RuntimeError(worker.communicate()[1])
        assert process_session.wait(10), "Capture did not stop after target exit"
        assert not process_session.error, process_session.error
        signal, rate = sf.read(process_session.directory / "audio.wav", dtype="float32", always_2d=True)
        assert rate == 48000 and signal.shape[1] == 2
        assert sf.info(process_session.directory / "audio.wav").subtype == "FLOAT"
        spectrum = np.abs(np.fft.rfft(signal, axis=0))
        target_peak = peak_near(spectrum[:, 0], 440, rate, len(signal))
        interference = peak_near(spectrum[:, 0], 1300, rate, len(signal))
        assert target_peak > 10, "Target was not captured"
        assert interference / target_peak < .01, "Unrelated process leaked into process capture"
        assert peak_near(spectrum[:, 1], 880, rate, len(signal)) > 5, "Right channel lost"
        rms = np.sqrt(np.mean(signal.astype(np.float64) ** 2, axis=0))
        assert 1.8 < rms[0] / rms[1] < 2.2, "Channel amplitudes were changed"
        rows = [json.loads(line) for line in (process_session.directory / "packets.jsonl").read_text().splitlines()]
        assert sum(row["audio_time_ns"] is not None for row in rows) >= len(rows) * .95
        assert all(row["stream_start_frame"] == row["file_start_frame"] for row in rows)
        snapshot = process_session.snapshot()
        assert snapshot["age_p50_ms"] is not None and -5 < snapshot["age_p50_ms"] < 200
        assert blocks and all(block.format.channels == 2 for block in blocks)
        assert snapshot["discontinuities"] < 5, "Continuous signal produced false discontinuities"
        # A second capture checks the independent endpoint-loopback path.
        rendered, rendered_start = emitter(folder, "endpoint", device.device_id, 660, 1.5)
        workers.append(rendered)
        endpoint_blocks = []
        endpoint_session = CaptureSession(SourceConfig("device", device.device_id, device.name, folder, save=False), endpoint_blocks.append)
        sessions.append(endpoint_session)
        endpoint_session.start()
        wait_for(lambda: endpoint_session.snapshot()["format"] is not None or endpoint_session.finished.is_set())
        rendered_start.touch()
        rendered.wait(timeout=10)
        time.sleep(.15)
        endpoint_session.stop()
        assert endpoint_session.wait(5)
        assert not endpoint_session.error, endpoint_session.error
        assert endpoint_blocks
        endpoint_signal = np.concatenate([block.samples for block in endpoint_blocks])
        assert np.max(np.abs(endpoint_signal)) > .01
        assert cspa.default_output_device_id() == before, "Default output was changed"
        report = {
            "passed": True, "endpoint": device.name,
            "process_isolation_interference_ratio": interference / target_peak,
            "left_right_rms_ratio": float(rms[0] / rms[1]),
            "saved_frames": len(signal), "saved_format": str(sf.info(process_session.directory / "audio.wav")),
            "valid_timestamps": sum(row["audio_time_ns"] is not None for row in rows),
            "packets": len(rows), "first_frame_age_p50_ms": snapshot["age_p50_ms"],
            "first_frame_age_p95_ms": snapshot["age_p95_ms"],
            "native_discontinuities": snapshot["discontinuities"],
            "analysis_dropped_blocks": snapshot["analysis_drops"],
            "endpoint_loopback_frames": len(endpoint_signal), "default_output_unchanged": True,
            "session_directory": str(process_session.directory),
        }
        (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        for session in sessions:
            session.stop()
            session.wait(20)
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
            worker.communicate(timeout=5)


if __name__ == "__main__":
    main()
