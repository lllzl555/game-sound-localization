import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from sound_capture.model import AudioBlock, AudioFormat
from sound_display.projection import marker_strength, offscreen_edges, project_azimuth
from sound_localization.live import LiveDirectionWorker


def test_perspective_matches_camera_rays_and_hides_rear():
    assert project_azimuth(0, 2560) == 1279.5
    assert project_azimuth(-45, 2560) == 0
    assert project_azimuth(45, 2560) == 2559
    # A ray halfway from center to the right edge is atan(0.5), not 22.5°.
    assert project_azimuth(math.degrees(math.atan(.5)), 2560) == pytest.approx(2559 * .75)
    assert project_azimuth(-30, 2560) + project_azimuth(30, 2560) == pytest.approx(2559)
    assert project_azimuth(30, 2560, 60) == pytest.approx(2559)
    for angle in (46, 90, 135, 179, -180, 180, 225, float("nan"), float("inf")):
        assert project_azimuth(angle, 2560) is None
    assert project_azimuth(360, 2560) == 1279.5


def test_marker_expiry_uses_audio_age_and_rejects_bad_results():
    now = 2_000_000_000
    result = {"status": "ok", "accepted": True, "azimuth_deg": 20, "freshness_time_ns": now - 100_000_000}
    assert marker_strength(result, now) == 1
    assert marker_strength({**result, "freshness_time_ns": now - 500_000_000}, now) == .5
    assert marker_strength({**result, "freshness_time_ns": now - 650_000_000,
                            "completed_time_ns": now}, now) == 0
    assert marker_strength({**result, "freshness_time_ns": now + 100_000_000}, now) == 0
    for status in ("silent", "ambiguous", "poor_fit", "buffering", "error", "stopped"):
        assert marker_strength({**result, "status": status}, now) == 0
    assert marker_strength({**result, "accepted": False}, now) == 0


def test_offscreen_edges_follow_direction_and_current_fov():
    assert offscreen_edges(60, 2560) == (2559.,)
    assert offscreen_edges(-60, 2560) == (0.,)
    assert offscreen_edges(135, 2560) == (2559.,)
    assert offscreen_edges(-135, 2560) == (0.,)
    assert offscreen_edges(300, 2560) == (0.,)
    for angle in (-45, 0, 45, 360, float("nan"), float("inf")):
        assert offscreen_edges(angle, 2560) == ()
    assert offscreen_edges(40, 2560, 60) == (2559.,)
    assert offscreen_edges(60, 2560, 120) == ()
    assert offscreen_edges(180, 2560) == (0., 2559.)
    assert offscreen_edges(-180, 2560) == (0., 2559.)


def block(start=0, *, audio_time=None, flags=(), channels=2):
    now = time.perf_counter_ns()
    return AudioBlock(np.zeros((480, channels), dtype=np.float32),
                      AudioFormat(48000, channels, ("FL", "FR")[:channels]), start,
                      now - 20_000_000 if audio_time is None else audio_time,
                      now, flags=flags, original_audio_time_ns=1)


def await_result(worker, predicate):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        value = worker.snapshot()
        if predicate(value):
            return value
        time.sleep(.005)
    pytest.fail(f"Worker timed out: {worker.snapshot()}")


class FakeStream:
    def __init__(self):
        self.extractor = SimpleNamespace(total_frames=0)
        self.history = []

    def push(self, audio):
        self.extractor.total_frames += audio.frames
        end = self.extractor.total_frames / 48000
        self.history = [SimpleNamespace(usable=bool(audio.samples[0, 0] == 0), row={"end_s": end})]
        return [{"status": "ok", "accepted": True, "azimuth_deg": 30, "end_s": end}]


def test_live_worker_replay_clock_boundaries_silence_and_shutdown():
    instances = []
    def factory():
        stream = FakeStream()
        instances.append(stream)
        return stream
    worker = LiveDirectionWorker(stream_factory=factory)
    worker.start()
    try:
        audio = block()
        worker.submit(audio)
        row = await_result(worker, lambda r: r.get("status") == "ok")
        assert row["source_end_time_ns"] == audio.audio_time_ns + 10_000_000
        assert row["freshness_time_ns"] != audio.original_audio_time_ns
        before = len(instances)
        worker.submit(block(960, flags=("queue_gap",)))
        await_result(worker, lambda r: r.get("freshness_time_ns", 0) > row["freshness_time_ns"])
        assert len(instances) > before
        quiet = block(1440)
        # FakeStream deliberately treats nonzero input as unusable.
        quiet = AudioBlock(np.ones((480, 2), dtype=np.float32), quiet.format, 1440,
                           quiet.audio_time_ns, quiet.received_time_ns)
        worker.submit(quiet)
        row = await_result(worker, lambda r: r.get("status") == "silent")
        assert row["azimuth_deg"] is None and not row["accepted"]
    finally:
        worker.stop()
        assert worker.finished.wait(2)
    assert worker.snapshot()["status"] == "stopped"


def test_live_queue_bounded_and_invalid_format_does_not_escape_to_capture():
    worker = LiveDirectionWorker(stream_factory=FakeStream)
    for i in range(100):
        worker.submit(block(i * 480))
    assert worker._queue.qsize() <= 12
    assert worker.snapshot()["inference_drops"] >= 88
    worker.stop()
    invalid = LiveDirectionWorker(stream_factory=FakeStream)
    invalid.start()
    try:
        invalid.submit(block(channels=1))
        value = await_result(invalid, lambda r: r.get("status") == "error")
        assert "原始双声道" in value["error"]
        assert not value["accepted"]
    finally:
        invalid.stop()
        assert invalid.finished.wait(2)


def test_real_model_replay_reaches_visible_marker_then_clears_on_silence(tmp_path):
    import threading
    import soundfile as sf
    from sound_capture.replay import replay_blocks
    from sound_localization.live import DEFAULT_MODEL
    from sound_localization.refined_model import RefinedLocalizer
    from sound_localization.refinement import apply_lateral_gain
    if not DEFAULT_MODEL.is_file():
        pytest.skip("Deployable model not available")
    model = RefinedLocalizer.load(DEFAULT_MODEL)
    impulse = np.fft.irfft(model.hrtf.transfer([25.])[0], n=2048, axis=0)[:700]
    source = np.random.default_rng(42).normal(0, .05, 38400)
    active = np.column_stack([np.convolve(source, impulse[:, ear])[:len(source)] for ear in range(2)])
    audio = np.vstack((active, np.zeros((38400, 2))))
    path = tmp_path / "reference.wav"
    sf.write(path, audio, 48000, subtype="FLOAT")
    worker = LiveDirectionWorker()
    worker.start()
    visible = []
    try:
        await_result(worker, lambda r: r["status"] == "buffering")
        for audio_block in replay_blocks(path, threading.Event()):
            worker.submit(audio_block)
            row = worker.snapshot()
            if marker_strength(row, time.perf_counter_ns()) and project_azimuth(row["azimuth_deg"], 2560) is not None:
                visible.append(row["azimuth_deg"])
        row = await_result(worker, lambda r: r.get("end_s", 0) >= 1.4)
        assert visible, "No accepted real-model direction reached the display"
        assert np.median(visible) == pytest.approx(float(apply_lateral_gain(25., model.lateral_gain)), abs=2)
        assert row["status"] == "silent"
        assert marker_strength(row, time.perf_counter_ns()) == 0
    finally:
        worker.stop()
        assert worker.finished.wait(3)


def _native_ruler_check():
    import os
    import tkinter as tk
    from sound_display.overlay import DirectionRuler
    from sound_display.windows import enable_dpi_awareness
    enable_dpi_awareness()
    root = tk.Tk()
    root.geometry("800x500+40+40")
    root.update()
    ruler = DirectionRuler(root)
    try:
        native = ruler.native
        actual_foreground = native.user.GetForegroundWindow
        before = actual_foreground()
        # Model the selected game being foreground without moving focus away
        # from the user's current app. Still check actual foreground afterwards.
        native.user.GetForegroundWindow = lambda: native.root_handle(root)
        now = time.perf_counter_ns()
        result = {"status": "ok", "accepted": True, "azimuth_deg": 30, "freshness_time_ns": now}
        ruler.update(result, now, pid=os.getpid())
        root.update()
        assert actual_foreground() == before
        assert ruler._visible
        assert ruler.marker_x == pytest.approx(project_azimuth(30, 800))
        import ctypes
        from ctypes import wintypes as wt
        rect, origin = wt.RECT(), wt.POINT()
        target_origin = wt.POINT()
        native.user.ClientToScreen(native.root_handle(root), ctypes.byref(target_origin))
        native.user.GetClientRect(ruler.hwnd, ctypes.byref(rect))
        native.user.ClientToScreen(ruler.hwnd, ctypes.byref(origin))
        assert rect.right == 800
        assert origin.x == target_origin.x
        assert origin.y == target_origin.y + 500 - 24 - 94
        assert ruler.readout_text == "+30.0°"
        style = native.user.GetWindowLongPtrW(ruler.hwnd, -20)
        assert style & 0x08080020 == 0x08080020
        # Win32 hit testing must find the underlying app, not the overlay.
        native.user.WindowFromPoint.argtypes = [wt.POINT]
        native.user.WindowFromPoint.restype = wt.HWND
        hit = native.user.WindowFromPoint(wt.POINT(origin.x + 400, origin.y + 55))
        assert native.user.GetAncestor(hit, 2) != ruler.hwnd
        ruler.update({**result, "azimuth_deg": 135}, now, pid=os.getpid())
        assert ruler.marker_x is None
        assert ruler.edge_xs == (799.,)
        assert ruler.readout_text == "+135.0°"
        for angle, edges in ((60, (799.,)), (-60, (0.,)), (-180, (0., 799.))):
            ruler.update({**result, "azimuth_deg": angle}, now, pid=os.getpid())
            assert ruler.marker_x is None
            assert ruler.edge_xs == edges
            blocks = ruler.canvas.find_withtag("edge")
            assert len(blocks) == len(edges)
            assert all(ruler.canvas.type(item) == "rectangle" for item in blocks)
            assert ruler.readout_text == f"{angle:+.1f}°"
        ruler.update(result, now, pid=os.getpid())
        assert ruler.marker_x is not None
        assert not ruler.edge_xs and not ruler.canvas.find_withtag("edge")
        ruler.update({**result, "status": "ambiguous", "accepted": False}, now, pid=os.getpid())
        assert ruler.marker_x is None
        assert not ruler.edge_xs
        assert ruler.readout_text == "候选 +30.0°"
        ruler.update({**result, "azimuth_deg": 60}, now + 700_000_000, pid=os.getpid())
        assert ruler.marker_x is None
        assert not ruler.edge_xs and not ruler.canvas.find_withtag("edge")
        assert ruler.readout_text == "—"
        ruler.hide()
        assert not native.user.IsWindowVisible(ruler.hwnd)
        assert not native.user.IsWindowVisible(ruler.readout_hwnd)
        native.user.GetForegroundWindow = lambda: 0
        ruler.update(result, now, pid=os.getpid())
        assert not ruler._visible
    finally:
        ruler.destroy()
        root.destroy()


def test_native_ruler_tracks_client_pixels_without_stealing_focus():
    import subprocess
    import sys
    from pathlib import Path
    # Keep process-wide DPI/Tk initialization out of other GUI tests.
    result = subprocess.run([sys.executable, "-X", "utf8", "-c",
                             "import runpy; runpy.run_path('tests/test_display.py')['_native_ruler_check']()"],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True,
                            text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
