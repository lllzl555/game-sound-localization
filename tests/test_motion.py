import ctypes as ct
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sound_capture.model import AudioBlock, AudioFormat
from sound_display.motion import MouseYaw, YawPose, load_gain, save_gain
from sound_display.projection import offscreen_edges, project_azimuth
from sound_display.raw_mouse import RawInputHeader, RawMouse, RawMouseListener, relative_dx


def tracker(gain=.1):
    clock = [1_000_000_000]
    yaw = MouseYaw(gain, clock=lambda: clock[0])
    yaw.set_target(42)
    yaw.observe_foreground(42)
    return yaw, clock


def result(yaw, angle=30):
    return {"status": "ok", "accepted": True, "azimuth_deg": angle,
            "yaw_reference_deg": yaw.snapshot()["yaw_deg"], "yaw_generation": yaw.snapshot()["generation"]}


def test_right_turn_30_moves_original_30_to_center_without_double_compensation():
    yaw, clock = tracker()
    audio = result(yaw)
    audio["freshness_time_ns"] = clock[0]
    clock[0] += 100_000_000
    yaw.feed(300, 42)
    shown = yaw.compensate(audio, clock[0])
    assert shown["azimuth_deg"] == 0
    assert shown["audio_azimuth_deg"] == 30
    assert shown["freshness_time_ns"] == audio["freshness_time_ns"]
    assert project_azimuth(shown["azimuth_deg"], 2560) == 1279.5
    assert yaw.compensate(audio, clock[0])["azimuth_deg"] == 0
    assert audio["azimuth_deg"] == 30
    # A NEW relative audio solution already reflects the earlier 30° turn.
    new_audio = result(yaw, 0)
    clock[0] += 10_000_000
    yaw.feed(50, 42)
    assert yaw.compensate(new_audio, clock[0])["azimuth_deg"] == -5


def test_compensation_can_move_an_edge_hint_back_inside_and_wrap_angles():
    yaw, clock = tracker()
    audio = result(yaw, 60)
    assert offscreen_edges(audio["azimuth_deg"], 2560) == (2559.,)
    clock[0] += 1_000_000
    yaw.feed(300, 42)
    shown = yaw.compensate(audio, clock[0])
    assert shown["azimuth_deg"] == 30
    assert not offscreen_edges(shown["azimuth_deg"], 2560)
    assert project_azimuth(shown["azimuth_deg"], 2560) is not None
    clock[0] += 1_000_000
    yaw.feed(4000, 42)
    assert yaw.compensate(audio, clock[0])["azimuth_deg"] == -10


def test_focus_pause_and_recalibration_invalidate_old_audio_anchors():
    yaw, clock = tracker()
    audio = result(yaw)
    clock[0] += 1_000_000
    yaw.feed(1000, 999)
    assert yaw.pose_at(clock[0]) is None
    assert yaw.compensate(audio, clock[0])["accepted"] is False
    yaw.observe_foreground(42)
    assert yaw.snapshot()["yaw_deg"] == 0
    assert yaw.compensate(audio, clock[0])["accepted"] is False
    audio = result(yaw)
    yaw.toggle_pause()
    clock[0] += 1_000_000
    yaw.feed(1000, 42)
    assert yaw.snapshot()["yaw_deg"] == 0
    assert not yaw.compensate(audio, clock[0])["accepted"]
    yaw.toggle_pause()
    yaw.observe_foreground(42)
    assert not yaw.compensate(audio, clock[0])["accepted"]
    yaw.set_enabled(False)
    assert yaw.compensate(audio, clock[0]) is audio


def test_pose_interpolation_keeps_idle_periods_stationary_and_history_bounded():
    yaw, clock = tracker()
    start = clock[0]
    clock[0] += 100_000_000
    yaw.feed(100, 42)
    assert yaw.pose_at(start + 50_000_000).yaw_deg == 0
    clock[0] += 2_000_000
    yaw.feed(100, 42)
    assert yaw.pose_at(clock[0] - 1_000_000).yaw_deg == 15
    before = yaw.snapshot()["yaw_deg"]
    yaw.feed(999, 42, clock[0] - 5_000_000)  # A late callback must not reorder samples.
    assert yaw.snapshot()["yaw_deg"] == before
    for _ in range(20000):
        clock[0] += 500_000
        yaw.feed(1, 42)
    assert len(yaw._history) <= 65536
    assert yaw.pose_at(start) is None


def test_calibration_signed_counts_validation_and_persistence(tmp_path):
    yaw, clock = tracker(None)
    audio = {"status": "ok", "accepted": True, "azimuth_deg": 30}
    assert yaw.compensate(audio, clock[0]) is audio
    yaw.toggle_calibration()
    clock[0] += 1_000_000
    yaw.feed(3600, 42)
    yaw.feed(999, 77)  # The desktop and other applications do not count.
    yaw.toggle_calibration()
    assert yaw.snapshot()["calibration_counts"] == 3600
    assert yaw.apply_calibration(360) == .1
    path = tmp_path / "settings/mouse_turn.json"
    save_gain(.1, path)
    assert load_gain(path) == .1
    yaw.toggle_calibration()
    clock[0] += 1_000_000
    yaw.feed(-3600, 42)
    yaw.toggle_calibration()
    assert yaw.apply_calibration(360) == -.1  # Inverted horizontal input is supported.
    yaw.toggle_calibration()
    yaw.toggle_calibration()
    with pytest.raises(ValueError):
        yaw.apply_calibration(360)
    for gain in (0, math.nan, math.inf, 2):
        with pytest.raises(ValueError):
            save_gain(gain, path)
    assert load_gain(path) == .1


def packet(dx, *, flags=0, kind=0):
    mouse = RawMouse(flags=flags, dx=dx)
    header = RawInputHeader(kind=kind, size=ct.sizeof(RawInputHeader) + ct.sizeof(mouse))
    return bytes(header) + bytes(mouse)


def test_raw_input_layout_and_relative_packet_filter():
    assert ct.sizeof(RawMouse) == 24
    assert ct.sizeof(RawInputHeader) == (24 if ct.sizeof(ct.c_void_p) == 8 else 16)
    assert relative_dx(packet(300)) == 300
    assert relative_dx(packet(-300, flags=8)) == -300
    assert relative_dx(packet(300, flags=1)) is None
    assert relative_dx(packet(300, kind=1)) is None
    assert relative_dx(packet(300)[:-1]) is None


def test_native_raw_input_listener_starts_and_stops_without_a_visible_window():
    listener = RawMouseListener(MouseYaw())
    listener.start()
    try:
        assert listener.ready.wait(4)
        assert listener.error is None, listener.error
        assert listener.hwnd is not None
    finally:
        listener.stop()
        assert listener.finished.wait(4)
    assert listener.hwnd is None


def test_real_packet_processing_reaches_calibration_and_reports_pid_filter(monkeypatch):
    yaw = MouseYaw()
    yaw.set_target(42)
    listener = RawMouseListener(yaw, register_hotkeys=False)
    monkeypatch.setattr(listener, "foreground_pid", lambda: 42)
    listener.toggle_calibration()
    listener._process_packet(packet(300))
    assert yaw.snapshot()["calibration_counts"] == 300
    assert listener.diagnostics()["calibration_target_horizontal_packets"] == 1
    monkeypatch.setattr(listener, "foreground_pid", lambda: 99)
    listener._process_packet(packet(-500))
    assert yaw.snapshot()["calibration_counts"] == 300
    assert listener.diagnostics()["foreground_pid"] == 99
    assert listener.diagnostics()["calibration_relative_packets"] == 2
    listener._process_packet(packet(100, flags=1))
    assert listener.diagnostics()["calibration_absolute_packets"] == 1


def test_input_diagnostics_distinguish_permission_mismatch_and_missing_packets():
    from sound_display.mouse_gui import input_diagnostic_text
    snap = {"target_pid": 42, "calibrating": True, "calibration_ready": False, "calibration_counts": 0}
    assert "尚未收到原始鼠标事件" in input_diagnostic_text(snap, {})
    warning = "游戏为管理员权限，采集器为普通权限"
    assert warning in input_diagnostic_text(snap, {"permission_warning": warning})
    text = input_diagnostic_text(snap, {"calibration_input_messages": 10, "calibration_relative_packets": 10,
                                       "current_foreground_pid": 99})
    assert "没有所选游戏的水平移动" in text
    text = input_diagnostic_text(snap, {"calibration_input_messages": 10, "calibration_absolute_packets": 10})
    assert "绝对坐标" in text


def test_process_elevation_query_is_read_only():
    import os
    from sound_display.windows import process_elevated
    assert isinstance(process_elevated(os.getpid()), bool)
    assert process_elevated(None) is None
    assert process_elevated(0xFFFFFFFE) is None


def test_admin_launcher_quotes_paths_and_leaves_uac_to_windows(tmp_path):
    from run_capture_admin import launch_elevated
    project = tmp_path / "project with spaces"
    python = project / ".venv/Scripts/pythonw.exe"
    python.parent.mkdir(parents=True)
    python.touch()
    calls = []
    def shell(*args):
        calls.append(args)
        return 42
    launch_elevated(project, shell_execute=shell)
    assert calls == [(None, "runas", str(python), f'"{project / "run_capture.py"}"', str(project), 1)]
    with pytest.raises(OSError, match="取消或失败"):
        launch_elevated(project, shell_execute=lambda *args: 5)


def test_real_model_drops_turning_windows_and_reanchors_after_turn():
    from sound_localization.live import DEFAULT_MODEL
    from sound_localization.refined_model import RefinedLocalizer, RefinedStream
    if not DEFAULT_MODEL.exists():
        pytest.skip("Deployable model not available")
    model = RefinedLocalizer.load(DEFAULT_MODEL)
    rng = np.random.default_rng(42)
    pieces = []
    for angle in (30, 0):
        impulse = np.fft.irfft(model.hrtf.transfer([angle])[0], n=2048, axis=0)[:700]
        source = rng.normal(0, .05, 38400)
        pieces.append(np.column_stack([np.convolve(source, impulse[:, ear])[:len(source)] for ear in range(2)]))
    audio = np.vstack(pieces).astype(np.float32)
    start = 1_000_000_000
    def pose_at(stamp):
        return YawPose(0 if stamp < start + 800_000_000 else 30, 1)
    stream = RefinedStream(model, pose_provider=pose_at)
    fmt = AudioFormat(48000, 2, ("FL", "FR"))
    rows = []
    for offset in range(0, len(audio), 480):
        block = AudioBlock(audio[offset:offset + 480], fmt, offset,
                           start + round(offset / 48000 * 1e9), start)
        rows.extend(stream.push(block))
    first = [r for r in rows if r["end_s"] < .8 and r["accepted"]]
    last = [r for r in rows if r["end_s"] > 1.1 and r["accepted"]]
    assert first and last
    assert first[-1]["yaw_reference_deg"] == 0
    assert last[-1]["yaw_reference_deg"] == 30
    assert abs(last[-1]["azimuth_deg"]) < 2
    assert not any(.8 < r["end_s"] < 1.0 for r in rows)
