import time

import numpy as np
import soundfile as sf

from sound_capture.gui import CaptureApp


def test_gui_replay_start_stop_save_and_marker(tmp_path, monkeypatch):
    import tkinter as tk
    # Exercise the application's widgets directly without desktop input or audio playback.
    monkeypatch.setattr(CaptureApp, "refresh", lambda self: None)
    root = tk.Tk()
    root.withdraw()
    app = CaptureApp(root)
    app.ruler_enabled.set(False)
    reference = tmp_path / "reference.wav"
    t = np.arange(14400) / 48000
    signal = np.column_stack((.2 * np.sin(2 * np.pi * 440 * t), .1 * np.sin(2 * np.pi * 880 * t))).astype(np.float32)
    sf.write(reference, signal, 48000, subtype="FLOAT")
    try:
        app.mode.set("录音文件回放")
        app.mode_changed()
        app.replay_path.set(str(reference))
        app.destination.set(str(tmp_path / "saved"))
        app.save.set(True)
        app.start_button.invoke()
        deadline = time.monotonic() + 6
        marked = False
        while not app.session.finished.is_set():
            root.update()
            if app.session.snapshot()["frames"] > 1000 and not marked:
                app.azimuth.set("90")
                app.mark_button.invoke()
                marked = True
            assert time.monotonic() < deadline
            time.sleep(.01)
        root.update()
        # The UI poll runs every 50 ms, independently of the acquisition thread.
        app.tick()
        assert app.session.error is None
        assert marked
        assert app.start_button.instate(["!disabled"])
        assert app.stop_button.instate(["disabled"])
        assert "48000" in app.format_text.get()
        assert "录音及时间信息" in app.log_widget.get("1.0", "end")
        assert "90.0" in (app.session.directory / "events.csv").read_text(encoding="utf-8-sig")
        recorded, rate = sf.read(app.session.directory / "audio.wav", dtype="float32", always_2d=True)
        assert rate == 48000
        np.testing.assert_array_equal(recorded, signal)
    finally:
        if app.session:
            app.session.stop()
            app.session.wait(5)
        root.destroy()


def test_gui_cold_model_warmup_is_reused_by_replay(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    reference = tmp_path / "warmup.wav"
    sf.write(reference, np.random.default_rng(42).normal(0, .03, (72000, 2)), 48000, subtype="FLOAT")
    script = r'''
import sys, time, tkinter as tk
from sound_capture.gui import CaptureApp
CaptureApp.refresh = lambda self: None
root = tk.Tk()
root.withdraw()
app = CaptureApp(root)
class Ruler:
    rows = 0
    def hide(self): pass
    def update(self, result, *args, **kwargs):
        self.rows += int('end_s' in result)
        return result['status']
app.ruler = Ruler()
try:
    app._warm_direction()
    warm = app._warm_worker
    deadline = time.monotonic() + 15
    while warm.snapshot()['status'] == 'loading':
        root.update()
        assert time.monotonic() < deadline, warm.snapshot()
        time.sleep(.01)
    assert warm.snapshot()['status'] == 'buffering', warm.snapshot()
    app.mode.set('录音文件回放')
    app.mode_changed()
    app.replay_path.set(sys.argv[1])
    app.start()
    assert app.direction_worker is warm
    assert app._warm_worker is None
    deadline = time.monotonic() + 6
    while not app.session.finished.is_set():
        root.update()
        assert time.monotonic() < deadline
        time.sleep(.01)
    app.tick()
    assert app.session.error is None, app.session.error
    assert app.ruler.rows > 0
    assert app.direction_worker is None
    assert warm.finished.wait(2)
finally:
    app._stop_direction()
    if app.session:
        app.session.stop()
        app.session.wait(3)
    root.destroy()
'''
    result = subprocess.run([sys.executable, "-X", "utf8", "-c", script, str(reference)],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True,
                            text=True, encoding="utf-8", timeout=25)
    assert result.returncode == 0, result.stdout + result.stderr


def test_mouse_calibration_window_saves_profile_and_connects_live_provider(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    profile = tmp_path / "mouse.json"
    script = r'''
import os, sys, time, tkinter as tk
from pathlib import Path
from types import SimpleNamespace
from sound_capture.gui import CaptureApp
from sound_capture.session import SourceConfig
from sound_display.motion import load_gain, save_gain
import sound_display.mouse_gui as calibration_gui
CaptureApp.refresh = lambda self: None
root = tk.Tk()
root.withdraw()
app = CaptureApp(root)
calibration_gui.save_gain = lambda gain: save_gain(gain, Path(sys.argv[1]))
try:
    app.pid.set(str(os.getpid()))
    app.open_mouse_calibration()
    dialog = app._mouse_dialog
    assert app.mouse_listener.ready.wait(4)
    assert app.mouse_listener.error is None, app.mouse_listener.error
    # A transient of a withdrawn root reports a 1x1 actual geometry until shown.
    assert dialog.window.winfo_reqheight() <= dialog.window.minsize()[1]
    dialog.toggle()
    app.mouse_yaw.feed(3600, os.getpid())
    dialog.toggle()
    dialog.turn.set(360)
    dialog.apply()
    assert dialog.closed
    assert load_gain(Path(sys.argv[1])) == .1
    app.session = SimpleNamespace(config=SourceConfig('process', str(os.getpid()), 'test', Path('.')), running=False)
    app.direction_worker = SimpleNamespace(pose_provider=None)
    app._configure_mouse_provider()
    assert app.direction_worker.pose_provider.__self__ is app.mouse_yaw
    app.mouse_enabled.set(False)
    app.toggle_mouse()
    assert app.direction_worker.pose_provider is None
    app.direction_worker = None
    app.session = None
finally:
    if app._mouse_dialog is not None and not app._mouse_dialog.closed:
        app._mouse_dialog.close()
    if app.mouse_listener is not None:
        app.mouse_listener.stop()
        assert app.mouse_listener.finished.wait(3)
    app._stop_direction()
    root.destroy()
'''
    result = subprocess.run([sys.executable, "-X", "utf8", "-c", script, str(profile)],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True,
                            text=True, encoding="utf-8", timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
