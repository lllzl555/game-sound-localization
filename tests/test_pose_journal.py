import json
from pathlib import Path
from types import SimpleNamespace
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from sound_display.motion import MouseYaw
from sound_display.pose_journal import SessionPoseJournal
from sound_localization.pose_alignment import PoseTimeline
from tools.analyze_pose_probe import analyze_probe


class SharedListener:
    def __init__(self, yaw, *, moving=True, previous_packets=0):
        self.yaw, self.moving = yaw, moving
        self.count, self.foreground = previous_packets, 42
        self.ready, self.finished = threading.Event(), threading.Event()
        self.ready.set()
        self.error, self.stop_calls = None, 0

    def poll_focus(self):
        self.yaw.observe_foreground(self.foreground)
        if self.moving and self.foreground == 42:
            self.yaw.feed(1, 42)
            self.count += 1

    def diagnostics(self):
        return {'target_horizontal_packets': self.count, 'permission_warning': ''}

    def stop(self):
        self.stop_calls += 1
        self.finished.set()


class ExistingAudioSession:
    def __init__(self, path):
        self.config = SimpleNamespace(mode='process', value='42', save=True)
        self.directory = path
        self.directory.mkdir()
        self.finished = threading.Event()
        self.error, self.stop_calls = None, 0
        self.audio_start = time.perf_counter_ns() + 60_000_000
        self.fmt = dict(sample_rate=48000, channels=2, channel_layout=['FL', 'FR'],
                        source_sample_type='float32', channel_mask=None)
        sf.write(path / 'audio.wav', np.random.default_rng(42).normal(0, .03, (5760, 2)), 48000, subtype='FLOAT')
        (path / 'session.json').write_text(json.dumps(dict(complete=True, format=self.fmt,
            source={'mode': 'process', 'value': '42'})), encoding='utf-8')
        (path / 'packets.jsonl').write_text(json.dumps(dict(file_start_frame=0, stream_start_frame=0,
            frames=5760, audio_time_ns=self.audio_start, flags=[])) + '\n', encoding='utf-8')

    def snapshot(self):
        return {'frames': 5760, 'format': self.fmt, 'plot': np.zeros((10, 2))}

    def stop(self):
        self.stop_calls += 1


class SyntheticProcessSource:
    def __init__(self, *, pid):
        from sound_capture.model import AudioFormat
        assert pid == 42
        self.format = AudioFormat(48000, 2, ('FL', 'FR'), 'float32')
        self.count = 0
    def __enter__(self):
        self.start_ns = time.perf_counter_ns()
        return self
    def __exit__(self, *args):
        pass
    def read(self, timeout):
        from sound_capture.model import AudioBlock
        if self.count >= 30:
            raise EOFError('controlled source completed')
        time.sleep(.01)
        index = self.count
        self.count += 1
        audio = np.random.default_rng(index).normal(0, .03, (480, 2)).astype('float32')
        return [AudioBlock(audio, self.format, index * 480,
            self.start_ns + index * 10_000_000, time.perf_counter_ns())]


def begin(tmp_path, *, moving=True, previous_packets=0):
    session = ExistingAudioSession(tmp_path / 'recording')
    yaw = MouseYaw(.01)
    yaw.set_target(42)
    listener = SharedListener(yaw, moving=moving, previous_packets=previous_packets)
    journal = SessionPoseJournal(session, yaw, listener)
    journal.start()
    assert journal.ready.wait(2)
    return session, yaw, listener, journal


def finish(session, listener, journal):
    session.finished.set()
    assert journal.finished.wait(3)
    assert session.stop_calls == listener.stop_calls == 0


def test_gui_sidecar_roundtrip_uses_original_audio_clock_without_owning_capture(tmp_path):
    session, yaw, listener, journal = begin(tmp_path)
    time.sleep(.28)
    finish(session, listener, journal)
    metadata = journal.metadata
    assert metadata['complete'] and metadata['analysis_ready'], metadata
    assert 'plot' not in metadata['audio_statistics']
    assert metadata['fresh_target_horizontal_packets'] > 0
    assert metadata['aligned_40ms_windows'] > 0
    assert metadata['raw_input_knots'] > 0
    timeline = PoseTimeline.from_jsonl(session.directory / 'poses.jsonl')
    assert timeline.pose_window(session.audio_start, session.audio_start + 100_000_000) is not None
    sofa = Path(__file__).resolve().parents[1] / 'data/hrtf/mit_kemar_large_pinna.sofa'
    result = analyze_probe(SimpleNamespace(probe=session.directory, output=tmp_path / 'analysis.json',
        sofa=sofa, start=0., seconds=.12, pose_offset_ms=0., no_refine=True))
    assert result['clock_domain'] == 'original_capture_qpc_ns'
    assert result['alignment_status_counts']['ok'] >= 5


def test_previous_session_input_does_not_make_new_recording_ready(tmp_path):
    session, yaw, listener, journal = begin(tmp_path, moving=False, previous_packets=100)
    time.sleep(.1)
    finish(session, listener, journal)
    assert journal.metadata['complete']
    assert not journal.metadata['analysis_ready']
    assert journal.metadata['fresh_target_horizontal_packets'] == 0
    assert journal.metadata['valid_pose_samples'] == 0


def test_mid_recording_calibration_change_is_rejected_without_stopping_audio(tmp_path):
    session, yaw, listener, journal = begin(tmp_path)
    time.sleep(.1)
    yaw.gain = .02
    time.sleep(.06)
    finish(session, listener, journal)
    assert journal.metadata['gain_changed_during_recording']
    assert journal.metadata['complete'] and not journal.metadata['analysis_ready']


def test_focus_loss_produces_invalid_pose_rows(tmp_path):
    session, yaw, listener, journal = begin(tmp_path)
    time.sleep(.1)
    listener.foreground = 7
    time.sleep(.06)
    finish(session, listener, journal)
    rows = [json.loads(line) for line in (session.directory / 'poses.jsonl').read_text(encoding='utf-8').splitlines()][1:]
    assert any(r['valid'] for r in rows)
    assert all(not r['valid'] and r['yaw_deg'] is None for r in rows[-3:])


def test_manual_observer_cancel_does_not_stop_shared_objects(tmp_path):
    session, yaw, listener, journal = begin(tmp_path)
    journal.stop()
    assert journal.finished.wait(2)
    assert session.stop_calls == listener.stop_calls == 0
    assert not journal.metadata['complete'] and not journal.metadata['analysis_ready']


def test_sidecar_collision_does_not_overwrite_existing_file(tmp_path):
    session = ExistingAudioSession(tmp_path / 'recording')
    original = session.directory / 'probe.json'
    original.write_text('existing data', encoding='utf-8')
    yaw = MouseYaw(.01)
    yaw.set_target(42)
    listener = SharedListener(yaw)
    journal = SessionPoseJournal(session, yaw, listener)
    journal.start()
    assert journal.finished.wait(2)
    assert journal.error and original.read_text(encoding='utf-8') == 'existing data'
    assert session.stop_calls == listener.stop_calls == 0


def test_final_snapshot_failure_always_finishes_observer(tmp_path):
    session, yaw, listener, journal = begin(tmp_path)
    session.snapshot = lambda: (_ for _ in ()).throw(RuntimeError('snapshot unavailable'))
    session.finished.set()
    assert journal.finished.wait(2)
    assert journal.error == 'snapshot unavailable'
    assert not journal.metadata['analysis_ready']


def test_pose_and_audio_from_disjoint_times_are_not_analysis_ready(tmp_path):
    session = ExistingAudioSession(tmp_path / 'recording')
    rows = json.loads((session.directory / 'packets.jsonl').read_text(encoding='utf-8'))
    rows['audio_time_ns'] -= 10_000_000_000
    (session.directory / 'packets.jsonl').write_text(json.dumps(rows) + '\n', encoding='utf-8')
    yaw = MouseYaw(.01)
    yaw.set_target(42)
    listener = SharedListener(yaw)
    journal = SessionPoseJournal(session, yaw, listener)
    journal.start()
    assert journal.ready.wait(2)
    time.sleep(.13)
    finish(session, listener, journal)
    assert journal.metadata['valid_pose_samples'] > 5
    assert journal.metadata['complete'] and not journal.metadata['analysis_ready']
    assert journal.metadata['aligned_40ms_windows'] == 0


def test_gui_attaches_journal_without_a_direction_overlay(tmp_path):
    # Native Tk interpreters are isolated, like the existing GUI integration
    # tests. No desktop input, actual process audio or visible window is used.
    import subprocess
    import sys
    script = r'''
import sys, time, runpy, tkinter as tk
from pathlib import Path
from sound_capture.gui import CaptureApp
from sound_display.motion import MouseYaw
import sound_capture.wasapi as wasapi
helpers = runpy.run_path('tests/test_pose_journal.py')
wasapi.WasapiSource = helpers['SyntheticProcessSource']
CaptureApp.refresh = lambda self: None
root = tk.Tk()
root.withdraw()
app = CaptureApp(root)
try:
    app.ruler_enabled.set(False)
    # Missing calibration must not prevent ordinary raw-audio acquisition.
    app.mouse_yaw = MouseYaw()
    app.mouse_yaw.set_target(42)
    app.mouse_listener = helpers['SharedListener'](app.mouse_yaw)
    app._ensure_mouse_capture = lambda pid: None
    app.pid.set('42')
    app.destination.set(sys.argv[1])
    app.start()
    assert app.pose_journal is None
    deadline = time.monotonic() + 5
    while not app.session.finished.is_set():
        root.update()
        assert time.monotonic() < deadline
        time.sleep(.005)
    app.tick()
    assert app.session.error is None
    assert (app.session.directory / 'audio.wav').exists()
    app.mouse_yaw = MouseYaw(.01)
    app.mouse_yaw.set_target(42)
    app.mouse_listener = helpers['SharedListener'](app.mouse_yaw)
    app._ensure_mouse_capture = lambda pid: None
    app.pid.set('42')
    app.destination.set(sys.argv[1])
    app.start()
    journal = app.pose_journal
    assert journal is not None
    assert app.direction_worker is None
    deadline = time.monotonic() + 5
    while app.session.snapshot()['frames'] < 4800:
        root.update()
        assert time.monotonic() < deadline
        time.sleep(.005)
    app.close()
    assert app.mouse_listener.stop_calls == 0  # tail must be journaled first
    while not app.mouse_listener.finished.is_set():
        root.update()
        assert time.monotonic() < deadline
        time.sleep(.005)
    assert journal.finished.is_set()
    assert journal.error is None, journal.error
    assert journal.metadata['analysis_ready'], journal.metadata
    assert app.session.error is None
finally:
    if app.session:
        app.session.stop()
        app.session.wait(3)
    if app.pose_journal and not app.pose_journal.finished.is_set():
        app.pose_journal.stop()
        app.pose_journal.finished.wait(2)
    try: root.destroy()
    except tk.TclError: pass
'''
    result = subprocess.run([sys.executable, '-X', 'utf8', '-c', script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, encoding='utf-8', timeout=12)
    assert result.returncode == 0, result.stdout + result.stderr


def test_actual_session_pipeline_can_finalize_pose_json_with_numpy_preview(tmp_path, monkeypatch):
    from sound_capture.session import CaptureSession, SourceConfig
    import sound_capture.wasapi as wasapi
    monkeypatch.setattr(wasapi, 'WasapiSource', SyntheticProcessSource)
    session = CaptureSession(SourceConfig('process', '42', 'controlled source', tmp_path))
    yaw = MouseYaw(.01)
    yaw.set_target(42)
    listener = SharedListener(yaw)
    journal = SessionPoseJournal(session, yaw, listener)
    journal.start()
    session.start()
    assert session.finished.wait(5)
    assert journal.finished.wait(4)
    assert session.error is None, session.error
    assert journal.error is None, journal.error
    assert isinstance(session.snapshot()['plot'], np.ndarray)
    metadata = json.loads((session.directory / 'probe.json').read_text(encoding='utf-8'))
    assert metadata['complete'] and metadata['analysis_ready'], metadata
    assert metadata['aligned_40ms_windows'] > 0
    assert 'plot' not in metadata['audio_statistics']
    assert json.loads((session.directory / 'session.json').read_text(encoding='utf-8'))['complete']


def test_alignment_readiness_does_not_bridge_short_audio_segments(tmp_path):
    from sound_display.pose_journal import count_aligned_pose_windows
    path = tmp_path
    stamp = 1_000_000_000
    header = dict(type='header', schema_version=1, clock_domain='capture_qpc_ns', yaw_mode='unwrapped')
    poses = [dict(type='pose', time_ns=stamp + i * 10_000_000, yaw_deg=0., generation=1, valid=True) for i in range(12)]
    (path / 'poses.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in [header] + poses), encoding='utf-8')
    packets = [dict(file_start_frame=0, stream_start_frame=0, frames=1440, audio_time_ns=stamp, flags=[]),
        dict(file_start_frame=1440, stream_start_frame=1440, frames=1440,
             audio_time_ns=stamp + 60_000_000, flags=['clock_gap'])]
    (path / 'packets.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in packets), encoding='utf-8')
    result = count_aligned_pose_windows(path, expected_frames=2880)
    assert result['candidate_audio_windows'] == result['aligned_40ms_windows'] == 0
