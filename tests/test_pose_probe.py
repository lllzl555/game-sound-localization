import argparse
import json
from pathlib import Path
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from sound_localization.pose_alignment import PoseTimeline
from tools.capture_pose_probe import capture_probe
from tools.analyze_pose_probe import analyze_probe


class FakeListener:
    move = True

    def __init__(self, yaw, *, register_hotkeys):
        assert register_hotkeys is False
        self.yaw = yaw
        self.ready, self.finished = threading.Event(), threading.Event()
        self.error = None
        self.count = 0

    def start(self):
        self.ready.set()

    def poll_focus(self):
        self.yaw.observe_foreground(42)
        if self.move:
            if self.count == 3:
                stamp = time.perf_counter_ns()
                self.yaw.feed(500, 42, stamp - 8_000_000)
                self.yaw.feed(-500, 42, stamp - 5_000_000)
            self.yaw.feed(1, 42)
            self.count += 1

    def diagnostics(self):
        return {'target_horizontal_packets': self.count, 'permission_warning': ''}

    def stop(self):
        self.finished.set()


class FakeSession:
    def __init__(self, config):
        self.config = config
        self.directory = config.output_root / 'controlled_fake_capture'
        self.finished = threading.Event()
        self.error = None

    def start(self):
        self.directory.mkdir(parents=True)
        self.start_ns = time.perf_counter_ns() + 80_000_000

    def stop(self):
        n = 5760
        fmt = {'sample_rate': 48000, 'channels': 2, 'channel_layout': ['FL', 'FR'], 'source_sample_type': 'float32', 'channel_mask': None}
        sf.write(self.directory / 'audio.wav', np.random.default_rng(42).normal(0, .03, (n, 2)), 48000, subtype='FLOAT')
        metadata = {'complete': True, 'format': fmt, 'source': {'mode': 'process', 'value': self.config.value}}
        (self.directory / 'session.json').write_text(json.dumps(metadata), encoding='utf-8')
        packet = {'file_start_frame': 0, 'stream_start_frame': 0, 'frames': n, 'audio_time_ns': self.start_ns, 'flags': []}
        (self.directory / 'packets.jsonl').write_text(json.dumps(packet) + '\n', encoding='utf-8')
        self.finished.set()

    def wait(self, timeout):
        return self.finished.is_set()

    def snapshot(self):
        return {'frames': 5760, 'format': {'sample_rate': 48000, 'channels': 2}, 'plot': np.zeros((10, 2))}


def args_for(path):
    return argparse.Namespace(pid=42, seconds=.3, output=path, gain=.01, hrtf='test fixture', notes='fake capture')


def test_pose_capture_log_replays_against_original_packet_clock(tmp_path):
    root = tmp_path / 'probe'
    metadata = capture_probe(args_for(root), listener_factory=FakeListener, session_factory=FakeSession)
    assert metadata['complete'] and metadata['analysis_ready']
    assert 'plot' not in metadata['audio_statistics']
    assert metadata['aligned_40ms_windows'] > 0
    timeline = PoseTimeline.from_jsonl(root / 'poses.jsonl')
    assert len(timeline.samples) == metadata['pose_samples']
    assert sum(p.valid for p in timeline.samples) >= 5
    assert max(p.yaw_deg for p in timeline.samples if p.valid) > 4
    assert metadata['raw_input_knots_included'] is True
    sofa = Path(__file__).resolve().parents[1] / 'data/hrtf/mit_kemar_large_pinna.sofa'
    if not sofa.exists():
        pytest.skip('Public SOFA test asset unavailable for analysis')
    result = analyze_probe(argparse.Namespace(probe=root, output=tmp_path / 'result.json', sofa=sofa,
        start=0., seconds=.12, pose_offset_ms=0., no_refine=True))
    assert result['clock_domain'] == 'original_capture_qpc_ns'
    assert result['alignment_status_counts']['ok'] >= 5
    assert result['results'][0]['source_count'] in (0, 1, 2)
    assert result['offset_calibrated_in_game'] is False


def test_pose_probe_does_not_mark_registration_as_actual_mouse_input(tmp_path):
    class NoMovement(FakeListener):
        move = False
    root = tmp_path / 'no_input'
    result = capture_probe(args_for(root), listener_factory=NoMovement, session_factory=FakeSession)
    assert result['complete'] and not result['analysis_ready']
    assert result['valid_pose_samples'] == 0
    with pytest.raises(ValueError, match='没有有效游戏内鼠标输入'):
        analyze_probe(argparse.Namespace(probe=root, output=tmp_path / 'unused.json', sofa=Path('unused'),
            start=0., seconds=.1, pose_offset_ms=0., no_refine=True))


def test_pose_log_rejects_an_undeclared_clock_or_empty_file(tmp_path):
    path = tmp_path / 'poses.jsonl'
    path.write_text('', encoding='utf-8')
    with pytest.raises(ValueError, match='为空'):
        PoseTimeline.from_jsonl(path)
    path.write_text(json.dumps({'type': 'header', 'schema_version': 1, 'clock_domain': 'wall_clock', 'yaw_mode': 'unwrapped'}) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='QPC'):
        PoseTimeline.from_jsonl(path)
