import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf

from tools.freeze_context_zero_eval import create_capsule
from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates


def test_frozen_worker_roundtrip_handles_gate_and_rejects_source_drift(tmp_path):
    frequencies = np.fft.rfftfreq(2048, 1 / 48000)
    profiles = np.tile(np.eye(2), (2, len(frequencies), 1, 1))
    profiles[0, :, 0, 0] = 4
    profiles[1, :, 1, 1] = 4
    noise = np.tile(np.eye(2), (len(frequencies), 1, 1))
    reference = SpectralCovarianceTemplates([-90, 90], profiles, frequencies, nuisance_profile=noise)
    protocol = create_capsule(tmp_path / 'capsule', dict(angles=[-90, 90], profiles=profiles,
        background=noise, frequency_scale=reference.scale), test_fixture=True)
    recording = tmp_path / 'synthetic_recording'
    recording.mkdir()
    audio = np.zeros((28800, 2), dtype='float32')
    audio[9600:19200] = np.random.default_rng(77).normal(0, .003, (9600, 2))
    sf.write(recording / 'audio.wav', audio, 48000, subtype='FLOAT')
    (recording / 'session.json').write_text(json.dumps(dict(complete=True, frames=len(audio),
        format=dict(sample_rate=48000, channels=2, channel_layout=['FL', 'FR'], source_sample_type='float32'),
        source=dict(mode='process', value='42'), settings=dict(notes='multi02_background_hold_take1 synthetic fixture'))), encoding='utf-8')
    (recording / 'packets.jsonl').write_text(json.dumps(dict(file_start_frame=0, stream_start_frame=0,
        frames=len(audio), audio_time_ns=1_000_000_000, flags=[])) + '\n', encoding='utf-8')
    evaluator = Path(__file__).resolve().parents[1] / 'tools/evaluate_context_zero.py'
    command = [sys.executable, '-X', 'utf8', str(evaluator), '--protocol', str(protocol),
        '--recording', str(recording), '--confirmed-target-zero']
    result = subprocess.run(command + ['--output', str(tmp_path / 'first')], capture_output=True, text=True, encoding='utf-8', timeout=35)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((tmp_path / 'first/result.json').read_text(encoding='utf-8'))
    assert report['scope'] == 'synthetic_pipeline_fixture' and report['independent_recordings'] == 0
    assert report['summary']['primary_context_activity']['windows'] == 3
    assert report['summary']['primary_context_activity']['above_gate'] == 1
    assert report['reproduction'] is False
    repeated_destination = subprocess.run(command + ['--output', str(tmp_path / 'first')], capture_output=True, text=True, encoding='utf-8', timeout=35)
    assert repeated_destination.returncode != 0
    assert json.loads((tmp_path / 'capsule/first_evaluation.json').read_text(encoding='utf-8'))['status'] == 'complete'
    result = subprocess.run(command + ['--output', str(tmp_path / 'second')], capture_output=True, text=True, encoding='utf-8', timeout=35)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((tmp_path / 'second/result.json').read_text(encoding='utf-8'))['reproduction']
    altered = tmp_path / 'capsule/code/sound_localization/context_activity.py'
    altered.write_bytes(altered.read_bytes() + b'\n# drift\n')
    result = subprocess.run(command + ['--output', str(tmp_path / 'tampered')], capture_output=True, text=True, encoding='utf-8', timeout=35)
    assert result.returncode != 0 and '冻结代码哈希不匹配' in result.stderr
    assert not (tmp_path / 'tampered').exists()
