import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from tools.check_multisource_batch import ROOT, check_batch


def write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def recording(path, note, seed, *, samples=None):
    path.mkdir()
    samples = np.random.default_rng(seed).normal(0, .03, (4800, 2)) if samples is None else samples
    sf.write(path / 'audio.wav', samples, 48000, subtype='FLOAT')
    metadata = dict(complete=True, error=None, frames=len(samples), packets=2,
        source={'mode': 'process', 'value': '42'},
        format={'sample_rate': 48000, 'channels': 2}, settings={'notes': note, 'hrtf': 'fixed_setting'},
        statistics={})
    write_json(path / 'session.json', metadata)
    packets = [dict(file_start_frame=i * 2400, stream_start_frame=i * 2400, frames=2400,
        audio_time_ns=1_000_000_000 + i * 50_000_000, flags=[], gap_frames=0) for i in range(2)]
    (path / 'packets.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in packets), encoding='utf-8')
    return metadata, packets


@pytest.fixture
def batch(tmp_path):
    root = tmp_path / 'recordings'
    root.mkdir()
    plan = json.loads((ROOT / 'data/multisource_capture_plan.json').read_text(encoding='utf-8'))
    for row in plan['first_batch']['recordings']:
        row['seconds'] = .1
    plan_path = tmp_path / 'plan.json'
    write_json(plan_path, plan)
    for i, row in enumerate(plan['first_batch']['recordings']):
        recording(root / str(i), row['note'], i)
    return root, plan_path


def test_batch_checks_all_roles_without_fitting_or_changing_raw_files(batch):
    root, plan = batch
    before = {p: p.read_bytes() for p in root.glob('*/*')}
    report = check_batch(root, plan)
    assert report['status'] == 'structurally_ready'
    assert [r['role'] for r in report['rows']] == ['background', 'calibration', 'calibration', 'development', 'heldout_test']
    assert not report['heldout_predictions_computed']
    assert not report['geometry_and_simultaneous_activity_verified']
    assert before == {p: p.read_bytes() for p in root.glob('*/*')}


def test_missing_batch_reports_every_required_recording(tmp_path):
    report = check_batch(tmp_path, ROOT / 'data/multisource_capture_plan.json')
    assert report['status'] == 'incomplete_or_invalid'
    assert len(report['rows']) == 5
    assert all(r['errors'] == ['missing_recording'] for r in report['rows'])


@pytest.mark.parametrize('corruption', ['packet_truncated', 'wav_truncated', 'incomplete', 'nonfinite'])
def test_batch_rejects_raw_corruption_including_heldout(batch, corruption):
    root, plan = batch
    target = root / '4'
    if corruption == 'packet_truncated':
        p = target / 'packets.jsonl'
        p.write_text(p.read_text().splitlines()[0] + '\n', encoding='utf-8')
    elif corruption == 'wav_truncated':
        sf.write(target / 'audio.wav', np.zeros((3000, 2)), 48000, subtype='FLOAT')
    elif corruption == 'incomplete':
        p = target / 'session.json'
        metadata = json.loads(p.read_text())
        metadata['complete'] = False
        write_json(p, metadata)
    else:
        data = np.zeros((4800, 2))
        data[100, 1] = np.nan
        sf.write(target / 'audio.wav', data, 48000, subtype='FLOAT')
    report = check_batch(root, plan)
    assert report['status'] == 'incomplete_or_invalid'
    assert report['rows'][4]['errors']
    assert all(not r['errors'] for r in report['rows'][:4])


def test_duplicate_notes_require_explicit_selection_and_allow_comment_suffix(batch):
    root, plan = batch
    note = 'multi01_AB_n45_45_gun_take2'
    recording(root / 'extra', note + '，实际距离11米', 999)
    report = check_batch(root, plan)
    assert 'ambiguous_duplicate_note_select_explicitly' in report['rows'][4]['errors']
    report = check_batch(root, plan, {note: root / 'extra'})
    assert report['status'] == 'structurally_ready'
    assert report['rows'][4]['directory'] == str((root / 'extra').resolve())


def test_heldout_copy_of_development_audio_is_not_an_independent_take(batch):
    root, plan = batch
    data, rate = sf.read(root / '3/audio.wav', dtype='float32')
    # Different WAV encoding still must not hide an identical decoded signal.
    sf.write(root / '4/audio.wav', data, rate, subtype='DOUBLE')
    report = check_batch(root, plan)
    assert report['status'] == 'incomplete_or_invalid'
    assert 'identical_decoded_audio_across_roles' in report['rows'][3]['errors']
    assert 'identical_decoded_audio_across_roles' in report['rows'][4]['errors']


@pytest.mark.parametrize('corruption', ['replay', 'hrtf_changed', 'false_gap'])
def test_batch_detects_replay_changed_hrtf_and_inconsistent_stream_positions(batch, corruption):
    root, plan = batch
    target = root / '4'
    if corruption in ('replay', 'hrtf_changed'):
        p = target / 'session.json'
        metadata = json.loads(p.read_text())
        if corruption == 'replay':
            metadata['source']['mode'] = 'replay'
        else:
            metadata['settings']['hrtf'] = 'different_setting'
        write_json(p, metadata)
    else:
        p = target / 'packets.jsonl'
        rows = [json.loads(line) for line in p.read_text().splitlines()]
        rows[1]['stream_start_frame'] += 480
        p.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    report = check_batch(root, plan)
    assert report['status'] == 'incomplete_or_invalid'
    assert report['rows'][4]['errors']


def test_clock_gap_is_reported_as_boundary_even_with_contiguous_wav_positions(batch):
    root, plan = batch
    p = root / '4/packets.jsonl'
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    rows[1]['flags'] = ['clock_gap']
    p.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    report = check_batch(root, plan)
    assert not report['rows'][4]['errors']
    assert 'capture_boundaries_require_segmented_analysis' in report['rows'][4]['warnings']
