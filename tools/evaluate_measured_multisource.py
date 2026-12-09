"""Frozen-model screening of the 2026-12-07 measured game sessions.

Labels are recording-level source sets, not per-window simultaneous activity.
Ambiguous motion/unlabelled sessions and supplemental repeats are excluded.
Raw metadata are never edited; a session-specific user correction overrides
only the final abbreviated note, never every note with the multi01 prefix.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.analyze_multisource import load_model
from tools.check_multisource_batch import inspect_session, sha256
from tools.study_multisource_mixtures import aggregate, save
from sound_localization.features import AnalysisConfig
from sound_localization.files import iter_features
from sound_localization.continuous import HorizontalHRTF
from sound_localization.multisource import localization_metrics
from sound_localization.pose_hrtf import PoseHRTFLocalizer
from sound_localization.pose_covariance import PoseCovarianceLocalizer


FINAL_SESSION = '20261207_180707_a296d0'


def angle(token):
    value = -float(token[1:]) if token.lower().startswith('n') else float(token)
    if not -180 <= value <= 180:
        raise ValueError('录音备注角度超出[-180,180]')
    return (value + 180) % 360 - 180


def describe(session, note):
    result = dict(session=session, original_note=note, role='needs_confirmation', truth_angles=None,
        label_scope='whole_recording_source_set_not_framewise_activity')
    if session == FINAL_SESSION:
        if note not in ('multi01', 'multi01_AB'):
            raise ValueError('末段备注已变化，请复核用户纠正是否仍适用')
        return dict(result, role='static_pair', truth_angles=[-90., 90.], event_type='gun',
            annotation_source='user_session_specific_confirmation',
            confirmed_description='Two sources at -90/+90 degrees firing continuously; source identity assignment unspecified.')
    token = r'(n\d+|[+-]?\d+)'
    pair = re.match(r'^multi01_AB_' + token + '_' + token + r'_(gun|jump)_take(\d+)(.*)$', note, re.I)
    single = re.match(r'^(multi01|multi_cal)_([ab])_' + token + r'_(gun|jump)(.*)$', note, re.I)
    suffix = ''
    if pair:
        a, b = angle(pair[1]), angle(pair[2])
        if a == b:
            raise ValueError('双声源备注的两个方向相同')
        result.update(role='static_pair', truth_angles=sorted([a, b]), event_type=pair[3].lower(), take=int(pair[4]))
        suffix = pair[5]
        if int(pair[4]) >= 2:
            result['role'] = 'reserved_repeat'
    elif single:
        result.update(role='calibration' if single[1].lower() == 'multi_cal' else 'static_single',
            truth_angles=[angle(single[3])], source_id=single[2].upper(), event_type=single[4].lower())
        suffix = single[5]
    elif note.startswith('multi01_background'):
        result.update(role='background', truth_angles=[], event_type='background')
        suffix = note[len('multi01_background'):]
    elif not note:
        result['role'] = 'unlabelled'
    if '补测' in suffix:
        result.update(role='reserved_repeat', reserve_reason='Independent repeat conditions pending confirmation; no inference or training.')
    result['annotation_source'] = 'recording_note' if result['truth_angles'] is not None else 'unresolved'
    return result


def snapshot(output):
    directory = output / 'code'
    directory.mkdir()
    paths = [Path(__file__)] + [ROOT / p for p in
        ['tools/analyze_multisource.py', 'tools/check_multisource_batch.py',
         'tools/study_multisource_mixtures.py', 'sound_localization/multisource.py',
         'sound_localization/pose_hrtf.py', 'sound_localization/pose_covariance.py',
         'sound_localization/continuous.py', 'sound_localization/features.py',
         'sound_localization/files.py', 'sound_capture/replay.py']]
    hashes = {}
    for path in paths:
        data = path.read_bytes()
        (directory / path.name).write_bytes(data)
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return hashes


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    hashes = snapshot(args.output)
    entries = []
    for path in sorted(args.recordings.glob('20261207*/session.json')):
        metadata = json.loads(path.read_text(encoding='utf-8-sig'))
        note = metadata.get('settings', {}).get('notes', '').strip()
        entries.append(dict(**describe(path.parent.name, note), **inspect_session(path.parent)))
    save(args.output / 'manifest.json', entries)
    game, header = load_model(args.model)
    training = {r['session'] for r in header['training_samples']}
    if training & {e['session'] for e in entries}:
        raise ValueError('冻结游戏模型训练素材与新采集会话发生重叠')
    hrtf = HorizontalHRTF.from_sofa(ROOT / 'data/hrtf/mit_kemar_large_pinna.sofa')
    models = {'old_game_spectral': game, 'public_hrtf_tf_mixture': PoseHRTFLocalizer(hrtf),
              'public_hrtf_covariance_sum': PoseCovarianceLocalizer(hrtf)}
    save(args.output / 'protocol.json', dict(model_sha256=sha256(args.model), model_header=header,
        measured_annotations=json.loads((ROOT / 'data/measured_multisource_20261207_annotations.json').read_text(encoding='utf-8')),
        measured_annotations_sha256=sha256(ROOT / 'data/measured_multisource_20261207_annotations.json'),
        code_sha256=hashes, source_count_given=False, refit_or_parameter_tuning_on_new_data=False,
        reserved_roles=['reserved_repeat', 'unlabelled', 'needs_confirmation'],
        public_parameters={'penalty': .08, 'tf_mixture_epsilon': .02, 'tf_point_limit': 3500},
        observed_settings='Raw metadata say HRTF unconfirmed; user confirms enabled, unchanged settings, static listener and roughly equal 10m distances.',
        label_limitations=['Recording labels describe sources appearing in the interval, not exact framewise activity.',
            'No camera/trajectory ground truth for motion notes; excluded.',
            'Supplemental repeats confirmed independent same-condition recordings; reserved, none used for inference or training.',
            'Only the last abbreviated session has the user-confirmed -90/+90 override.',
            'User confirms fixed listener position/heading except the four motion sessions, which are excluded.',
            'Whole-segment successes do not establish simultaneous separation; shorter windows are diagnostics only.']))
    results = []
    eligible = [e for e in entries if e['role'] not in ('reserved_repeat', 'unlabelled', 'needs_confirmation')]
    for entry in eligible:
        if entry['errors']:
            continue
        frames = list(iter_features(Path(entry['directory']) / 'audio.wav', AnalysisConfig(window_ms=40, hop_ms=20)))
        segments = sorted({f.row['segment'] for f in frames})
        for segment in segments:
            group = [f for f in frames if f.row['segment'] == segment]
            if len(group) < 5:
                continue
            scopes = [('whole_segment', group)]
            # Only the last session has an explicit continuous-two-source
            # description. No per-window truth scores even for that session.
            if entry['session'] == FINAL_SESSION:
                end = group[-1].row['end_s']
                for start in np.arange(0, end - 2.4 + 1e-8, 2.4):
                    window = [f for f in group if f.row['start_s'] >= start - 1e-8 and f.row['end_s'] <= start + 2.4 + 1e-8]
                    if len(window) >= 5:
                        scopes.append(('fixed_2p4s_diagnostic', window))
            for scope, selected in scopes:
                spectra = np.stack([f.spectrum for f in selected])
                for name, model in models.items():
                    begin = time.perf_counter()
                    if name == 'old_game_spectral':
                        obs = model.observe(spectra)
                        result = model.select(model.fit_candidates(obs, header['parameter']), header['penalty'])
                    else:
                        obs = model.prepare(spectra, 0, sample_rate=entry['sample_rate'])
                        result = model.predict(obs)
                    record = dict(session=entry['session'], recording_note=entry['original_note'], role=entry['role'],
                        nominal_source_set=entry['truth_angles'], scope=scope, segment=segment, model=name,
                        start_s=selected[0].row['start_s'], end_s=selected[-1].row['end_s'],
                        computation_s=time.perf_counter() - begin, **result)
                    if scope == 'whole_segment' and len(segments) == 1:
                        record['recording_label_comparison'] = localization_metrics(result['angles'], entry['truth_angles'])
                    results.append(record)
            print(f'completed {entry["session"]}/{entry["original_note"]}', flush=True)
            save(args.output / 'results_partial.json', results)
    save(args.output / 'results.json', results)
    summary = {}
    for name in models:
        for role in ('background', 'static_single', 'calibration', 'static_pair'):
            rows = [r['recording_label_comparison'] for r in results if r['model'] == name and r['role'] == role and 'recording_label_comparison' in r]
            if rows:
                summary[f'{name}/{role}/nominal_whole_recording_labels_only'] = aggregate(rows)
    save(args.output / 'summary.json', summary)
    print(json.dumps({'evaluated_sessions': len(eligible), 'reserved_or_unlabelled_sessions': len(entries) - len(eligible),
        'prediction_records': len(results), 'summary': summary}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', type=Path, default=ROOT / 'recordings')
    parser.add_argument('--model', type=Path, default=ROOT / 'models/multisource_experimental_20261207.npz')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
