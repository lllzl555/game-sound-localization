"""Frozen same-day candidate on old single-source recordings; stress only.

Old material was explored by earlier methods, so this is not a new held-out
benchmark. This particular candidate has no old raw recording in calibration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates
from sound_localization.multisource import localization_metrics
from tools.check_multisource_batch import sha256
from tools.evaluate_direction_recordings import collect
from tools.study_multisource_feasibility import clip, spectrum, RATE
from tools.study_multisource_mixtures import aggregate, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT / 'analysis/20261207_measured_shared_spectral_covariance')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    study = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    samples, ignored = collect(ROOT / 'recordings')
    if {s['session'] for s in samples} & {s['session'] for s in study['training']}:
        raise ValueError('跨会话压力测试和标定原录音重叠')
    args.output.mkdir(parents=True, exist_ok=False)
    directory = args.output / 'code'
    directory.mkdir()
    hashes = {}
    for path in [Path(__file__)] + [ROOT / p for p in
        ['sound_localization/spectral_covariance_templates.py', 'sound_localization/multisource.py',
         'sound_localization/multisource_relative.py', 'tools/check_multisource_batch.py',
         'tools/evaluate_direction_recordings.py', 'tools/study_multisource_feasibility.py',
         'tools/study_multisource_mixtures.py']]:
        (directory / path.name).write_bytes(path.read_bytes())
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    profile_file = args.study / 'training_profiles.npz'
    with np.load(profile_file, allow_pickle=False) as arrays:
        model = SpectralCovarianceTemplates(arrays['angles8'], arrays['profiles8'],
            np.fft.rfftfreq(2048, 1 / RATE), nuisance_profile=arrays['background'], frequency_scale=arrays['frequency_scale'])
    save(args.output / 'protocol.json', dict(candidate='8nodes_recorded_frequency_free', source_count_given=False,
        profile_sha256=sha256(profile_file), source_sha256=hashes, calibration=study['training'],
        new_holdout=False, no_refit_or_parameter_change=True,
        settings={'block_frames': 15, 'per_source_penalty': .03, 'couple_frequencies': False},
        limitations=['Old material already used by earlier studies; transfer stress only.',
            'No old raw recording occurs in this candidate calibration, but this is not a globally untouched dataset.',
            'Unknown old gun type, source height, scene and event differences; no matched-condition causal claim.',
            'Single-source recordings only; strongest 2.5s excerpt on a pre-existing 0.5s grid, RMS normalized.',
            'No live performance, real old two-source or verified-zero-source validation.']))
    rows = []
    for sample in samples:
        audio, info = clip(sample)
        start, end = round(info['start_s'] * RATE), round(info['start_s'] * RATE) + len(audio)
        boundaries = []
        sidecar = Path(sample['path']).parent / 'packets.jsonl'
        previous_valid = None
        for line in sidecar.read_text(encoding='utf-8-sig').splitlines():
            packet = json.loads(line)
            offset = packet['file_start_frame']
            valid = packet.get('audio_time_ns') is not None
            flag = bool({'clock_gap', 'queue_gap', 'discontinuity', 'timestamp_error'} & set(packet.get('flags', [])))
            changed = previous_valid is not None and valid != previous_valid
            if start < offset < end and (flag or changed or packet.get('gap_frames', 0)):
                boundaries.append(offset)
            previous_valid = valid
        if boundaries:
            rows.append(dict(**info, excluded=True, reason='Selected excerpt crosses original capture boundary', boundary_frames=boundaries))
            continue
        result = model.select(model.fit_candidates(model.observe(spectrum(audio)), 15, couple_frequencies=False), .03)
        rows.append(dict(**info, excluded=False, **result,
            label10=localization_metrics(result['angles'], [sample['angle_deg']], 10),
            label15=localization_metrics(result['angles'], [sample['angle_deg']], 15)))
    save(args.output / 'results.json', rows)
    summary = {}
    for kind in ('gun', 'jump', 'walk', 'all'):
        for tolerance in (10, 15):
            data = [r['label' + str(tolerance)] for r in rows if not r['excluded'] and (kind == 'all' or r['kind'] == kind)]
            value = aggregate(data)
            value['matching_tolerance_deg'] = tolerance
            value['f1_at_tolerance'] = value.pop('f1_15deg')
            summary[f'{kind}/{tolerance}deg'] = value
    save(args.output / 'summary.json', summary)
    print(json.dumps({k: (v['all_correct'], v['cases']) for k, v in summary.items()}))


if __name__ == '__main__':
    main()
