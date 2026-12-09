"""Fixed 200ms history blocks for whole-recording static source-set diagnosis.

Post-synthetic development follow-up only. This evaluates the whole recording's
contributor set, not instantaneous source activity or real turning listeners.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.multisource import localization_metrics
from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates
from tools.study_causal_history_controls import causal_window_indices, fit_history
from tools.study_measured_calibration import features
from tools.study_multisource_mixtures import save, aggregate
from tools.check_multisource_batch import sha256


def run(args):
    previous = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    entries = json.loads(args.manifest.read_text(encoding='utf-8'))
    train_ids = {e['session'] for e in previous['training']} | {'20261207_174608_1fd5c3'}
    selected = set(previous['development_sessions'] + previous['reserved_sessions'])
    if selected & train_ids:
        raise ValueError('标定与真实静态开发录音重叠')
    evaluation = [e for e in entries if e['session'] in selected]
    if {e['session'] for e in evaluation} != selected:
        raise ValueError('真实静态开发素材不完整')
    bank_path = args.covariance_study / 'training_profiles.npz'
    with np.load(bank_path, allow_pickle=False) as bank:
        model = SpectralCovarianceTemplates(bank['angles8'], bank['profiles8'], np.fft.rfftfreq(2048, 1 / 48000),
            nuisance_profile=bank['background'], frequency_scale=bank['frequency_scale'])
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    paths = [Path(__file__)] + [ROOT / p for p in
        ['tools/study_causal_history_controls.py', 'tools/study_measured_linear_mixtures.py',
         'tools/study_measured_calibration.py', 'tools/study_multisource_mixtures.py',
         'tools/study_multisource_feasibility.py', 'tools/check_multisource_batch.py',
         'sound_localization/spectral_covariance_templates.py', 'sound_localization/multisource.py',
         'sound_localization/multisource_relative.py', 'sound_localization/features.py',
         'sound_localization/files.py', 'sound_capture/replay.py']]
    hashes = {}
    for path in paths:
        (code / path.name).write_bytes(path.read_bytes())
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    save(args.output / 'protocol.json', dict(source_count_given=False, new_holdout=False,
        comparison_scope='Whole-recording static contributor set; not instantaneous activity.',
        stage='After inspecting synthetic causal-history results, freeze 200ms-block representation and apply to already-opened real static recordings. No parameter changes based on this output.',
        calibration_sessions=sorted(train_ids), evaluation_sessions=sorted(selected),
        source_sha256=hashes, template_sha256=sha256(bank_path), manifest_sha256=sha256(args.manifest),
        settings=dict(source_penalty=.03, block_energy_relative_floor=.01,
            methods=['original_15frames_all', 'matched_200ms_frames_pooled', 'matched_200ms_frames_segmented']),
        limitations=['All real recordings have been used for development; no new held-out score.',
            'Single original capture segment required; no crossing clock/focus gaps or real turns.',
            '200ms matched methods use identical complete-window frames, omitting boundary-crossing STFT frames.',
            'Original 15-frame reference uses all STFT frames and a different block geometry.',
            'No independently verified real zero-source scene or time-aligned dual-source activities.',
            'Recording labels have nominal angle/position error and do not establish degree-level precision.']))
    rows = []
    for entry in evaluation:
        x = features(entry)
        # Enough capacity for every complete 200ms window before file end.
        requested = (1 + len(x) // 10) * 200
        indices = causal_window_indices(len(x), requested, total_frames=len(x))
        original = model.select(model.fit_candidates(model.observe(x), 15, couple_frequencies=False), .03)
        pooled, _, _ = fit_history(model, x, indices, pooled=True)
        segmented, _, _ = fit_history(model, x, indices, pooled=False)
        for method, result in [('original_15frames_all', original), ('matched_200ms_frames_pooled', pooled),
                               ('matched_200ms_frames_segmented', segmented)]:
            row = dict(session=entry['session'], recording_note=entry['original_note'], method=method,
                complete_windows=len(indices), retained_stft_frames=indices.size,
                original_stft_frames=len(x), **result)
            for tolerance in (10, 15):
                row['label' + str(tolerance)] = localization_metrics(result['angles'], entry['truth_angles'], tolerance)
            rows.append(row)
        save(args.output / 'results_partial.json', rows)
        print('completed ' + entry['original_note'], flush=True)
    summary = {}
    for method in ('original_15frames_all', 'matched_200ms_frames_pooled', 'matched_200ms_frames_segmented'):
        for count in (1, 2):
            for tolerance in (10, 15):
                values = [r['label' + str(tolerance)] for r in rows if r['method'] == method and r['label10']['true_count'] == count]
                value = aggregate(values)
                value['matching_tolerance_deg'] = tolerance
                value['f1_at_tolerance'] = value.pop('f1_15deg')
                summary[f'{method}/{count}sources/{tolerance}deg'] = value
    save(args.output / 'results.json', rows)
    save(args.output / 'summary.json', summary)
    print(json.dumps({k: (v['all_correct'], v['cases']) for k, v in summary.items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT / 'analysis/20261207_measured_reviewed')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'analysis/20261207_measured_frozen_baselines_v2/manifest.json')
    parser.add_argument('--covariance-study', type=Path, default=ROOT / 'analysis/20261207_measured_shared_spectral_covariance')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
