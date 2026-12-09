"""Development control: measured off-grid nodes versus interpolation mismatch.

Add the isolated -60/+30 recordings to a global direction dictionary. Do not
force the AB directions/count. Additional calibration files are removed from
evaluation. No new independent test or source waveform separation claim.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.features import AnalysisConfig
from sound_localization.files import iter_features
from sound_localization.multisource import SpatialMixture, CovarianceMixture, localization_metrics
from tools.study_measured_calibration import features
from tools.check_multisource_batch import sha256
from tools.study_multisource_mixtures import aggregate, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT / 'analysis/20261207_measured_reviewed')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'analysis/20261207_measured_frozen_baselines_v2/manifest.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    previous = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    entries = json.loads(args.manifest.read_text(encoding='utf-8'))
    extras = [e for e in entries if e['original_note'] in ('multi01_A_n60_gun', 'multi01_B_30_gun')]
    if len(extras) != 2 or {e['truth_angles'][0] for e in extras} != {-60, 30}:
        raise ValueError('补充标定方向不完整或重复')
    args.output.mkdir(parents=True, exist_ok=False)
    directory = args.output / 'code'
    directory.mkdir()
    hashes = {}
    for path in [Path(__file__)] + [ROOT / p for p in
        ['sound_localization/multisource.py', 'sound_localization/features.py', 'sound_localization/files.py',
         'sound_capture/replay.py', 'tools/study_measured_calibration.py',
         'tools/study_multisource_mixtures.py', 'tools/check_multisource_batch.py']]:
        (directory / path.name).write_bytes(path.read_bytes())
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    template = args.study / 'same_day_templates.npz'
    with np.load(template, allow_pickle=False) as arrays:
        angles, cov, q, weights = [arrays[k].copy() for k in ('angles', 'covariance', 'steering', 'frequency_weights')]
    nodes = {a: (c, v) for a, c, v in zip(angles, cov, q)}
    for entry in extras:
        path = Path(entry['directory'])
        if any(sha256(path / f) != digest for f, digest in entry['file_sha256'].items()):
            raise ValueError('原始标定录音已变化')
        # Stack already extracted spectra, not waveform samples. Every STFT
        # window was formed within its own original clock segment.
        frames = list(iter_features(path / 'audio.wav', AnalysisConfig(window_ms=40, hop_ms=20)))
        x = np.stack([f.spectrum for f in frames])
        energy = np.sum(np.abs(x) ** 2, axis=(1, 2))
        x = x[energy >= energy.max() * .05]
        c = np.einsum('tfi,tfj->fij', x, x.conj())
        c /= np.maximum(np.trace(c, axis1=-2, axis2=-1).real[..., None, None], 1e-30)
        nodes[entry['truth_angles'][0]] = (c, np.linalg.eigh(c)[1][..., -1])
    all_angles = np.array(sorted(nodes))
    all_cov = np.stack([nodes[a][0] for a in all_angles])
    all_q = np.stack([nodes[a][1] for a in all_angles])
    models = {
        '8nodes_tf': (SpatialMixture(angles, q, weights), .02, .08),
        '10nodes_tf': (SpatialMixture(all_angles, all_q, weights), .02, .08),
        '8nodes_covariance15': (CovarianceMixture(angles, q, weights, template_covariances=cov), 15, .03),
        '10nodes_covariance15': (CovarianceMixture(all_angles, all_q, weights, template_covariances=all_cov), 15, .03)}
    training_ids = {e['session'] for e in previous['training'] + extras}
    selected_ids = set(previous['development_sessions']) | set(previous['reserved_sessions'])
    selected_ids |= {e['session'] for e in entries if e['role'] == 'reserved_repeat' and e['truth_angles'] == []}
    selected_ids -= training_ids
    save(args.output / 'protocol.json', dict(source_count_given=False, new_holdout=False,
        source_sha256=hashes, previous_template_sha256=sha256(template), manifest_sha256=sha256(args.manifest),
        additional_calibration=extras, previous_training=previous['training'],
        evaluation_sessions=sorted(selected_ids), global_candidate_angles_deg=all_angles.tolist(),
        evaluation_excludes_calibration_recordings=True,
        settings={name: {'concentration_or_block': c, 'penalty': p} for name, (_, c, p) in models.items()},
        limitations=['Same-scene development. Both single and AB labels were already viewed.',
            'Isolated source and AB recordings are different files, but may share source identity/weapon effects.',
            'No per-frame simultaneous-activity ground truth; no verified zero-source control.',
            'Combining calibrated statistics from clock segments does not stitch samples or create cross-gap windows.',
            'Known measured angles enrich the global candidate bank; the correct pair or source count is never supplied.']))
    with (args.output / 'ten_node_templates.npz').open('xb') as stream:
        np.savez_compressed(stream, angles=all_angles, covariance=all_cov, steering=all_q, frequency_weights=weights)
    rows = []
    for entry in [e for e in entries if e['session'] in selected_ids]:
        x = features(entry)
        for name, (model, concentration, penalty) in models.items():
            result = model.select(model.fit_candidates(model.observe(x), concentration), penalty)
            row = dict(session=entry['session'], recording_note=entry['original_note'], model=name, **result)
            if entry['truth_angles']:
                for tolerance in (10, 15):
                    row['label' + str(tolerance)] = localization_metrics(result['angles'], entry['truth_angles'], tolerance)
            rows.append(row)
        print('completed ' + entry['original_note'], flush=True)
    save(args.output / 'results.json', rows)
    summary = {}
    for name in models:
        for count in (1, 2):
            for tolerance in (10, 15):
                key = 'label' + str(tolerance)
                data = [r[key] for r in rows if r['model'] == name and key in r and r[key]['true_count'] == count]
                value = aggregate(data)
                value['matching_tolerance_deg'] = tolerance
                value['f1_at_tolerance'] = value.pop('f1_15deg')
                summary[f'{name}/{count}sources/{tolerance}deg/development_only'] = value
    save(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
