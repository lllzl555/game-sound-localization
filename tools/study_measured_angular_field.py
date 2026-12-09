"""Learn single-source angular shapes; all measured evaluation is development.

Fixed-width, power-covariance and angular-scatter controls use the same search,
point preparation, EM and penalty. No new held-out or live validation claim.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.angular_field import fit_angular_scatter, AngularScatterField, AngularFieldLocalizer
from sound_localization.features import AnalysisConfig
from sound_localization.files import iter_features
from sound_localization.multisource import localization_metrics
from tools.check_multisource_batch import sha256
from tools.study_measured_calibration import features
from tools.study_multisource_mixtures import aggregate, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT / 'analysis/20261207_measured_reviewed')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'analysis/20261207_measured_frozen_baselines_v2/manifest.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--separate-center-and-width', action='store_true', help='Add controls changing only the direction center or only the angular width.')
    args = parser.parse_args()
    prior = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    entries = json.loads(args.manifest.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=False)
    directory = args.output / 'code'
    directory.mkdir()
    hashes = {}
    for path in [Path(__file__)] + [ROOT / p for p in
        ['sound_localization/angular_field.py', 'sound_localization/calibrated_manifold.py',
         'sound_localization/pose_hrtf.py', 'sound_localization/pose_covariance.py',
         'sound_localization/multisource.py', 'sound_localization/features.py', 'sound_localization/files.py',
         'sound_capture/replay.py', 'tools/study_measured_calibration.py',
         'tools/study_multisource_mixtures.py', 'tools/check_multisource_batch.py']]:
        (directory / path.name).write_bytes(path.read_bytes())
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    template = args.study / 'same_day_templates.npz'
    with np.load(template, allow_pickle=False) as arrays:
        angles, q, power_shape = [arrays[k].copy() for k in ('angles', 'steering', 'covariance')]
    epsilon, penalty = .02, .08
    shrinkage = 2 * epsilon / (1 + 2 * epsilon)
    selected_ids = set(prior['development_sessions']) | set(prior['reserved_sessions'])
    selected_ids |= {e['session'] for e in entries if e['role'] == 'reserved_repeat' and e['truth_angles'] == []}
    selected_ids.add('20261207_175952_74e0cc')
    if selected_ids & {e['session'] for e in prior['training']}:
        raise ValueError('训练与测量诊断文件重叠')
    save(args.output / 'protocol.json', dict(source_count_given=False, new_holdout=False,
        selected_sessions=sorted(selected_ids), training=prior['training'],
        separate_center_and_width=args.separate_center_and_width,
        settings={'fixed_epsilon': epsilon, 'identity_shrinkage': shrinkage, 'shape_iterations': 20,
            'mixture_em_iterations': 16, 'per_source_penalty': penalty, 'tf_limit': 3500,
            'training_frame_energy_relative_threshold': .05, 'continuous_scan_deg': 2},
        template_sha256=sha256(template), manifest_sha256=sha256(args.manifest), source_sha256=hashes,
        scatter_reference='https://doi.org/10.1186/s13634-016-0417-0',
        method='Trace-normalized complex angular fixed-point update followed by fixed identity shrinkage; engineering adaptation.',
        limitations=['All measured evaluation is development; the previous independent repeat has been opened.',
            'No per-event source activity/overlap annotations; window estimates have no accuracy score.',
            'Angular shapes are fitted to unit snapshots; inference retains previous frame-normalized sqrt-power weights for comparison.',
            'One angular component per source is still a dominant-TF approximation, not a simultaneous covariance-sum model.',
            'No verified zero-source background control; no live integration.',
            'Scatter interpolation inherits uncertain 45-degree gaps and fitted delay assumptions.']))
    angular = []
    for a in angles:
        training = [e for e in prior['training'] if e['truth_angles'] == [a]]
        if len(training) != 1:
            raise ValueError('每个方向需要唯一单源标定录音')
        x = features(training[0])
        energy = np.sum(np.abs(x) ** 2, axis=(1, 2))
        angular.append(fit_angular_scatter(x[energy >= energy.max() * .05], shrinkage=shrinkage))
    angular = np.stack(angular)
    fixed = (epsilon * np.eye(2) + q[..., :, None] * q[..., None, :].conj()) / (1 + 2 * epsilon)
    power_shape = power_shape / np.maximum(np.trace(power_shape, axis1=-2, axis2=-1).real[..., None, None], 1e-30)
    power_shape = (1 - shrinkage) * power_shape + shrinkage * np.eye(2) / 2
    banks = {'fixed_width': AngularScatterField(angles, fixed),
             'learned_power_width': AngularScatterField(angles, power_shape),
             'learned_angular_width': AngularScatterField(angles, angular)}
    if args.separate_center_and_width:
        eig, vec = np.linalg.eigh(angular)
        minor = eig[..., 0] / eig.sum(axis=-1)
        width_only = minor[..., None, None] * np.eye(2) + (1 - 2 * minor[..., None, None]) * q[..., :, None] * q[..., None, :].conj()
        angular_q = vec[..., -1]
        center_only = (epsilon * np.eye(2) + angular_q[..., :, None] * angular_q[..., None, :].conj()) / (1 + 2 * epsilon)
        banks['old_center_learned_width'] = AngularScatterField(angles, width_only)
        banks['learned_center_fixed_width'] = AngularScatterField(angles, center_only)
    models = {name: AngularFieldLocalizer(field) for name, field in banks.items()}
    models['learned_angular_native_only'] = AngularFieldLocalizer(banks['learned_angular_width'])
    with (args.output / 'learned_shapes.npz').open('xb') as stream:
        np.savez_compressed(stream, angles=angles, fixed=fixed, power=power_shape, angular=angular)
    mask = models['fixed_width'].mask
    stats = []
    for name, bank in banks.items():
        for i, a in enumerate(angles):
            small = 1 / (1 + np.exp(bank.log_condition[i, mask]))
            stats.append(dict(model=name, angle_deg=float(a), minor_eigenvalue_median=float(np.median(small)),
                minor_eigenvalue_p90=float(np.quantile(small, .9))))
    save(args.output / 'width_statistics.json', stats)
    rows, votes = [], []
    for entry in [e for e in entries if e['session'] in selected_ids]:
        path = Path(entry['directory'])
        if any(sha256(path / f) != digest for f, digest in entry['file_sha256'].items()):
            raise ValueError('原始数据已变化：' + entry['session'])
        frames = list(iter_features(path / 'audio.wav', AnalysisConfig(window_ms=40, hop_ms=20)))
        segments = sorted({f.row['segment'] for f in frames})
        for segment in segments:
            group = [f for f in frames if f.row['segment'] == segment]
            if len(group) < 5:
                continue
            scopes = [('whole_segment', group)]
            if entry['session'] in ('20261207_180707_a296d0', '20261207_175024_1e9386'):
                for start in np.arange(0, entry['duration_s'] - 2.4 + 1e-8, 2.4):
                    window = [f for f in group if f.row['start_s'] >= start - 1e-8 and f.row['end_s'] <= start + 2.4 + 1e-8]
                    if window:
                        scopes.append(('window_diagnostic', window))
            for scope, chosen in scopes:
                x = np.stack([f.spectrum for f in chosen])
                for name, model in models.items():
                    start = time.perf_counter()
                    observation = model.prepare(x, 0, sample_rate=48000)
                    result = model.predict(observation, penalty=penalty, continuous=name != 'learned_angular_native_only')
                    record = dict(session=entry['session'], recording_note=entry['original_note'], role=entry['role'],
                        segment=segment, scope=scope, model=name,
                        start_s=chosen[0].row['start_s'], end_s=chosen[-1].row['end_s'],
                        computation_s=time.perf_counter() - start, **result)
                    if scope == 'whole_segment' and len(segments) == 1 and entry['truth_angles']:
                        for tolerance in (10, 15):
                            record['label' + str(tolerance)] = localization_metrics(result['angles'], entry['truth_angles'], tolerance)
                    rows.append(record)
                    if (entry['original_note'] == 'multi01_B_30_gun' and scope == 'whole_segment' and
                            name in ('fixed_width', 'learned_angular_width')):
                        grid = np.arange(-180, 180, 5.)
                        density = model.density(observation, grid)
                        best = density.argmax(axis=0)
                        bins = observation.frequency_indices
                        for lo, hi in [(300, 1500), (1500, 4000), (4000, 8000), (8000, 12001)]:
                            keep = (model.hrtf.freqs[bins] >= lo) & (model.hrtf.freqs[bins] < hi)
                            histogram = np.bincount(best[keep], weights=observation.weights[keep], minlength=len(grid))
                            order = np.argsort(-histogram)[:5]
                            votes.append(dict(session=entry['session'], segment=segment, model=name,
                                frequency_band_hz=[lo, hi], band_point_weight=float(histogram.sum()),
                                top_angle_votes=[dict(angle_deg=float(grid[j]), weight=float(histogram[j])) for j in order],
                                note='Model-relative weighted votes, not independently observed source activity.'))
            print('completed ' + entry['original_note'] + '/' + str(segment), flush=True)
            save(args.output / 'results_partial.json', rows)
    save(args.output / 'results.json', rows)
    save(args.output / 'offgrid_frequency_votes.json', votes)
    summary = {}
    for name in models:
        for count in (1, 2):
            for tolerance in (10, 15):
                label = 'label' + str(tolerance)
                subset = [r[label] for r in rows if r['model'] == name and label in r and r[label]['true_count'] == count]
                value = aggregate(subset)
                value['matching_tolerance_deg'] = tolerance
                value['f1_at_tolerance'] = value.pop('f1_15deg')
                summary[f'{name}/{count}sources/{tolerance}deg/development_only'] = value
    save(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
