"""Development-only constrained spectral variability with fixed game spatial SCMs.

One weighted principal colour mode per direction gives two nonnegative spectral
endpoints containing the original mean. This screens a limited spectral model
between a single fixed spectrum and independent frequency powers. Not MNMF.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.multisource import localization_metrics
from sound_localization.source_spectral_variation import spectral_endpoints
from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates
from tools.study_measured_calibration import features
from tools.study_multisource_mixtures import aggregate, save
from tools.check_multisource_batch import sha256


def run(args):
    previous = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    entries = json.loads(args.manifest.read_text(encoding='utf-8'))
    background = [e for e in entries if e['session'] == '20261207_174608_1fd5c3']
    if len(background) != 1:
        raise ValueError('背景估计素材不唯一')
    training = previous['training'] + background
    train_ids = {e['session'] for e in training}
    selected_ids = set(previous['development_sessions'] + previous['reserved_sessions'])
    if train_ids & selected_ids:
        raise ValueError('原始标定与开发评价集合重叠')
    evaluation = [e for e in entries if e['session'] in selected_ids]
    if {e['session'] for e in evaluation} != selected_ids:
        raise ValueError('开发素材不完整')
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    dependencies = [Path(__file__)] + [ROOT / p for p in
        ['sound_localization/source_spectral_variation.py', 'sound_localization/spectral_covariance_templates.py',
         'sound_localization/multisource.py', 'sound_localization/multisource_relative.py',
         'sound_localization/features.py', 'sound_localization/files.py', 'sound_capture/replay.py',
         'tools/study_measured_calibration.py', 'tools/study_multisource_mixtures.py', 'tools/check_multisource_batch.py']]
    hashes = {}
    for path in dependencies:
        (code / path.name).write_bytes(path.read_bytes())
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    parent = args.parent / 'training_profiles.npz'
    # Only the original eight-node profiles and their frequency balance are
    # accessed. The ten-node extension is not used in training or inference.
    with np.load(parent, allow_pickle=False) as data:
        angles, covariance = data['angles8'], data['profiles8']
        background_covariance, scale = data['background'], data['frequency_scale']
    frequencies = np.fft.rfftfreq(2048, 1 / 48000)
    fixed = SpectralCovarianceTemplates(angles, covariance, frequencies,
        nuisance_profile=background_covariance, frequency_scale=scale)
    save(args.output / 'protocol.json', dict(source_count_given=False, new_holdout=False,
        training=training, evaluation_sessions=sorted(selected_ids),
        source_sha256=hashes, parent_profile_sha256=sha256(parent), manifest_sha256=sha256(args.manifest),
        versions=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__),
        settings=dict(calibration_frame_energy_relative=.05, block_frames=15, active_block_energy_relative=.01,
            calibration_power_region_frames=args.calibration_block_frames,
            spectral_variation='One power-weighted PCA mode per angle, whitened by frozen frequency scale.',
            spectral_tail_quantile=.1, positivity_fraction=.99,
            per_source_penalties=dict(fixed=.03, variable=.03, variable_component_scaled=.06, frequency_free=.03)),
        nuisance='Frozen lowest-energy-half background covariance from the previous study; source-free status unverified.',
        inference='Each candidate contains 0/1/2 directions; each variable direction has both colour endpoints. Exact NNLS with up to five columns.',
        references=[dict(title='Munoz-Montoro et al., Source localization using a spatial kernel based covariance model and supervised complex nonnegative matrix factorization',
            url='https://pub.dega-akustik.de/ICA2019/data/articles/000452.pdf',
            relationship='Motivation for spectral dictionaries plus spatial covariance only. This experiment uses constrained PCA endpoints and squared-error NNLS, not CNMF/IS-divergence or a paper reproduction.')],
        limitations=['All evaluation material has already been used for development; no new unseen accuracy claim.',
            'Static gun material uses attachment-free M16A4. Jump recordings deliberately differ from gun calibration.',
            'No per-shot overlap truth or waveform stems, and no new independently verified zero-source recording.',
            'Scores are normalized covariance residual utilities; coefficients are not calibrated powers or probabilities.',
            'A smaller residual does not prove a correct count, valid direction or game mixing linearity.',
            'The higher penalty is a prespecified complexity sensitivity check, not a statistically calibrated model-selection criterion.',
            'Profiles may encode player, distance, room/game rendering and weapon as well as direction.']))
    shapes, centers, diagnostics = [], [], []
    means = np.trace(fixed.profiles, axis1=-2, axis2=-1).real
    for index, angle in enumerate(angles):
        source = [e for e in previous['training'] if e['truth_angles'] == [angle]]
        if len(source) != 1:
            raise ValueError('每个方向需要唯一单源标定素材')
        x = features(source[0])
        energy = np.sum(np.abs(x) ** 2, axis=(1, 2))
        strong = energy >= energy.max() * .05
        power = np.sum(np.abs(x[:, fixed.mask]) ** 2, axis=-1)
        # Preserve original time regions; weak frames contribute zero rather
        # than moving later shots into an earlier region. Region sums keep the
        # pooled strong-frame mean exactly equal to the parent profile.
        power[~strong] = 0
        region = args.calibration_block_frames
        power = np.stack([power[start:start + region].sum(axis=0) for start in range(0, len(power), region)])
        basis, weights, info = spectral_endpoints(power, fixed.scale)
        if not np.allclose(weights @ basis, means[index], rtol=1e-8, atol=1e-10):
            raise ValueError('原模板与当前单源标定的平均谱不一致')
        shapes.append(basis)
        centers.append(weights)
        diagnostics.append(dict(angle_deg=float(angle), session=source[0]['session'],
            strong_frames=int(np.count_nonzero(strong)), calibration_region_frames=region,
            center_weights=weights.tolist(), **info))
    shapes, centers = np.stack(shapes), np.stack(centers)
    variable = SpectralCovarianceTemplates(angles, covariance, frequencies,
        nuisance_profile=background_covariance, frequency_scale=scale,
        spectral_shapes=shapes, center_weights=centers)
    with (args.output / 'spectral_basis.npz').open('xb') as stream:
        np.savez_compressed(stream, angles=angles, covariance=covariance, background=background_covariance,
            frequency_scale=scale, spectral_shapes=shapes, center_weights=centers)
    save(args.output / 'calibration_diagnostics.json', diagnostics)
    rows, nesting = [], []
    for entry in evaluation:
        x = features(entry)
        observation = fixed.observe(x)
        sets, elapsed = {}, {}
        for name, model, coupled in [('fixed', fixed, True), ('variable', variable, True), ('frequency_free', fixed, False)]:
            started = time.perf_counter()
            sets[name] = model.fit_candidates(observation, 15, couple_frequencies=coupled)
            elapsed[name] = time.perf_counter() - started
        for a, b, c in zip(sets['fixed'], sets['variable'], sets['frequency_free']):
            if a['indices'] != b['indices'] or a['indices'] != c['indices']:
                raise ValueError('候选集合不一致')
            if c['relative_residual'] > b['relative_residual'] + 1e-7 or b['relative_residual'] > a['relative_residual'] + 1e-7:
                raise ValueError('受约束谱模型的嵌套关系失败')
            nesting.append(dict(session=entry['session'], indices=a['indices'],
                fixed_residual=a['relative_residual'], variable_residual=b['relative_residual'],
                frequency_free_residual=c['relative_residual']))
        for method, name, model, penalty in [('fixed', 'fixed', fixed, .03),
            ('variable', 'variable', variable, .03), ('variable_component_scaled', 'variable', variable, .06),
            ('frequency_free', 'frequency_free', fixed, .03)]:
            result = model.select(sets[name], penalty)
            row = dict(session=entry['session'], recording_note=entry['original_note'],
                method=method, penalty_per_direction=penalty, fit_computation_s=elapsed[name], **result)
            for tolerance in (10, 15):
                row['label' + str(tolerance)] = localization_metrics(result['angles'], entry['truth_angles'], tolerance)
            truth = [np.flatnonzero(angles == angle).tolist() for angle in entry['truth_angles']]
            if all(len(i) == 1 for i in truth):
                indices = sorted(i[0] for i in truth)
                nominal = next(c for c in sets[name] if c['indices'] == indices)
                row['nominal_fit_diagnostic_not_inference_input'] = dict(relative_residual=nominal['relative_residual'],
                    penalized_rank=1 + sum(c['log_likelihood'] - penalty * len(c['indices']) >
                        nominal['log_likelihood'] - penalty * len(indices) + 1e-12 for c in sets[name]))
            rows.append(row)
        save(args.output / 'results_partial.json', rows)
        print('completed ' + entry['original_note'], flush=True)
    summary = {}
    for method in ('fixed', 'variable', 'variable_component_scaled', 'frequency_free'):
        for count in (1, 2):
            for tolerance in (10, 15):
                subset = [r['label' + str(tolerance)] for r in rows if r['method'] == method and r['label10']['true_count'] == count]
                value = aggregate(subset)
                value['matching_tolerance_deg'] = tolerance
                value['f1_at_tolerance'] = value.pop('f1_15deg')
                summary[f'{method}/{count}sources/{tolerance}deg/development_only'] = value
    save(args.output / 'results.json', rows)
    save(args.output / 'nested_residuals.json', nesting)
    save(args.output / 'summary.json', summary)
    print(json.dumps({key: value['all_correct'] for key, value in summary.items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT / 'analysis/20261207_measured_reviewed')
    parser.add_argument('--parent', type=Path, default=ROOT / 'analysis/20261207_measured_shared_spectral_covariance')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'analysis/20261207_measured_frozen_baselines_v2/manifest.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--calibration-block-frames', type=int, choices=(1, 15), default=1)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
