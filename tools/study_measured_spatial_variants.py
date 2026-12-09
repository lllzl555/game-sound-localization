"""Development-only per-direction spatial covariance state alternatives.

Mean plus early/late calibration halves, with no evaluation-label fitting.
Unknown 0/1/2 directions; constant versus blockwise state selection controls.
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
from sound_localization.spatial_variants import SpatialVariantTemplates
from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates
from tools.check_multisource_batch import sha256
from tools.study_measured_calibration import features
from tools.study_multisource_mixtures import save


def spatial_distance(a, b, mask):
    def unit(c):
        c = c[mask]
        return c / np.maximum(np.trace(c, axis1=-2, axis2=-1).real[:, None, None], 1e-30)
    return float(np.sqrt(np.mean(np.sum(np.abs(unit(a) - unit(b)) ** 2, axis=(-2, -1)))))


def run(args):
    previous = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    training = previous['training']
    evaluation_ids = set(previous['development_sessions'] + previous['reserved_sessions'])
    evaluation = [e for e in manifest if e['session'] in evaluation_ids]
    if {e['session'] for e in training} & evaluation_ids or len(evaluation) != len(evaluation_ids):
        raise ValueError('标定/评价会话重叠或评价集合不完整')
    parent = args.parent / 'training_profiles.npz'
    with np.load(parent, allow_pickle=False) as bank:
        angles, means = bank['angles8'], bank['profiles8']
        noise, scale = bank['background'], bank['frequency_scale']
    frequencies = np.fft.rfftfreq(2048, 1 / 48000)
    baseline = SpectralCovarianceTemplates(angles, means, frequencies,
        nuisance_profile=noise, frequency_scale=scale)
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    hashes = {}
    for path in [Path(__file__)] + [ROOT / name for name in [
            'sound_localization/spatial_variants.py', 'sound_localization/spectral_covariance_templates.py',
            'sound_localization/multisource.py', 'sound_localization/multisource_relative.py',
            'sound_localization/features.py', 'sound_localization/files.py', 'sound_capture/replay.py',
            'tools/study_measured_calibration.py', 'tools/study_multisource_mixtures.py',
            'tools/check_multisource_batch.py']]:
        (code / path.name).write_bytes(path.read_bytes())
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    save(args.output / 'protocol.json', dict(source_count_given=False, new_holdout=False,
        training=training, evaluation=evaluation, source_sha256=hashes,
        parent_profile_sha256=sha256(parent), manifest_sha256=sha256(args.manifest),
        versions=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__),
        settings=dict(spatial_states=['original_mean', 'first_time_half', 'second_time_half'],
            calibration_strong_frame_energy_relative=.05, block_frames=15, active_block_energy_relative=.01,
            frequency_powers='Independent per source/frequency/block; shared training-only frequency balance.',
            state_selection='Shared across frequency, either constant per recording or independent per block.',
            penalties=dict(original=.03, constant_state=.03, block_state=.03, block_state_cost06=.06)),
        nuisance='Previously fitted background supplement lowest-energy half; not independently confirmed source-free.',
        reference=dict(title='Nikunen, Diment and Virtanen, Separation of Moving Sound Sources Using Multichannel NMF and Acoustic Tracking',
            url='https://arxiv.org/abs/1710.10005',
            relationship='Motivates testing time-varying SCMs only; this is a discrete calibration-state NNLS diagnostic, not NMF, tracking, or a paper reproduction.'),
        limitations=['All evaluation audio has already been used for development; no new held-out performance.',
            'Half-recording differences include shot timing, ambient noise, player/distance and rendering; not isolated HRTF variation.',
            'The mean state is retained exactly. More states cannot increase the best fixed-candidate residual, which is not evidence of accuracy.',
            'No per-shot overlap truth or source waveform separation; scores are residual utilities, not probabilities.',
            'One state per direction/block, not one per frequency; no extra directional count is charged for a state.',
            'The 0.06 cost is a complexity sensitivity control, not statistically calibrated or selected on new data.',
            'The sealed new-background zero experiment is not opened or modified.']))
    variants, diagnostics = [], []
    for index, angle in enumerate(angles):
        entries = [e for e in training if e['truth_angles'] == [float(angle)]]
        if len(entries) != 1:
            raise ValueError('每方向需要唯一标定录音')
        x = features(entries[0])
        energy = np.sum(np.abs(x) ** 2, axis=(1, 2))
        strong = energy >= energy.max() * .05
        original = np.einsum('tfi,tfj->fij', x[strong], x[strong].conj()) / strong.sum()
        np.testing.assert_allclose(original, means[index], rtol=1e-10, atol=1e-12)
        split = len(x) // 2
        states = [means[index]]
        counts = []
        for begin, end in [(0, split), (split, len(x))]:
            selected = x[begin:end][strong[begin:end]]
            if len(selected) < 5:
                raise ValueError('半段标定的强帧不足五个')
            states.append(np.einsum('tfi,tfj->fij', selected, selected.conj()) / len(selected))
            counts.append(len(selected))
        variants.append(states)
        distances = [spatial_distance(means[index], other, baseline.mask) if j != index else np.inf
                     for j, other in enumerate(means)]
        nearest = int(np.argmin(distances))
        diagnostics.append(dict(angle_deg=float(angle), session=entries[0]['session'],
            total_frames=len(x), strong_frames=int(strong.sum()), first_second_strong_frames=counts,
            time_split_frame=split, spatial_distance_early_late=spatial_distance(states[1], states[2], baseline.mask),
            nearest_other_mean_angle_deg=float(angles[nearest]), nearest_other_mean_distance=distances[nearest],
            distance_definition='RMS over selected frequency bins of Frobenius distance between trace-normalized 2x2 SCMs.'))
    variants = np.asarray(variants)
    model = SpatialVariantTemplates(angles, variants, frequencies,
        nuisance_profile=noise, frequency_scale=scale)
    with (args.output / 'spatial_states.npz').open('xb') as stream:
        np.savez_compressed(stream, angles=angles, profiles=variants, background=noise, frequency_scale=scale)
    save(args.output / 'calibration_diagnostics.json', diagnostics)
    rows, nesting = [], []
    for entry in evaluation:
        x = features(entry)
        observation = baseline.observe(x)
        sets, elapsed = {}, {}
        for name in ['original', 'constant_state', 'block_state']:
            start = time.perf_counter()
            sets[name] = (baseline.fit_candidates(observation, 15, couple_frequencies=False)
                          if name == 'original' else model.fit_candidates(observation, 15, switching=name == 'block_state'))
            elapsed[name] = time.perf_counter() - start
        for original, constant, block in zip(sets['original'], sets['constant_state'], sets['block_state']):
            assert original['indices'] == constant['indices'] == block['indices']
            assert block['relative_residual'] <= constant['relative_residual'] + 1e-9
            assert constant['relative_residual'] <= original['relative_residual'] + 1e-9
            nesting.append(dict(session=entry['session'], indices=original['indices'],
                original=original['relative_residual'], constant_state=constant['relative_residual'],
                block_state=block['relative_residual']))
        for method, key, cost in [('original', 'original', .03), ('constant_state', 'constant_state', .03),
                                  ('block_state', 'block_state', .03), ('block_state_cost06', 'block_state', .06)]:
            result = (baseline if method == 'original' else model).select(sets[key], cost)
            row = dict(session=entry['session'], recording_note=entry['original_note'], method=method,
                       penalty_per_direction=cost, fit_computation_s=elapsed[key], **result)
            for tolerance in [10, 15]:
                row['label' + str(tolerance)] = localization_metrics(result['angles'], entry['truth_angles'], tolerance)
            rows.append(row)
        save(args.output / 'results_partial.json', rows)
        print('completed ' + entry['original_note'], flush=True)
    summary = {}
    for method in sorted({r['method'] for r in rows}):
        for count in [1, 2]:
            group = [r for r in rows if r['method'] == method and r['label10']['true_count'] == count]
            summary[f'{method}/{count}sources'] = dict(recordings=len(group),
                source_count_correct=sum(r['source_count'] == count for r in group),
                complete10=sum(r['label10']['all_correct'] for r in group),
                complete15=sum(r['label15']['all_correct'] for r in group),
                total_fit_computation_s=sum(r['fit_computation_s'] for r in group))
    save(args.output / 'nested_residuals.json', nesting)
    save(args.output / 'results.json', rows)
    save(args.output / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT / 'analysis/20261207_measured_reviewed')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'analysis/20261207_measured_frozen_baselines_v2/manifest.json')
    parser.add_argument('--parent', type=Path, default=ROOT / 'analysis/20261207_measured_shared_spectral_covariance')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
