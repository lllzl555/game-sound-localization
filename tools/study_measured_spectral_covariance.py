"""Development-only frequency-coupled covariance-profile fitting on game data.

Compare identical full-spectrum atoms with shared versus frequency-free source
activations. A matched-label residual is a model diagnostic, not proof of game
mixing linearity: isolated recordings contain different shots/timing/assets.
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
from sound_localization.spectral_covariance_templates import SpectralCovarianceTemplates
from sound_localization.features import AnalysisConfig
from sound_localization.files import iter_features
from sound_localization.multisource import localization_metrics
from tools.study_measured_calibration import features
from tools.study_multisource_mixtures import aggregate, save
from tools.check_multisource_batch import sha256


def spectra_by_original_segments(entry):
    path = Path(entry['directory'])
    if any(sha256(path / f) != digest for f, digest in entry['file_sha256'].items()):
        raise ValueError('原始音频自审计后已变化：' + entry['session'])
    # Each window is extracted inside its segment. Only the resulting statistics
    # are pooled for stationary single-source calibration.
    frames = list(iter_features(path / 'audio.wav', AnalysisConfig(window_ms=40, hop_ms=20)))
    return np.stack([f.spectrum for f in frames])


def profile(entry, *, quiet_background=False):
    x = spectra_by_original_segments(entry)
    energy = np.sum(np.abs(x) ** 2, axis=(1, 2))
    if quiet_background:
        x = x[energy <= np.quantile(energy, .5)]
    else:
        x = x[energy >= energy.max() * .05]
    return np.einsum('tfi,tfj->fij', x, x.conj()) / len(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT / 'analysis/20261207_measured_reviewed')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'analysis/20261207_measured_frozen_baselines_v2/manifest.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    previous = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    entries = json.loads(args.manifest.read_text(encoding='utf-8'))
    extras = [e for e in entries if e['original_note'] in ('multi01_A_n60_gun', 'multi01_B_30_gun')]
    background = [e for e in entries if e['session'] == '20261207_174608_1fd5c3']
    if len(extras) != 2 or len(background) != 1:
        raise ValueError('缺少扩展标定或背景候选录音')
    background = background[0]
    args.output.mkdir(parents=True, exist_ok=False)
    directory = args.output / 'code'
    directory.mkdir()
    hashes = {}
    for path in [Path(__file__)] + [ROOT / p for p in
        ['sound_localization/spectral_covariance_templates.py', 'sound_localization/multisource.py',
         'sound_localization/multisource_relative.py', 'sound_localization/features.py',
         'sound_localization/files.py', 'sound_capture/replay.py', 'tools/study_measured_calibration.py',
         'tools/study_multisource_mixtures.py', 'tools/check_multisource_batch.py']]:
        (directory / path.name).write_bytes(path.read_bytes())
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    training = previous['training'] + extras + [background]
    train_ids = {e['session'] for e in training}
    selected_ids = (set(previous['development_sessions']) | set(previous['reserved_sessions'])) - train_ids
    if selected_ids & train_ids:
        raise ValueError('标定与开发评价集合重叠')
    save(args.output / 'protocol.json', dict(source_count_given=False, new_holdout=False,
        training=training, evaluation_sessions=sorted(selected_ids), manifest_sha256=sha256(args.manifest),
        source_sha256=hashes, source_profiles='Strong-frame mean unnormalized full-frequency 2x2 covariance, then global energy normalization.',
        nuisance='Diffuse with original eight-node mean training spectrum, or lowest-energy half of background supplement frames.',
        common_frequency_balance='Derived from the original eight nodes, frozen for both eight/ten node banks and both nuisance choices.',
        settings={'calibration_frame_energy_relative': .05, 'background_quantile': .5,
            'block_frames': 15, 'per_source_penalty': .03, 'active_block_energy_relative': .01},
        assumptions=['Independent source covariance contributions add; source spectrum/profile fixed across time, activation changes per block.',
            'Shared activation is one scalar per source/block; frequency-free ablation uses the same atoms/metric with one scalar per source/frequency/block.'],
        limitations=['All evaluation is already-viewed development data, not a new held-out test.',
            'Templates may encode player, distance and rendering as well as direction; static gun recordings share the confirmed attachment-free M16A4, while jump recordings differ in event type.',
            'Background recording is not independently verified source-free. Low-energy selection is a nuisance estimate, not zero-source truth.',
            'No per-shot overlap truth or waveform stems; residuals cannot prove nonlinear game mixing.',
            'Shared profiles assume source colour stability. Jump tests deliberately challenge gun-only profiles.',
            'Candidate scores are normalized residual utilities, not calibrated likelihoods/probabilities.']))
    profiles = {e['truth_angles'][0]: profile(e) for e in previous['training']}
    angles8 = np.array(sorted(profiles))
    profiles8 = np.stack([profiles[a] for a in angles8])
    for entry in extras:
        profiles[entry['truth_angles'][0]] = profile(entry)
    angles10 = np.array(sorted(profiles))
    profiles10 = np.stack([profiles[a] for a in angles10])
    frequencies = np.fft.rfftfreq(2048, 1 / 48000)
    reference = SpectralCovarianceTemplates(angles8, profiles8, frequencies)
    diffuse = np.zeros((len(frequencies), 2, 2), complex)
    diffuse[reference.mask] = reference.nuisance
    measured_background = profile(background, quiet_background=True)
    settings = {}
    for nodes, angles, covariance in [(8, angles8, profiles8), (10, angles10, profiles10)]:
        for nuisance, noise in [('diffuse', diffuse), ('recorded', measured_background)]:
            model = SpectralCovarianceTemplates(angles, covariance, frequencies,
                nuisance_profile=noise, frequency_scale=reference.scale)
            for coupled in (True, False):
                name = f'{nodes}nodes_{nuisance}_' + ('shared' if coupled else 'frequency_free')
                settings[name] = (model, coupled)
    with (args.output / 'training_profiles.npz').open('xb') as stream:
        np.savez_compressed(stream, angles8=angles8, profiles8=profiles8, angles10=angles10,
            profiles10=profiles10, diffuse=diffuse, background=measured_background, frequency_scale=reference.scale)
    rows = []
    for entry in [e for e in entries if e['session'] in selected_ids]:
        x = features(entry)
        for name, (model, coupled) in settings.items():
            start = time.perf_counter()
            candidates = model.fit_candidates(model.observe(x), 15, couple_frequencies=coupled)
            result = model.select(candidates, .03)
            row = dict(session=entry['session'], recording_note=entry['original_note'], model=name,
                computation_s=time.perf_counter() - start, **result)
            for tolerance in (10, 15):
                row['label' + str(tolerance)] = localization_metrics(result['angles'], entry['truth_angles'], tolerance)
            truth_indices = [np.flatnonzero(model.angles == a).tolist() for a in entry['truth_angles']]
            if all(len(i) == 1 for i in truth_indices):
                indices = sorted(i[0] for i in truth_indices)
                oracle = next(c for c in candidates if c['indices'] == indices)
                same_count = [c for c in candidates if len(c['indices']) == len(indices)]
                row['nominal_set_fit_diagnostic_not_inference_input'] = dict(
                    relative_residual=oracle['relative_residual'], block_residuals=oracle['block_residuals'],
                    rank_within_same_count=1 + sum(c['relative_residual'] < oracle['relative_residual'] - 1e-12 for c in same_count),
                    penalized_rank=1 + sum(c['log_likelihood'] - .03 * len(c['indices']) >
                        oracle['log_likelihood'] - .03 * len(indices) + 1e-12 for c in candidates))
            rows.append(row)
        print('completed ' + entry['original_note'], flush=True)
        save(args.output / 'results_partial.json', rows)
    save(args.output / 'results.json', rows)
    summary = {}
    for name in settings:
        for count in (1, 2):
            for tolerance in (10, 15):
                key = 'label' + str(tolerance)
                subset = [r[key] for r in rows if r['model'] == name and r[key]['true_count'] == count]
                value = aggregate(subset)
                value['matching_tolerance_deg'] = tolerance
                value['f1_at_tolerance'] = value.pop('f1_15deg')
                summary[f'{name}/{count}sources/{tolerance}deg/development_only'] = value
    save(args.output / 'summary.json', summary)
    print(json.dumps({k: v['all_correct'] for k, v in summary.items()}, indent=2))


if __name__ == '__main__':
    main()
