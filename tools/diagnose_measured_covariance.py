"""Development diagnostics after the first real-game reserved test was opened.

No new holdout claim: the former repeat is now a disclosed development case.
Templates and all model settings are fixed before this run. No live changes.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.multisource import SpatialMixture, CovarianceMixture, SpectralCovarianceMixture, localization_metrics
from sound_localization.continuous import HorizontalHRTF
from sound_localization.multisource_relative import RelativeCovarianceMixture
from sound_localization.features import AnalysisConfig
from sound_localization.files import iter_features
from tools.study_measured_calibration import features
from tools.study_multisource_mixtures import aggregate, save
from tools.check_multisource_batch import sha256


def template_separation(angles, steering, covariance, mask):
    q = steering[:, mask]
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-30)
    cov = covariance[:, mask]
    cov = cov / np.maximum(np.trace(cov, axis1=-2, axis2=-1).real[..., None, None], 1e-30)
    records = []
    for i, j in itertools.combinations(range(len(angles)), 2):
        overlap = np.clip(np.abs(np.sum(q[i].conj() * q[j], axis=-1)), 0, 1)
        # Singular-value condition of a 2x2 matrix with unit columns q_i,q_j.
        # This is a rank-one steering diagnostic, not a full-rank identifiability proof.
        condition = np.sqrt((1 + overlap) / np.maximum(1 - overlap, 1e-12))
        distances = np.linalg.norm(cov[i] - cov[j], axis=(-2, -1))
        records.append(dict(angles=[float(angles[i]), float(angles[j])],
            squared_steering_overlap_median=float(np.median(overlap ** 2)),
            rank1_condition_median=float(np.median(condition)),
            covariance_distance_median=float(np.median(distances)),
            frequency_bins=len(overlap), weighting='equal selected frequency bins'))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=ROOT / 'analysis/20261207_measured_reviewed')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'analysis/20261207_measured_frozen_baselines_v2/manifest.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--empirical-spectrum', action='store_true', help='Compare recorded gun spectral exemplars with the public-HRTF spectral prior; development only.')
    args = parser.parse_args()
    protocol = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    entries = json.loads(args.manifest.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=False)
    directory = args.output / 'code'
    directory.mkdir()
    hashes = {}
    for path in [Path(__file__)] + [ROOT / p for p in
            ['sound_localization/multisource.py', 'sound_localization/multisource_relative.py',
             'tools/study_measured_calibration.py', 'tools/study_multisource_mixtures.py',
             'tools/check_multisource_batch.py', 'sound_localization/features.py',
             'sound_localization/files.py', 'sound_capture/replay.py']]:
        (directory / path.name).write_bytes(path.read_bytes())
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    templates = args.study / 'same_day_templates.npz'
    with np.load(templates, allow_pickle=False) as arrays:
        angles, cov, q, weights = [arrays[k].copy() for k in ('angles', 'covariance', 'steering', 'frequency_weights')]
    freqs = np.fft.rfftfreq(2048, 1 / 48000)
    spatial = SpatialMixture(angles, q, weights)
    covariance = CovarianceMixture(angles, q, weights, template_covariances=cov)
    relative = RelativeCovarianceMixture(angles, cov, freqs)
    settings = {'tf_mixture': (spatial, .02, .08), 'covariance_5frames': (covariance, 5, .03),
        'covariance_15frames': (covariance, 15, .03), 'covariance_whole': (covariance, 0, .03),
        'relative_covariance_whole': (relative, .01, .03)}
    if args.empirical_spectrum:
        powers = []
        for a in angles:
            train = [e for e in protocol['training'] if e['truth_angles'] == [a]]
            if len(train) != 1:
                raise ValueError('每个方向需要唯一单源标定录音')
            x = features(train[0])
            energy = np.sum(np.abs(x) ** 2, axis=(1, 2))
            x = x[energy >= energy.max() * .05]
            powers.append(np.mean(np.abs(x) ** 2, axis=0))
        power = np.stack(powers)
        # A recorded gun exemplar includes source spectrum and is NOT an HRTF.
        # sqrt(power) supplies the existing spectral-loss API with that shape.
        empirical = SpectralCovarianceMixture(angles, q, weights, template_covariances=cov,
            frequencies=freqs, spectral_transfers=np.sqrt(power))
        hrtf = HorizontalHRTF.from_sofa(ROOT / 'data/hrtf/mit_kemar_large_pinna.sofa')
        public = SpectralCovarianceMixture(angles, q, weights, template_covariances=cov,
            frequencies=freqs, spectral_transfers=hrtf.transfer(angles))
        settings['public_hrtf_spectral_prior'] = (public, .15, .08)
        settings['empirical_gun_spectral_prior'] = (empirical, .15, .08)
        with (args.output / 'empirical_training_power.npz').open('xb') as stream:
            np.savez_compressed(stream, angles=angles, power=power)
        for name in ['sound_localization/refinement.py', 'sound_localization/continuous.py']:
            path = ROOT / name
            (directory / path.name).write_bytes(path.read_bytes())
            hashes[name] = sha256(path)
    development_ids = set(protocol['development_sessions'])
    previous_repeat_ids = set(protocol['reserved_sessions'])
    diagnostic_ids = {e['session'] for e in entries if e['role'] == 'reserved_repeat' and e['truth_angles'] == []}
    training_ids = {e['session'] for e in protocol['training']}
    selected_ids = development_ids | previous_repeat_ids | diagnostic_ids
    if training_ids & selected_ids:
        raise ValueError('标定与诊断会话重叠')
    save(args.output / 'protocol.json', dict(algorithm='real_game_temporal_covariance_development_diagnostic',
        settings={name: {'concentration_or_block': c, 'penalty': p} for name, (_, c, p) in settings.items()},
        source_count_given=False, refit_templates=False, new_holdout=False,
        all_evaluation_audio_has_been_used_for_development_or_prior_verification=True,
        original_study=str(args.study.resolve()), template_sha256=sha256(templates),
        empirical_spectrum=args.empirical_spectrum,
        training=protocol['training'],
        manifest_sha256=sha256(args.manifest), source_sha256=hashes,
        development_sessions=sorted(development_ids), former_repeat_now_development=sorted(previous_repeat_ids),
        unverified_background_diagnostics=sorted(diagnostic_ids),
        limitations=['Same scene, no new independent validation.',
            'Source-set labels are per recording, not time aligned; window estimates have no accuracy score.',
            '0-source background truth remains unverified.',
            'Covariance sums assume independent sources; coherent samples/cross terms can violate this.',
            'Condition number is a rank-one steering proxy, not a proof of impossibility.',
            'Real-game directions remain restricted to eight templates; no interpolation here.']))
    separation = template_separation(angles, q, cov, weights > 0)
    save(args.output / 'template_separation.json', separation)
    rows, levels = [], []
    for entry in [e for e in entries if e['session'] in selected_ids]:
        spectra = features(entry)
        scopes = [('whole_recording', spectra, 0., entry['duration_s'])]
        if entry['session'] == '20261207_180707_a296d0' or entry['session'] in previous_repeat_ids:
            frames = list(iter_features(Path(entry['directory']) / 'audio.wav', AnalysisConfig(window_ms=40, hop_ms=20)))
            for start in np.arange(0, entry['duration_s'] - 2.4 + 1e-8, 2.4):
                window = [f for f in frames if f.row['start_s'] >= start - 1e-8 and f.row['end_s'] <= start + 2.4 + 1e-8]
                if window:
                    scopes.append(('fixed_2p4s_diagnostic', np.stack([f.spectrum for f in window]), float(start), float(start + 2.4)))
                    # Raw ear levels only; they do not prove source identity/activity.
                    levels.append(dict(session=entry['session'], start_s=float(start), end_s=float(start + 2.4),
                        frame_rms_left_db=[f.row['rms_l_dbfs'] for f in window],
                        frame_rms_right_db=[f.row['rms_r_dbfs'] for f in window]))
        for scope, x, start_s, end_s in scopes:
            for name, (model, concentration, penalty) in settings.items():
                start = time.perf_counter()
                candidates = model.fit_candidates(model.observe(x), concentration)
                result = model.select(candidates, penalty)
                row = dict(session=entry['session'], recording_note=entry['original_note'], model=name,
                    scope=scope, start_s=start_s, end_s=end_s, computation_s=time.perf_counter() - start,
                    former_independent_repeat=entry['session'] in previous_repeat_ids, **result)
                if scope == 'whole_recording' and entry['session'] not in diagnostic_ids:
                    row['nominal_recording_label_comparison'] = localization_metrics(result['angles'], entry['truth_angles'])
                rows.append(row)
        print('completed ' + entry['original_note'], flush=True)
        save(args.output / 'results_partial.json', rows)
    save(args.output / 'results.json', rows)
    save(args.output / 'ear_level_windows.json', levels)
    summary = {}
    for name in settings:
        for count in (1, 2):
            evaluated = [r['nominal_recording_label_comparison'] for r in rows if r['model'] == name and
                'nominal_recording_label_comparison' in r and r['nominal_recording_label_comparison']['true_count'] == count]
            summary[f'{name}/{count}sources/development_only'] = aggregate(evaluated)
    save(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
