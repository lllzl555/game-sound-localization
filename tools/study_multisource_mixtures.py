"""Nested sound-type holdouts for unknown-count 0/1/2 spatial mixtures."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.continuous import HorizontalHRTF
from sound_localization.multisource import SpatialMixture, CovarianceMixture, SpectralCovarianceMixture, localization_metrics
from tools.evaluate_direction_recordings import collect
from tools.study_multisource_feasibility import clip, spectrum, RATE, NFFT

ANGLES = np.arange(-180, 180, 45.)
KINDS = ('gun', 'jump', 'walk')
EPSILONS = (.002, .02, .08)
PENALTIES = (.025, .08, .2, .4)


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def frequency_weights():
    frequencies = np.fft.rfftfreq(NFFT, 1 / RATE)
    mask = (frequencies >= 300) & (frequencies <= 12000) & (np.arange(len(frequencies)) % 4 == 0)
    return mask.astype(float)


def calibrated(train_kinds, spectra, family='spatial'):
    vectors, templates = [], []
    for angle in ANGLES:
        covariances = []
        for kind in train_kinds:
            y = spectra[kind, angle]
            energy = np.sum(np.abs(y) ** 2, axis=(1, 2))
            y = y[energy >= energy.max() * .05]
            c = np.einsum('tfc,tfd->fcd', y, y.conj())
            c /= np.maximum(np.trace(c, axis1=1, axis2=2).real[:, None, None], 1e-30)
            covariances.append(c)
        template = np.mean(covariances, axis=0)
        templates.append(template)
        _, eigenvectors = np.linalg.eigh(template)
        vectors.append(eigenvectors[:, :, -1])
    if family == 'spectral':
        hrtf = HorizontalHRTF.from_sofa(ROOT / 'data/hrtf/mit_kemar_large_pinna.sofa', RATE, NFFT)
        return SpectralCovarianceMixture(ANGLES, np.stack(vectors), frequency_weights(),
            template_covariances=np.stack(templates), frequencies=hrtf.freqs, spectral_transfers=hrtf.transfer(ANGLES))
    if family == 'covariance':
        return CovarianceMixture(ANGLES, np.stack(vectors), frequency_weights(), template_covariances=np.stack(templates))
    return SpatialMixture(ANGLES, np.stack(vectors), frequency_weights())


def cases(kind, clips, *, levels=(0, -6, -12)):
    for angle in ANGLES:
        yield {'id': f'{kind}/single/{angle:g}', 'truth': [angle], 'kind': kind,
               'level_db': None, 'mode': 'single', 'spectra': spectrum(clips[kind, angle])}
    for a, b in itertools.combinations(ANGLES, 2):
        x, y = clips[kind, a], clips[kind, b]
        # Non-circular delay, fixed before evaluating any method.
        y = np.pad(y, ((round(.137 * RATE), 0), (0, 0)))[:len(x)]
        for db in levels:
            yield {'id': f'{kind}/pair/{a:g}/{b:g}/{db:g}', 'truth': [a, b], 'kind': kind,
                   'level_db': db, 'mode': 'pair', 'spectra': spectrum(x + 10 ** (db / 20) * y)}


def aggregate(rows):
    tp, fp, fn = (sum(r[key] for r in rows) for key in ('tp', 'fp', 'fn'))
    assigned = [e for r in rows for e in r['assigned_errors_deg']]
    return {'cases': len(rows), 'all_correct': sum(r['all_correct'] for r in rows),
            'count_correct': sum(r['count_correct'] for r in rows), 'tp': tp, 'fp': fp, 'fn': fn,
            'f1_15deg': 2 * tp / max(2 * tp + fp + fn, 1),
            'assigned_mae_deg_conditional_on_returned_matches': float(np.mean(assigned)) if assigned else None}


def balanced_selection_score(rows):
    # Equal weight to 0/1/2-source cases, regardless of mixture enumeration.
    groups = [[r for r in rows if r['true_count'] == n] for n in (0, 1, 2)]
    return float(np.mean([np.mean([r['all_correct'] for r in group]) for group in groups if group]))


def score_model(model, batch, *, keep_profiles=False):
    records = defaultdict(list)
    for case in batch:
        observation = model.observe(case['spectra'])
        metadata = {k: v for k, v in case.items() if k != 'spectra'}
        for epsilon in EPSILONS:
            fits = model.fit_candidates(observation, epsilon)
            for penalty in PENALTIES:
                result = model.select(fits, penalty)
                records[epsilon, penalty].append(dict(**metadata, **result,
                    **localization_metrics(result['angles'], case['truth'])))
    return records


def main():
    global EPSILONS, PENALTIES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--quick', action='store_true', help='Development smoke run, not full evaluation')
    parser.add_argument('--method', choices=('spatial', 'covariance', 'spectral'), default='spatial')
    args = parser.parse_args()
    if args.method == 'covariance':
        EPSILONS, PENALTIES = (5, 15, 0), (.003, .01, .03, .08, .15, .3)
    elif args.method == 'spectral':
        EPSILONS, PENALTIES = (0., .15, .4), (.003, .01, .03, .08, .15, .3)
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    code_hashes = {}
    for path in (Path(__file__), ROOT / 'sound_localization/multisource.py', ROOT / 'tools/study_multisource_feasibility.py'):
        contents = path.read_bytes()
        (code / path.name).write_bytes(contents)
        code_hashes[str(path.relative_to(ROOT))] = hashlib.sha256(contents).hexdigest()
    samples, ignored = collect(ROOT / 'recordings')
    clips, spectra, manifest = {}, {}, []
    for sample in samples:
        audio, info = clip(sample)
        clips[sample['kind'], sample['angle_deg']] = audio
        spectra[sample['kind'], sample['angle_deg']] = spectrum(audio)
        manifest.append(info)
    batch = {kind: list(cases(kind, clips, levels=(0,) if args.quick else (0, -6, -12))) for kind in KINDS}
    # Controls are generated independently in each fold. No game null-background
    # recording exists with agreed ground truth; noise controls are synthetic.
    for k, kind in enumerate(KINDS):
        rng = np.random.default_rng(20261207 + k)
        for label, audio in [('silence', np.zeros((RATE, 2))),
                             ('diffuse_noise', rng.normal(size=(RATE, 2)) * .03)]:
            batch[kind].append({'id': f'{kind}/{label}', 'truth': [], 'kind': kind,
                                'level_db': None, 'mode': label, 'spectra': spectrum(audio)})
    hrtf = HorizontalHRTF.from_sofa(ROOT / 'data/hrtf/mit_kemar_large_pinna.sofa', RATE, NFFT)
    model_class = CovarianceMixture if args.method == 'covariance' else SpatialMixture
    public = model_class(ANGLES, hrtf.steering(ANGLES), frequency_weights())
    if args.method == 'spectral':
        public = SpectralCovarianceMixture(ANGLES, hrtf.steering(ANGLES), frequency_weights(),
            frequencies=hrtf.freqs, spectral_transfers=hrtf.transfer(ANGLES))
    inner_cache, all_rows, audits = {}, [], []
    started = time.perf_counter()
    for heldout in KINDS:
        train = [k for k in KINDS if k != heldout]
        inner = defaultdict(list)
        for fit_kind, validation_kind in (train, train[::-1]):
            key = fit_kind, validation_kind
            if key not in inner_cache:
                print(f'inner fit={fit_kind}, validation={validation_kind}', flush=True)
                inner_cache[key] = score_model(calibrated([fit_kind], spectra, args.method), batch[validation_kind])
            for option, rows in inner_cache[key].items():
                inner[option].extend(rows)
        metrics = {option: aggregate(rows) for option, rows in inner.items()}
        selected = max(metrics, key=lambda p: (balanced_selection_score(inner[p]), metrics[p]['f1_15deg'], -p[0], p[1]))
        print(f'outer heldout={heldout}, selected={selected}, inner={metrics[selected]}', flush=True)
        fold_rows = []
        for method, model in [('game_dictionary', calibrated(train, spectra, args.method)), ('public_hrtf', public)]:
            for case in batch[heldout]:
                begin = time.perf_counter()
                obs = model.observe(case['spectra'])
                fits = model.fit_candidates(obs, selected[0])
                result = model.select(fits, selected[1])
                fold_rows.append(dict(method=method, heldout=heldout,
                    **{k: v for k, v in case.items() if k != 'spectra'}, **result,
                    **localization_metrics(result['angles'], case['truth']), elapsed_s=time.perf_counter() - begin))
        all_rows.extend(fold_rows)
        audit = {'heldout': heldout, 'training_kinds': train, 'selected_epsilon': selected[0],
                 'selected_penalty': selected[1], 'inner_metrics': [{'parameter': p[0], 'penalty': p[1], 'macro_exact_set_accuracy': balanced_selection_score(inner[p]), **m} for p, m in metrics.items()],
                 'training_sessions': [s['session'] for s in samples if s['kind'] in train],
                 'test_sessions': [s['session'] for s in samples if s['kind'] == heldout]}
        assert not set(audit['training_sessions']) & set(audit['test_sessions'])
        audits.append(audit)
        save(args.output / f'{heldout}_results.json', fold_rows)
        save(args.output / f'{heldout}_audit.json', audit)
    summary = {}
    for method in ('game_dictionary', 'public_hrtf'):
        for mode, level in [('single', None), ('pair', 0), ('pair', -6), ('pair', -12), ('silence', None), ('diffuse_noise', None)]:
            rows = [r for r in all_rows if r['method'] == method and r['mode'] == mode and r['level_db'] == level]
            if rows:
                summary[f'{method}/{mode}/{level}'] = aggregate(rows)
    protocol = {'date': '2026-12-07', 'quick': args.quick, 'algorithm': args.method + '_exhaustive_K0_K1_K2',
                'count_given_to_estimator': False, 'angles_deg': ANGLES.tolist(), 'duration_s': 2.5,
                'epsilon_grid': EPSILONS, 'per_source_penalty_grid': PENALTIES,
                'iterations': 16, 'max_tf_points': 3500, 'selection': 'nested leave-one-sound-type-out, maximize macro exact-set accuracy across true counts 0/1/2; F1 breaks ties',
                'parameter_meaning': {'spatial': 'cACG epsilon', 'covariance': 'covariance block length in STFT frames, 0=whole excerpt', 'spectral': 'spectral penalty weight; whole-excerpt covariance'}[args.method],
                'public_hrtf_selection_note': 'Public HRTF uses game-dictionary-selected parameters; not separately optimized.',
                'raw_session_leakage': False, 'samples': manifest, 'ignored': ignored,
                'hrtf': hrtf.metadata, 'elapsed_s': time.perf_counter() - started,
                'code_sha256': code_hashes,
                'limitations': ['Eight calibrated directions only; not continuous-angle validation.',
                    'Previously examined dataset; nested resampling is exploratory, not a new independent test.',
                    'Same-class offline mixtures; pooled source set does not establish simultaneous separation.',
                    'Synthetic silence/diffuse-noise controls do not establish game-background false alarm rate.',
                    'Angle notes are approximate; mixtures share component recordings and are not independent samples.',
                    'Count is number of directional components over the excerpt; moving source may produce multiple directions.']}
    save(args.output / 'protocol.json', protocol)
    save(args.output / 'results.json', all_rows)
    save(args.output / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
