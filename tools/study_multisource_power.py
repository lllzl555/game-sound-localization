"""Nested sound-type holdouts for smooth-spectrum binaural NNLS fitting."""
from __future__ import annotations

import argparse
from collections import defaultdict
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
from sound_localization.multisource import localization_metrics
from sound_localization.multisource_power import PowerTemplateMixture
from sound_localization.multisource_relative import RelativeCovarianceMixture
from tools.evaluate_direction_recordings import collect
from tools.study_multisource_feasibility import clip, spectrum, RATE, NFFT
from tools.study_multisource_mixtures import ANGLES, KINDS, aggregate, balanced_selection_score, save, calibrated
from tools.study_multisource_fusion import prepare_batch

WIDTHS = (.7, 1.3, 2.)
PENALTIES = (.001, .003, .01, .03, .08, .15)


def calibrated_power(train_kinds, spectra):
    profiles = []
    for kind in train_kinds:
        powers = []
        for angle in ANGLES:
            y = spectra[kind, angle]
            energy = np.sum(np.abs(y) ** 2, axis=(1, 2))
            p = np.mean(np.abs(y[energy >= energy.max() * .05]) ** 2, axis=0)
            p /= max(float(p.sum()), 1e-30)
            powers.append(p)
        powers = np.asarray(powers)
        mean = powers.mean(axis=(0, 2))
        profile = powers / np.maximum(mean, mean.max() * 1e-8)[None, :, None]
        profiles.append(np.maximum(profile, 1e-8))
    power = np.exp(np.mean(np.log(profiles), axis=0))
    return PowerTemplateMixture(ANGLES, power, np.fft.rfftfreq(NFFT, 1 / RATE))


def score(model, batch):
    records = defaultdict(list)
    for case in batch:
        obs = model.observe(case['spectra'])
        for width in WIDTHS:
            fits = model.fit_candidates(obs, width)
            for penalty in PENALTIES:
                result = model.select(fits, penalty)
                records[width, penalty].append(dict(**{k: v for k, v in case.items() if k != 'spectra'},
                    **result, **localization_metrics(result['angles'], case['truth'])))
    return records


def main():
    global WIDTHS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--method', choices=('power', 'relative_covariance'), default='power')
    args = parser.parse_args()
    if args.method == 'relative_covariance':
        WIDTHS = (.001, .01, .05)
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    hashes = {}
    for path in (Path(__file__), ROOT / 'sound_localization/multisource_power.py', ROOT / 'sound_localization/multisource.py',
                 ROOT / 'sound_localization/multisource_relative.py',
                 ROOT / 'tools/study_multisource_mixtures.py', ROOT / 'tools/study_multisource_fusion.py',
                 ROOT / 'tools/study_multisource_feasibility.py'):
        contents = path.read_bytes()
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(contents).hexdigest()
        (code / path.name).write_bytes(contents)
    samples, ignored = collect(ROOT / 'recordings')
    clips, spectra, manifest = {}, {}, []
    for sample in samples:
        audio, info = clip(sample)
        clips[sample['kind'], sample['angle_deg']] = audio
        spectra[sample['kind'], sample['angle_deg']] = spectrum(audio)
        manifest.append(info)
    batch = prepare_batch(clips, args.quick)
    hrtf = HorizontalHRTF.from_sofa(ROOT / 'data/hrtf/mit_kemar_large_pinna.sofa', RATE, NFFT)
    powers = np.abs(hrtf.transfer(ANGLES)) ** 2
    powers /= np.maximum(powers.mean(axis=(0, 2))[None, :, None], 1e-30)
    public = PowerTemplateMixture(ANGLES, powers, hrtf.freqs)
    def train_model(kinds):
        if args.method == 'power':
            return calibrated_power(kinds, spectra)
        base = calibrated(kinds, spectra, 'covariance')
        return RelativeCovarianceMixture(ANGLES, base.full_cov, hrtf.freqs)
    if args.method == 'relative_covariance':
        q = hrtf.steering(ANGLES)
        public = RelativeCovarianceMixture(ANGLES, np.einsum('afc,afd->afcd', q, q.conj()), hrtf.freqs)
    cache, results = {}, []
    started = time.perf_counter()
    for heldout in KINDS:
        train = [k for k in KINDS if k != heldout]
        inner = defaultdict(list)
        for fit_kind, validation in (train, train[::-1]):
            key = fit_kind, validation
            if key not in cache:
                print(f'inner train={fit_kind}, validation={validation}', flush=True)
                cache[key] = score(train_model([fit_kind]), batch[validation])
            for option, rows in cache[key].items():
                inner[option].extend(rows)
        metrics = {p: dict(macro_exact_set_accuracy=balanced_selection_score(r), **aggregate(r)) for p, r in inner.items()}
        selected = max(metrics, key=lambda p: (metrics[p]['macro_exact_set_accuracy'], metrics[p]['f1_15deg'], p[1], p[0]))
        print(f'outer={heldout}, selected={selected}, inner={metrics[selected]}', flush=True)
        fold = []
        for name, model in [('game_dictionary', train_model(train)), ('public_hrtf', public)]:
            for case in batch[heldout]:
                begin = time.perf_counter()
                result = model.select(model.fit_candidates(model.observe(case['spectra']), selected[0]), selected[1])
                fold.append(dict(method=name, heldout=heldout,
                    **{k: v for k, v in case.items() if k != 'spectra'}, **result,
                    **localization_metrics(result['angles'], case['truth']), computation_s=time.perf_counter() - begin))
        audit = {'heldout': heldout, 'training_kinds': train, 'selected_width': selected[0], 'selected_penalty': selected[1],
            'inner_metrics': [{'width': p[0], 'penalty': p[1], **m} for p, m in metrics.items()],
            'training_sessions': [s['session'] for s in samples if s['kind'] in train],
            'test_sessions': [s['session'] for s in samples if s['kind'] == heldout]}
        assert not set(audit['training_sessions']) & set(audit['test_sessions'])
        save(args.output / f'{heldout}_audit.json', audit)
        save(args.output / f'{heldout}_results.json', fold)
        results.extend(fold)
    summary = {}
    for method in ('game_dictionary', 'public_hrtf'):
        for mode, level in [('single', None), ('pair', 0), ('pair', -6), ('pair', -12), ('silence', None), ('diffuse_noise', None)]:
            group = [r for r in results if r['method'] == method and r['mode'] == mode and r['level_db'] == level]
            if group:
                summary[f'{method}/{mode}/{level}'] = aggregate(group)
    save(args.output / 'summary.json', summary)
    save(args.output / 'results.json', results)
    save(args.output / 'protocol.json', {'date': '2026-12-07', 'algorithm': args.method + '_NNLS',
        'quick': args.quick, 'source_count_given': False, 'width_grid': WIDTHS, 'source_penalty_grid': PENALTIES,
        'source_basis': '10 Gaussian frequency bases' if args.method == 'power' else 'full complex covariance templates with observation whitening',
        'parameter_meaning': 'source-spectrum bandwidth' if args.method == 'power' else 'relative diagonal loading',
        'noise': 'equal-ear smooth-spectrum component' if args.method == 'power' else 'isotropic covariance with independent nonnegative power per frequency',
        'selection': 'nested sound-type holdout; macro exact-set accuracy across 0/1/2, F1 tie-break',
        'samples': manifest, 'ignored': ignored, 'code_sha256': hashes, 'elapsed_s': time.perf_counter() - started,
        'limitations': ['Pooled statistics, no temporal factorization.', 'Independent source cross terms must average out.',
            'Same old corpus; eight directions, offline mixtures, synthetic null controls.',
            'Public template uses game-template-selected hyperparameters; not individually optimized.']})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
