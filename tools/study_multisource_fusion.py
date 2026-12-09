"""Nested evaluation of spatial-probability and spectral-covariance fusion.

Only original-component-disjoint sound-type folds select parameters. This is
continued exploratory research on the same small, previously viewed corpus.
"""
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
from sound_localization.multisource import localization_metrics
from sound_localization.multisource_fusion import fuse_candidates
from tools.evaluate_direction_recordings import collect
from tools.study_multisource_feasibility import clip, spectrum, RATE
from tools.study_multisource_mixtures import (calibrated, cases, aggregate, balanced_selection_score, save, KINDS)

EPSILONS = (.02, .08)
BLENDS = (0., .1, .25, .5, 1.)
PENALTIES = (.01, .025, .08, .2, .4)


def prepare_batch(clips, quick):
    batch = {kind: list(cases(kind, clips, levels=(0,) if quick else (0, -6, -12))) for kind in KINDS}
    for k, kind in enumerate(KINDS):
        rng = np.random.default_rng(20261207 + k)
        for label, audio in [('silence', np.zeros((RATE, 2))), ('diffuse_noise', rng.normal(size=(RATE, 2)) * .03)]:
            batch[kind].append({'id': f'{kind}/{label}', 'truth': [], 'kind': kind,
                'level_db': None, 'mode': label, 'spectra': spectrum(audio)})
    return batch


def cache_fit(train, validation, spectra, batch, output):
    spatial = calibrated(train, spectra, 'spatial')
    spectral = calibrated(train, spectra, 'spectral')
    fits = []
    for case in batch[validation]:
        obs_a, obs_b = spatial.observe(case['spectra']), spectral.observe(case['spectra'])
        cov_candidates = spectral.fit_candidates(obs_b, .15)
        fits.append({'case': {k: v for k, v in case.items() if k != 'spectra'},
            'spectral': cov_candidates, 'spatial': {e: spatial.fit_candidates(obs_a, e) for e in EPSILONS}})
    # Candidate scores retain all models, enabling audits and deterministic
    # alternative selection criteria without refitting on outer test truth.
    save(output, fits)
    return spatial, fits


def predict(spatial, fits, option):
    epsilon, blend, penalty = option
    rows = []
    for row in fits:
        candidates = fuse_candidates(row['spatial'][epsilon], row['spectral'], blend)
        result = spatial.select(candidates, penalty)
        rows.append(dict(**row['case'], **result, **localization_metrics(result['angles'], row['case']['truth'])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    hashes = {}
    for path in (Path(__file__), ROOT / 'sound_localization/multisource.py', ROOT / 'sound_localization/multisource_fusion.py',
                 ROOT / 'tools/study_multisource_mixtures.py', ROOT / 'tools/study_multisource_feasibility.py'):
        content = path.read_bytes()
        (code / path.name).write_bytes(content)
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(content).hexdigest()
    samples, ignored = collect(ROOT / 'recordings')
    clips, spectra, manifest = {}, {}, []
    for sample in samples:
        audio, info = clip(sample)
        clips[sample['kind'], sample['angle_deg']] = audio
        spectra[sample['kind'], sample['angle_deg']] = spectrum(audio)
        manifest.append(info)
    batch = prepare_batch(clips, args.quick)
    options = list(itertools.product(EPSILONS, BLENDS, PENALTIES))
    cache, results, audits = {}, [], []
    started = time.perf_counter()
    for heldout in KINDS:
        train = [k for k in KINDS if k != heldout]
        inner = defaultdict(list)
        for fit_kind, validation in (train, train[::-1]):
            key = fit_kind, validation
            if key not in cache:
                print(f'inner train={fit_kind}, validation={validation}', flush=True)
                cache[key] = cache_fit([fit_kind], validation, spectra, batch,
                    args.output / f'candidate_cache_{fit_kind}_to_{validation}.json')
            model, fits = cache[key]
            for option in options:
                inner[option].extend(predict(model, fits, option))
        inner_metrics = {option: dict(macro_exact_set_accuracy=balanced_selection_score(rows), **aggregate(rows))
                         for option, rows in inner.items()}
        # A pure model wins exact ties over fusion; no extra parameters rewarded.
        selected = max(options, key=lambda p: (inner_metrics[p]['macro_exact_set_accuracy'],
            inner_metrics[p]['f1_15deg'], p[1] in (0., 1.), p[2], -p[0], -p[1]))
        print(f'outer={heldout}, selected={selected}, inner={inner_metrics[selected]}', flush=True)
        model, fits = cache_fit(train, heldout, spectra, batch, args.output / f'candidate_cache_outer_{heldout}.json')
        rows = [dict(heldout=heldout, **r) for r in predict(model, fits, selected)]
        results.extend(rows)
        audit = {'heldout': heldout, 'training_kinds': train, 'selected_epsilon': selected[0],
            'selected_spatial_weight': selected[1], 'selected_source_penalty': selected[2],
            'inner_metrics': [{'epsilon': p[0], 'spatial_weight': p[1], 'source_penalty': p[2], **m} for p, m in inner_metrics.items()],
            'training_sessions': [s['session'] for s in samples if s['kind'] in train],
            'test_sessions': [s['session'] for s in samples if s['kind'] == heldout]}
        assert not set(audit['training_sessions']) & set(audit['test_sessions'])
        audits.append(audit)
        save(args.output / f'{heldout}_results.json', rows)
        save(args.output / f'{heldout}_audit.json', audit)
    summary = {}
    for mode, level in [('single', None), ('pair', 0), ('pair', -6), ('pair', -12), ('silence', None), ('diffuse_noise', None)]:
        group = [r for r in results if r['mode'] == mode and r['level_db'] == level]
        if group:
            summary[f'{mode}/{level}'] = aggregate(group)
    save(args.output / 'results.json', results)
    save(args.output / 'summary.json', summary)
    save(args.output / 'protocol.json', {'date': '2026-12-07', 'algorithm': 'spatial_spectral_score_fusion',
        'quick': args.quick, 'source_count_given': False, 'epsilon_grid': EPSILONS, 'spatial_weights': BLENDS,
        'per_source_penalties': PENALTIES, 'spectral_weight_fixed': .15,
        'selection': 'nested sound-type holdout; maximize equal-count macro exact-set accuracy; F1 then pure-model preference break ties',
        'score_note': 'Linear combination of unlike scores is an empirical utility, not a calibrated likelihood.',
        'samples': manifest, 'ignored': ignored, 'code_sha256': hashes, 'elapsed_s': time.perf_counter() - started,
        'limitations': ['Same old corpus; exploratory, not independent generalization evidence.',
            'Eight direction templates; 2.5-second same-class offline mixtures.',
            'Synthetic null controls; real simultaneous sources and game backgrounds remain unverified.']})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
