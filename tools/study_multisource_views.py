"""Cached-score diagnostic for synthetic known-yaw multi-view observation.

Uses distinct fixed-angle recordings as if one fixed world source set were
heard at yaw 0/45/90. This is not a recorded turn, temporal tracking, or a
matched-duration comparison: three 2.5s recordings supply extra observations.
Only equal-level pairs are used because sorted pair caches assign attenuation
to the second local direction, which would swap source identity across turns.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.multisource import localization_metrics
from sound_localization.multisource_views import pool_view_candidates
from tools.study_multisource_mixtures import ANGLES, KINDS, aggregate, save


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-study', type=Path, default=Path('analysis/20261207_spatial_spectral_fusion'))
    parser.add_argument('--baseline-root', type=Path, default=Path('analysis'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    protocol = read(args.cache_study / 'protocol.json')
    if protocol['quick']:
        raise ValueError('需要完整候选缓存')
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for kind in KINDS:
        cache_path = args.cache_study / f'candidate_cache_outer_{kind}.json'
        cache = {r['case']['id']: r for r in read(cache_path)}
        for family in ('spatial', 'spectral'):
            baseline_name = '20261207_spatial_mixtures_balanced' if family == 'spatial' else '20261207_spectral_covariance_balanced'
            audit = read(args.baseline_root / baseline_name / f'{kind}_audit.json')
            epsilon, penalty = audit['selected_epsilon'], audit['selected_penalty']
            baseline = {r['id']: r for r in read(args.baseline_root / baseline_name / f'{kind}_results.json') if r['method'] == 'game_dictionary'}
            for count in (1, 2):
                for world in itertools.combinations(ANGLES, count):
                    for yaws in ((0,), (0, 45, 90)):
                        views = []
                        for yaw in yaws:
                            local = sorted((a - yaw + 180) % 360 - 180 for a in world)
                            identifier = (f'{kind}/single/{local[0]:g}' if count == 1 else
                                          f'{kind}/pair/{local[0]:g}/{local[1]:g}/0')
                            entry = cache[identifier]
                            views.append(entry['spectral'] if family == 'spectral' else entry['spatial'][str(epsilon)])
                        candidates = pool_view_candidates(ANGLES, views, yaws)
                        best = max(candidates, key=lambda c: c['log_likelihood'] - penalty * len(c['indices']))
                        predicted = ANGLES[best['indices']].tolist()
                        if len(yaws) == 1:
                            identifier = f'{kind}/single/{world[0]:g}' if count == 1 else f'{kind}/pair/{world[0]:g}/{world[1]:g}/0'
                            assert predicted == baseline[identifier]['angles']
                        rows.append(dict(kind=kind, family=family, view_count=len(yaws), yaw_deg=yaws,
                            truth=list(world), angles=predicted, **localization_metrics(predicted, world)))
    summary = {}
    for family, count, sources in itertools.product(('spatial', 'spectral'), (1, 3), (1, 2)):
        selected = [r for r in rows if r['family'] == family and r['view_count'] == count and r['true_count'] == sources]
        summary[f'{family}/{count}views/{sources}sources'] = aggregate(selected)
    save(args.output / 'results.json', rows)
    save(args.output / 'summary.json', summary)
    save(args.output / 'protocol.json', {'date': '2026-12-07', 'algorithm': 'finite_set_evidence_pooling_under_known_yaw',
        'cache_study': str(args.cache_study.resolve()), 'frozen_parameters': True, 'new_parameter_tuning': False,
        'yaws_deg': [0, 45, 90], 'equal_level_only': True,
        'input_cache_sha256': {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in args.cache_study.glob('candidate_cache_outer_*.json')},
        'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__), ROOT / 'sound_localization/multisource_views.py')},
        'limitations': ['Synthetic views formed from separate stationary recordings, not an actual head/camera turn.',
            'Three views use 7.5s vs a 2.5s baseline and different recorded waveforms; motion and extra-data gains are confounded.',
            'Independent viewwise RMS normalization, approximate angle notes, and eight-direction grid.',
            'No weak-source test, moving-source tracking, latency validation, or pose-clock alignment.']})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
