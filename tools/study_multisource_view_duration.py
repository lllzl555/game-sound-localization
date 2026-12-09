"""Equal-audio-duration diagnostic for known-yaw evidence pooling.

Each condition uses three 0.8s intervals. Synthetic turns use separate
fixed-direction recordings; this still does not reproduce an actual turn.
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
from sound_localization.multisource_joint import joint_spatial_observation
from tools.evaluate_direction_recordings import collect
from tools.study_multisource_feasibility import clip, spectrum, RATE
from tools.study_multisource_mixtures import ANGLES, KINDS, calibrated, aggregate, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--study', type=Path)
    parser.add_argument('--family', choices=('spectral', 'spatial_joint'), default='spectral')
    parser.add_argument('--levels', type=float, nargs='+', default=[0], help='Second-source RMS levels, e.g. 0 -6 -12')
    args = parser.parse_args()
    if not args.levels or not all(np.isfinite(v) and -30 <= v <= 0 for v in args.levels):
        raise ValueError('第二路音量须在-30至0 dB之间')
    ordered_sources = any(v != 0 for v in args.levels)
    if args.study is None:
        args.study = Path('analysis/20261207_spatial_mixtures_balanced' if args.family == 'spatial_joint' else 'analysis/20261207_spectral_covariance_balanced')
    protocol = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    for path, digest in protocol['code_sha256'].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f'基线模型研究后代码已有变化：{path}')
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    hashes = {}
    for p in (Path(__file__), ROOT / 'sound_localization/multisource_views.py', ROOT / 'sound_localization/multisource_joint.py'):
        contents = p.read_bytes()
        (code / p.name).write_bytes(contents)
        hashes[str(p.relative_to(ROOT))] = hashlib.sha256(contents).hexdigest()
    samples, ignored = collect(ROOT / 'recordings')
    clips, spectra, manifest = {}, {}, []
    for sample in samples:
        audio, info = clip(sample)
        clips[sample['kind'], sample['angle_deg']] = audio
        spectra[sample['kind'], sample['angle_deg']] = spectrum(audio)
        manifest.append(info)
    rows = []
    for kind in KINDS:
        audit = json.loads((args.study / f'{kind}_audit.json').read_text(encoding='utf-8'))
        model = calibrated(audit['training_kinds'], spectra, 'spatial' if args.family == 'spatial_joint' else 'spectral')
        cache = {}
        for count in (1, 2):
            local_sets = itertools.permutations(ANGLES, count) if count == 2 and ordered_sources else itertools.combinations(ANGLES, count)
            for local in local_sets:
                for db in (args.levels if count == 2 else [None]):
                    audio = clips[kind, local[0]].copy()
                    if count == 2:
                        y = clips[kind, local[1]]
                        audio += 10 ** (db / 20) * np.pad(y, ((round(.137 * RATE), 0), (0, 0)))[:len(audio)]
                    spec = spectrum(audio)
                    for part in range(3):
                        interval = spec[part * 40:part * 40 + 39]
                        obs = model.observe(interval)
                        cache[tuple(local), part, db] = obs if args.family == 'spatial_joint' else model.fit_candidates(obs, audit['selected_epsilon'])
        for count in (1, 2):
            for world in itertools.combinations(ANGLES, count):
                for condition, actual_yaws, decoder_yaws in (
                    ('static_same_heading', (0, 0, 0), (0, 0, 0)),
                    ('rotating_known_yaw', (0, 45, 90), (0, 45, 90)),
                    ('rotating_uncompensated', (0, 45, 90), (0, 0, 0))):
                    for db in (args.levels if count == 2 else [None]):
                        views = []
                        for part, yaw in enumerate(actual_yaws):
                            local = tuple((a - yaw + 180) % 360 - 180 for a in world)
                            if not ordered_sources:
                                local = tuple(sorted(local))
                            views.append(cache[local, part, db])
                        if args.family == 'spatial_joint':
                            joint = joint_spatial_observation(ANGLES, views, decoder_yaws)
                            candidates = model.fit_candidates(joint, audit['selected_epsilon'])
                        else:
                            candidates = pool_view_candidates(ANGLES, views, decoder_yaws)
                        result = model.select(candidates, audit['selected_penalty'])
                        rows.append(dict(kind=kind, condition=condition, truth=list(world), second_level_db=db,
                            angles=result['angles'], **localization_metrics(result['angles'], world)))
        print(f'completed {kind}', flush=True)
    summary = {}
    for condition, count in itertools.product(('static_same_heading', 'rotating_known_yaw', 'rotating_uncompensated'), (1, 2)):
        for db in (args.levels if count == 2 else [None]):
            subset = [r for r in rows if r['condition'] == condition and r['true_count'] == count and r['second_level_db'] == db]
            key = f'{condition}/{count}sources' + (f'/{db:g}dB' if count == 2 and ordered_sources else '')
            summary[key] = aggregate(subset)
    save(args.output / 'results.json', rows)
    save(args.output / 'summary.json', summary)
    save(args.output / 'protocol.json', {'date': '2026-12-07', 'algorithm': args.family + '_known_yaw_equal_duration',
        'window_s': .8, 'views': 3, 'total_audio_s': 2.4, 'source_count_given': False, 'equal_level_only': not ordered_sources,
        'second_source_levels_db': args.levels, 'source_identity_preserved_across_views': ordered_sources,
        'parameters_frozen_from': str(args.study.resolve()), 'samples': manifest, 'ignored': ignored,
        'code_sha256': hashes,
        'limitations': ['Synthetic turns assembled from different fixed-angle recordings; not a true turn or trajectory.',
            'Equal duration reduces one confound but source waveforms, event timing and rendering remain different.',
            'Known yaw exact on the eight-direction grid; no pose-estimation error or timing drift.',
            'Clip-level source set; source activity is not guaranteed in every 0.8s interval.',
            'Only old same-class mixtures; no real multi-source or real-turn validation.']})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
