"""Arbitrary-yaw and continuous-angle STFT controls, not game validation.

Matched rendering/inference is an algebraic positive control. A second HRTF,
dense overlap and correlated sources test mismatch/model assumptions.
"""
from __future__ import annotations

import argparse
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
from sound_localization.multisource import localization_metrics
from sound_localization.pose_hrtf import PoseHRTFLocalizer
from tools.study_multisource_mixtures import aggregate, save


def yaw_at(seconds):
    u = np.asarray(seconds) / 1.6
    return -13.7 + 35 * (u + .12 * np.sin(2 * np.pi * u))


def render(hrtf, angles, yaws, mode, db, seed):
    rng = np.random.default_rng(seed)
    frames, bins = len(yaws), len(hrtf.freqs)
    x = np.zeros((frames, bins, 2), complex)
    common = rng.normal(size=(frames, bins)) + 1j * rng.normal(size=(frames, bins))
    for i, angle in enumerate(angles):
        source = common.copy() if mode == 'correlated' else rng.normal(size=(frames, bins)) + 1j * rng.normal(size=(frames, bins))
        source *= 1 / np.maximum(hrtf.freqs[None] / 600, 1) ** .25
        if mode == 'tf_sparse':
            owner = (np.arange(bins)[None] // 4 + np.arange(frames)[:, None]) % len(angles)
            source[owner != i] = 0
        transfer = hrtf.transfer_samples(angle - yaws[:, None], np.arange(bins)[None])
        x += 10 ** ((db if i else 0) / 20) * source[..., None] * transfer
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    hashes = {}
    for p in (Path(__file__), ROOT / 'sound_localization/pose_hrtf.py', ROOT / 'sound_localization/continuous.py', ROOT / 'sound_localization/multisource.py'):
        data = p.read_bytes()
        (code / p.name).write_bytes(data)
        hashes[str(p.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    files = ['mit_kemar_large_pinna.sofa'] if args.quick else ['mit_kemar_large_pinna.sofa', 'mit_kemar_normal_pinna.sofa']
    models = {name: HorizontalHRTF.from_sofa(ROOT / 'data/hrtf' / name) for name in files}
    infer = models[files[0]]
    localizer = PoseHRTFLocalizer(infer)
    times = np.arange(80) * .02 + .02
    yaws = yaw_at(times)
    sets = [[17.3], [-37.4, 52.6]] if args.quick else [[17.3], [-37.4, 52.6], [17.3, 36.1], [-153.8, 126.4]]
    modes = ['tf_sparse'] if args.quick else ['tf_sparse', 'dense', 'correlated']
    records = []
    seed = 2026120701
    for name, hrtf in models.items():
        for mode, angles in itertools.product(modes, sets):
            for db in ([0] if len(angles) == 1 or args.quick else [0, -12]):
                spectra = render(hrtf, angles, yaws, mode, db, seed)
                seed += 1
                conditions = [('correct_coarse', yaws, False), ('correct_continuous', yaws, True)]
                if not args.quick:
                    conditions += [('ignore_yaw', np.zeros_like(yaws), True), ('pose_offset_100ms', yaw_at(times + .1), True)]
                for condition, supplied_yaw, refine in conditions:
                    begin = time.perf_counter()
                    obs = localizer.prepare(spectra, supplied_yaw, sample_rate=48000)
                    result = localizer.predict(obs, refine=refine)
                    records.append(dict(renderer=name, mode=mode, truth=angles, level_db=db,
                        condition=condition, **result, **localization_metrics(result['angles'], angles),
                        computation_s=time.perf_counter() - begin))
                print(f'completed {name}/{mode}/{angles}/{db}dB', flush=True)
                save(args.output / 'results_partial.json', records)
    rng = np.random.default_rng(42)
    for label, x in [('silence', np.zeros((80, len(infer.freqs), 2), complex)),
                     ('independent_noise', rng.normal(size=(80, len(infer.freqs), 2)) + 1j * rng.normal(size=(80, len(infer.freqs), 2)))]:
        obs = localizer.prepare(x, yaws, sample_rate=48000)
        result = localizer.predict(obs)
        records.append(dict(renderer=files[0], mode=label, truth=[], level_db=None, condition='correct_continuous',
            **result, **localization_metrics(result['angles'], [])))
    summary = {}
    for renderer, mode, condition in itertools.product(files, modes + ['silence', 'independent_noise'], ['correct_coarse', 'correct_continuous', 'ignore_yaw', 'pose_offset_100ms']):
        subset = [r for r in records if r['renderer'] == renderer and r['mode'] == mode and r['condition'] == condition]
        if subset:
            summary[f'{renderer}/{mode}/{condition}'] = aggregate(subset)
    save(args.output / 'results.json', records)
    save(args.output / 'summary.json', summary)
    save(args.output / 'protocol.json', {'date': '2026-12-07', 'algorithm': 'paired_HRTF_arbitrary_yaw_continuous_world_set_search',
        'quick': args.quick, 'source_count_given': False, 'angle_sets_deg': sets, 'epsilon': .02, 'source_penalty': .08,
        'coarse_step_deg': 30, 'continuous_candidate_scan_step_deg': 2, 'candidate_pool_limit': 12,
        'candidate_pool_separation_deg': 6, 'continuous_local_bounds_deg': 4,
        'point_sampling': 'fixed_seed_0_uniform_without_replacement',
        'continuous_starts_per_count': 2, 'tf_point_limit': 3500,
        'sampling_rate': 48000, 'nfft': 2048, 'frame_hop_s': .02,
        'yaw_deg': yaws.tolist(), 'yaw_formula': '-13.7 + 35*(t/1.6 + 0.12*sin(2*pi*t/1.6))',
        'inference_hrtf': infer.metadata, 'renderers': {name: h.metadata for name, h in models.items()},
        'code_sha256': hashes,
        'limitations': ['Direct TF construction, not time-domain convolution, audio acquisition, or a real game turn.',
            'Matched HRTF controls share the forward/inverse model; mismatch is only a second public HRTF.',
            'TF-sparse sources coexist in each frame but occupy disjoint bins by construction.',
            'Dense/correlated conditions violate the single-source-dominant TF approximation.',
            'No listener-fixed nuisance model, moving sources, recorded poses, or end-to-end latency validation.',
            'Offset sweep is synthetic; zero timing offset has not been calibrated in the actual game.']})
    print(json.dumps({'summary_path': str((args.output / 'summary.json').resolve()), 'groups': len(summary)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
