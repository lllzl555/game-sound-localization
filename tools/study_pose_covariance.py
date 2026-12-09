"""Frozen-parameter comparison of dominant-TF mixtures and covariance sums.

Direct STFT construction only. Dense, sparse, coherent and spectral-mismatch
conditions are kept separate; none is independent real-game validation.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.pose_covariance import PoseCovarianceLocalizer
from tools.study_pose_hrtf import HorizontalHRTF, PoseHRTFLocalizer, render, yaw_at, localization_metrics, aggregate, save


def spectral_mismatch(hrtf, angles, yaws, db, seed):
    # Independent Gaussian sources, but complementary non-proportional spectra.
    spectra = np.zeros((len(yaws), len(hrtf.freqs), 2), complex)
    for i, a in enumerate(angles):
        contribution = render(hrtf, [a], yaws, 'dense', 0, seed + i * 1201)
        f = hrtf.freqs / 1800
        envelope = 1 / (1 + f * f) if i == 0 else .1 + f * f / (1 + f * f)
        spectra += contribution * np.sqrt(envelope)[None, :, None] * 10 ** ((db if i else 0) / 20)
    return spectra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    hashes = {}
    for name in ['tools/study_pose_covariance.py', 'tools/study_pose_hrtf.py',
                 'sound_localization/pose_covariance.py', 'sound_localization/pose_hrtf.py',
                 'sound_localization/continuous.py', 'sound_localization/multisource.py',
                 'tools/study_multisource_mixtures.py']:
        path = ROOT / name
        data = path.read_bytes()
        (code / path.name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    files = ['mit_kemar_large_pinna.sofa'] if args.quick else ['mit_kemar_large_pinna.sofa', 'mit_kemar_normal_pinna.sofa']
    hrirs = {f: HorizontalHRTF.from_sofa(ROOT / 'data/hrtf' / f) for f in files}
    models = {'dominant_tf_mixture': PoseHRTFLocalizer(hrirs[files[0]], max_points=3500),
              'covariance_sum': PoseCovarianceLocalizer(hrirs[files[0]], max_points=3500)}
    times = np.arange(80) * .02 + .02
    yaws = yaw_at(times)
    sets = [[17.3], [-37.4, 52.6], [17.3, 36.1], [-153.8, 126.4]]
    records = []
    # These settings are fixed before the comparison, including the source
    # penalty used by the earlier mixture study; no fit on reported labels.
    save(args.output / 'protocol.json', dict(source_count_given=False, quick=args.quick,
        settings={'penalty_per_source': .08, 'max_tf_points': 3500, 'covariance_grid_deg': 15,
                  'covariance_starts_per_count': 3, 'covariance_sample_weighting': 'equal'},
        seed=2026120711, yaws_deg=yaws.tolist(), angle_sets=sets, code_sha256=hashes,
        renderers={k: v.metadata for k, v in hrirs.items()},
        reference='https://doi.org/10.1186/1687-6180-2013-149',
        limitations=['Restricted constant relative source power, not a full local Gaussian/NMF implementation.',
            'TF construction, shared synthetic transfer assumptions, no real game/waveform convolution.',
            'Only two related public HRTFs; coherent condition violates independence.',
            'The comparison uses new fixed seed but previously studied angle sets; it is not an independent benchmark.']))
    modes = ['dense'] if args.quick else ['tf_sparse', 'dense', 'correlated', 'spectral_mismatch']
    for renderer, mode, angles in itertools.product(files, modes, sets):
        for db in ([0] if len(angles) == 1 else [0, -12]):
            hrtf = hrirs[renderer]
            x = (spectral_mismatch(hrtf, angles, yaws, db, 2026120711) if mode == 'spectral_mismatch'
                 else render(hrtf, angles, yaws, mode, db, 2026120711))
            for name, model in models.items():
                begin = time.perf_counter()
                obs = model.prepare(x, yaws, sample_rate=48000)
                result = model.predict(obs)
                records.append(dict(renderer=renderer, mode=mode, truth=angles, level_db=db,
                    model=name, **result, **localization_metrics(result['angles'], angles),
                    computation_s=time.perf_counter() - begin))
            print(f'completed {renderer}/{mode}/{angles}/{db}', flush=True)
            save(args.output / 'results_partial.json', records)
    rng = np.random.default_rng(42)
    shape = (80, len(hrirs[files[0]].freqs), 2)
    for label, x in [('silence', np.zeros(shape, complex)),
                     ('independent_noise', rng.normal(size=shape) + 1j * rng.normal(size=shape))]:
        for name, model in models.items():
            result = model.predict(model.prepare(x, yaws, sample_rate=48000))
            records.append(dict(renderer=files[0], mode=label, truth=[], level_db=None, model=name,
                **result, **localization_metrics(result['angles'], [])))
    summary = {}
    for renderer, mode, name in itertools.product(files, modes + ['silence', 'independent_noise'], models):
        rows = [r for r in records if r['renderer'] == renderer and r['mode'] == mode and r['model'] == name]
        if rows:
            summary[f'{renderer}/{mode}/{name}'] = aggregate(rows)
    save(args.output / 'results.json', records)
    save(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
