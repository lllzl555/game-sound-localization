"""Public-HRTF covariance screening on mixtures of old fixed-angle game clips.

Separate recordings simulate three headings; this is neither a real turn nor
a real two-source recording. No game clip trains either public-HRTF model.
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
from tools.study_pose_hrtf import HorizontalHRTF, PoseHRTFLocalizer, localization_metrics, aggregate, save
from tools.evaluate_direction_recordings import collect
from tools.study_multisource_feasibility import clip, spectrum, RATE
from tools.study_multisource_mixtures import KINDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    code = args.output / 'code'
    code.mkdir()
    hashes = {}
    for path in [Path(__file__)] + [ROOT / p for p in
            ['sound_localization/pose_covariance.py', 'sound_localization/pose_hrtf.py',
             'sound_localization/continuous.py', 'sound_localization/multisource.py',
             'tools/study_pose_hrtf.py', 'tools/study_multisource_feasibility.py',
             'tools/evaluate_direction_recordings.py', 'tools/study_multisource_mixtures.py']]:
        data = path.read_bytes()
        (code / path.name).write_bytes(data)
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    samples, ignored = collect(ROOT / 'recordings')
    clips, manifest = {}, []
    for sample in samples:
        audio, info = clip(sample)
        clips[sample['kind'], sample['angle_deg']] = audio
        manifest.append(info)
    hrtf = HorizontalHRTF.from_sofa(ROOT / 'data/hrtf/mit_kemar_large_pinna.sofa')
    models = {'dominant_tf_mixture': PoseHRTFLocalizer(hrtf), 'covariance_sum': PoseCovarianceLocalizer(hrtf)}
    worlds = [[0], [-45, 45], [0, 45], [-180, 0]]
    save(args.output / 'protocol.json', dict(world_sets=worlds, levels_db=[0, -12], yaws_deg=[0, 45, 90],
        source_count_given=False, penalty_per_source=.08, tf_points=3500,
        source_delay_s=.137, nominal_audio_duration_s=2.4, samples=manifest, ignored=ignored,
        no_game_training=True, hrtf=hrtf.metadata, code_sha256=hashes,
        limitations=['Old separately recorded directions, per-clip RMS normalization, synthetic turns/mixing.',
            'Source identity and gain preserved across headings, but source waveforms/event timing differ.',
            'Whole-interval source sets, not guaranteed concurrent activity.',
            'Small predefined diagnostic subset, previously used audio; not independent real validation.']))
    rows = []
    for kind, angles in itertools.product(KINDS, worlds):
        for db in ([0] if len(angles) == 1 else [0, -12]):
            parts, poses = [], []
            for part, yaw in enumerate([0, 45, 90]):
                local = [(a - yaw + 180) % 360 - 180 for a in angles]
                audio = clips[kind, local[0]].copy()
                if len(local) == 2:
                    second = np.pad(clips[kind, local[1]], ((round(.137 * RATE), 0), (0, 0)))[:len(audio)]
                    audio += 10 ** (db / 20) * second
                interval = spectrum(audio)[part * 40:part * 40 + 39]
                parts.append(interval)
                poses.extend([yaw] * len(interval))
            x = np.concatenate(parts)
            for name, model in models.items():
                begin = time.perf_counter()
                result = model.predict(model.prepare(x, poses, sample_rate=RATE))
                rows.append(dict(kind=kind, truth=angles, level_db=db, model=name,
                    **result, **localization_metrics(result['angles'], angles),
                    computation_s=time.perf_counter() - begin))
            print(f'completed {kind}/{angles}/{db}', flush=True)
            save(args.output / 'results_partial.json', rows)
    summary = {}
    for name, count in itertools.product(models, [1, 2]):
        for db in ([0] if count == 1 else [0, -12]):
            subset = [r for r in rows if r['model'] == name and r['true_count'] == count and r['level_db'] == db]
            summary[f'{name}/{count}sources/{db}dB'] = aggregate(subset)
    save(args.output / 'results.json', rows)
    save(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
