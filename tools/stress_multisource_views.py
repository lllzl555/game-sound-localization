"""Known-yaw stress controls including head-locked non-positional audio.

World-source counts exclude UI-like audio fixed to the listener. These are
synthetic distractors, not recordings or annotations of actual game UI.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.multisource import localization_metrics
from sound_localization.multisource_joint import joint_spatial_observation
from tools.evaluate_direction_recordings import collect
from tools.study_multisource_feasibility import clip, spectrum, RATE
from tools.study_multisource_mixtures import ANGLES, KINDS, calibrated, aggregate, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    samples, _ = collect(ROOT / 'recordings')
    clips, spectra = {}, {}
    for sample in samples:
        audio, _ = clip(sample)
        clips[sample['kind'], sample['angle_deg']] = audio
        spectra[sample['kind'], sample['angle_deg']] = spectrum(audio)
    rows = []
    scenes = [('silence', [], 'silence'), ('diffuse_noise', [], 'diffuse'),
              ('head_locked_mono', [], 'mono'), ('head_locked_panned', [], 'panned'),
              ('one_world_plus_head_locked', [0], 'mono'),
              ('two_world_plus_head_locked', [-45, 45], 'mono')]
    for k, kind in enumerate(KINDS):
        audit = json.loads((ROOT / 'analysis/20261207_spatial_mixtures_balanced' / f'{kind}_audit.json').read_text(encoding='utf-8'))
        model = calibrated(audit['training_kinds'], spectra, 'spatial')
        for scene, world, nuisance in scenes:
            rng = np.random.default_rng(20261208 + k)
            observations = []
            for part, yaw in enumerate((0, 45, 90)):
                n = round(.8 * RATE)
                if nuisance == 'silence':
                    audio = np.zeros((n, 2))
                elif nuisance == 'diffuse':
                    audio = rng.normal(size=(n, 2))
                else:
                    mono = rng.normal(size=n)
                    audio = mono[:, None] * np.array([1., 1.] if nuisance == 'mono' else [1., .3])[None]
                for angle in world:
                    local = (angle - yaw + 180) % 360 - 180
                    audio = audio + clips[kind, local][part * n:(part + 1) * n]
                observations.append(model.observe(spectrum(audio)))
            joint = joint_spatial_observation(ANGLES, observations, [0, 45, 90])
            result = model.select(model.fit_candidates(joint, audit['selected_epsilon']), audit['selected_penalty'])
            rows.append(dict(kind=kind, scene=scene, expected_world_directions=world, **result,
                **localization_metrics(result['angles'], world)))
    summary = {scene: aggregate([r for r in rows if r['scene'] == scene]) for scene, _, _ in scenes}
    save(args.output / 'results.json', rows)
    save(args.output / 'summary.json', summary)
    save(args.output / 'protocol.json', {'date': '2026-12-07', 'algorithm': 'spatial_joint_known_yaw_stress',
        'frozen_parameters': True, 'yaws_deg': [0, 45, 90], 'total_audio_s': 2.4,
        'null_meaning': 'No stable world-frame directional source; synthetic head-locked audio is a nuisance.',
        'limitations': ['Synthetic UI/noise, not actual game UI.', 'World scenes assembled from separate fixed-angle recordings.',
            'No continuous yaw, movement, or actual game multi-source validation.'],
        'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__), ROOT / 'sound_localization/multisource_joint.py')}})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
