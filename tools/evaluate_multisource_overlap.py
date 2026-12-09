"""Frozen-parameter diagnostic on short, energy-selected overlap intervals.

This uses isolated component energies to select a favorable overlap interval,
so it is a conditional offline diagnostic, not blind onset/overlap detection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.multisource import localization_metrics
from tools.evaluate_direction_recordings import collect
from tools.study_multisource_feasibility import clip, spectrum, RATE
from tools.study_multisource_mixtures import calibrated, aggregate, save, KINDS

PAIRS = ((-45, 45), (0, 45), (45, 90), (0, -180), (-135, 45), (-90, 90))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((args.study / 'protocol.json').read_text(encoding='utf-8'))
    family = protocol['algorithm'].split('_exhaustive')[0]
    for path, digest in protocol['code_sha256'].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f'研究后代码已有变化，请先复跑研究：{path}')
    args.output.mkdir(parents=True, exist_ok=False)
    samples, _ = collect(ROOT / 'recordings')
    clips, spectra = {}, {}
    for sample in samples:
        audio, _ = clip(sample)
        clips[sample['kind'], sample['angle_deg']] = audio
        spectra[sample['kind'], sample['angle_deg']] = spectrum(audio)
    rows = []
    for kind in KINDS:
        audit = json.loads((args.study / f'{kind}_audit.json').read_text(encoding='utf-8'))
        estimator = calibrated(audit['training_kinds'], spectra, family)
        for a, b in PAIRS:
            x, y = clips[kind, a], clips[kind, b]
            y = np.pad(y, ((round(.137 * RATE), 0), (0, 0)))[:len(x)]
            sx, sy = spectrum(x), spectrum(y)
            ex, ey = (np.sum(np.abs(s) ** 2, axis=(1, 2)) for s in (sx, sy))
            for db in (0, -12):
                mixture = spectrum(x + 10 ** (db / 20) * y)
                second_energy = ey * 10 ** (db / 10)
                # Source activity is relative to each isolated component, and
                # requires its energy within 20 dB of the other to count as
                # acoustically present in the selected evaluation window.
                overlap = (ex >= ex.max() * .05) & (ey >= ey.max() * .05)
                ratio = ex / np.maximum(second_energy, 1e-30)
                overlap &= (ratio >= .01) & (ratio <= 100)
                for seconds in (.2, .5, 1.):
                    frames = max(1, round((seconds - .04) / .02) + 1)
                    counts = np.convolve(overlap.astype(float), np.ones(frames), mode='valid')
                    start = int(np.argmax(counts))
                    fraction = float(counts[start] / frames)
                    metadata = {'kind': kind, 'truth': [a, b], 'second_level_db': db,
                                'window_s': seconds, 'start_s': start * .02,
                                'estimated_overlap_fraction': fraction, 'eligible': fraction >= .5}
                    if not metadata['eligible']:
                        rows.append(metadata)
                        continue
                    begin = time.perf_counter()
                    observation = estimator.observe(mixture[start:start + frames])
                    fits = estimator.fit_candidates(observation, audit['selected_epsilon'])
                    result = estimator.select(fits, audit['selected_penalty'])
                    rows.append(dict(**metadata, **result, **localization_metrics(result['angles'], [a, b]),
                                     computation_s=time.perf_counter() - begin))
        print(f'completed {kind}', flush=True)
    summary = {}
    for seconds in (.2, .5, 1.):
        for db in (0, -12):
            group = [r for r in rows if r['window_s'] == seconds and r['second_level_db'] == db]
            eligible = [r for r in group if r['eligible']]
            summary[f'{seconds}s/{db}dB'] = {'candidate_cases': len(group), 'eligible_cases': len(eligible),
                **aggregate(eligible), 'computation_p95_s': float(np.percentile([r['computation_s'] for r in eligible], 95)) if eligible else None}
    save(args.output / 'results.json', rows)
    save(args.output / 'summary.json', summary)
    save(args.output / 'protocol.json', {'study': str(args.study.resolve()), 'family': family,
        'frozen_parameters': True, 'selection': 'maximize isolated-component energy-rule overlap; require at least half the frames to pass',
        'limitations': ['Oracle component activity, not blind overlap detection.',
            'Energy thresholds do not replace manually labeled event truth.', 'Best-overlap interval selection is favorable.',
            'Compute timing excludes acquisition/window wait and is not end-to-end latency.'],
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
