"""Offline two-source feasibility probe; no changes to the live localizer.

Known source count is supplied ONLY to peak selection/evaluation. This is a
fixed baseline, not a reproduction of MESSL or a source-count estimator.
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
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve, find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sound_localization.continuous import HorizontalHRTF
from tools.evaluate_direction_recordings import collect

RATE, NFFT, WINDOW, HOP = 48000, 2048, 1920, 960


def distance(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180)


def spectrum(audio):
    frames = np.lib.stride_tricks.sliding_window_view(audio, WINDOW, axis=0)[::HOP]
    return np.fft.rfft(frames * np.hanning(WINDOW), n=NFFT, axis=-1).transpose(0, 2, 1)


class Probe:
    def __init__(self, hrtf):
        self.angles = np.arange(-180, 180, 2.)
        self.mask = (hrtf.freqs >= 300) & (hrtf.freqs <= 10000)
        # Every second frequency bin limits research runtime.
        self.mask &= np.arange(len(hrtf.freqs)) % 2 == 0
        self.q = hrtf.steering(self.angles)[:, self.mask].astype(np.complex64)

    def predict(self, audio, count):
        started = time.perf_counter()
        y = spectrum(audio)[:, self.mask].astype(np.complex64)
        power = np.sum(np.abs(y) ** 2, axis=-1)
        energy = np.sum(power, axis=1)
        active = energy >= max(float(np.max(energy)) * .01, 1e-20)
        y, power = y[active], power[active]
        if not len(y):
            return {"angles": [], "peak_votes": [], "elapsed_s": time.perf_counter() - started}
        y /= np.sqrt(np.maximum(power[..., None], 1e-30))
        projection = np.abs(np.einsum('afc,tfc->atf', self.q.conj(), y, optimize=True)) ** 2
        best = projection.argmax(axis=0)
        residual = 1 - projection.max(axis=0)
        # Bound domination by the loudest bins; retain bins fitting one direction.
        weights = np.sqrt(power)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-30)
        weights *= (residual <= .15) & (power >= power.max() * 1e-5)
        histogram = np.bincount(best.ravel(), weights=weights.ravel(), minlength=len(self.angles))
        histogram = gaussian_filter1d(histogram, 3, mode='wrap')
        histogram /= max(float(histogram.sum()), 1e-30)
        # Circular local maxima, with fixed 24-degree exclusion.
        peaks = find_peaks(np.tile(histogram, 3))[0]
        peaks = [int(p - len(histogram)) for p in peaks if len(histogram) <= p < 2 * len(histogram)]
        chosen = []
        for p in sorted(peaks, key=lambda p: -histogram[p]):
            if all(distance(self.angles[p], self.angles[q]) >= 24 for q in chosen):
                chosen.append(p)
            if len(chosen) == count:
                break
        return {"angles": self.angles[chosen].tolist(), "peak_votes": histogram[chosen].tolist(),
                "elapsed_s": time.perf_counter() - started}


def match(result, truth):
    if len(result['angles']) != len(truth):
        return {"errors_deg": [], "both_within_15deg": False, "matched_mae_deg": None}
    cost = distance(np.asarray(truth)[:, None], np.asarray(result['angles'])[None])
    i, j = linear_sum_assignment(cost)
    errors = cost[i, j]
    lateral = lambda x: np.degrees(np.arcsin(np.sin(np.radians(x))))
    lateral_cost = np.abs(lateral(np.asarray(truth))[:, None] - lateral(np.asarray(result['angles']))[None])
    li, lj = linear_sum_assignment(lateral_cost)
    return {"errors_deg": errors.tolist(), "both_within_15deg": bool(np.all(errors <= 15)),
            "matched_mae_deg": float(errors.mean()),
            "lateral_errors_deg": lateral_cost[li, lj].tolist()}


def clip(sample):
    audio, rate = sf.read(sample['path'], dtype='float32', always_2d=True)
    assert rate == RATE and audio.shape[1] == 2 and np.all(np.isfinite(audio))
    length = int(RATE * 2.5)
    if len(audio) < length:
        raise ValueError(f"录音不足2.5秒：{sample['path']}")
    starts = np.arange(0, len(audio) - length + 1, RATE // 2)
    start = int(max(starts, key=lambda s: np.sum(audio[s:s + length] ** 2)))
    audio = audio[start:start + length].astype(float)
    rms = np.sqrt(np.mean(audio ** 2))
    if rms <= 1e-10:
        raise ValueError('静音录音')
    return audio / rms, {"session": sample['session'], "kind": sample['kind'],
                          "angle_deg": sample['angle_deg'], "start_s": start / RATE,
                          "sha256": hashlib.sha256(Path(sample['path']).read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    hrtf = HorizontalHRTF.from_sofa(ROOT / 'data/hrtf/mit_kemar_large_pinna.sofa', RATE, NFFT)
    probe = Probe(hrtf)
    samples, ignored = collect(ROOT / 'recordings')
    clips, manifest = {}, []
    rows = []

    def run(group, audio, truth, **extra):
        result = probe.predict(audio, len(truth))
        rows.append(dict(group=group, truth_deg=truth, **extra, **result, **match(result, truth)))

    for sample in samples:
        audio, info = clip(sample)
        clips[sample['kind'], sample['angle_deg']] = audio
        manifest.append(info)
        run('game_single', audio, [sample['angle_deg']], kind=sample['kind'])
    # Fixed pairs: wide, narrow, same side, front/back; same/different event class.
    pairs = [('gun', -45, 'walk', 45), ('walk', -45, 'walk', 45),
             ('gun', 0, 'walk', 45), ('jump', 45, 'walk', 90),
             ('gun', 0, 'walk', -180), ('gun', -135, 'jump', 45)]
    for ka, a, kb, b in pairs:
        for db, shift in itertools.product((0, -6, -12), (0., .37)):
            audio = clips[ka, a] + 10 ** (db / 20) * np.roll(clips[kb, b], round(shift * RATE), axis=0)
            run('game_offline_mix', audio, [a, b], kinds=[ka, kb], second_level_db=db,
                second_circular_shift_s=shift)
    rng = np.random.default_rng(20261206)
    for angle in range(-180, 180, 45):
        mono = rng.normal(size=int(RATE * 2.5))
        ir = np.fft.irfft(hrtf.transfer([angle])[0], n=NFFT, axis=0)
        stereo = np.stack([fftconvolve(mono, ir[:, ear])[:len(mono)] for ear in range(2)], axis=-1)
        run('synthetic_single', stereo, [angle])
    for mode in ('dense_noise', 'independent_bursts'):
        for a, b in ((-45, 45), (0, 30), (45, 90), (0, -180)):
            for db in (0, -6, -12):
                sources = []
                for angle in (a, b):
                    mono = rng.normal(size=int(RATE * 2.5))
                    if mode == 'independent_bursts':
                        gates = rng.random(25) < .35
                        mono *= np.repeat(gates, RATE // 10)
                    ir = np.fft.irfft(hrtf.transfer([angle])[0], n=NFFT, axis=0)
                    stereo = np.stack([fftconvolve(mono, ir[:, ear])[:len(mono)] for ear in range(2)], axis=-1)
                    stereo /= np.sqrt(np.mean(stereo ** 2))
                    sources.append(stereo)
                run('synthetic_' + mode, sources[0] + 10 ** (db / 20) * sources[1], [a, b], second_level_db=db)
    silence = probe.predict(np.zeros((RATE, 2)), 2)
    assert silence['angles'] == []
    assert match({'angles': [179, -40]}, [-179, -45])['errors_deg'] == [2., 5.]
    summary = {}
    for group in sorted({r['group'] for r in rows}):
        for level in ([None] if group.endswith('_single') else [0, -6, -12]):
            selected = [r for r in rows if r['group'] == group and r.get('second_level_db') == level]
            errors = [e for r in selected for e in r['errors_deg']]
            lateral_errors = [e for r in selected for e in r.get('lateral_errors_deg', [])]
            summary[f'{group}/{level}dB'] = {"cases": len(selected),
                "all_sources_within_15deg": sum(r['both_within_15deg'] for r in selected),
                "missing_peak_cases": sum(len(r['angles']) != len(r['truth_deg']) for r in selected),
                "matched_mae_deg": float(np.mean(errors)) if errors else None,
                "matched_p90_deg": float(np.percentile(errors, 90)) if errors else None,
                "lateral_mae_deg": float(np.mean(lateral_errors)) if lateral_errors else None,
                "all_lateral_within_15deg": sum(bool(r.get('lateral_errors_deg')) and max(r['lateral_errors_deg']) <= 15 for r in selected)}
    protocol = {"seed": 20261206, "known_source_count": True, "duration_s": 2.5,
                "window_ms": 40, "hop_ms": 20, "grid_deg": 2, "peak_exclusion_deg": 24,
                "residual_gate": .15, "spectral_source_shape_term_used": False,
                "lateral_gain_used": False, "hrtf": hrtf.metadata, "samples": manifest,
                "ignored": ignored, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "limitations": ['Offline mixtures are not real simultaneous game captures.',
                    '2.5-second pooled estimates do not establish instantaneous overlap recovery or tracking.',
                    'Synthetic rendering and inference share HRTF; this is a positive control.',
                    'No source count estimation, training, threshold tuning, or independent accuracy certification.',
                    'Game recordings were used in previous single-source development; nominal angles are approximate.',
                    'RMS levels describe whole excerpts, not event-wise SIR. Circular shifts add a wrap seam.']}
    for name, value in [('protocol', protocol), ('results', rows), ('summary', summary)]:
        (args.output / f'{name}.json').write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
