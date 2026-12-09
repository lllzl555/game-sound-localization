"""Offline attack-frame screening; selected peaks are not annotated gunshots.

Positive spectral flux uses both ears, with no phase/direction input. A local
maximum needs its following frame, so this is not a zero-lookahead live API.
Differences and peak suppression never cross capture/invalid-frame boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.signal import find_peaks


@dataclass(frozen=True)
class AttackSelection:
    indices: np.ndarray
    eligible_indices: np.ndarray
    flux: np.ndarray
    threshold: float


def select_attack_frames(spectra, segments, *, valid=None, hop_ms=20.,
                         minimum_gap_ms=60., relative_threshold=.05,
                         mad_multiplier=3., active_energy_relative=.01):
    """Select one flux maximum per refractory interval within each valid run.

    The frequency band is chosen by the caller before this function. Global
    relative energy/flux floors and a median+3-scaled-MAD threshold are fixed
    screening rules, not a learned gunshot detector or source-activity truth.
    """
    x, segment = np.asarray(spectra), np.asarray(segments)
    if (x.ndim != 3 or x.shape[-1] != 2 or x.shape[1] < 1 or
            segment.shape != (len(x),) or segment.dtype.kind not in 'iu' or
            np.any(segment[1:] < segment[:-1]) or not np.all(np.isfinite(x))):
        raise ValueError('起始帧筛选需要有限双声道频谱和递增的采集段编号')
    good = np.ones(len(x), bool) if valid is None else np.asarray(valid, dtype=bool)
    if good.shape != (len(x),):
        raise ValueError('有效帧掩码尺寸不符')
    parameters = (hop_ms, minimum_gap_ms, relative_threshold, mad_multiplier, active_energy_relative)
    if (not all(math.isfinite(v) for v in parameters) or hop_ms <= 0 or
            minimum_gap_ms < hop_ms or not 0 < relative_threshold <= 1 or
            mad_multiplier < 0 or not 0 < active_energy_relative <= 1):
        raise ValueError('起始帧筛选参数无效')
    magnitude = np.abs(x)
    energy = np.sum(magnitude ** 2, axis=(1, 2))
    flux = np.zeros(len(x))
    if len(x) > 1:
        contiguous = (segment[1:] == segment[:-1]) & good[1:] & good[:-1]
        flux[1:] = np.sum(np.maximum(magnitude[1:] - magnitude[:-1], 0) ** 2, axis=(1, 2)) * contiguous
    eligible = good & (energy >= max(float(energy.max(initial=0)) * active_energy_relative, 1e-30))
    eligible_indices = np.flatnonzero(eligible)
    maximum = float(flux.max(initial=0))
    if not maximum:
        return AttackSelection(np.empty(0, int), eligible_indices, flux, 0.)
    values = flux[good]
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    threshold = max(maximum * relative_threshold, median + mad_multiplier * 1.4826 * mad)
    distance = math.ceil(minimum_gap_ms / hop_ms)
    # Split on invalid frames as well as capture boundaries. Both end frames
    # of each run lack a two-sided comparison and cannot become peak events.
    starts = np.flatnonzero(good & np.r_[True, (segment[1:] != segment[:-1]) | ~good[:-1]]) if len(x) else []
    indices = []
    for start in starts:
        end = int(start) + 1
        while end < len(x) and good[end] and segment[end] == segment[start]:
            end += 1
        peaks, _ = find_peaks(flux[start:end], height=threshold, distance=distance)
        indices.extend(int(start + p) for p in peaks if eligible[start + p])
    return AttackSelection(np.asarray(indices, int), eligible_indices, flux, threshold)


def equal_count_uniform_indices(eligible_indices, count):
    """Deterministic frame-count control over the same eligible time axis."""
    eligible = np.asarray(eligible_indices)
    if (eligible.ndim != 1 or eligible.dtype.kind not in 'iu' or
            np.any(eligible[1:] <= eligible[:-1]) or np.any(eligible < 0) or
            type(count) is not int or not 0 <= count <= len(eligible)):
        raise ValueError('均匀帧控制需要有序唯一索引和有效数量')
    if not count:
        return np.empty(0, int)
    positions = np.rint(np.linspace(0, len(eligible) - 1, count)).astype(int)
    return eligible[positions]
