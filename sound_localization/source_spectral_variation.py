"""One calibration-only spectral variation mode with nonnegative endpoints.

This is weighted PCA with positivity-limited endpoints, not an NMF/MNMF or
waveform-separation implementation. The mean is exactly in the endpoint cone.
"""
from __future__ import annotations

import numpy as np


def spectral_endpoints(power, frequency_scale, *, tail_quantile=.1, positivity_fraction=.99):
    """Power is [calibration frame, selected frequency]; returns two unit spectra.

    Frames' total powers weight the PCA, so its center is the original pooled
    calibration spectrum. Quantile extents are clipped before a bin can become
    negative. A degenerate mode returns duplicate means, adding no new shape.
    """
    p, scale = np.asarray(power, float), np.asarray(frequency_scale, float)
    if (p.ndim != 2 or min(p.shape, default=0) < 1 or scale.shape != (p.shape[1],) or
            not np.all(np.isfinite(p)) or not np.all(np.isfinite(scale)) or
            np.any(p < 0) or np.any(scale <= 0) or
            not 0 < tail_quantile < .5 or not 0 < positivity_fraction < 1):
        raise ValueError('标定频谱功率、频率尺度或端点参数无效')
    energy = p.sum(axis=-1)
    p, energy = p[energy > 0], energy[energy > 0]
    if not len(p):
        raise ValueError('标定频谱没有正能量')
    shapes = p / energy[:, None]
    weights = energy / energy.sum()
    mean = weights @ shapes
    deviations = (shapes - mean) / scale
    _, singular, vh = np.linalg.svd(deviations * np.sqrt(weights[:, None]), full_matrices=False)
    variation = float(np.sum(singular ** 2))
    cumulative = np.cumsum(singular ** 2) / variation if variation > 0 else np.zeros(len(singular))
    dimensions = dict(learning_samples=len(p),
        principal_components_for_90pct=int(np.searchsorted(cumulative, .9) + 1) if variation > 1e-24 else 0)
    if variation <= 1e-24:
        return np.stack([mean, mean]), np.array([.5, .5]), dict(
            **dimensions, degenerate=True, explained_weighted_variation=0., positive_extent=0., negative_extent=0.)
    vector = vh[0]
    if vector[np.argmax(np.abs(vector))] < 0:
        vector = -vector
    direction = vector * scale
    direction -= mean * direction.sum()  # preserve unit total power
    scores = deviations @ vector
    positive = max(0., float(np.quantile(scores, 1 - tail_quantile)))
    negative = max(0., -float(np.quantile(scores, tail_quantile)))
    if np.any(direction < 0):
        positive = min(positive, positivity_fraction * float(np.min(mean[direction < 0] / -direction[direction < 0])))
    if np.any(direction > 0):
        negative = min(negative, positivity_fraction * float(np.min(mean[direction > 0] / direction[direction > 0])))
    if positive + negative <= 1e-30:
        return np.stack([mean, mean]), np.array([.5, .5]), dict(
            **dimensions, degenerate=True, explained_weighted_variation=float(singular[0] ** 2 / variation),
            positive_extent=0., negative_extent=0.)
    endpoints = np.stack([mean + positive * direction, mean - negative * direction])
    center = np.array([negative, positive]) / (positive + negative)
    return endpoints, center, dict(**dimensions, degenerate=False,
        explained_weighted_variation=float(singular[0] ** 2 / variation),
        positive_extent=positive, negative_extent=negative,
        whitened_mode_singular_value=float(singular[0]))
