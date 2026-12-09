"""Experimental fixed-spatial cACG mixture selection, independent of live UI.

Each time-frequency observation has an unknown common complex source value.
Unit normalization removes that value. A directional cACG component models its
spatial vector; a uniform component absorbs points not explained by a source.
We compare 0/1/2-direction models with a per-source likelihood penalty. This is
an engineering baseline, not a DP-RTF/MESSL paper reproduction.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class SpatialObservation:
    projection: np.ndarray  # direction, retained TF point; squared unit overlap
    weights: np.ndarray
    active_frames: int


class SpatialMixture:
    def __init__(self, angles_deg, steering, frequency_weights, *, max_points=3500):
        angles = np.asarray(angles_deg, dtype=float)
        q = np.asarray(steering, dtype=np.complex128)
        weights = np.asarray(frequency_weights, dtype=float)
        if (angles.ndim != 1 or len(angles) < 2 or q.ndim != 3 or
                q.shape[0] != len(angles) or q.shape[-1] != 2 or weights.shape != (q.shape[1],)):
            raise ValueError('方向、空间向量或频率权重尺寸不一致')
        if (not all(np.all(np.isfinite(a)) for a in (angles, q, weights)) or
                np.any(weights < 0) or not np.any(weights > 0) or max_points < 20):
            raise ValueError('模型参数必须有限，权重非负且存在有效频点')
        if len(np.unique((angles + 180) % 360)) != len(angles):
            raise ValueError('方向重复')
        self.angles = (angles + 180) % 360 - 180
        self.mask = weights > 0
        q = q[:, self.mask]
        norms = np.linalg.norm(q, axis=-1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError('空间向量不可为零')
        self.q = q / norms
        self.frequency_weights = weights[self.mask]
        self.max_points = max_points

    def observe(self, spectra, *, silence_power=1e-12):
        x = np.asarray(spectra)
        if x.ndim != 3 or x.shape[1:] != (len(self.mask), 2) or not np.all(np.isfinite(x)):
            raise ValueError('频谱必须是有限的[时间,频率,双声道]数组')
        y = x[:, self.mask].astype(np.complex128, copy=True)
        power = np.sum(np.abs(y) ** 2, axis=-1)
        frame_energy = np.sum(power, axis=1)
        if not len(frame_energy) or float(frame_energy.max()) <= silence_power:
            return SpatialObservation(np.empty((len(self.angles), 0)), np.empty(0), 0)
        active = frame_energy >= max(float(frame_energy.max()) * .01, silence_power)
        y, power = y[active], power[active]
        y /= np.sqrt(np.maximum(power[..., None], 1e-30))
        projection = np.clip(np.abs(np.einsum('afc,tfc->atf', self.q.conj(), y, optimize=True)) ** 2, 0, 1)
        weights = np.sqrt(power) * self.frequency_weights[None]
        # Equal-frame pooling prevents a loud transient swallowing all footsteps.
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-30)
        retained = power >= max(float(power.max()) * 1e-5, silence_power)
        p, w = projection[:, retained], weights[retained]
        stride = max(1, int(np.ceil(len(w) / self.max_points)))
        p, w = p[:, ::stride], w[::stride]
        if not len(w) or w.sum() <= 0:
            return SpatialObservation(np.empty((len(self.angles), 0)), np.empty(0), 0)
        return SpatialObservation(p, w / w.sum(), int(np.count_nonzero(active)))

    def fit_candidates(self, observation, concentration=.02, *, iterations=16):
        if not np.isfinite(concentration) or concentration <= 0 or iterations < 1:
            raise ValueError('浓度参数和迭代次数必须为正')
        if not len(observation.weights):
            return [{"indices": [], "log_likelihood": 0., "mixture_weights": [1.]}]
        p, w = observation.projection, observation.weights
        # For B = epsilon I + q q^H in C^2, density / uniform density:
        # det(B)^-1 (y^H B^-1 y)^-2 = e(1+e)/(1+e-|q^H y|^2)^2.
        e = concentration
        density = e * (1 + e) / np.maximum(1 + e - p, 1e-15) ** 2
        candidates = [{"indices": [], "log_likelihood": 0., "mixture_weights": [1.]}]
        for count in (1, 2):
            subsets = np.asarray(list(combinations(range(len(self.angles)), count)))
            d = density[subsets]
            d = np.concatenate((d, np.ones((len(subsets), 1, len(w)))), axis=1)
            prior = np.full((len(subsets), count + 1), .9 / count)
            prior[:, -1] = .1
            for _ in range(iterations):
                joint = prior[..., None] * d
                posterior = joint / np.maximum(joint.sum(axis=1, keepdims=True), 1e-30)
                prior = np.maximum(np.einsum('mkn,n->mk', posterior, w), 1e-8)
                prior /= prior.sum(axis=1, keepdims=True)
            score = np.log(np.maximum(np.einsum('mk,mkn->mn', prior, d), 1e-30)) @ w
            for subset, value, mix in zip(subsets, score, prior):
                candidates.append({"indices": subset.tolist(), "log_likelihood": float(value),
                                   "mixture_weights": mix.tolist()})
        return candidates

    def select(self, candidates, penalty=.1):
        if not np.isfinite(penalty) or penalty <= 0:
            raise ValueError('每声源惩罚必须为有限正数')
        ranked = sorted(candidates, key=lambda c: c['log_likelihood'] - penalty * len(c['indices']), reverse=True)
        best = ranked[0]
        score = best['log_likelihood'] - penalty * len(best['indices'])
        return {"angles": self.angles[best['indices']].tolist(), "source_count": len(best['indices']),
                "mixture_weights": best['mixture_weights'], "penalized_log_likelihood": score,
                "selection_margin_not_probability": score - (ranked[1]['log_likelihood'] - penalty * len(ranked[1]['indices'])) if len(ranked) > 1 else None}


def localization_metrics(predicted, truth, tolerance=15):
    """One-to-one gated matching; misses/extras remain in the denominator."""
    predicted, truth = np.asarray(predicted, dtype=float), np.asarray(truth, dtype=float)
    tp, errors = 0, []
    if len(predicted) and len(truth):
        cost = np.abs((truth[:, None] - predicted[None] + 180) % 360 - 180)
        # First maximize the number of matches within tolerance, then minimize
        # distance, rather than allowing a distant pair to displace a valid one.
        gated_cost = (cost > tolerance) * (360 * (min(cost.shape) + 1)) + cost
        i, j = linear_sum_assignment(gated_cost)
        errors = cost[i, j].tolist()
        tp = sum(e <= tolerance for e in errors)
    return {"true_count": len(truth), "predicted_count": len(predicted),
            "count_correct": len(truth) == len(predicted), "tp": tp,
            "fp": len(predicted) - tp, "fn": len(truth) - tp,
            "all_correct": len(truth) == len(predicted) == tp,
            "assigned_errors_deg": errors}


class CovarianceMixture(SpatialMixture):
    """Incoherent source powers form line segments in normalized covariance space.

The three real Bloch coordinates retain the 2x2 Hermitian covariance without
its trace. Each pair is fitted with a free nonnegative power ratio at each
frequency/block. No claim is made for correlated or unmodeled moving sources.
"""

    def __init__(self, angles_deg, steering, frequency_weights, *, template_covariances=None):
        super().__init__(angles_deg, steering, frequency_weights)
        if template_covariances is None:
            cov = np.einsum('afc,afd->afcd', self.q, self.q.conj())
            full_q = np.asarray(steering) / np.maximum(np.linalg.norm(steering, axis=-1, keepdims=True), 1e-30)
            full_cov = np.einsum('afc,afd->afcd', full_q, full_q.conj())
        else:
            full_cov = np.asarray(template_covariances)
            full_cov = full_cov / np.maximum(np.trace(full_cov, axis1=-2, axis2=-1).real[..., None, None], 1e-30)
            cov = full_cov[:, self.mask]
            if cov.shape != (len(self.angles), len(self.frequency_weights), 2, 2) or not np.all(np.isfinite(cov)):
                raise ValueError('协方差模板尺寸或数值无效')
            cov = cov / np.maximum(np.trace(cov, axis1=-2, axis2=-1).real[..., None, None], 1e-30)
        self.basis = self.bloch(cov)
        self.full_cov = full_cov
        self.full_basis = self.bloch(full_cov)

    @staticmethod
    def bloch(cov):
        return np.stack((2 * cov[..., 0, 1].real, 2 * cov[..., 0, 1].imag,
                         cov[..., 0, 0].real - cov[..., 1, 1].real), axis=-1)

    def observe(self, spectra, *, silence_power=1e-12):
        x = np.asarray(spectra)
        if x.ndim != 3 or x.shape[1:] != (len(self.mask), 2) or not np.all(np.isfinite(x)):
            raise ValueError('频谱必须是有限的[时间,频率,双声道]数组')
        y = x.astype(np.complex128, copy=True)
        if not len(y) or float(np.sum(np.abs(y) ** 2, axis=(1, 2)).max()) <= silence_power:
            return np.empty((0, len(self.mask), 2), dtype=complex)
        return y

    def fit_candidates(self, observation, concentration=5, *, iterations=16):
        # concentration is block length here; 0 pools the whole excerpt.
        spectral_weight = concentration if hasattr(self, 'spectral_shapes') else 0
        block = len(observation) if hasattr(self, 'spectral_shapes') else (int(concentration) or len(observation))
        if not len(observation):
            return [{"indices": [], "log_likelihood": 0., "mixture_weights": [1.]}]
        if block < 1:
            raise ValueError('协方差块长度必须非负')
        blocks = [observation[start:start + block] for start in range(0, len(observation), block)]
        full_cov = np.stack([np.einsum('tfc,tfd->fcd', y, y.conj()) / len(y) for y in blocks])
        cov = full_cov[:, self.mask]
        power = np.trace(cov, axis1=-2, axis2=-1).real
        active = power.sum(axis=-1) >= power.sum(axis=-1).max() * .01
        cov, power, full_cov = cov[active], power[active], full_cov[active]
        b = self.bloch(cov / np.maximum(power[..., None, None], 1e-30))
        weights = np.sqrt(power) * self.frequency_weights[None]
        weights *= power >= power.max() * 1e-5
        weights /= np.maximum(weights.sum(axis=-1, keepdims=True), 1e-30)
        weights /= max(float(weights.sum()), 1e-30)
        score = lambda residual: -float(np.sum(weights * np.sum(residual ** 2, axis=-1)))
        candidates = [{"indices": [], "log_likelihood": score(b), "mixture_weights": [1.]}]
        for i in range(len(self.angles)):
            candidates.append({"indices": [i], "log_likelihood": score(b - self.basis[i][None]), 'mixture_weights': [1., 0.]})
        for i, j in combinations(range(len(self.angles)), 2):
            difference = self.basis[i] - self.basis[j]
            relative = b - self.basis[j][None]
            t = np.clip(np.sum(relative * difference[None], axis=-1) /
                        np.maximum(np.sum(difference ** 2, axis=-1)[None], 1e-30), 0, 1)
            fraction = float(np.sum(weights * t))
            candidates.append({"indices": [i, j], 'log_likelihood': score(relative - t[..., None] * difference[None]),
                               'mixture_weights': [fraction, 1 - fraction, 0.]})
        if spectral_weight:
            from .refinement import spectral_shape
            full_power = np.trace(full_cov, axis1=-2, axis2=-1).real
            full_b = self.bloch(full_cov / np.maximum(full_power[..., None, None], 1e-30))
            for candidate in candidates:
                indices = candidate['indices']
                if not indices:
                    continue
                if len(indices) == 1:
                    powers = [np.diagonal(full_cov, axis1=-2, axis2=-1).real.mean(axis=0)]
                else:
                    i, j = indices
                    difference = self.full_basis[i] - self.full_basis[j]
                    relative = full_b - self.full_basis[j][None]
                    t = np.clip(np.sum(relative * difference[None], axis=-1) /
                                np.maximum(np.sum(difference ** 2, axis=-1)[None], 1e-30), 0, 1)
                    powers = [np.mean(full_power * ratio, axis=0)[:, None] *
                              np.diagonal(self.full_cov[index], axis1=-2, axis2=-1).real
                              for index, ratio in zip(indices, (t, 1 - t))]
                losses = [float(np.mean((spectral_shape(p, self.frequencies) - self.spectral_shapes[i]) ** 2) / 4)
                          for i, p in zip(indices, powers)]
                candidate['spectral_loss'] = float(np.mean(losses))
                candidate['log_likelihood'] -= spectral_weight * candidate['spectral_loss']
        return candidates


class SpectralCovarianceMixture(CovarianceMixture):
    """Exploratory spectral regularization after covariance power allocation.

The concentration argument now selects spectral weight; covariance is pooled
over the excerpt. Allocation does not constitute waveform source separation.
"""

    def __init__(self, *args, frequencies, spectral_transfers, **kwargs):
        super().__init__(*args, **kwargs)
        from .refinement import spectral_shape
        self.frequencies = np.asarray(frequencies)
        self.spectral_shapes = spectral_shape(np.abs(spectral_transfers) ** 2, self.frequencies)
