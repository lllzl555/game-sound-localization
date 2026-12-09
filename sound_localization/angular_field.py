"""Experimental learned angular scatter and unknown-count continuous mixtures.

Single-source calibration estimates frequency-dependent spatial shape. The
trace-normalized fixed-point update is followed by fixed identity shrinkage;
this engineering variant is not a reproduction of a regularized-Tyler paper.
No source power spectra, source identities, or absolute HRIRs are recovered.
"""
from __future__ import annotations

import itertools
import math
import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .calibrated_manifold import CalibratedSpatialManifold
from .pose_hrtf import PoseHRTFLocalizer
from .pose_covariance import angular_log_density


def fit_angular_scatter(spectra, *, shrinkage=.02, iterations=20):
    x = np.asarray(spectra, complex)
    if (x.ndim != 3 or x.shape[-1] != 2 or not len(x) or not np.all(np.isfinite(x)) or
            not math.isfinite(shrinkage) or not 0 < shrinkage < 1 or
            not isinstance(iterations, int) or iterations < 1):
        raise ValueError('角分布标定数据或参数无效')
    power = np.sum(np.abs(x) ** 2, axis=-1)
    valid = power > 1e-30
    unit = x / np.sqrt(np.maximum(power[..., None], 1e-30))
    count = valid.sum(axis=0)
    shape = np.broadcast_to(np.eye(2), (x.shape[1], 2, 2)).copy().astype(complex)
    for _ in range(iterations):
        inv = np.linalg.inv(shape)
        quadratic = np.einsum('tfi,fij,tfj->tf', unit.conj(), inv, unit).real
        weights = valid / np.maximum(quadratic, 1e-30)
        update = 2 * np.einsum('tf,tfi,tfj->fij', weights, unit, unit.conj()) / np.maximum(count[:, None, None], 1)
        update = np.where((count > 0)[:, None, None], update, np.eye(2))
        update *= 2 / np.maximum(np.trace(update, axis1=-2, axis2=-1).real[:, None, None], 1e-30)
        shape = (1 - shrinkage) * update + shrinkage * np.eye(2)
        shape = (shape + shape.conj().swapaxes(-1, -2)) / 2
    return shape / np.trace(shape, axis1=-2, axis2=-1).real[:, None, None]


class AngularScatterField:
    def __init__(self, angles, scatter, *, sample_rate=48000, nfft=2048):
        angles, scatter = np.asarray(angles, float), np.asarray(scatter, complex)
        if (angles.ndim != 1 or scatter.shape != (len(angles), nfft // 2 + 1, 2, 2) or
                not np.all(np.isfinite(scatter)) or
                not np.allclose(scatter, scatter.conj().swapaxes(-1, -2), atol=1e-10)):
            raise ValueError('角分布矩阵尺寸或厄米性无效')
        eig, vectors = np.linalg.eigh(scatter)
        if np.any(eig[..., 0] <= 0):
            raise ValueError('角分布矩阵必须正定')
        self.geometry = CalibratedSpatialManifold(angles, vectors[..., -1], sample_rate=sample_rate, nfft=nfft)
        order = np.argsort((angles + 180) % 360 - 180)
        self.log_condition = np.log(eig[order, ..., 1] / eig[order, ..., 0])
        self.sample_rate, self.nfft, self.freqs = sample_rate, nfft, self.geometry.freqs
        self.angles = self.geometry.angles
        self.metadata = dict(self.geometry.metadata,
            angular_shape_interpolation='log_eigenvalue_ratio_plus_principal_steering',
            width_is_learned_from_single_source_calibration=True)

    def transfer_samples(self, angles, bins):
        return self.geometry.transfer_samples(angles, bins)

    def steering(self, angles):
        return self.geometry.steering(angles)

    def covariance_samples(self, angles, bins):
        # Geometry also validates finite angles, integer bins and broadcasting.
        q = self.geometry.transfer_samples(angles, bins)
        a, bins = np.broadcast_arrays((np.asarray(angles, float) + 180) % 360 - 180, np.asarray(bins))
        g = self.geometry
        right = np.clip(np.searchsorted(g.extended, a, side='right'), 1, len(g.extended) - 1)
        left = right - 1
        t = (a - g.extended[left]) / (g.extended[right] - g.extended[left])
        condition = (1 - t) * self.log_condition[g.indices[left], bins] + t * self.log_condition[g.indices[right], bins]
        minor = 1 / (1 + np.exp(np.minimum(condition, 60)))
        return minor[..., None, None] * np.eye(2) + (1 - 2 * minor[..., None, None]) * q[..., :, None] * q[..., None, :].conj()


def fit_density_weights(density, point_weights, *, iterations=16):
    """EM for a batch of positive directional densities plus a uniform row.

Shape is [..., components, points]. Background has to be provided explicitly.
"""
    d, w = np.asarray(density, float), np.asarray(point_weights, float)
    if (d.ndim < 2 or d.shape[-1] != len(w) or d.shape[-2] < 1 or not len(w) or
            not np.all(np.isfinite(d)) or np.any(d <= 0) or not np.all(np.isfinite(w)) or
            np.any(w < 0) or w.sum() <= 0 or iterations < 1):
        raise ValueError('密度或点权重无效')
    w = w / w.sum()
    count = d.shape[-2] - 1
    prior = np.full(d.shape[:-1], .9 / max(count, 1))
    prior[..., -1] = .1 if count else 1.
    for _ in range(iterations):
        joint = prior[..., None] * d
        posterior = joint / np.maximum(joint.sum(axis=-2, keepdims=True), 1e-30)
        prior = np.maximum(np.sum(posterior * w, axis=-1), 1e-8)
        prior /= prior.sum(axis=-1, keepdims=True)
    score = np.sum(w * np.log(np.maximum(np.sum(prior[..., None] * d, axis=-2), 1e-30)), axis=-1)
    return score, prior


class AngularFieldLocalizer(PoseHRTFLocalizer):
    """cACG mixtures with calibrated full-rank shapes, not covariance sums."""
    def density(self, obs, angles):
        a = np.atleast_1d(np.asarray(angles, float))
        cov = self.hrtf.covariance_samples(a[:, None] - obs.yaws_deg[None], obs.frequency_indices[None])
        return np.exp(angular_log_density(obs.unit_spectra[None], cov))

    def _fit_angles(self, obs, angles, iterations):
        angles = np.atleast_1d(np.asarray(angles, float))
        if not len(angles):
            return dict(angles=[], log_likelihood=0., mixture_weights=[1.])
        d = np.vstack((self.density(obs, angles), np.ones(len(obs.weights))))
        score, prior = fit_density_weights(d, obs.weights, iterations=iterations)
        wrapped = (angles + 180) % 360 - 180
        order = np.argsort(wrapped)
        return dict(angles=wrapped[order].tolist(), log_likelihood=float(score),
            mixture_weights=np.r_[prior[:-1][order], prior[-1]].tolist())

    def predict(self, obs, *, penalty=.08, iterations=16, continuous=True):
        if not math.isfinite(penalty) or penalty <= 0 or not isinstance(iterations, int) or iterations < 1:
            raise ValueError('角分布候选参数无效')
        if not len(obs.weights):
            return dict(angles=[], source_count=0, status='silent')
        grid = self.scan_grid if continuous else self.hrtf.angles
        full = self.density(obs, grid)
        if continuous:
            _, prior = fit_density_weights(np.vstack((full, np.ones(len(obs.weights)))), obs.weights, iterations=iterations)
            pool = []
            for i in np.argsort(-prior[:-1]):
                if all(abs((grid[i] - grid[j] + 180) % 360 - 180) >= 6 for j in pool):
                    pool.append(int(i))
                if len(pool) == 12:
                    break
            grid, full = grid[pool], full[pool]
        candidates = [dict(angles=[], log_likelihood=0., mixture_weights=[1.])]
        for count in (1, 2):
            subsets = np.asarray(list(itertools.combinations(range(len(grid)), count)))
            d = np.concatenate((full[subsets], np.ones((len(subsets), 1, len(obs.weights)))), axis=1)
            values, priors = fit_density_weights(d, obs.weights, iterations=iterations)
            for subset, value, prior in zip(subsets, values, priors):
                a = grid[subset]
                order = np.argsort(a)
                candidates.append(dict(angles=a[order].tolist(), log_likelihood=float(value),
                    mixture_weights=np.r_[prior[:-1][order], prior[-1]].tolist()))
        if continuous:
            for count in (1, 2):
                seeds = sorted([c for c in candidates if len(c['angles']) == count], key=lambda c: -c['log_likelihood'])[:2]
                for seed in seeds:
                    initial = np.asarray(seed['angles'])
                    bounds = [(a - 4, a + 4) for a in initial]
                    loss = lambda a: -self._fit_angles(obs, np.atleast_1d(a), iterations)['log_likelihood']
                    if count == 1:
                        optimum = minimize_scalar(loss, bounds=bounds[0], method='bounded', options={'xatol': .05, 'maxiter': 70})
                        a = [optimum.x]
                    else:
                        optimum = minimize(loss, initial, bounds=bounds, method='Powell',
                            options={'xtol': .05, 'ftol': 1e-5, 'maxfev': 120})
                        a = optimum.x
                    candidates.append(self._fit_angles(obs, a, iterations))
        score = lambda c: c['log_likelihood'] - penalty * len(c['angles'])
        by_count = [max((c for c in candidates if len(c['angles']) == k), key=score) for k in (0, 1, 2)]
        ranked = sorted(by_count, key=score, reverse=True)
        best = ranked[0]
        return dict(best, source_count=len(best['angles']), status='experimental_learned_angular_field',
            best_by_count=[dict(c, penalized_log_likelihood=score(c)) for c in by_count],
            count_margin_not_probability=score(ranked[0]) - score(ranked[1]),
            continuous=continuous, active_frames=obs.active_frames, retained_tf_points=len(obs.weights),
            note='Learned single-source angular shapes; no new held-out game or live validation.')
