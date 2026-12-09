"""Experimental continuous world-angle search under arbitrary known yaw.

This public-HRTF prototype isolates pose geometry and continuous search. It has
no listener-fixed nuisance model, moving-target tracker or live UI integration.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .multisource import SpatialMixture, SpatialObservation


@dataclass(frozen=True)
class PoseHRTFObservation:
    unit_spectra: np.ndarray
    frequency_indices: np.ndarray
    yaws_deg: np.ndarray
    weights: np.ndarray
    active_frames: int


class PoseHRTFLocalizer:
    def __init__(self, hrtf, *, coarse_step_deg=30., reference_offset_deg=0., max_points=3500):
        if (not math.isfinite(coarse_step_deg) or not 15 <= coarse_step_deg <= 60 or
                not math.isfinite(reference_offset_deg) or not isinstance(max_points, int) or max_points < 20):
            raise ValueError('初始角网格或点数上限无效')
        self.hrtf = hrtf
        count = math.ceil(360 / coarse_step_deg)
        self.step = 360 / count
        self.grid = (np.linspace(-180, 180, count, endpoint=False) + reference_offset_deg + 180) % 360 - 180
        self.scan_grid = (np.arange(-180, 180, 2.) + reference_offset_deg + 180) % 360 - 180
        frequencies = hrtf.freqs
        self.mask = (frequencies >= 300) & (frequencies <= 12000) & (np.arange(len(frequencies)) % 4 == 0)
        if np.count_nonzero(self.mask) < 4:
            raise ValueError('有效频点不足')
        self.max_points = max_points
        self.coarse = SpatialMixture(self.grid, hrtf.steering(self.grid), self.mask.astype(float), max_points=max_points)

    def prepare(self, spectra, yaws_deg, *, sample_rate):
        x = np.asarray(spectra)
        if sample_rate != self.hrtf.sample_rate or x.ndim != 3 or x.shape[1:] != (len(self.hrtf.freqs), 2) or not np.all(np.isfinite(x)):
            raise ValueError('频谱、声道或采样率与HRTF不一致')
        yaw = np.asarray(yaws_deg, float)
        if yaw.ndim == 0:
            yaw = np.full(len(x), float(yaw))
        if yaw.shape != (len(x),) or not np.all(np.isfinite(yaw)):
            raise ValueError('每个频谱窗必须有一个有限朝向')
        y = x[:, self.mask].astype(complex, copy=True)
        power = np.sum(np.abs(y) ** 2, axis=-1)
        energy = power.sum(axis=-1)
        if not len(energy) or energy.max() <= 1e-12:
            return PoseHRTFObservation(np.empty((0, 2), complex), np.empty(0, int), np.empty(0), np.empty(0), 0)
        active = energy >= max(float(energy.max()) * .01, 1e-12)
        y, power, yaw = y[active], power[active], yaw[active]
        y /= np.sqrt(np.maximum(power[..., None], 1e-30))
        weights = np.sqrt(power)
        weights /= np.maximum(weights.sum(axis=-1, keepdims=True), 1e-30)
        retained = power >= max(float(power.max()) * 1e-5, 1e-12)
        fi = np.broadcast_to(np.flatnonzero(self.mask), retained.shape)[retained]
        point_yaw = np.broadcast_to(yaw[:, None], retained.shape)[retained]
        y, weights = y[retained], weights[retained]
        # A regular stride can select only one interleaved frequency pattern.
        # Fixed-seed uniform sampling is content-independent and reproducible.
        selection = (np.sort(np.random.default_rng(0).choice(len(weights), self.max_points, replace=False))
                     if len(weights) > self.max_points else np.arange(len(weights)))
        y, weights, fi, point_yaw = y[selection], weights[selection], fi[selection], point_yaw[selection]
        weights /= max(float(weights.sum()), 1e-30)
        return PoseHRTFObservation(y, fi, point_yaw, weights, int(np.count_nonzero(active)))

    def projection(self, obs, angles):
        angles = np.atleast_1d(np.asarray(angles, float))
        if angles.ndim != 1 or not np.all(np.isfinite(angles)):
            raise ValueError('方向查询必须是一维有限角度数组')
        h = self.hrtf.transfer_samples(angles[:, None] - obs.yaws_deg[None], obs.frequency_indices[None])
        q = h / np.sqrt(np.maximum(np.sum(np.abs(h) ** 2, axis=-1, keepdims=True), 1e-30))
        return np.clip(np.abs(np.sum(q.conj() * obs.unit_spectra[None], axis=-1)) ** 2, 0, 1)

    def _fit(self, obs, angles, epsilon, iterations):
        angles = np.atleast_1d(np.asarray(angles, float))
        if not len(angles):
            return {'angles': [], 'log_likelihood': 0., 'mixture_weights': [1.]}
        projection = self.projection(obs, angles)
        density = epsilon * (1 + epsilon) / np.maximum(1 + epsilon - projection, 1e-15) ** 2
        d = np.vstack((density, np.ones(len(obs.weights))))
        prior = np.r_[np.full(len(angles), .9 / len(angles)), .1]
        for _ in range(iterations):
            joint = prior[:, None] * d
            posterior = joint / np.maximum(joint.sum(axis=0, keepdims=True), 1e-30)
            prior = np.maximum(posterior @ obs.weights, 1e-8)
            prior /= prior.sum()
        value = float(np.sum(obs.weights * np.log(np.maximum(prior @ d, 1e-30))))
        wrapped = (angles + 180) % 360 - 180
        order = np.argsort(wrapped)
        return {'angles': wrapped[order].tolist(), 'log_likelihood': value,
                'mixture_weights': np.r_[prior[:-1][order], prior[-1]].tolist()}

    def predict(self, obs, *, epsilon=.02, penalty=.08, iterations=16, starts_per_count=2, refine=True):
        if (not all(math.isfinite(v) and v > 0 for v in (epsilon, penalty)) or iterations < 1 or
                not isinstance(starts_per_count, int) or not 1 <= starts_per_count <= 5):
            raise ValueError('连续搜索参数无效')
        if not len(obs.weights):
            return {'angles': [], 'source_count': 0, 'status': 'silent', 'candidate_counts': [0], 'retained_tf_points': 0}
        grid, projection, finite_model = self.grid, None, self.coarse
        if refine:
            full = self.projection(obs, self.scan_grid)
            d = epsilon * (1 + epsilon) / np.maximum(1 + epsilon - full, 1e-15) ** 2
            d = np.vstack((d, np.ones(len(obs.weights))))
            prior = np.r_[np.full(len(self.scan_grid), .9 / len(self.scan_grid)), .1]
            for _ in range(iterations):
                joint = prior[:, None] * d
                posterior = joint / np.maximum(joint.sum(axis=0, keepdims=True), 1e-30)
                prior = np.maximum(posterior @ obs.weights, 1e-8)
                prior /= prior.sum()
            proposals = []
            for i in np.argsort(-prior[:-1]):
                if all(abs((self.scan_grid[i] - self.scan_grid[j] + 180) % 360 - 180) >= 6 for j in proposals):
                    proposals.append(int(i))
                if len(proposals) == 12:
                    break
            grid, projection = self.scan_grid[proposals], full[proposals]
            finite_model = SpatialMixture(grid, self.hrtf.steering(grid), self.mask.astype(float), max_points=self.max_points)
        coarse_obs = SpatialObservation(self.projection(obs, grid) if projection is None else projection, obs.weights, obs.active_frames)
        fits = finite_model.fit_candidates(coarse_obs, epsilon, iterations=iterations)
        candidates = []
        for c in fits:
            angles = grid[c['indices']]
            order = np.argsort(angles)
            candidates.append({'angles': angles[order].tolist(), 'log_likelihood': c['log_likelihood'],
                               'mixture_weights': [c['mixture_weights'][i] for i in order] + [c['mixture_weights'][-1]],
                               'origin': 'dense_scan_pool' if refine else 'coarse'})
        if refine:
            for count in (1, 2):
                seeds = sorted([c for c in candidates if len(c['angles']) == count], key=lambda c: -c['log_likelihood'])[:starts_per_count]
                for seed in seeds:
                    centers = np.asarray(seed['angles'])
                    bounds = [(a - 4, a + 4) for a in centers]
                    loss = lambda a: -self._fit(obs, np.atleast_1d(a), epsilon, iterations)['log_likelihood']
                    if count == 1:
                        optimum = minimize_scalar(loss, bounds=bounds[0], method='bounded', options={'xatol': .05, 'maxiter': 70})
                        angles = [float(optimum.x)]
                    else:
                        optimum = minimize(loss, centers, method='Powell', bounds=bounds,
                                           options={'xtol': .05, 'ftol': 1e-5, 'maxfev': 120})
                        angles = optimum.x
                    candidates.append(dict(**self._fit(obs, angles, epsilon, iterations), origin='continuous'))
        score = lambda c: c['log_likelihood'] - penalty * len(c['angles'])
        ranked = sorted(candidates, key=score, reverse=True)
        best = ranked[0]
        by_count = [max((c for c in ranked if len(c['angles']) == k), key=score) for k in (0, 1, 2)]
        alternatives = sorted(by_count, key=score, reverse=True)
        return {'angles': best['angles'], 'source_count': len(best['angles']),
            'status': 'experimental_pose_candidate' if best['angles'] else 'no_directional_fit',
            'mixture_weights': best['mixture_weights'], 'penalized_log_likelihood': score(best),
            'count_margin_not_probability': score(alternatives[0]) - score(alternatives[1]),
            'best_by_count': [dict(c, penalized_log_likelihood=score(c)) for c in by_count],
            'retained_tf_points': len(obs.weights), 'active_frames': obs.active_frames,
            'reference': 'world relative to the pose origin; right positive',
            'continuous_refinement': refine, 'coarse_step_deg': self.step,
            'candidate_scan_step_deg': 2 if refine else self.step,
            'point_sampling': 'fixed_seed_uniform_without_replacement',
            'note': 'Public-HRTF experimental inference; optimizer tolerance is not measured accuracy; no live/moving-source validation.'}


def prepare_aligned_groups(localizer, frames, poses, *, sample_rate):
    """Never combine audio segments or yaw generations; count rejected frames."""
    if len(frames) != len(poses):
        raise ValueError('频谱与朝向数量不一致')
    groups, skipped = {}, {}
    for frame, pose in zip(frames, poses):
        if not pose.valid or not frame.usable:
            reason = pose.status if not pose.valid else 'inactive_audio'
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        key = frame.row['segment'], pose.generation
        groups.setdefault(key, []).append((frame.spectrum, pose.yaw_deg))
    return {key: localizer.prepare(np.stack([s for s, _ in rows]), [yaw for _, yaw in rows], sample_rate=sample_rate)
            for key, rows in groups.items()}, skipped
