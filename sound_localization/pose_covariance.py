"""Experimental covariance-sum angular likelihood for dense independent sources.

Unlike a mixture of single-source densities, each TF vector has one covariance
formed by summing the source covariances. Source power ratios are constant
across the selected interval/frequencies. This is a restricted screening model,
not an implementation of a full local-Gaussian/NMF separation paper.
"""
from __future__ import annotations

import itertools
import math
import numpy as np
from scipy.optimize import minimize

from .pose_hrtf import PoseHRTFLocalizer


def angular_log_density(unit_spectra, covariance):
    """cACG log density relative to uniform, with broadcastable 2x2 matrices."""
    a = covariance[..., 0, 0].real
    b = covariance[..., 1, 1].real
    c = covariance[..., 0, 1]
    determinant = np.maximum(a * b - np.abs(c) ** 2, 1e-30)
    x, y = unit_spectra[..., 0], unit_spectra[..., 1]
    quadratic = np.maximum(b * np.abs(x) ** 2 + a * np.abs(y) ** 2 -
                           2 * np.real(x.conj() * c * y), 1e-30)
    return np.log(determinant) - 2 * np.log(quadratic)


class PoseCovarianceLocalizer(PoseHRTFLocalizer):
    def covariance_components(self, obs, angles):
        angles = np.atleast_1d(np.asarray(angles, float))
        h = self.hrtf.transfer_samples(angles[:, None] - obs.yaws_deg[None], obs.frequency_indices[None])
        return h[..., :, None] * h[..., None, :].conj()

    @staticmethod
    def _value(obs, components, fraction, noise):
        spatial = components[0] if len(components) == 1 else (1 - fraction) * components[0] + fraction * components[1]
        spatial = spatial / np.maximum(np.trace(spatial, axis1=-2, axis2=-1).real[..., None, None], 1e-30)
        covariance = (1 - noise) * spatial + noise * np.eye(2) / 2
        # Angular samples require equal weighting; magnitude weighting changes
        # the distribution for dense Gaussian sums and biases power estimates.
        return float(np.mean(angular_log_density(obs.unit_spectra, covariance)))

    def predict(self, obs, *, penalty=.08, grid_step_deg=15., starts_per_count=3):
        if not math.isfinite(penalty) or penalty <= 0 or grid_step_deg not in (10., 15., 30.):
            raise ValueError('协方差候选参数无效')
        if not isinstance(starts_per_count, int) or not 1 <= starts_per_count <= 5:
            raise ValueError('连续优化初值数量无效')
        if not len(obs.weights):
            return {'angles': [], 'source_count': 0, 'status': 'silent'}
        grid = np.arange(-180, 180, grid_step_deg)
        components = self.covariance_components(obs, grid)
        candidates = [{'angles': [], 'log_likelihood': 0., 'noise_fraction': 1., 'source_power_fractions': []}]
        ratios = np.array([.01, .04, .15, .5, .85, .96, .99])
        noises = [.001, .05, .3]
        for count in (1, 2):
            seeds = []
            for indices in itertools.combinations(range(len(grid)), count):
                subset = components[list(indices)]
                options = ((self._value(obs, subset, r, n), r, n)
                           for r in ([.5] if count == 1 else ratios) for n in noises)
                value, ratio, noise = max(options, key=lambda x: x[0])
                seeds.append((value, grid[list(indices)], ratio, noise))
            seeds.sort(key=lambda c: -c[0])
            for value, angles, ratio, noise in seeds[:starts_per_count]:
                # Optimize physical angles and bounded log odds. The absolute
                # source scale cancels from the angular distribution.
                logit = lambda x: float(np.log(x / (1 - x)))
                sigmoid = lambda x: 1 / (1 + np.exp(-x))
                initial = np.r_[angles, logit(noise), logit(ratio)] if count == 2 else np.r_[angles, logit(noise)]
                bounds = [(a - grid_step_deg, a + grid_step_deg) for a in angles] + [(-9., 7.)]
                if count == 2:
                    bounds += [(-7., 7.)]
                def unpack(p):
                    return self.covariance_components(obs, p[:count]), float(sigmoid(p[-1])) if count == 2 else .5, float(sigmoid(p[count]))
                def loss(p):
                    c, r, n = unpack(p)
                    return -self._value(obs, c, r, n)
                optimum = minimize(loss, initial, method='Powell', bounds=bounds,
                                   options={'xtol': .02, 'ftol': 1e-6, 'maxfev': 400})
                # Never discard the coarse fit if local optimization regresses.
                p = optimum.x if -optimum.fun >= value else initial
                c, r, n = unpack(p)
                wrapped = (p[:count] + 180) % 360 - 180
                order = np.argsort(wrapped)
                fractions = np.array([1.]) if count == 1 else np.array([1 - r, r])
                candidates.append({'angles': wrapped[order].tolist(), 'log_likelihood': self._value(obs, c, r, n),
                    'noise_fraction': n, 'source_power_fractions': fractions[order].tolist(),
                    'optimizer_success': bool(optimum.success)})
        score = lambda c: c['log_likelihood'] - penalty * len(c['angles'])
        by_count = [max((c for c in candidates if len(c['angles']) == k), key=score) for k in (0, 1, 2)]
        ranked = sorted(by_count, key=score, reverse=True)
        best = ranked[0]
        return dict(best, source_count=len(best['angles']), status='experimental_covariance_sum',
            best_by_count=[dict(c, penalized_log_likelihood=score(c)) for c in by_count],
            count_margin_not_probability=score(ranked[0]) - score(ranked[1]),
            retained_tf_points=len(obs.weights), active_frames=obs.active_frames,
            assumption='independent Gaussian sources, shared spectral shape and constant relative powers',
            note='No full local-Gaussian spectral model, listener-fixed nuisance model or real-game validation.')
