"""Development-only discrete spatial-covariance states per direction.

The state is shared across frequency, but source powers remain frequency-free.
One state per direction is chosen for the whole recording or independently in
each covariance block. States are nuisance alternatives, not extra sources.
No trajectories, source identities or source waveforms are recovered.
"""
from __future__ import annotations

from itertools import combinations, product
import numpy as np

from .multisource_relative import RelativeCovarianceMixture
from .spectral_covariance_templates import SpectralCovarianceTemplates, nnls_frequency_batch


class SpatialVariantTemplates:
    def __init__(self, angles, profiles, frequencies, *, nuisance_profile=None, frequency_scale=None):
        values = np.asarray(profiles, complex)
        if values.ndim != 5 or not 1 <= values.shape[1] <= 4:
            raise ValueError('空间状态模板需要[方向,状态,频率,2,2]，每方向1至4个状态')
        self.base = SpectralCovarianceTemplates(angles, values[:, 0], frequencies,
            nuisance_profile=nuisance_profile, frequency_scale=frequency_scale)
        self.angles = self.base.angles
        self.variant_count = values.shape[1]
        self.atoms = np.stack([SpectralCovarianceTemplates(angles, values[:, i], frequencies,
            nuisance_profile=nuisance_profile, frequency_scale=self.base.scale).atoms
            for i in range(self.variant_count)], axis=1)

    def observe(self, spectra):
        return self.base.observe(spectra)

    def fit_candidates(self, observation, concentration=15, *, switching=True):
        if not isinstance(concentration, (int, np.integer)) or concentration < 0 or type(switching) is not bool:
            raise ValueError('空间状态拟合的时间块或切换参数无效')
        if observation is None:
            return [dict(indices=[], log_likelihood=0., mixture_weights=[1.], relative_residual=0.,
                         variant_assignments=[], active_blocks=0)]
        x = np.asarray(observation, complex)
        if (x.ndim != 3 or not len(x) or x.shape[1:] != (np.count_nonzero(self.base.mask), 2) or
                not np.all(np.isfinite(x))):
            raise ValueError('需要经频点选择的有限双声道观测')
        block = concentration or len(x)
        covariance = np.stack([np.einsum('tfi,tfj->fij', x[start:start + block],
            x[start:start + block].conj()) / len(x[start:start + block]) for start in range(0, len(x), block)])
        energy = np.trace(covariance, axis1=-2, axis2=-1).real.sum(axis=-1)
        covariance = covariance[energy >= energy.max() * .01]
        target = (RelativeCovarianceMixture.vectorize(covariance) /
                  self.base.scale[None, :, None]).reshape(len(covariance), -1)
        target /= np.maximum(np.linalg.norm(target, axis=-1, keepdims=True), 1e-30)
        candidates = []
        for count in (0, 1, 2):
            for indices in combinations(range(len(self.angles)), count):
                assignments = list(product(range(self.variant_count), repeat=count))
                losses, priors = [], []
                for states in assignments:
                    design = np.stack([self.atoms[i, v] for i, v in zip(indices, states)] +
                                      [self.base.noise_atom], axis=-1)
                    norms = np.maximum(np.linalg.norm(design, axis=0), 1e-30)
                    coefficients, loss = nnls_frequency_batch(
                        (design / norms[None]).reshape(-1, 4, count + 1),
                        target.reshape(len(target), -1, 4))
                    losses.append(loss.sum(axis=1))
                    priors.append(coefficients.mean(axis=1) / norms[None])
                losses, priors = np.stack(losses), np.stack(priors)
                winners = (np.argmin(losses, axis=0) if switching else
                           np.full(len(target), np.argmin(losses.mean(axis=1)), int))
                block_ids = np.arange(len(target))
                loss = losses[winners, block_ids]
                prior = priors[winners, block_ids].mean(axis=0)
                prior /= max(float(prior.sum()), 1e-30)
                residual = float(loss.mean())
                candidates.append(dict(indices=list(indices), log_likelihood=-residual,
                    relative_residual=residual, mixture_weights=prior.tolist(),
                    block_residuals=loss.tolist(), active_blocks=len(target),
                    variant_assignments=[list(assignments[i]) for i in winners],
                    spatial_states_per_source=self.variant_count,
                    variant_scope='per_block' if switching else 'whole_recording'))
        return candidates

    def select(self, candidates, penalty=.03):
        result = self.base.select(candidates, penalty)
        best = next(c for c in candidates if self.angles[c['indices']].tolist() == result['angles'])
        result.update(variant_assignments=best['variant_assignments'],
            spatial_states_per_source=self.variant_count, variant_scope=best.get('variant_scope', 'silent'),
            note='Discrete empirical spatial-state alternatives per direction; frequency-free NNLS weights are not source powers or activity probabilities.')
        return result
