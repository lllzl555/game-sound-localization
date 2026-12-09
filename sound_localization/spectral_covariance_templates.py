"""Experimental full-spectrum covariance templates with temporal activations.

Each source has a recorded spatial covariance profile over frequency. Its
nonnegative activation can change between time blocks but is shared across
frequencies. Optional two-colour spectral profiles allow constrained variation
while retaining the original mean profile as a nonnegative special case.
This is a fixed-template NNLS screening model, not a full multichannel NMF
implementation or a waveform separator. Correlated sources are not modeled.
"""
from __future__ import annotations

from itertools import combinations
import math
import numpy as np

from .multisource import SpatialMixture
from .multisource_relative import RelativeCovarianceMixture


def nnls_batch(design, targets):
    """Exact small active-set enumeration for <=5 columns, multiple rows."""
    d, y = np.asarray(design, float), np.asarray(targets, float)
    if (d.ndim != 2 or y.ndim != 2 or d.shape[0] != y.shape[1] or not 1 <= d.shape[1] <= 5 or
            not np.all(np.isfinite(d)) or not np.all(np.isfinite(y))):
        raise ValueError('小型非负拟合矩阵无效')
    best_loss = np.sum(y * y, axis=-1)
    best_coeff = np.zeros((len(y), d.shape[1]))
    for count in range(1, d.shape[1] + 1):
        for active in combinations(range(d.shape[1]), count):
            a = d[:, active]
            coefficients = y @ a @ np.linalg.pinv(a.T @ a, rcond=1e-10)
            valid = np.all(coefficients >= -1e-8, axis=-1)
            coefficients = np.maximum(coefficients, 0)
            residual = y - coefficients @ a.T
            loss = np.sum(residual ** 2, axis=-1)
            improve = valid & (loss < best_loss)
            full = np.zeros_like(best_coeff)
            full[:, active] = coefficients
            best_loss[improve], best_coeff[improve] = loss[improve], full[improve]
    return best_coeff, best_loss


def nnls_frequency_batch(design, targets):
    """Independent NNLS at each frequency: [F,P,K] and [B,F,P]."""
    d, y = np.asarray(design, float), np.asarray(targets, float)
    if (d.ndim != 3 or y.ndim != 3 or d.shape[:2] != y.shape[1:] or not 1 <= d.shape[-1] <= 3 or
            not np.all(np.isfinite(d)) or not np.all(np.isfinite(y))):
        raise ValueError('逐频点非负拟合矩阵无效')
    loss = np.sum(y * y, axis=-1)
    coefficients = np.zeros(y.shape[:2] + (d.shape[-1],))
    for count in range(1, d.shape[-1] + 1):
        for active in combinations(range(d.shape[-1]), count):
            a = d[..., active]
            inverse = np.linalg.pinv(np.einsum('fpk,fpl->fkl', a, a), rcond=1e-10)
            rhs = np.einsum('bfp,fpk->bfk', y, a)
            coef = np.einsum('bfk,fkl->bfl', rhs, inverse)
            valid = np.all(coef >= -1e-8, axis=-1)
            coef = np.maximum(coef, 0)
            residual = y - np.einsum('fpk,bfk->bfp', a, coef)
            current = np.sum(residual ** 2, axis=-1)
            improve = valid & (current < loss)
            full = np.zeros_like(coefficients)
            full[..., active] = coef
            loss[improve], coefficients[improve] = current[improve], full[improve]
    return coefficients, loss


class SpectralCovarianceTemplates:
    def __init__(self, angles, profiles, frequencies, *, nuisance_profile=None, frequency_scale=None,
                 spectral_shapes=None, center_weights=None):
        angles, profiles, freq = np.asarray(angles, float), np.asarray(profiles, complex), np.asarray(frequencies, float)
        if (angles.ndim != 1 or len(angles) < 2 or freq.ndim != 1 or
                profiles.shape != (len(angles), len(freq), 2, 2) or
                not all(np.all(np.isfinite(a)) for a in (angles, profiles, freq)) or
                not np.all(np.diff(freq) > 0) or len(np.unique((angles + 180) % 360)) != len(angles)):
            raise ValueError('方向频谱协方差尺寸或数值无效')
        if (not np.allclose(profiles, profiles.conj().swapaxes(-1, -2), atol=1e-10) or
                np.min(np.linalg.eigvalsh(profiles)) < -1e-8):
            raise ValueError('频谱协方差必须厄米半正定')
        self.angles = (angles + 180) % 360 - 180
        self.all_bins = len(freq)
        self.mask = (freq >= 300) & (freq <= 12000) & (np.arange(len(freq)) % 4 == 0)
        if np.count_nonzero(self.mask) < 4:
            raise ValueError('有效频点不足')
        profiles = profiles[:, self.mask]
        trace = np.trace(profiles, axis1=-2, axis2=-1).real
        totals = trace.sum(axis=-1)
        if np.any(totals <= 1e-30):
            raise ValueError('标定模板总能量必须为正')
        self.profiles = profiles / totals[:, None, None, None]
        average_power = np.trace(self.profiles, axis1=-2, axis2=-1).real.mean(axis=0)
        # A training-derived frequency balance; target spectra do not choose it.
        self.scale = np.sqrt(np.maximum(average_power, average_power.max() * 1e-5))
        if frequency_scale is not None:
            supplied = np.asarray(frequency_scale, float)
            if supplied.shape != self.scale.shape or not np.all(np.isfinite(supplied)) or np.any(supplied <= 0):
                raise ValueError('共享频率尺度必须为选定频点的有限正数向量')
            self.scale = supplied.copy()
        if nuisance_profile is None:
            noise = average_power[:, None, None] * np.eye(2) / 2
        else:
            noise = np.asarray(nuisance_profile, complex)
            if (noise.shape != (self.all_bins, 2, 2) or not np.all(np.isfinite(noise)) or
                    not np.allclose(noise, noise.conj().swapaxes(-1, -2), atol=1e-10) or
                    np.min(np.linalg.eigvalsh(noise)) < -1e-8):
                raise ValueError('背景协方差模板无效')
            noise = noise[self.mask]
            total = float(np.trace(noise, axis1=-2, axis2=-1).real.sum())
            if total <= 1e-30:
                raise ValueError('背景模板能量必须为正')
            noise = noise / total
        self.nuisance = noise
        vector = RelativeCovarianceMixture.vectorize
        self.atoms = (vector(self.profiles) / self.scale[None, :, None]).reshape(len(angles), -1)
        self.noise_atom = (vector(noise) / self.scale[:, None]).reshape(-1)
        self.component_count = 1
        self.components = self.atoms[:, None]
        if (spectral_shapes is None) != (center_weights is None):
            raise ValueError('双频谱形状与平均谱组合权重需要同时提供')
        if spectral_shapes is not None:
            shapes, center = np.asarray(spectral_shapes, float), np.asarray(center_weights, float)
            mean_power = np.trace(self.profiles, axis1=-2, axis2=-1).real
            if (shapes.shape != (len(angles), 2, len(self.scale)) or center.shape != (len(angles), 2) or
                    not np.all(np.isfinite(shapes)) or not np.all(np.isfinite(center)) or
                    np.any(shapes < 0) or np.any(center < 0) or
                    not np.allclose(shapes.sum(axis=-1), 1, rtol=1e-8, atol=1e-10) or
                    not np.allclose(center.sum(axis=-1), 1, rtol=1e-8, atol=1e-10) or
                    not np.allclose(np.einsum('ar,arf->af', center, shapes), mean_power, rtol=1e-8, atol=1e-10)):
                raise ValueError('双频谱基必须非负、归一化且包含原平均频谱')
            spatial = self.profiles / np.maximum(mean_power[..., None, None], 1e-30)
            covariance = shapes[..., None, None] * spatial[:, None]
            self.components = (vector(covariance) / self.scale[None, None, :, None]).reshape(len(angles), 2, -1)
            self.component_count = 2

    def observe(self, spectra):
        x = np.asarray(spectra, complex)
        if x.ndim != 3 or x.shape[1:] != (self.all_bins, 2) or not np.all(np.isfinite(x)):
            raise ValueError('频谱必须为有限的[时间,频率,双声道]数组')
        if not len(x) or np.max(np.sum(np.abs(x) ** 2, axis=(1, 2))) <= 1e-12:
            return None
        return x[:, self.mask]

    def fit_candidates(self, observation, concentration=15, *, iterations=16, couple_frequencies=True):
        # concentration is block length, consistent with the earlier covariance
        # diagnostic. It is not a probabilistic concentration here.
        if not isinstance(concentration, (int, np.integer)) or concentration < 0:
            raise ValueError('时间块长度必须是非负整数')
        if observation is None:
            return [dict(indices=[], log_likelihood=0., mixture_weights=[1.], relative_residual=0.)]
        x = observation
        block = concentration or len(x)
        covariance = np.stack([np.einsum('tfi,tfj->fij', x[start:start + block], x[start:start + block].conj()) /
                               len(x[start:start + block]) for start in range(0, len(x), block)])
        energy = np.trace(covariance, axis1=-2, axis2=-1).real.sum(axis=-1)
        active = energy >= energy.max() * .01
        covariance = covariance[active]
        target = (RelativeCovarianceMixture.vectorize(covariance) / self.scale[None, :, None]).reshape(len(covariance), -1)
        target /= np.maximum(np.linalg.norm(target, axis=-1, keepdims=True), 1e-30)
        candidates = []
        for count in (0, 1, 2):
            for indices in combinations(range(len(self.angles)), count):
                # With independent per-frequency coefficients, spectral colour
                # components share the same spatial ray and are redundant.
                rank = self.component_count if couple_frequencies else 1
                atoms = self.components if couple_frequencies else self.atoms[:, None]
                selected = [atoms[i, r] for i in indices for r in range(rank)]
                design = np.stack(selected + [self.noise_atom], axis=-1)
                norms = np.maximum(np.linalg.norm(design, axis=0), 1e-30)
                if couple_frequencies:
                    coefficients, loss = nnls_batch(design / norms[None], target)
                else:
                    independent, frequency_loss = nnls_frequency_batch(
                        (design / norms[None]).reshape(-1, 4, count + 1), target.reshape(len(target), -1, 4))
                    coefficients, loss = independent.mean(axis=1), frequency_loss.sum(axis=1)
                component_prior = np.mean(coefficients / norms[None], axis=0)
                prior = np.r_[component_prior[:-1].reshape(count, rank).sum(axis=-1), component_prior[-1]]
                prior /= max(float(prior.sum()), 1e-30)
                residual = float(np.mean(loss))
                candidates.append(dict(indices=list(indices), log_likelihood=-residual,
                    relative_residual=residual, mixture_weights=prior.tolist(),
                    block_residuals=loss.tolist(), active_blocks=len(covariance),
                    spectral_components_per_source=rank,
                    couple_frequencies=bool(couple_frequencies)))
        return candidates

    def select(self, candidates, penalty=.03):
        if not math.isfinite(penalty) or penalty <= 0:
            raise ValueError('每源惩罚无效')
        result = SpatialMixture.select(self, candidates, penalty)
        best = next(c for c in candidates if self.angles[c['indices']].tolist() == result['angles'])
        result.update(relative_residual=best['relative_residual'], active_blocks=best.get('active_blocks', 0),
            block_residuals=best.get('block_residuals', []),
            spectral_components_per_source=best.get('spectral_components_per_source', self.component_count),
            note='Fixed spatial covariance with constrained spectral profiles; normalized NNLS fit weights are not calibrated source powers.')
        return result
