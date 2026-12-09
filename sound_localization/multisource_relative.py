"""Relative covariance fitting that gives weak covariance modes more weight.

Each candidate set fits nonnegative source/noise powers per frequency. Unlike
trace MSE, observation whitening measures mismatch relative to both covariance
eigenmodes. Diagonal loading bounds noise amplification. Scores are utilities.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .multisource import SpatialMixture


class RelativeCovarianceMixture:
    def __init__(self, angles_deg, templates, frequencies):
        angles, cov, freq = np.asarray(angles_deg, float), np.asarray(templates, complex), np.asarray(frequencies, float)
        if (angles.ndim != 1 or len(angles) < 2 or freq.ndim != 1 or cov.shape != (len(angles), len(freq), 2, 2)):
            raise ValueError('方向协方差尺寸无效')
        if (not all(np.all(np.isfinite(x)) for x in (angles, cov, freq)) or not np.all(np.diff(freq) > 0) or
                len(np.unique((angles + 180) % 360)) != len(angles) or
                not np.allclose(cov, cov.swapaxes(-1, -2).conj(), atol=1e-8) or
                np.min(np.linalg.eigvalsh(cov)) < -1e-8):
            raise ValueError('协方差必须有限、厄米且半正定，方向不可重复')
        trace = np.trace(cov, axis1=-2, axis2=-1).real
        if np.any(trace <= 0):
            raise ValueError('模板能量必须为正')
        self.angles = (angles + 180) % 360 - 180
        self.mask = (freq >= 300) & (freq <= 12000) & (np.arange(len(freq)) % 4 == 0)
        if np.count_nonzero(self.mask) < 4:
            raise ValueError('有效频点不足')
        self.templates = (cov / trace[..., None, None])[:, self.mask]
        self.all_bins = len(freq)

    @staticmethod
    def vectorize(matrix):
        return np.stack((matrix[..., 0, 0].real, matrix[..., 1, 1].real,
                         np.sqrt(2) * matrix[..., 0, 1].real, np.sqrt(2) * matrix[..., 0, 1].imag), axis=-1)

    def observe(self, spectra):
        x = np.asarray(spectra)
        if x.ndim != 3 or x.shape[1:] != (self.all_bins, 2) or not np.all(np.isfinite(x)):
            raise ValueError('频谱必须是有限的[时间,频率,双声道]数组')
        if not len(x):
            return None
        x = x[:, self.mask]
        energy = np.sum(np.abs(x) ** 2, axis=(1, 2))
        if energy.max() <= 1e-12:
            return None
        x = x[energy >= energy.max() * .01]
        covariance = np.einsum('tfc,tfd->fcd', x, x.conj()) / len(x)
        power = np.trace(covariance, axis1=-2, axis2=-1).real
        return covariance / np.maximum(power[:, None, None], 1e-30), power

    def fit_candidates(self, observation, concentration=.01, *, iterations=16):
        if not np.isfinite(concentration) or concentration <= 0:
            raise ValueError('对角加载必须为有限正数')
        if observation is None:
            return [{'indices': [], 'log_likelihood': 0., 'mixture_weights': [1.]}]
        cov, power = observation
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        inv = 1 / np.sqrt(np.maximum(eigenvalues, 0) + concentration)
        root = (eigenvectors * inv[:, None, :]) @ eigenvectors.swapaxes(-1, -2).conj()
        whiten = lambda c: root @ c @ root
        target = self.vectorize(whiten(cov))
        atoms = self.vectorize(whiten(self.templates))
        noise = self.vectorize(whiten(np.eye(2) / 2))
        weights = np.sqrt(power) * (power >= power.max() * 1e-5)
        weights /= max(float(weights.sum()), 1e-30)
        normalizer = np.maximum(np.sum(target ** 2, axis=-1), 1e-30)
        candidates = []
        for count in (0, 1, 2):
            for indices in combinations(range(len(self.angles)), count):
                # F x 4 real covariance coordinates x (sources + diffuse).
                design = np.stack([atoms[i] for i in indices] + [noise], axis=-1)
                best_loss = np.sum(target ** 2, axis=-1)
                best_coeff = np.zeros((len(power), count + 1))
                # Tiny NNLS problems: enumerate active sets exactly, using a
                # pseudoinverse for collinear directions instead of an inverse.
                for active_count in range(1, count + 2):
                    for active in combinations(range(count + 1), active_count):
                        d = design[..., active]
                        gram = np.einsum('fpk,fpl->fkl', d, d)
                        rhs = np.einsum('fpk,fp->fk', d, target)
                        coef = np.einsum('fkl,fl->fk', np.linalg.pinv(gram, rcond=1e-10), rhs)
                        valid = np.all(coef >= -1e-8, axis=-1)
                        coef = np.maximum(coef, 0)
                        residual = target - np.einsum('fpk,fk->fp', d, coef)
                        loss = np.sum(residual ** 2, axis=-1)
                        improve = valid & (loss < best_loss)
                        best_loss[improve] = loss[improve]
                        full = np.zeros_like(best_coeff)
                        full[:, active] = coef
                        best_coeff[improve] = full[improve]
                prior = weights @ best_coeff
                prior /= max(float(prior.sum()), 1e-30)
                candidates.append({'indices': list(indices), 'log_likelihood': -float(np.sum(weights * best_loss / normalizer)),
                    'mixture_weights': prior.tolist()})
        return candidates

    def select(self, candidates, penalty=.03):
        return SpatialMixture.select(self, candidates, penalty)
