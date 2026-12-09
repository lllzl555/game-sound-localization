"""Smooth source-spectrum plus binaural power-template set fitting.

This pooled-spectrum NNLS baseline is inspired by spectral/spatial factoring;
it is not a reproduction of NTF and does not model temporal activations.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.optimize import nnls

from .multisource import SpatialMixture


class PowerTemplateMixture:
    def __init__(self, angles_deg, directional_power, frequencies):
        angles = np.asarray(angles_deg, dtype=float)
        power = np.asarray(directional_power, dtype=float)
        freq = np.asarray(frequencies, dtype=float)
        if (angles.ndim != 1 or len(angles) < 2 or freq.ndim != 1 or
                power.shape != (len(angles), len(freq), 2)):
            raise ValueError('方向功率模板尺寸无效')
        if (not all(np.all(np.isfinite(x)) for x in (angles, power, freq)) or
                np.any(power < 0) or not np.all(np.diff(freq) > 0) or
                len(np.unique((angles + 180) % 360)) != len(angles)):
            raise ValueError('方向、功率模板和频率必须有限且有效')
        self.angles = (angles + 180) % 360 - 180
        self.mask = (freq >= 300) & (freq <= 12000) & (np.arange(len(freq)) % 4 == 0)
        if np.count_nonzero(self.mask) < 10:
            raise ValueError('有效频点不足')
        self.frequencies = freq[self.mask]
        self.power = np.maximum(power[:, self.mask], 1e-12)
        self.all_bins = len(freq)
        self._dictionaries = {}

    def observe(self, spectra):
        x = np.asarray(spectra)
        if x.ndim != 3 or x.shape[1:] != (self.all_bins, 2) or not np.all(np.isfinite(x)):
            raise ValueError('频谱必须是有限的[时间,频率,双声道]数组')
        if not len(x):
            return None
        p = np.abs(x[:, self.mask]) ** 2
        energy = p.sum(axis=(1, 2))
        if energy.max() <= 1e-12:
            return None
        # Pool powers over active frames; unlike TF voting no W-disjoint
        # assumption is used, but source cross-terms must average out.
        active = energy >= energy.max() * .01
        return p[active].mean(axis=0)

    def dictionaries(self, bandwidth):
        if not np.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError('源频谱带宽必须为有限正数')
        if bandwidth not in self._dictionaries:
            centers = np.array([200, 400, 800, 1400, 2400, 4000, 6000, 8000, 10000, 12000])
            widths = np.array([200, 200, 400, 600, 1000, 1600, 2000, 2000, 2000, 2000]) * bandwidth
            basis = np.exp(-.5 * ((self.frequencies[:, None] - centers[None]) / widths[None]) ** 2)
            # [direction, frequency, ear, smooth-source basis]
            directional = self.power[..., None] * basis[None, :, None, :]
            diffuse = np.repeat(basis[:, None, :], 2, axis=1)
            self._dictionaries[bandwidth] = directional, diffuse
        return self._dictionaries[bandwidth]

    def fit_candidates(self, observation, concentration=1.3, *, iterations=16):
        if observation is None:
            return [{'indices': [], 'log_likelihood': 0., 'mixture_weights': [1.]}]
        directional, diffuse = self.dictionaries(concentration)
        # Frequency-wise observed-power scaling reduces bass dominance while
        # leaving each ear's relative amplitude and the spectral notches intact.
        scale = np.sqrt(np.maximum(observation.mean(axis=-1), observation.max() * 1e-5))
        target = (observation / scale[:, None]).reshape(-1)
        target /= max(float(np.linalg.norm(target)), 1e-30)
        candidates = []
        for count in (0, 1, 2):
            for indices in combinations(range(len(self.angles)), count):
                atoms = [directional[index] for index in indices] + [diffuse]
                design = np.concatenate(atoms, axis=-1).reshape(len(target), -1)
                design /= np.repeat(scale, 2)[:, None]
                norms = np.maximum(np.linalg.norm(design, axis=0), 1e-30)
                design = design / norms[None]
                coefficients, residual = nnls(design, target, maxiter=1000)
                rank = diffuse.shape[-1]
                totals = coefficients.reshape(count + 1, rank).sum(axis=-1)
                totals /= max(float(totals.sum()), 1e-30)
                candidates.append({'indices': list(indices), 'log_likelihood': -float(residual ** 2),
                    'mixture_weights': totals.tolist()})
        return candidates

    def select(self, candidates, penalty=.03):
        # Shares the generic penalized finite-set selection; score is negative
        # NNLS residual, not a statistical likelihood.
        return SpatialMixture.select(self, candidates, penalty)
