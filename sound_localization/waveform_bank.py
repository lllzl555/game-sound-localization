"""Offline stereo waveform recurrence screening, not a source-count estimator.

Only one common lag and signed amplitude are allowed for both ears. Independent
ear alignment or normalization would destroy localization cues and is excluded.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import next_fast_len


def common_phase_surrogate(templates, *, seed=481):
    x = np.asarray(templates, float)
    if x.ndim != 3 or x.shape[-1] != 2 or x.shape[1] < 2 or not np.all(np.isfinite(x)):
        raise ValueError('相位对照需要有限的双声道模板数组')
    z = np.fft.rfft(x, axis=1)
    phase = np.random.default_rng(seed).uniform(-np.pi, np.pi, z.shape[:2])
    phase[:, 0] = 0
    if x.shape[1] % 2 == 0:
        phase[:, -1] = 0
    return np.fft.irfft(z * np.exp(1j * phase)[..., None], n=x.shape[1], axis=1)


class StereoWaveformBank:
    def __init__(self, templates, *, maximum_lag_samples, minimum_energy_retention=.5):
        if np.iscomplexobj(templates):
            raise ValueError('波形模板必须是实数')
        x = np.asarray(templates, float)
        if (x.ndim != 3 or x.shape[-1] != 2 or not len(x) or x.shape[1] < 4 or
                not np.all(np.isfinite(x)) or type(maximum_lag_samples) is not int or
                not 0 <= maximum_lag_samples < x.shape[1] or not 0 < minimum_energy_retention <= 1):
            raise ValueError('双声道波形模板或平移范围无效')
        self.samples = x.shape[1]
        self.nfft = next_fast_len(2 * self.samples - 1)
        self.lags = np.arange(-maximum_lag_samples, maximum_lag_samples + 1)
        self.minimum_retention = minimum_energy_retention
        self.fft = np.fft.rfft(x, n=self.nfft, axis=1)
        power = np.sum(x * x, axis=-1)
        self.prefix = np.concatenate((np.zeros((len(x), 1)), np.cumsum(power, axis=1)), axis=1)
        self.energy = self.prefix[:, -1]
        if np.any(self.energy <= 1e-30):
            raise ValueError('波形模板不能静音')
        self.a_begin = np.maximum(self.lags, 0)
        self.a_end = self.samples + np.minimum(self.lags, 0)
        self.q_begin = np.maximum(-self.lags, 0)
        self.q_end = self.samples - np.maximum(self.lags, 0)
        self.overlap_energy = self.prefix[:, self.a_end] - self.prefix[:, self.a_begin]

    def match(self, query, *, allowed=None):
        if np.iscomplexobj(query):
            raise ValueError('查询波形必须是实数')
        q = np.asarray(query, float)
        if q.shape != (self.samples, 2) or not np.all(np.isfinite(q)):
            raise ValueError('查询波形与模板长度/声道不匹配')
        permitted = np.ones(len(self.energy), bool) if allowed is None else np.asarray(allowed, bool)
        if permitted.shape != self.energy.shape:
            raise ValueError('模板可用掩码尺寸不匹配')
        prefix = np.r_[0., np.cumsum(np.sum(q * q, axis=-1))]
        query_energy = prefix[-1]
        overlap_query = prefix[self.q_end] - prefix[self.q_begin]
        q_fft = np.fft.rfft(q, n=self.nfft, axis=0)
        cross = np.fft.irfft(np.sum(self.fft * q_fft.conj()[None], axis=-1), n=self.nfft, axis=1)
        numerators = cross[:, self.lags % self.nfft]
        denominator = np.sqrt(np.maximum(self.overlap_energy * overlap_query[None], 1e-60))
        valid = ((self.overlap_energy >= self.minimum_retention * self.energy[:, None]) &
                 (overlap_query[None] >= max(query_energy * self.minimum_retention, 1e-30)) & permitted[:, None])
        scores = np.where(valid, np.clip(np.abs(numerators) / denominator, 0, 1), -np.inf)
        positions = np.argmax(scores, axis=1)
        row = np.arange(len(self.energy))
        available = np.any(valid, axis=1)
        best = np.where(available, scores[row, positions], 0.)
        lags = np.where(available, self.lags[positions], 0)
        gains = np.where(available, numerators[row, positions] / np.maximum(self.overlap_energy[row, positions], 1e-30), 0.)
        return dict(scores=best, lags_samples=lags, common_amplitude_fits=gains, available=available)
