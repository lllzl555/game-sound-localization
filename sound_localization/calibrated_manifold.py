"""Experimental continuous interaural transfer ratios from single-source templates.

No absolute HRTF or source waveform is recovered. Common per-TF phase/gain
is a gauge and is discarded. Interaural log gain, low-frequency delay and
delay-stripped residual phase are interpolated around the circle. Rank-one
steering is retained: convex covariance interpolation would itself resemble
a two-source mixture. Native template uncertainty is not modeled here.
"""
from __future__ import annotations

import numpy as np


class CalibratedSpatialManifold:
    def __init__(self, angles_deg, steering, *, sample_rate=48000, nfft=2048):
        angles, q = np.asarray(angles_deg, float), np.asarray(steering, complex)
        if (angles.ndim != 1 or len(angles) < 4 or q.shape != (len(angles), nfft // 2 + 1, 2)
                or not all(np.all(np.isfinite(a)) for a in (angles, q)) or sample_rate < 1000):
            raise ValueError('连续标定模板尺寸或数值无效')
        angles = (angles + 180) % 360 - 180
        order = np.argsort(angles)
        angles, q = angles[order], q[order]
        gaps = np.diff(np.r_[angles, angles[0] + 360])
        if np.any(gaps < 1e-6) or np.any(gaps > 45 + 1e-6):
            raise ValueError('方向重复或标定间隔超过45度')
        norms = np.linalg.norm(q, axis=-1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError('空间向量不可为零')
        q = q / norms
        self.sample_rate, self.nfft = sample_rate, nfft
        self.freqs = np.fft.rfftfreq(nfft, 1 / sample_rate)
        self.angles = angles
        magnitude = np.maximum(np.abs(q), 1e-8)
        self.log_ratio = np.log(magnitude[..., 1] / magnitude[..., 0])
        phase = np.angle(q[..., 1] * q[..., 0].conj())
        delays = []
        for i in range(len(angles)):
            valid = ((self.freqs >= 300) & (self.freqs <= 1500) &
                     (np.min(magnitude[i], axis=-1) > 1e-6))
            if np.count_nonzero(valid) >= 4:
                unwrapped = np.unwrap(phase[i])
                slope = np.polyfit(self.freqs[valid], unwrapped[valid], 1,
                                   w=np.prod(magnitude[i, valid], axis=-1))[0]
                delay = float(np.clip(-slope / (2 * np.pi), -.0015, .0015))
            else:
                delay = 0.
            delays.append(delay)
        self.delays = np.asarray(delays)
        self.residual_phase = np.angle(np.exp(1j * (phase + 2 * np.pi * self.delays[:, None] * self.freqs[None])))
        self.extended = np.r_[angles[-1] - 360, angles, angles[0] + 360]
        self.indices = np.r_[len(angles) - 1, np.arange(len(angles)), 0]
        self.metadata = dict(interpolation='interaural_log_gain_delay_and_residual_phase',
            native_angles_deg=angles.tolist(), fitted_interaural_delay_s=self.delays.tolist(),
            delay_fit_hz=[300, 1500], delay_limit_s=.0015, ratio_magnitude_floor=1e-8,
            recovered_absolute_hrtf=False, native_diffuse_covariance_retained=False,
            warning='Interpolated game transfer ratios; delay is a fitted phase slope, not a physical measurement.')

    def transfer_samples(self, angles_deg, frequency_indices):
        angles, bins = np.asarray(angles_deg, float), np.asarray(frequency_indices)
        if (not np.all(np.isfinite(angles)) or bins.dtype.kind not in 'iu' or
                np.any(bins < 0) or np.any(bins >= len(self.freqs))):
            raise ValueError('方向或频率索引无效')
        angles, bins = np.broadcast_arrays((angles + 180) % 360 - 180, bins)
        right = np.clip(np.searchsorted(self.extended, angles, side='right'), 1, len(self.extended) - 1)
        left = right - 1
        t = (angles - self.extended[left]) / (self.extended[right] - self.extended[left])
        i, j = self.indices[left], self.indices[right]
        gain = (1 - t) * self.log_ratio[i, bins] + t * self.log_ratio[j, bins]
        residual = self.residual_phase[i, bins]
        delta = np.angle(np.exp(1j * (self.residual_phase[j, bins] - residual)))
        delay = (1 - t) * self.delays[i] + t * self.delays[j]
        phase = residual + t * delta - 2 * np.pi * self.freqs[bins] * delay
        ratio = np.exp(gain + 1j * phase)
        pair = np.stack((np.ones_like(ratio), ratio), axis=-1)
        return pair / np.sqrt(np.sum(np.abs(pair) ** 2, axis=-1, keepdims=True))

    def transfer(self, angles_deg):
        a = np.atleast_1d(np.asarray(angles_deg, float))
        if a.ndim != 1:
            raise ValueError('完整方向查询必须是一维')
        return self.transfer_samples(a[:, None], np.arange(len(self.freqs))[None])

    steering = transfer
