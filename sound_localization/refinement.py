"""Experimental event/spectral/HRTF-bank refinement, with calibration kept separate.

Spectral preprocessing follows the cue-separation idea of Hammond & Jackson,
ICASSP 2018: suppress rapid fluctuations and broad source-envelope components
before comparing monaural spectral peaks/notches. This is an engineering
adaptation, not a reproduction of every masking stage in that paper.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.fft import dct, idct
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import find_peaks
from scipy.special import expit

from .continuous import ContinuousConfig, HorizontalHRTF
from .features import FeatureFrame, angular_error, wrap_angle


def spectral_shape(power, frequencies, *, first_coefficient=2, last_coefficient=8):
    """DCT-liftered, smoothed per-ear log spectrum; last two axes are f/ear."""
    mask = frequencies <= 11000
    p = np.asarray(power)[..., mask, :]
    floor = np.maximum(np.max(p, axis=-2, keepdims=True) * 1e-8, 1e-30)
    log_magnitude = .5 * np.log(np.maximum(p, floor))
    smooth = gaussian_filter1d(log_magnitude, 450 / (frequencies[1] - frequencies[0]), axis=-2, mode="nearest")
    coefficients = dct(smooth, type=2, axis=-2, norm="ortho")
    filtered = np.zeros_like(coefficients)
    filtered[..., first_coefficient:last_coefficient + 1, :] = coefficients[..., first_coefficient:last_coefficient + 1, :]
    shape = idct(filtered, type=2, axis=-2, norm="ortho")
    compare = frequencies[mask] >= 4000
    shape = shape[..., compare, :]
    scale = np.sqrt(np.mean(shape ** 2, axis=-2, keepdims=True))
    return shape / np.maximum(scale, 1e-10)


def front_back_features(power, frequencies):
    """Level-invariant source-envelope and interaural shape features, no event label."""
    mask = frequencies <= 12000
    p = np.asarray(power)[mask]
    floor = np.maximum(np.max(p, axis=0, keepdims=True) * 1e-8, 1e-30)
    log_magnitude = .5 * np.log(np.maximum(p, floor))
    smooth = gaussian_filter1d(log_magnitude, 200 / (frequencies[1] - frequencies[0]), axis=0, mode="nearest")
    c = dct(smooth, axis=0, norm="ortho") / math.sqrt(len(smooth))
    common = np.mean(c, axis=1)
    difference = c[:, 1] - c[:, 0]
    return np.r_[common[2:16], difference[:10]]


def select_onsets(frames: list[FeatureFrame], *, duration_ms=80, separation_ms=180, hop_ms=10):
    if not frames:
        return []
    energy = np.array([(10 ** (f.row["rms_l_dbfs"] / 10) + 10 ** (f.row["rms_r_dbfs"] / 10)) / 2 for f in frames])
    level = 10 * np.log10(np.maximum(energy, 1e-24))
    magnitude = np.stack([np.abs(f.spectrum) for f in frames])
    previous = np.concatenate((np.zeros_like(magnitude[:1]), magnitude[:-1]))
    flux = np.sum(np.maximum(magnitude - previous, 0), axis=(1, 2)) / np.maximum(np.sum(magnitude, axis=(1, 2)), 1e-24)
    floor_db = float(np.quantile(level, .2))
    score = flux * np.maximum(level - floor_db - 3, 0)
    center = float(np.median(score))
    mad = float(np.median(np.abs(score - center)))
    peaks, _ = find_peaks(score, height=max(center + 3 * mad, .5),
                          prominence=max(2 * mad, .3), distance=max(1, round(separation_ms / hop_ms)))
    peaks = list(peaks)
    if score[0] > max(center + 3 * mad, .5):
        peaks.insert(0, 0)
    groups = []
    duration = max(3, round(duration_ms / hop_ms))
    for peak in peaks:
        if level[peak] < max(-65, floor_db + 6):
            continue
        begin = max(0, peak - 1)
        group = [i for i in range(begin, min(len(frames), begin + duration))
                 if frames[i].usable and frames[i].row["segment"] == frames[peak].row["segment"]]
        if len(group) >= 3:
            groups.append(group)
    return groups


@dataclass
class Observation:
    covariance: np.ndarray
    weights: np.ndarray
    shape: np.ndarray
    classifier_features: np.ndarray
    info: dict


def observe(frames: list[FeatureFrame], frequencies, mode="activity", config=None) -> Observation:
    config = config or ContinuousConfig()
    valid = np.array([f.usable for f in frames])
    if np.count_nonzero(valid) < 5:
        raise ValueError("有效窗口不足")
    spectra = np.stack([f.spectrum for f in frames])
    energy = np.array([(10 ** (f.row["rms_l_dbfs"] / 10) + 10 ** (f.row["rms_r_dbfs"] / 10)) / 2 for f in frames])
    floor = float(np.quantile(energy[valid], config.floor_quantile))
    gate = max(10 ** (config.features.min_dbfs / 10), floor * 10 ** (config.activity_rise_db / 10))
    active = np.flatnonzero(valid & (energy >= gate))
    steady = len(active) < 5
    if steady:
        active = np.flatnonzero(valid)
    detected = select_onsets(frames, hop_ms=config.features.hop_ms) if mode == "onset" else []
    groups = detected if detected else [active.tolist()]
    if mode == "activity":
        groups = [active.tolist()]
    covariances, powers = [], []
    for group in groups:
        y = spectra[group]
        covariance = np.einsum("tfc,tfd->fcd", y, y.conj(), optimize=True) / len(y)
        covariances.append(covariance)
        powers.append(np.diagonal(covariance, axis1=1, axis2=2).real)
    if mode == "onset" and detected:
        # Equal-event pooling stops a nearby/loud footstep dominating the clip.
        normalized = [c / np.maximum(np.trace(c, axis1=1, axis2=2).real[:, None, None], 1e-30)
                      for c in covariances]
        covariance = np.mean(normalized, axis=0)
        powers_for_shape = np.mean([p / max(float(np.sum(p)), 1e-30) for p in powers], axis=0)
    else:
        covariance = covariances[0]
        powers_for_shape = powers[0]
    raw_power = np.mean(powers, axis=0)
    raw_trace = np.maximum(np.sum(raw_power, axis=1), 1e-30)
    trace = np.maximum(np.trace(covariance, axis1=1, axis2=2).real, 1e-30)
    coherence = np.clip(np.abs(covariance[:, 0, 1]) ** 2 /
                        np.maximum(covariance[:, 0, 0].real * covariance[:, 1, 1].real, 1e-30), 0, 1)
    if not steady:
        quiet = spectra[valid & (energy <= floor)]
        noise_power = np.mean(np.sum(np.abs(quiet) ** 2, axis=-1), axis=0)
        snr = np.clip(1 - noise_power / raw_trace, 0, 1)
    else:
        snr = np.ones_like(trace)
    mask = ((frequencies >= config.features.low_hz) & (frequencies <= config.features.high_hz) &
            (raw_trace >= np.max(raw_trace) * 1e-5))
    weights = coherence * snr * mask
    octave = np.floor(np.log2(np.maximum(frequencies, 1) / config.features.low_hz)).astype(int)
    for band in np.unique(octave[mask]):
        selected = mask & (octave == band)
        weights[selected] /= max(int(np.count_nonzero(selected)), 1)
    if np.sum(weights) <= 1e-8:
        raise ValueError("有效空间特征不足")
    weights /= np.sum(weights)
    return Observation(covariance / trace[:, None, None], weights,
                       spectral_shape(powers_for_shape, frequencies),
                       front_back_features(powers_for_shape, frequencies),
                       {"mode": mode, "onsets": len(detected), "groups_used": len(groups),
                        "selected_windows": len(set(i for group in groups for i in group)),
                        "total_windows": len(frames), "fallback_to_activity": mode == "onset" and not detected,
                        "event_start_s": [frames[g[0]].row["start_s"] for g in groups]})


class ProfileModel:
    def __init__(self, hrtf: HorizontalHRTF, step=2):
        self.hrtf = hrtf
        self.angles = np.linspace(-180, 180, math.ceil(360 / step), endpoint=False)
        self.step = 360 / len(self.angles)
        transfer = hrtf.transfer(self.angles)
        q = transfer / np.sqrt(np.maximum(np.sum(np.abs(transfer) ** 2, axis=-1, keepdims=True), 1e-30))
        self.left = np.abs(q[:, :, 0]) ** 2
        self.right = np.abs(q[:, :, 1]) ** 2
        self.cross = np.conj(q[:, :, 0]) * q[:, :, 1]
        self.shapes = spectral_shape(np.abs(transfer) ** 2, hrtf.freqs)

    def profiles(self, observation: Observation):
        c, w = observation.covariance, observation.weights
        interaural = np.clip(1 - (self.left @ (c[:, 0, 0].real * w) + self.right @ (c[:, 1, 1].real * w)
                                 + 2 * (self.cross @ (c[:, 0, 1] * w)).real), 0, 1)
        spectral = np.mean((self.shapes - observation.shape[None]) ** 2, axis=(1, 2)) / 4
        return interaural, spectral

    def loss(self, angle, observation: Observation, spectral_weight=0):
        transfer = self.hrtf.transfer([angle])[0]
        q = transfer / np.sqrt(np.maximum(np.sum(np.abs(transfer) ** 2, axis=-1, keepdims=True), 1e-30))
        c, w = observation.covariance, observation.weights
        projection = np.abs(q[:, 0]) ** 2 * c[:, 0, 0].real + np.abs(q[:, 1]) ** 2 * c[:, 1, 1].real
        projection += 2 * (np.conj(q[:, 0]) * c[:, 0, 1] * q[:, 1]).real
        value = float(np.clip(1 - np.sum(w * projection), 0, 1))
        if spectral_weight:
            shape = spectral_shape(np.abs(transfer) ** 2, self.hrtf.freqs)
            value += spectral_weight * float(np.mean((shape - observation.shape) ** 2) / 4)
        return value

    def predict(self, observation: Observation, spectral_weight=0):
        interaural, spectral = self.profiles(observation)
        curve = interaural + spectral_weight * spectral
        candidates = []
        local = [i for i in range(len(curve)) if curve[i] <= curve[i - 1] and curve[i] <= curve[(i + 1) % len(curve)]]
        # Independently preserve front and rear optima for the second-stage head.
        for rear in (False, True):
            indices = [i for i in local if (abs(self.angles[i]) > 90) == rear]
            if not indices:
                indices = [int(np.argmin(np.where((np.abs(self.angles) > 90) == rear, curve, np.inf)))]
            for i in sorted(indices, key=lambda x: curve[x])[:2]:
                center = self.angles[i]
                # Bound optimization to one hemisphere; lateral boundaries are
                # shared by the two branches and evaluated explicitly below.
                low, high = center - self.step, center + self.step
                if not rear:
                    low, high = max(low, -90), min(high, 90)
                elif center > 0:
                    low = max(low, 90)
                else:
                    high = min(high, -90)
                result = minimize_scalar(lambda a: self.loss(a, observation, spectral_weight),
                                         bounds=(low, high), method="bounded", options={"xatol": .02})
                angle = math.degrees(wrap_angle(math.radians(float(result.x))))
                candidates.append({"angle": angle, "loss": self.loss(angle, observation, spectral_weight), "rear": rear})
            for angle in (-90., 90.):
                candidates.append({"angle": angle, "loss": self.loss(angle, observation, spectral_weight), "rear": rear})
        front = min((c for c in candidates if not c["rear"]), key=lambda c: c["loss"])
        back = min((c for c in candidates if c["rear"]), key=lambda c: c["loss"])
        best = min((front, back), key=lambda c: c["loss"])
        return {"angle": best["angle"], "loss": best["loss"],
                "front": front["angle"], "back": back["angle"],
                "front_loss": front["loss"], "back_loss": back["loss"],
                "profile": curve.tolist(), "spectral_weight": spectral_weight}


class FrontBackHead:
    def fit(self, features, angles_deg, regularization=.5):
        angles = np.radians(angles_deg)
        keep = np.abs(np.cos(angles)) > .05
        x = np.asarray(features)[keep]
        y = (np.cos(angles[keep]) < 0).astype(float)
        if len(x) < 4 or len(np.unique(y)) < 2:
            raise ValueError("前后判别训练集需含前后两类，且排除正侧方")
        self.center = np.mean(x, axis=0)
        self.scale = np.maximum(np.std(x, axis=0), .02)
        z = (x - self.center) / self.scale
        sample_weights = np.where(y > .5, .5 / np.mean(y > .5), .5 / np.mean(y < .5))
        def objective(parameters):
            weights, bias = parameters[:-1], parameters[-1]
            score = z @ weights + bias
            terms = np.logaddexp(0, score) - y * score
            value = float(np.mean(sample_weights * terms) + regularization * np.dot(weights, weights) / 2 + .001 * bias * bias)
            residual = sample_weights * (expit(score) - y) / len(y)
            gradient = np.r_[z.T @ residual + regularization * weights, np.sum(residual) + .002 * bias]
            return value, gradient
        fit = minimize(objective, np.zeros(z.shape[1] + 1), jac=True, method="L-BFGS-B")
        if not fit.success and np.linalg.norm(fit.jac) > 1e-3:
            raise ValueError("前后分类器优化没有收敛")
        self.weights, self.bias = fit.x[:-1], float(fit.x[-1])
        self.regularization = regularization
        return self

    def predict(self, features):
        z = (np.asarray(features) - self.center) / self.scale
        return expit(z @ self.weights + self.bias)

    def to_dict(self):
        return {"center": self.center.tolist(), "scale": self.scale.tolist(), "weights": self.weights.tolist(),
                "bias": self.bias, "regularization": self.regularization,
                "score_note": "regularized classification score, not calibrated probability"}


def lateral_gain_fit(predicted_deg, truth_deg):
    predicted = np.arcsin(np.sin(np.radians(predicted_deg)))
    truth = np.arcsin(np.sin(np.radians(truth_deg)))
    denom = float(np.dot(predicted, predicted))
    return float(np.clip(np.dot(predicted, truth) / denom, .75, 1.35)) if denom > 1e-12 else 1.


def apply_lateral_gain(angles_deg, gain):
    a = np.radians(angles_deg)
    lateral = np.clip(np.arcsin(np.sin(a)) * gain, -math.pi / 2, math.pi / 2)
    corrected = np.where(np.cos(a) >= 0, lateral, math.pi - lateral)
    return (np.degrees(corrected) + 180) % 360 - 180


def ensemble_predict(models, observation, spectral_weight=0):
    components = [model.profiles(observation) for model in models]
    curve = np.median(np.stack([a + spectral_weight * b for a, b in components]), axis=0)
    angles, step = models[0].angles, models[0].step
    def objective(angle):
        return float(np.median([model.loss(angle, observation, spectral_weight) for model in models]))
    local = [i for i in range(len(curve)) if curve[i] <= curve[i - 1] and curve[i] <= curve[(i + 1) % len(curve)]]
    candidates = []
    for i in sorted(local, key=lambda x: curve[x])[:5]:
        result = minimize_scalar(objective, bounds=(angles[i] - step, angles[i] + step),
                                 method="bounded", options={"xatol": .02})
        angle = math.degrees(wrap_angle(math.radians(float(result.x))))
        candidates.append((objective(angle), angle))
    best = min(candidates)
    return {"angle": best[1], "loss": best[0], "profile": curve.tolist()}
