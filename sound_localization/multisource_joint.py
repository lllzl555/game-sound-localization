"""Pool TF observations into a fixed world frame before spatial EM fitting."""
from __future__ import annotations

import numpy as np

from .multisource import SpatialObservation


def joint_spatial_observation(angles_deg, observations, yaws_deg):
    angles, yaws = np.asarray(angles_deg, float), np.asarray(yaws_deg, float)
    if (angles.ndim != 1 or len(angles) < 2 or len(observations) != len(yaws) or not len(observations) or
            not np.all(np.isfinite(angles)) or not np.all(np.isfinite(yaws))):
        raise ValueError('方向与朝向观测必须有效且一一对应')
    projections, weights, frames = [], [], 0
    for observation, yaw in zip(observations, yaws):
        if observation.projection.shape != (len(angles), len(observation.weights)):
            raise ValueError('观测方向维数不匹配')
        mapping = []
        for world in angles:
            delta = np.abs((angles - (world - yaw) + 180) % 360 - 180)
            index = int(np.argmin(delta))
            if delta[index] > 1e-6:
                raise ValueError('当前有限网格不支持该朝向，不可四舍五入')
            mapping.append(index)
        if len(observation.weights):
            projections.append(observation.projection[mapping])
            weights.append(observation.weights / max(float(observation.weights.sum()), 1e-30))
            frames += observation.active_frames
    if not weights:
        return SpatialObservation(np.empty((len(angles), 0)), np.empty(0), 0)
    return SpatialObservation(np.concatenate(projections, axis=1), np.concatenate(weights) / len(weights), frames)
