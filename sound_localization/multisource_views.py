"""Combine finite direction-set evidence under known listener yaw changes."""
from __future__ import annotations

from itertools import combinations

import numpy as np


def pool_view_candidates(angles_deg, views, yaws_deg):
    angles, yaws = np.asarray(angles_deg, float), np.asarray(yaws_deg, float)
    if (angles.ndim != 1 or len(angles) < 2 or len(views) != len(yaws) or not len(views) or
            not np.all(np.isfinite(angles)) or not np.all(np.isfinite(yaws)) or
            len(np.unique((angles + 180) % 360)) != len(angles)):
        raise ValueError('方向与朝向观测必须有效且一一对应')
    lookup, permutations = [], []
    for view, yaw in zip(views, yaws):
        mapping = {}
        for i, world in enumerate(angles):
            delta = np.abs((angles - (world - yaw) + 180) % 360 - 180)
            local = int(np.argmin(delta))
            if delta[local] > 1e-6:
                raise ValueError('当前有限网格不支持该转角；不能直接四舍五入朝向')
            mapping[i] = local
        table = {tuple(c['indices']): c for c in view}
        if not table or len(table) != len(view):
            raise ValueError('观测候选不可为空或重复')
        lookup.append(table)
        permutations.append(mapping)
    result = []
    for count in (0, 1, 2):
        for indices in combinations(range(len(angles)), count):
            score, prior = 0., np.zeros(count + 1)
            for table, mapping in zip(lookup, permutations):
                local_indices = [mapping[i] for i in indices]
                key = tuple(sorted(local_indices))
                candidate = table.get(key)
                if candidate is None:
                    # A silent view has no evidence for or against any set.
                    if set(table) != {()}:
                        raise ValueError('观测缺少必要的方向集合候选')
                    candidate = table[()]
                    weights = [0.] * count + [1.]
                else:
                    local_prior = candidate['mixture_weights']
                    weights = [local_prior[key.index(i)] for i in local_indices] + [local_prior[-1]]
                if not np.isfinite(candidate['log_likelihood']):
                    raise ValueError('候选评分必须有限')
                score += candidate['log_likelihood']
                prior += weights
            result.append({'indices': list(indices), 'log_likelihood': score / len(views),
                           'mixture_weights': (prior / len(views)).tolist()})
    return result
