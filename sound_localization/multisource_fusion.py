"""Experimental score fusion; the fused utility is not a log probability."""
from __future__ import annotations

import math


def fuse_candidates(spatial, spectral, spatial_weight):
    if not math.isfinite(spatial_weight) or not 0 <= spatial_weight <= 1:
        raise ValueError('空间评分权重必须在0至1之间')
    a = {tuple(c['indices']): c for c in spatial}
    b = {tuple(c['indices']): c for c in spectral}
    if len(a) != len(spatial) or len(b) != len(spectral) or a.keys() != b.keys():
        raise ValueError('两个模型必须具有相同且不重复的候选集合')
    result = []
    for key in a:
        left, right = a[key], b[key]
        score_a, score_b = left['log_likelihood'], right['log_likelihood']
        if not math.isfinite(score_a) or not math.isfinite(score_b):
            raise ValueError('候选评分必须有限')
        score = spatial_weight * score_a + (1 - spatial_weight) * score_b
        result.append({'indices': list(key), 'log_likelihood': score,
            'mixture_weights': left['mixture_weights'] if spatial_weight >= .5 else right['mixture_weights'],
            'score_components': {'spatial_log_likelihood': score_a, 'negative_regularized_covariance_loss': score_b}})
    return result
