"""Experimental history-constrained current activity on discrete candidates.

Historical directions are inferred from the same stream, never source labels.
This stateless policy is not a particle filter or a complete tracking system.
Source births, motion, pose epochs and real activity calibration remain external.
"""
from __future__ import annotations

import math
import numpy as np


def select_current_activity(model, current_candidates, history_angles, *,
                            keep_all_singletons=True, first_source_cost=.03,
                            second_source_cost=.03):
    """Use current fit utilities; history only restricts permitted pairs.

    With all singletons enabled and equal .03 costs, any unrestricted current
    zero/single winner remains available and unchanged. A historical pair is
    allowed, never forced active. Lower second-source cost is an uncalibrated
    sensitivity control, not a prior probability or source-power threshold.
    """
    if (not all(math.isfinite(v) and v > 0 for v in (first_source_cost, second_source_cost)) or
            not current_candidates):
        raise ValueError('活动判断需要有效候选和正代价')
    angles = np.asarray(history_angles, float)
    if angles.ndim != 1 or len(angles) > 2 or not np.all(np.isfinite(angles)):
        raise ValueError('历史方位需要是推断得到的0至2个有限角度')
    indices = []
    for angle in (angles + 180) % 360 - 180:
        found = np.flatnonzero(np.isclose(model.angles, angle, rtol=0, atol=1e-8))
        if len(found) != 1 or int(found[0]) in indices:
            raise ValueError('历史方位必须唯一且来自同一角度字典')
        indices.append(int(found[0]))
    historical = set(indices)
    allowed = []
    has_zero = False
    for candidate in current_candidates:
        current = candidate['indices']
        if (len(current) > 2 or len(set(current)) != len(current) or
                any(type(i) is not int or not 0 <= i < len(model.angles) for i in current) or
                not math.isfinite(candidate['log_likelihood'])):
            raise ValueError('当前候选索引或评分无效')
        has_zero |= len(current) == 0
        if (keep_all_singletons and len(current) <= 1) or set(current) <= historical:
            cost = 0 if not current else first_source_cost + (len(current) - 1) * second_source_cost
            allowed.append((candidate['log_likelihood'] - cost, candidate))
    if not has_zero or not allowed:
        raise ValueError('当前候选缺少历史允许的零源状态')
    allowed.sort(key=lambda item: item[0], reverse=True)
    score, best = allowed[0]
    result = model.select([best], first_source_cost)
    result.update(penalized_log_likelihood=score,
        selection_margin_not_probability=score - allowed[1][0] if len(allowed) > 1 else None,
        history_angles=((angles + 180) % 360 - 180).tolist(),
        history_source_count=len(historical), current_activity_from_current_fit=True,
        all_current_singletons_available=bool(keep_all_singletons),
        first_source_cost=first_source_cost, second_source_extra_cost=second_source_cost,
        allowed_current_states=len(allowed), historical_pair_available=len(historical) == 2,
        current_fit_utility=best['log_likelihood'])
    return result
