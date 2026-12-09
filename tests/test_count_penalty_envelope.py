from types import SimpleNamespace
import json

import numpy as np
import pytest

from tools.diagnose_count_penalty import count_at_penalty, count_intervals, common_penalty_interval, penalty_probes
from sound_localization.multisource import SpatialMixture


def test_middle_count_can_be_skipped_due_to_zero_vs_two_intersection():
    r = [1., .7, .2]
    assert not count_intervals(r)[1]['exists']
    assert count_at_penalty(r, .399) == 2
    assert count_at_penalty(r, .4) == 0
    json.dumps(count_intervals(r), allow_nan=False)


def test_incompatible_single_and_pair_intervals_have_no_shared_penalty():
    result = common_penalty_interval([[1., .2, .17], [1., .2, .199]], [1, 2])
    assert not result['exists']
    assert result['lower'] == pytest.approx(.03)
    assert result['upper'] == pytest.approx(.001)
    feasible = common_penalty_interval([[1., .2, .19], [1., .6, .2]], [1, 2])
    assert feasible['exists']
    p = (feasible['lower'] + feasible['upper']) / 2
    assert count_at_penalty([1., .2, .19], p) == 1
    assert count_at_penalty([1., .6, .2], p) == 2
    with pytest.raises(ValueError):
        common_penalty_interval([[1., .2, .19]], [1, 2])


def test_analytic_choice_matches_production_selection_and_is_monotone():
    rng = np.random.default_rng(81)
    model = SimpleNamespace(angles=np.array([-90., 90.]))
    for _ in range(20):
        losses = np.sort(rng.uniform(0, 1, 3))[::-1]
        candidates = [dict(indices=list(range(k)), log_likelihood=-float(losses[k]), mixture_weights=[1.]) for k in (0, 1, 2)]
        selected = []
        for penalty in np.linspace(.0001, 1.1, 40):
            actual = SpatialMixture.select(model, candidates, penalty)['source_count']
            assert count_at_penalty(losses, penalty) == actual
            selected.append(actual)
        assert all(a >= b for a, b in zip(selected, selected[1:]))


def test_all_open_regions_cover_dense_penalty_configurations():
    losses = [[1., .3, .1], [.8, .6, .5]]
    probes = penalty_probes(losses)
    configs = {tuple(count_at_penalty(r, p['penalty']) for r in losses) for p in probes}
    for penalty in np.linspace(.0001, 2., 3000):
        assert tuple(count_at_penalty(r, penalty) for r in losses) in configs
    with pytest.raises(ValueError):
        count_at_penalty([1., .2, .5], .03)
