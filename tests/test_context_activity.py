from itertools import combinations

import numpy as np
import pytest

from sound_localization.context_activity import select_current_activity
from sound_localization.multisource import SpatialMixture


def model():
    q = np.ones((3, 4, 2), complex)
    return SpatialMixture([-90, 0, 90], q, np.ones(4))


def candidates(utilities):
    result = []
    for count in (0, 1, 2):
        for indices in combinations(range(3), count):
            result.append(dict(indices=list(indices), log_likelihood=utilities.get(indices, -.5),
                               mixture_weights=[1 / (count + 1)] * (count + 1)))
    return result


@pytest.mark.parametrize('history', [[], [-90], [-90, 90]])
@pytest.mark.parametrize('winning', [(), (1,)])
def test_equal_cost_policy_preserves_current_zero_or_single_winner(history, winning):
    m = model()
    current = candidates({winning: 1.})
    expected = m.select(current, .03)
    actual = select_current_activity(m, current, history)
    assert actual['angles'] == expected['angles']
    assert actual['source_count'] == expected['source_count']


def test_historical_pair_is_not_forced_when_second_component_stops():
    m = model()
    active = candidates({(): 0, (0,): .4, (2,): .3, (0, 2): .5})
    stopped = candidates({(): 0, (0,): .4, (2,): -.1, (0, 2): .405})
    assert select_current_activity(m, active, [-90, 90])['angles'] == [-90., 90.]
    assert select_current_activity(m, stopped, [-90, 90])['angles'] == [-90.]


def test_current_single_birth_is_permitted_but_new_pair_needs_history():
    m = model()
    current = candidates({(): 0, (1,): .4, (1, 2): .6, (0, 2): .5})
    assert select_current_activity(m, current, [-90])['angles'] == [0.]
    assert select_current_activity(m, current, [-90, 90])['angles'] == [-90., 90.]
    assert select_current_activity(m, current, [0, 90])['angles'] == [0., 90.]


def test_lower_continuation_cost_can_activate_a_weak_second_component():
    m = model()
    current = candidates({(): 0, (0,): .4, (0, 2): .42})
    assert select_current_activity(m, current, [-90, 90])['source_count'] == 1
    assert select_current_activity(m, current, [-90, 90], second_source_cost=.015)['source_count'] == 2


def test_numeric_silence_remains_zero_even_with_two_historical_directions():
    m = model()
    current = [dict(indices=[], log_likelihood=0., mixture_weights=[1.])]
    assert select_current_activity(m, current, [-90, 90])['source_count'] == 0
    with pytest.raises(ValueError):
        select_current_activity(m, current, [-45])
    with pytest.raises(ValueError):
        select_current_activity(m, current, [90, 90])
    with pytest.raises(ValueError):
        select_current_activity(m, candidates({})[1:], [-90, 90])
