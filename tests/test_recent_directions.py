import pytest

from sound_display.recent_directions import RecentDirectionMarkers


def update(markers, angles, stamp, *, arrival=None, epoch='test', scope='current_200ms_activity'):
    return markers.update(angles, evidence_end_ns=round(stamp * 1e9),
                          now_ns=round((stamp if arrival is None else arrival) * 1e9),
                          epoch=epoch, evidence_scope=scope)


def test_one_continuing_direction_does_not_refresh_the_stopped_other():
    markers = RecentDirectionMarkers()
    markers.reset('test')
    update(markers, [-45, 45], .2)
    for stamp in [.4, .6, .8]:
        update(markers, [-45], stamp)
    shown = markers.snapshot(800_000_000)
    assert [r['azimuth_deg'] for r in shown] == [-45, 45]
    assert [r['freshness_time_ns'] for r in shown] == [800_000_000, 200_000_000]
    assert shown[1]['strength'] == pytest.approx(1 / 6)
    assert [r['azimuth_deg'] for r in markers.snapshot(850_000_000)] == [-45]


def test_zero_result_and_repeated_reads_keep_original_hold_and_expiry():
    markers = RecentDirectionMarkers()
    markers.reset('test')
    update(markers, [0], .2)
    assert markers.snapshot(550_000_000)[0]['strength'] == 1
    update(markers, [], .6)
    assert markers.snapshot(700_000_000)[0]['strength'] == pytest.approx(.5)
    assert markers.snapshot(850_000_000) == []


def test_old_duplicate_delayed_and_historical_outputs_cannot_revive_markers():
    markers = RecentDirectionMarkers()
    markers.reset('test')
    update(markers, [-45], .2)
    assert update(markers, [45], .2, arrival=.4)['reason'] == 'old_or_duplicate_evidence'
    assert update(markers, [-90, 90], .5, scope='recent_history_contributors')['reason'] == 'current_evidence_required'
    assert update(markers, [45], .1, arrival=.6)['reason'] == 'old_or_duplicate_evidence'
    assert update(markers, [45], .4, arrival=1.1)['reason'] == 'expired_before_receipt'
    assert markers.snapshot(1_100_000_000) == []


def test_epoch_reset_clears_markers_and_rejects_old_inflight_result():
    markers = RecentDirectionMarkers()
    markers.reset('test')
    update(markers, [180], .2)
    assert markers.snapshot(200_000_000)[0]['azimuth_deg'] == -180
    markers.reset('new', now_ns=300_000_000)
    assert update(markers, [0], .4)['reason'] == 'stale_epoch'
    assert markers.snapshot(400_000_000) == []
    with pytest.raises(ValueError):
        markers.reset('test')


def test_direction_aliases_are_exposed_instead_of_capped_to_make_count_look_correct():
    markers = RecentDirectionMarkers()
    markers.reset('test')
    update(markers, [-45, 45], .2)
    update(markers, [-90, 90], .4)
    assert len(markers.snapshot(400_000_000)) == 4
    with pytest.raises(ValueError):
        update(markers, [0, 90, -90], .5)
    with pytest.raises(ValueError):
        update(markers, [-180, 180], .5)
    with pytest.raises(ValueError):
        update(markers, [0], .6, arrival=.5)
