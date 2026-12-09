"""Offline recent-direction persistence, independent of source-count inference.

This is an exact-direction evidence cache, not source identity association or
motion tracking. Up to two CURRENT directions may update it; successive outputs
can leave more than two recent directions. That condition is exposed, not capped.
No GUI or live worker imports this experimental component.
"""
from __future__ import annotations

import math

from .projection import marker_strength


def timestamp(value):
    if type(value) is not int or value < 0:
        raise ValueError('声音时间需要非负整数纳秒')
    return value


class RecentDirectionMarkers:
    def __init__(self, *, hold_ms=350, expire_ms=650):
        if not all(math.isfinite(v) for v in (hold_ms, expire_ms)) or not 0 <= hold_ms < expire_ms:
            raise ValueError('近期方向保持/过期时间无效')
        self.hold_ms, self.expire_ms = hold_ms, expire_ms
        self.epoch = None
        self._used_epochs = set()
        self._markers = {}
        self._now = 0
        self._last_evidence = -1

    def reset(self, epoch, *, now_ns=0):
        timestamp(now_ns)
        if not isinstance(epoch, str) or not epoch or epoch in self._used_epochs:
            raise ValueError('重置需要新的非空采集/朝向代次标识')
        self.epoch = epoch
        self._used_epochs.add(epoch)
        self._markers.clear()
        self._now, self._last_evidence = now_ns, -1

    def _advance(self, now_ns):
        timestamp(now_ns)
        if self.epoch is None or now_ns < self._now:
            raise ValueError('需要有效代次和单调递增的显示时间')
        self._now = now_ns
        self._markers = {angle: marker for angle, marker in self._markers.items()
                         if marker_strength(marker, now_ns, self.hold_ms, self.expire_ms) > 0}

    def update(self, angles, *, evidence_end_ns, now_ns, epoch, evidence_scope):
        """Refresh only directions in a current-window estimate, never history.

        Evidence time is the current audio-window end, NOT the last exact shot.
        Completion latency therefore consumes persistence instead of extending
        it. Old/duplicate results and prior epochs cannot revive a marker.
        """
        timestamp(evidence_end_ns)
        timestamp(now_ns)
        if evidence_end_ns > now_ns:
            raise ValueError('声音证据时间不能晚于接收时间')
        supplied = list(angles)
        if len(supplied) > 2 or any(not math.isfinite(a) for a in supplied):
            raise ValueError('一次当前估计需要0至2个有限角度')
        normalized = [round((a + 180) % 360 - 180, 8) for a in supplied]
        if len(set(normalized)) != len(normalized):
            raise ValueError('一次当前估计中的方向不能重复')
        self._advance(now_ns)
        if epoch != self.epoch:
            return dict(applied=False, reason='stale_epoch', refreshed=0)
        if evidence_scope != 'current_200ms_activity':
            return dict(applied=False, reason='current_evidence_required', refreshed=0)
        if evidence_end_ns <= self._last_evidence:
            return dict(applied=False, reason='old_or_duplicate_evidence', refreshed=0)
        self._last_evidence = evidence_end_ns
        if now_ns - evidence_end_ns >= self.expire_ms * 1e6:
            return dict(applied=False, reason='expired_before_receipt', refreshed=0)
        for angle in normalized:
            self._markers[angle] = dict(status='ok', accepted=True, azimuth_deg=angle,
                freshness_time_ns=evidence_end_ns, epoch=epoch,
                freshness_basis='current_audio_window_end_not_exact_shot')
        return dict(applied=True, reason='current_evidence', refreshed=len(normalized))

    def snapshot(self, now_ns):
        self._advance(now_ns)
        return [dict(marker, strength=marker_strength(marker, now_ns, self.hold_ms, self.expire_ms))
                for _, marker in sorted(self._markers.items())]
