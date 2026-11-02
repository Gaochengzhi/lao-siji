"""Route hold, PAI track: on a session-start highway route drawn one parallel lane over, the model would be told to change lane at the handoff.

In the first 3 s at >= 20 m/s, 3 messages in a row that fit a parallel line 2.5 .. 4.6 m off the ego fix an offset; every message is then fed moved into
the ego's lane, up to the point where the raw route leaves its own recent chord (a lateral step), fading to 0 over 50 m. The turn command is computed
from the fed points.
"""
from __future__ import annotations

import numpy as np

from ..common import rot, wrap
from .geometry import finite
from .route import RouteMemory

HOLD_T, HOLD_SPEED, HOLD_N = 3.0, 20.0, 3       # s from the first message, m/s, messages in a row
HOLD_A0, HOLD_A1, HOLD_SLOPE, HOLD_DPSI, HOLD_RES = 2.5, 4.6, 0.05, 3.0, 0.35   # the line fit: offset m, slope, deg, residual m
HOLD_PTP = 0.7                                  # m: spread of the offsets on a curved road, with the ego's curvature taken off
HOLD_STEP, HOLD_STEP_LINE, HOLD_CHORD, HOLD_DEV = 1.2, 0.45, 3, 0.6   # the end test: m off the chord (a curved fix, a straight one), route intervals, m
HOLD_TURN, HOLD_FADE = 60.0, 50.0               # deg off the held line that ends the stretch, m of fade


def to_world(wp, pose):
    """Rig-frame points of pose (x, y, yaw) -> local frame, as a matrix product (not bit-equal to geometry.to_local)."""
    return wp @ rot(pose[2]).T + np.asarray(pose[:2], np.float64)


def line_fit(wp):
    """-> (a, b, max residual, heading change deg first -> last segment) of y = a + b x."""
    A = np.c_[np.ones(len(wp)), wp[:, 0]]
    ab = np.linalg.lstsq(A, wp[:, 1], rcond=None)[0]
    d = np.diff(wp, axis=0)
    dpsi = float(np.degrees(abs(np.arctan2(d[-1, 1], d[-1, 0]) - np.arctan2(d[0, 1], d[0, 0]))))
    return float(ab[0]), float(ab[1]), float(np.abs(wp[:, 1] - A @ ab).max()), dpsi


def step_end(W, u, thr: float, n: int = HOLD_CHORD):
    """W a message's points relative to the held line's start, u the line's direction -> the arc along u where the route leaves its own recent chord, or None."""
    d = W[1:] - W[:-1]
    far = np.abs(np.degrees(np.arctan2(d[:, 0] * u[1] - d[:, 1] * u[0], d @ u))) > HOLD_TURN
    if far.any():
        return float(W[int(np.argmax(far)) + 1] @ u)
    for i in range(2 * n, len(W)):
        c = W[i - n] - W[i - 2 * n]
        c = c / max(float(np.hypot(*c)), 1e-9)
        lat = np.abs((W[i - n:i + 1, 0] - W[i - n, 0]) * c[1] - (W[i - n:i + 1, 1] - W[i - n, 1]) * c[0])
        if lat[-1] > thr:
            return float(W[i - n + int(np.argmax(lat > min(thr, HOLD_DEV)))] @ u)
    return None


class RouteHold:
    def __init__(self):
        self.t_first = self.last = self.P0 = self.u = None
        self.run, self.seen = [], []                  # trigger offsets in a row; (ts, pose, raw waypoints) of the window's messages
        self.d, self.closed, self.s_end, self.curved = 0.0, False, np.inf, False

    def observe(self, ts: int, pose, wp) -> bool:
        """One message, before it is fed -> True when it fixes the hold."""
        wp = np.asarray(wp, np.float64).reshape(-1, 2)
        w = finite(wp)
        if self.P0 is not None:
            if len(w):
                s = step_end(to_world(w, pose) - self.P0, self.u, HOLD_STEP if self.curved else HOLD_STEP_LINE)
                self.s_end = self.s_end if s is None else min(self.s_end, s)
            return False
        if self.closed:
            return False
        self.t_first = ts if self.t_first is None else self.t_first
        if (ts - self.t_first) * 1e-6 > HOLD_T:
            self.closed = True
            return False
        v = None if self.last is None else float(np.hypot(*(np.asarray(pose[:2]) - self.last[1][:2]))) / max((ts - self.last[0]) * 1e-6, 1e-3)
        prev, self.last = self.last, (ts, np.asarray(pose, np.float64))
        self.seen.append((ts, np.asarray(pose, np.float64), wp.copy()))
        trig, curved, a = False, False, 0.0
        if v is not None and v >= HOLD_SPEED and len(w) >= 3:
            a, b, res, dpsi = line_fit(w)
            trig = HOLD_A0 <= abs(a) <= HOLD_A1 and abs(b) <= HOLD_SLOPE and dpsi <= HOLD_DPSI and res <= HOLD_RES
            if not trig:                              # a parallel lane on a curved road: the ego's path curvature off the waypoints
                ch = float(np.hypot(*(self.last[1][:2] - prev[1][:2])))
                k = wrap(self.last[1][2] - prev[1][2]) / max(ch, 1e-3) if ch > 0.5 else 0.0
                o = w[:, 1] - k * w[:, 0] ** 2 / 2
                trig, a = HOLD_A0 <= abs(o.mean()) <= HOLD_A1 and np.ptp(o) <= HOLD_PTP, float(o.mean())
                curved = trig
        self.run = self.run + [a] if trig else []
        if len(self.run) < HOLD_N:
            return False
        W = to_world(w, pose)
        self.d, self.P0, self.curved = -float(np.median(self.run[-HOLD_N:])), W[0], curved
        self.u = (W[-1] - W[0]) / max(float(np.hypot(*(W[-1] - W[0]))), 1e-9)
        return True

    def offset(self, p):
        """Local-frame points -> lateral offsets: d up to s_end along the held line, fading to 0 over HOLD_FADE m."""
        if self.P0 is None:
            return np.zeros(len(p))
        s = (np.asarray(p, np.float64) - self.P0) @ self.u
        return self.d * np.clip(1.0 - (s - self.s_end) / HOLD_FADE, 0.0, 1.0)

    def shifted(self, wp, pose):
        """A message's rig-frame waypoints moved along the polyline's left normal by offset(their local position)."""
        wp = np.asarray(wp, np.float64).reshape(-1, 2)
        out, ok = wp.copy(), np.isfinite(wp).all(1)
        if ok.sum() < 2:
            return out
        W = to_world(wp[ok], pose)
        t = np.gradient(W, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        out[ok] = (W + self.offset(W)[:, None] * np.stack([-t[:, 1], t[:, 0]], 1) - np.asarray(pose[:2], np.float64)) @ rot(pose[2])
        return out

    def feed(self, ts: int, pose, memory: RouteMemory) -> None:
        """Message ts of the memory, its pose now known, is replaced by what is fed; a fix re-feeds the window's earlier messages."""
        if self.observe(ts, pose, memory.routes[ts]):
            for ts2, pose2, wp2 in self.seen[:-1]:
                if ts2 in memory.routes:
                    memory.add(ts2, self.shifted(wp2, pose2))
        memory.add(ts, self.shifted(memory.routes[ts], pose))
