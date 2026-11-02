"""The route: what the driver keeps of the simulator's route messages, and what the model is fed of it.

A route message holds up to 10 points 42 .. 80 m ahead, in the rig frame of its time. RouteMemory keeps every message and merges them into one polyline,
which gives the 200 route numbers the model is fed and the carried route the cruise limit reads. What the PAI track does with the route besides is in
hold.py (a route drawn one lane over at the session start) and takeover.py (a route reversal).
"""
from __future__ import annotations

import numpy as np

from .geometry import finite, in_rig, to_local

N_PT, NF = 40, 5
OFFS = -6.0 + 2.0 * np.arange(N_PT)             # arc offsets (m) of the fed route points from the ego's projection
EXTEND = 1.0                                    # m: a newer message extends the merged polyline with the points beyond its end by more than this


def merge(batches):
    """Polylines in one frame, oldest first -> the oldest followed by every newer one's points beyond its end (along its last segment), or None."""
    M = None
    for B in batches:
        M = extend(M, B)
    return M


def extend(M, B):
    """One step of merge: the merged polyline so far (or None) and the next batch -> the merged polyline."""
    if M is None:
        return B.copy()
    if len(M) < 2:
        return B.copy() if len(B) > 1 else M
    u = M[-1] - M[-2]
    j = np.flatnonzero((B - M[-1]) @ (u / max(np.hypot(*u), 1e-9)) > EXTEND)
    return np.vstack([M, B[j[0]:]]) if len(j) else M


def window(M) -> np.ndarray:
    """Merged polyline in the current rear-axle frame -> (N_PT, NF) float32 per point [valid, x / 20, y / 20, cos(heading), sin(heading)], zeros where
    the polyline does not cover the offset. The ego's arc is its projection, extrapolated along the first or last segment before or beyond the polyline."""
    F = np.zeros((N_PT, NF), np.float32)
    if M is None or len(M) < 2:
        return F
    d = np.diff(M, axis=0)
    L = np.hypot(d[:, 0], d[:, 1])
    keep = L > 1e-6
    if not keep.any():
        return F
    M = np.vstack([M[:1], M[1:][keep]])
    d, L = d[keep], L[keep]
    u = d / L[:, None]
    cum = np.r_[0.0, np.cumsum(L)]
    t = np.clip(-(M[:-1] * u).sum(1), 0.0, L)
    q = M[:-1] + t[:, None] * u
    i = int(np.argmin(np.hypot(q[:, 0], q[:, 1])))
    s_e = cum[i] + t[i]
    if i == 0 and t[0] <= 0.0:
        s_e = float(-(M[0] * u[0]).sum())
    elif i == len(L) - 1 and t[i] >= L[i]:
        s_e = cum[-1] + float(-((M[-1]) * u[-1]).sum())
    s = s_e + OFFS
    ok = (s >= 0.0) & (s <= cum[-1])
    if not ok.any():
        return F
    j = np.clip(np.searchsorted(cum, s[ok], side="right") - 1, 0, len(L) - 1)
    P = M[j] + (s[ok] - cum[j])[:, None] * u[j]
    F[ok] = np.c_[np.ones(ok.sum()), P[:, 0] / 20.0, np.clip(P[:, 1] / 20.0, -4, 4), u[j, 0], u[j, 1]].astype(np.float32)
    return F


class RouteMemory:
    """Every route message of the session (time -> rig-frame waypoints); pose_of(time) gives the local pose of a message, None until it is known.

    The merge is a fold over the messages in time order, so the merged polyline of the last call is kept with what went into it (each message's
    time, version and pose) and only extended while that stays a prefix of what goes in now."""

    def __init__(self):
        self.routes, self.version, self.n = {}, {}, 0
        self.inputs, self.M = [], None

    def add(self, ts: int, wp):
        """A message, or the replacement of one."""
        self.n += 1
        self.routes[int(ts)], self.version[int(ts)] = np.asarray(wp, np.float64).reshape(-1, 2), self.n

    def polyline(self, t0: int, pose_of, anchor):
        """The merged route in the rig frame of anchor, or None."""
        known = [(ts, p) for ts in sorted(self.routes) if ts <= t0 and (p := pose_of(ts)) is not None]
        inputs = [(ts, self.version[ts], np.asarray(p, np.float64).tobytes()) for ts, p in known]
        k = len(self.inputs)
        if inputs[:k] != self.inputs:
            k, self.M = 0, None
        for ts, p in known[k:]:
            wp = finite(self.routes[ts])
            if len(wp):
                self.M = extend(self.M, to_local(p, wp))
        self.inputs = inputs
        return None if self.M is None else in_rig(anchor, self.M)


def command(wp) -> np.ndarray:
    """Rig-frame waypoints -> the turn command, one-hot [left, straight, right, unknown]: the first finite waypoint >= 5 m away, > 2 m to a side."""
    wp = np.asarray(wp, np.float64).reshape(-1, 2)
    k = 3 if not len(wp) else 1
    for x, y in wp:
        if np.hypot(x, y) >= 5.0:
            k = 0 if y > 2.0 else 2 if y < -2.0 else 1
            break
    return np.eye(4, dtype=np.float32)[k]
