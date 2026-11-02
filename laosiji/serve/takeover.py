"""Route takeover, PAI track: through a route reversal the model's plan does not follow the route, so the served path does, from the moment the
reversal is within 15 m along the carried route and its turn run within 30 m, until the route runs with the ego again. Fired on 3 messages in a row
with a point turned back >= 150 deg within 60 m. The speed stays the serving layer's. Once per session.
"""
from __future__ import annotations

import numpy as np

from ..common import wrap
from .geometry import arcs, distinct, finite, in_rig, to_local
from .route import EXTEND

ON_END = 2.0                                    # m: the merged end lies on a newer message when within this of its segments
FIRE_DEG, FIRE_ARC, FIRE_N = 150.0, 60.0, 3     # deg, m, messages in a row
ENGAGE_M, ENGAGE_RUN_M, ENGAGE_DEG, T_FORCED = 15.0, 30.0, 15.0, 1.7   # m to the first bend, m to the turn run, deg off the ego's heading, s of forced replay
RUN_W, RUN_RATE = 12.0, 1.2                     # a turn run ends backward at the last RUN_W m turning slower than RUN_RATE deg/m
ON_DIST, ON_DEG = 3.0, 60.0                     # the ego is on the route
JOIN_G, JOIN_MIN, JOIN_MAX = 1.5, 4.0, 18.0     # Hermite join into the route: s, m, m
OFF_DEG, OFF_ARC, OFF_DIST = 10.0, 30.0, 2.0    # release
LOOK, TANGENT = (4.0, 15.0), 0.3                # m: the lock's arc window behind / ahead; the chord of a served pose's tangent


def nearest(P, q, u=None):
    """Polyline P, point q -> (arc of q's nearest point on P, its distance, side): side -1 = q lies before P's start, +1 beyond its end. With a direction
    u only the segments within 90 deg of it count, and None comes back when there is none."""
    d = np.diff(P, axis=0)
    L = np.hypot(d[:, 0], d[:, 1])
    v = d / L[:, None]
    tr = ((np.asarray(q, np.float64) - P[:-1]) * v).sum(1)
    t = np.clip(tr, 0.0, L)
    D = np.hypot(*(P[:-1] + t[:, None] * v - q).T)
    if u is not None:
        if not (v @ u > 0).any():
            return None
        D = np.where(v @ u > 0, D, np.inf)
    i = int(np.argmin(D))
    return float(L[:i].sum() + t[i]), float(D[i]), -1 if i == 0 and tr[0] < 0 else 1 if i == len(L) - 1 and tr[i] > L[i] else 0


def merge_loops(M, B):
    """route.merge without its fold-back at loops: the batch B extends the memory M from the arc of M's end on B. A batch that starts beyond M's end
    (a gap) is appended whole, one with no segment running with M's end adds nothing."""
    M, B = distinct(M, 1e-6), distinct(B, 1e-6)
    if len(M) < 2:
        return B.copy() if len(B) > 1 else M
    u = (M[-1] - M[-2]) / np.hypot(*(M[-1] - M[-2]))
    if len(B) == 1:
        return np.vstack([M, B]) if nearest(M, B[0])[2] == 1 and (B[0] - M[-1]) @ u > EXTEND else M
    r = nearest(B, M[-1], u)
    if r is None:
        return M
    if r[2] == 0 and r[1] <= ON_END:
        j = np.flatnonzero(arcs(B) > r[0] + EXTEND)
        return np.vstack([M, B[j[0]:]]) if len(j) else M
    start = nearest(M, B[0], B[1] - B[0])
    return np.vstack([M, B]) if r[2] == -1 or (r[2] == 0 and start is not None and start[2] == 1) else M


def hermite(A, hA, B, hB, n: int):
    D = float(np.hypot(*(B - A)))
    t = np.linspace(0.0, 1.0, n)[:, None]
    m0, m1 = D * np.array([np.cos(hA), np.sin(hA)]), D * np.array([np.cos(hB), np.sin(hB)])
    return (2 * t**3 - 3 * t**2 + 1) * A + (t**3 - 2 * t**2 + t) * m0 + (-2 * t**3 + 3 * t**2) * B + (t**3 - t**2) * m1


def heading(X):
    g = np.gradient(X, axis=0)
    return np.arctan2(g[:, 1], g[:, 0])


def reach(X, c):
    """Rig-frame carried route, its arcs -> the distance along it to the first point ENGAGE_DEG off the ego's heading, None when there is none."""
    h = np.degrees(np.abs(wrap(heading(X))))
    near = int(np.argmin(np.hypot(*X.T)))
    on = np.hypot(*X[near]) < ON_DIST and h[near] < ON_DEG
    i0 = near if on else 0
    j = np.flatnonzero(h[i0:] >= ENGAGE_DEG)
    return float((0.0 if on else np.hypot(*X[0])) + c[i0 + j[0]] - c[i0]) if len(j) else None


def run_start(M, c, c_rev: float) -> float:
    """Carried route, its arcs, arc of the fired reversal point -> the arc where the turn run holding it starts."""
    s = np.arange(0.0, c_rev + 1e-6, 1.0)
    w = int(RUN_W)
    if len(s) < w + 3:
        return 0.0
    q = np.c_[np.interp(s, c, M[:, 0]), np.interp(s, c, M[:, 1])]
    d = q[2:] - q[:-2]
    g = np.degrees(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))
    s = s[1:-1]
    sg = np.sign(g[-1] - g[max(len(g) - 1 - w, 0)]) or 1.0
    low = np.flatnonzero((g[w:] - g[:-w]) * sg / RUN_W < RUN_RATE)
    return float(s[w:][low[-1]]) if len(low) else 0.0


def blend(path, Lb: float):
    """Rig-frame path from near the ego -> a Hermite from the ego into the path at arc Lb."""
    c = arcs(path)
    if c[-1] < Lb + 1:
        return path
    j = int(np.searchsorted(c, Lb))
    h = float(np.arctan2(*(path[j + 1] - path[j])[::-1])) if j + 1 < len(path) else 0.0
    return np.vstack([hermite(np.zeros(2), 0.0, path[j], h, 16), path[j + 1:]])


def sampler(path):
    """Rig-frame path -> over(arc lengths (8,)) = the served poses (8, 3): points at those arcs, yaw the chord over the next TANGENT m, straight past the end."""
    P = distinct(path, 1e-3)
    c = arcs(P)
    u = (P[-1] - P[-2]) / max(float(np.hypot(*(P[-1] - P[-2]))), 1e-9)

    def at(s):
        return np.c_[np.interp(s, c, P[:, 0]), np.interp(s, c, P[:, 1])] + np.maximum(s - c[-1], 0.0)[:, None] * u

    def over(s):
        q, q1 = at(s), at(s + TANGENT)
        return np.c_[q, np.unwrap(np.arctan2(q1[:, 1] - q[:, 1], q1[:, 0] - q[:, 0]))]
    return over


class RouteTakeover:
    """add() every raw route message in time order, step() at every decision. idle -> fired -> on -> off."""

    def __init__(self):
        self.M, self.t_first, self.run, self.s, self.state, self.turn = None, None, 0, None, "idle", None

    def add(self, ts: int, pose, wp) -> None:
        w = finite(wp)
        self.t_first = int(ts) if self.t_first is None else self.t_first
        if len(w) >= 2:
            W = to_local(pose, w)
            self.M = W.copy() if self.M is None else merge_loops(self.M, W)
        if len(w) < 3 or self.state != "idle":
            return
        d = np.diff(w, axis=0)
        a = float(np.hypot(*w[0])) + np.r_[0.0, np.cumsum(np.hypot(*d.T))][:-1]
        h = np.degrees(np.abs(np.arctan2(d[:, 1], d[:, 0])))
        self.run = self.run + 1 if (h[a <= FIRE_ARC] >= FIRE_DEG).any() else 0
        if self.run >= FIRE_N:
            self.state = "fired"
            k = int(np.flatnonzero((h >= FIRE_DEG) & (a <= FIRE_ARC))[0])
            self.turn = to_local(pose, w[k:k + 1])[0]

    def _path(self, X, c, v: float):
        """Rig-frame carried route, its arcs, ego speed -> the rig-frame path from the ego."""
        Lb = float(np.clip(JOIN_G * v, JOIN_MIN, JOIN_MAX))
        w = np.flatnonzero(c >= 0.0) if self.s is None else np.flatnonzero((c >= self.s - LOOK[0]) & (c <= self.s + LOOK[1]))
        if self.s is None:                            # the first lock: only a stretch running with the ego (a return leg can lie nearer)
            w = w[np.abs(wrap(heading(X)[w])) < np.radians(ON_DEG)]
        i = int(w[np.argmin(np.hypot(*X[w].T))]) if len(w) else (int(np.searchsorted(c, self.s)) if self.s is not None else 0)
        i = min(i, len(X) - 2)
        on = self.s is not None or (np.hypot(*X[i]) < ON_DIST and (c[i] > 0 or X[0, 0] < ON_DIST))
        if on or (X[0, 0] <= 0.0 and len(w)):         # never bridge back to a route start behind the ego
            self.s = float(c[i])
            return blend(X[i:], Lb)
        return np.vstack([hermite(np.zeros(2), 0.0, X[0], float(np.arctan2(*(X[1] - X[0])[::-1])), 24), X[1:]])

    def _released(self, X, c) -> bool:
        if self.s is None:
            return False
        d = np.diff(X, axis=0)
        L = np.maximum(np.hypot(*d.T), 1e-9)
        t = np.clip(-(X[:-1] * d).sum(1) / L ** 2, 0.0, 1.0)
        near = (c[1:] >= self.s - 2 * LOOK[0]) & (c[:-1] <= self.s + 2 * LOOK[0])
        r = np.where(near, np.hypot(*(X[:-1] + t[:, None] * d).T), np.inf)
        i = int(np.argmin(r))
        se = float(c[i] + t[i] * L[i])
        if r[i] > OFF_DIST or c[-1] < se + OFF_ARC:
            return False
        ahead = (c[1:] > se) & (c[:-1] < se + OFF_ARC)
        return bool((np.abs(wrap(np.arctan2(d[ahead, 1], d[ahead, 0]))) <= np.radians(OFF_DEG)).all())

    def step(self, pose, v: float, t0: int):
        """A decision at t0, pose = the rig's local pose -> over(arc lengths) = the served poses in the rig frame, or None."""
        if self.state in ("idle", "off"):
            return None
        M = distinct(self.M, 1e-3)
        X, c = in_rig(pose, M), arcs(M)
        if self.state == "fired":
            D = reach(X, c)
            if (t0 - self.t_first) * 1e-6 < T_FORCED or D is None or D > ENGAGE_M:
                return None
            near = int(np.argmin(np.hypot(*X.T)))
            ego_c = float(c[near]) if np.hypot(*X[near]) < ON_DIST else -float(np.hypot(*X[0]))
            if run_start(M, c, float(c[int(np.argmin(np.hypot(*(M - self.turn).T)))])) - ego_c > ENGAGE_RUN_M:
                return None
            self.state = "on"
        path = self._path(X, c, float(v))
        if self._released(X, c):
            self.state = "off"
            return None
        return sampler(path)
