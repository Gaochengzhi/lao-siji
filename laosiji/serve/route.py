"""The route: what the driver keeps of the simulator's route messages, and the two things the serving layer does with it.

A route message holds up to 10 points 42 .. 80 m ahead, in the rig frame of its time. RouteMemory keeps every message and merges them into one polyline,
which gives the 200 route numbers the model is fed and the carried route the cruise limit reads.

RouteHold: on a session-start highway route drawn one parallel lane over, the model would be told to change lane at the handoff. In the first 3 s at
>= 20 m/s, 3 messages in a row that fit a parallel line 2.5 .. 4.6 m off the ego fix an offset; every message is then fed moved into the ego's lane, up to
the point where the raw route leaves its own recent chord (a lateral step), fading to 0 over 50 m. The turn command is computed from the fed points.

RouteTakeover: through a route reversal the model's plan does not follow the route, so the served path does, from the moment the reversal is within 15 m
along the carried route and its turn run within 30 m, until the route runs with the ego again. Fired on 3 messages in a row with a point turned back
>= 150 deg within 60 m. The speed stays the serving layer's. Once per session.
"""
from __future__ import annotations

import numpy as np

N_PT, NF = 40, 5
OFFS = -6.0 + 2.0 * np.arange(N_PT)             # arc offsets (m) of the fed route points from the ego's projection
EXTEND = 1.0                                    # m: a newer message extends the merged polyline with the points beyond its end by more than this
ON_END = 2.0                                    # m: the merged end lies on a newer message when within this of its segments

HOLD_T, HOLD_SPEED, HOLD_N = 3.0, 20.0, 3       # s from the first message, m/s, messages in a row
HOLD_A0, HOLD_A1, HOLD_SLOPE, HOLD_DPSI, HOLD_RES = 2.5, 4.6, 0.05, 3.0, 0.35   # the line fit: offset m, slope, deg, residual m
HOLD_PTP = 0.7                                  # m: spread of the offsets on a curved road, with the ego's curvature taken off
HOLD_STEP, HOLD_STEP_LINE, HOLD_CHORD, HOLD_DEV = 1.2, 0.45, 3, 0.6   # the end test: m off the chord (a curved fix, a straight one), route intervals, m
HOLD_TURN, HOLD_FADE = 60.0, 50.0               # deg off the held line that ends the stretch, m of fade

FIRE_DEG, FIRE_ARC, FIRE_N = 150.0, 60.0, 3     # deg, m, messages in a row
ENGAGE_M, ENGAGE_RUN_M, ENGAGE_DEG, T_FORCED = 15.0, 30.0, 15.0, 1.7   # m to the first bend, m to the turn run, deg off the ego's heading, s of forced replay
RUN_W, RUN_RATE = 12.0, 1.2                     # a turn run ends backward at the last RUN_W m turning slower than RUN_RATE deg/m
ON_DIST, ON_DEG = 3.0, 60.0                     # the ego is on the route
JOIN_G, JOIN_MIN, JOIN_MAX = 1.5, 4.0, 18.0     # Hermite join into the route: s, m, m
OFF_DEG, OFF_ARC, OFF_DIST = 10.0, 30.0, 2.0    # release
LOOK, TANGENT = (4.0, 15.0), 0.3                # m: the lock's arc window behind / ahead; the chord of a served pose's tangent


def to_local(a, X):
    """Rig-frame points X (n, 2) of pose a = (x, y, yaw) -> local frame."""
    c, s = np.cos(a[2]), np.sin(a[2])
    X = np.asarray(X, np.float64).reshape(-1, 2)
    return np.c_[a[0] + c * X[:, 0] - s * X[:, 1], a[1] + s * X[:, 0] + c * X[:, 1]]


def in_rig(a, X):
    """Local-frame points X (n, 2) -> rig frame of pose a = (x, y, yaw)."""
    c, s = np.cos(a[2]), np.sin(a[2])
    d = np.asarray(X, np.float64).reshape(-1, 2) - np.asarray(a[:2], np.float64)
    return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]


def finite(wp):
    wp = np.asarray(wp, np.float64).reshape(-1, 2)
    return wp[np.isfinite(wp).all(1)]


def merge(batches):
    """Polylines in one frame, oldest first -> the oldest followed by every newer one's points beyond its end (along its last segment), or None."""
    M = None
    for B in batches:
        if M is None:
            M = B.copy()
        elif len(M) < 2:
            M = B.copy() if len(B) > 1 else M
        else:
            u = M[-1] - M[-2]
            j = np.flatnonzero((B - M[-1]) @ (u / max(np.hypot(*u), 1e-9)) > EXTEND)
            if len(j):
                M = np.vstack([M, B[j[0]:]])
    return M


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
    """Every route message of the session (time -> rig-frame waypoints); pose_of(time) gives the local pose of a message, None until it is known."""

    def __init__(self):
        self.routes = {}

    def add(self, ts: int, wp):
        self.routes[int(ts)] = np.asarray(wp, np.float64).reshape(-1, 2)

    def polyline(self, t0: int, pose_of, anchor):
        """The merged route in the rig frame of anchor, or None."""
        B = []
        for ts in sorted(self.routes):
            p, wp = (pose_of(ts) if ts <= t0 else None), finite(self.routes[ts])
            if p is not None and len(wp):
                B.append(to_local(p, wp))
        M = merge(B)
        return None if M is None else in_rig(anchor, M)


def command(wp) -> np.ndarray:
    """Rig-frame waypoints -> the turn command, one-hot [left, straight, right, unknown]: the first finite waypoint >= 5 m away, > 2 m to a side."""
    wp = np.asarray(wp, np.float64).reshape(-1, 2)
    k = 3 if not len(wp) else 1
    for x, y in wp:
        if np.hypot(x, y) >= 5.0:
            k = 0 if y > 2.0 else 2 if y < -2.0 else 1
            break
    return np.eye(4, dtype=np.float32)[k]


# ---------------------------------------------------------------- hold
def to_world(wp, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return wp @ np.array([[c, -s], [s, c]]).T + np.asarray(pose[:2], np.float64)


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
        w = wp[np.isfinite(wp).all(1)]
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
                k = ((self.last[1][2] - prev[1][2] + np.pi) % (2 * np.pi) - np.pi) / max(ch, 1e-3) if ch > 0.5 else 0.0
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
        c, s = np.cos(pose[2]), np.sin(pose[2])
        R = np.array([[c, -s], [s, c]])
        W = wp[ok] @ R.T + np.asarray(pose[:2], np.float64)
        t = np.gradient(W, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        out[ok] = (W + self.offset(W)[:, None] * np.stack([-t[:, 1], t[:, 0]], 1) - np.asarray(pose[:2], np.float64)) @ R
        return out

    def feed(self, ts: int, pose, memory: RouteMemory) -> None:
        """Message ts of the memory, its pose now known, is replaced by what is fed; a fix re-feeds the window's earlier messages."""
        if self.observe(ts, pose, memory.routes[ts]):
            for ts2, pose2, wp2 in self.seen[:-1]:
                if ts2 in memory.routes:
                    memory.routes[ts2] = self.shifted(wp2, pose2)
        memory.routes[ts] = self.shifted(memory.routes[ts], pose)


# ---------------------------------------------------------------- takeover
def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def arcs(P):
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]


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


def distinct(B):
    return B[np.r_[True, np.hypot(*np.diff(B, axis=0).T) > 1e-6]] if len(B) > 1 else B


def merge_loops(M, B):
    """merge without its fold-back at loops: the batch B extends the memory M from the arc of M's end on B. A batch that starts beyond M's end (a gap) is
    appended whole, one with no segment running with M's end adds nothing."""
    M, B = distinct(M), distinct(B)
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
    P = path[np.r_[True, np.hypot(*np.diff(path, axis=0).T) > 1e-3]]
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
        M = self.M[np.r_[True, np.hypot(*np.diff(self.M, axis=0).T) > 1e-3]]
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
