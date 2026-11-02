"""The lane-return teacher: at a state of the policy, a path back onto the route lane, kept at the human's lateral offset from it.

The route is the one the driver received: AlpaSim's map route generator on the scene's recorded rig trajectory. Per recorded pose it takes the lane the
generator would, projects the pose onto that lane's centre line, and blends lateral lane switches over clip(3 s x human speed, 15, 60) m. Past the log the
generator's own lane following extends it. The human's lateral offset from this line, smoothed along the station and saturated at +-0.5 m, shifts it. From
a state, a Frenet quintic closes offset and heading over clip(horizon x v0, 6, 80) m; the points sit at given arc lengths, so only the shape is taught.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..common import arc_length, shift_left, to_frame, wrap

STEP_M, SMOOTH_M, OFFSET_SMOOTH_M, OFFSET_CLIP_M = 0.25, 3.0, 10.0, 0.5
ROUTE_START_OFFSET_M = 40.0                  # the rollouts' route_start_offset_m
MAX_OFFSET_M, MAX_HEADING = 5.0, np.radians(60.0)
MERGE_LEN_M = (6.0, 80.0)
A_LAT_LIMIT = 4.0                            # m/s^2 read from the 8 label points
HORIZONS_S = (2.0, 2.5, 3.0)


class Reference:
    """Resampled, smoothed polyline: s, x, y, th (unwrapped), kap."""

    def __init__(self, xy):
        xy = np.asarray(xy, np.float64)[:, :2]
        xy = xy[np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 1e-6]]
        s = arc_length(xy)
        self.s = np.arange(0.0, s[-1] + 1e-9, STEP_M)
        sg = SMOOTH_M / STEP_M
        self.x = gaussian_filter1d(np.interp(self.s, s, xy[:, 0]), sg, mode="nearest")
        self.y = gaussian_filter1d(np.interp(self.s, s, xy[:, 1]), sg, mode="nearest")
        self.th = np.unwrap(np.arctan2(np.gradient(self.y), np.gradient(self.x)))
        self.kap = gaussian_filter1d(np.gradient(self.th) / STEP_M, 2.0, mode="nearest")

    def at(self, s):
        return np.interp(s, self.s, self.x), np.interp(s, self.s, self.y), np.interp(s, self.s, self.th)

    def project(self, pose):
        """Pose -> (station, signed offset left +, heading error), or None when no point lies within 90 deg of the heading."""
        d2 = (self.x - pose[0]) ** 2 + (self.y - pose[1]) ** 2
        d2 = np.where(np.abs(wrap(self.th - pose[2])) < np.pi / 2, d2, np.inf)
        i = int(np.argmin(d2))
        if not np.isfinite(d2[i]):
            return None
        c, sn = np.cos(self.th[i]), np.sin(self.th[i])
        dx, dy = pose[0] - self.x[i], pose[1] - self.y[i]
        s0 = self.s[i] + c * dx + sn * dy
        return float(s0), float(c * dy - sn * dx), float(wrap(pose[2] - np.interp(s0, self.s, self.th)))


def fade(t):
    """The quintic from 1 at t = 0 to 0 at t = 1 with zero slope and curvature at both ends."""
    return 1 - 10 * t ** 3 + 15 * t ** 4 - 6 * t ** 5


def merge_length(horizon, v0) -> float:
    """The distance over which a label closes its offset: horizon x speed, clipped to MERGE_LEN_M."""
    return float(np.clip(horizon * v0, *MERGE_LEN_M))


def _smoothstep(t):
    """1 - fade(t) on the clipped t, written as the route blend always was (not bit-equal to 1 - fade)."""
    t = np.clip(t, 0.0, 1.0)
    return t ** 3 * (10 - 15 * t + 6 * t * t)


def _nearest_on(line, p):
    """p (2,) onto the polyline (m, 2) with its end segments extended without end."""
    a, ab = line[:-1], np.diff(line, axis=0)
    t = ((p - a) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-12)
    lo, hi = np.zeros(len(t)), np.ones(len(t))
    lo[0], hi[-1] = -np.inf, np.inf
    q = a + np.clip(t, lo, hi)[:, None] * ab
    return q[np.argmin(((q - p) ** 2).sum(1))]


def _lane_line(rig, vmap):
    """The route as the driver's route messages cut it from the recorded rig trajectory: (points (m, 2), points past the log (k, 2))."""
    from alpasim_runtime.route_generator import RouteGeneratorMap
    P, ts = np.asarray(rig.positions, np.float64), np.asarray(rig.timestamps_us, np.int64)
    gen = RouteGeneratorMap(P, vmap, route_start_offset_m=ROUTE_START_OFFSET_M)
    n0 = len(gen.route_polyline_in_local.points)
    gen._ensure_sufficient_waypoints(np.asarray(gen.route_polyline_in_local.points, np.float64)[-1])
    tail = np.asarray(gen.route_polyline_in_local.points, np.float64)[n0:, :2]
    ids, hd = [], 0.0
    for i in range(len(P)):
        if i < len(P) - 1:
            d = (P[i + 1] - P[i])[:2]
            if np.linalg.norm(d) > 1e-2:
                hd = float(np.arctan2(d[1], d[0]))
        ids.append([ln.id for ln in vmap.get_current_lane(np.r_[P[i], hd], max_dist=4.0)] or [vmap.get_closest_lane(P[i]).id])
    best = gen._determine_best_lane_sequence(ids)
    centre = {i: np.asarray(vmap.get_road_lane(i).center.points, np.float64)[:, :2] for i in set(best)}
    W = np.array([np.asarray(vmap.get_road_lane(best[i]).center.project_onto(P[i].reshape(1, 3)))[0, :2] for i in range(len(P))])
    sP = arc_length(P[:, :2])
    tsec = ts * 1e-6 if len(ts) == len(P) else np.arange(len(P)) * 0.1
    v = np.gradient(sP, tsec)
    blended = W.copy()
    for i in range(1, len(best)):
        if best[i] == best[i - 1] or best[i] in vmap.get_road_lane(best[i - 1]).next_lanes:
            continue
        a, b = centre[best[i - 1]], centre[best[i]]                 # a lateral lane switch in the route
        L = float(np.clip(3.0 * v[i], 15.0, 60.0))
        for j in np.flatnonzero(np.abs(sP - sP[i]) <= L / 2):
            w = _smoothstep((sP[j] - (sP[i] - L / 2)) / L)
            frm, to = (blended[j], _nearest_on(b, P[j, :2])) if j < i else (_nearest_on(a, P[j, :2]), blended[j])
            blended[j] = (1 - w) * frm + w * to
    return blended, tail


def route_reference(rig, vmap) -> Reference:
    """The teacher's reference: the route's lane line shifted by the human's own lateral offset from it."""
    line, tail = _lane_line(rig, vmap)
    ref = Reference(np.concatenate([line, tail]))
    P, yaw = np.asarray(rig.positions, np.float64), np.unwrap(np.asarray(rig.yaws, np.float64))
    pr = [ref.project(np.r_[P[i, :2], yaw[i]]) for i in range(len(P))]
    sd = np.array([(p[0], p[1]) for p in pr if p is not None]).reshape(-1, 2)
    b = np.zeros(len(ref.s))
    if len(sd) >= 2:                                                # a parked log may project nowhere: the lane centre then
        o = np.argsort(sd[:, 0])
        s_, d_ = sd[o, 0], sd[o, 1]
        inside = (ref.s >= s_[0]) & (ref.s <= s_[-1])
        b = np.where(inside, np.interp(ref.s, s_, d_), 0.0)
        b = np.clip(gaussian_filter1d(b, OFFSET_SMOOTH_M / STEP_M, mode="nearest"), -OFFSET_CLIP_M, OFFSET_CLIP_M)
    return Reference(np.stack(shift_left(ref.x, ref.y, ref.th, b), -1))


def lane_return_path(ref: Reference, pose, v0, reach, horizon):
    """-> (arc, X, Y, TH) from the pose, at least `reach` long (straight past the reference's end), or None beyond the label limits."""
    pr = ref.project(pose)
    if pr is None:
        return None
    s0, d0, psi0 = pr
    if abs(d0) > MAX_OFFSET_M or abs(psi0) > MAX_HEADING:
        return None
    L = merge_length(horizon, v0)
    m0 = np.tan(psi0) * (1 - float(np.interp(s0, ref.s, ref.kap)) * d0)
    u = np.arange(0.0, max(reach, L) + 12.0, STEP_M)
    tau = np.clip(u / L, 0, 1)
    d = d0 * fade(tau) + m0 * L * (tau - 6 * tau ** 3 + 8 * tau ** 4 - 3 * tau ** 5)
    su = s0 + u
    past = su > ref.s[-1]
    xr, yr, tr = ref.at(np.minimum(su, ref.s[-1]))
    if past.any():
        e = su[past] - ref.s[-1]
        xr[past] += e * np.cos(ref.th[-1])
        yr[past] += e * np.sin(ref.th[-1])
    X, Y = shift_left(xr, yr, tr, d)
    return arc_length(np.stack([X, Y], -1)), X, Y, np.unwrap(np.arctan2(np.gradient(Y), np.gradient(X)))


def place(path, arcs, anchor):
    """The path at arc lengths (8,) -> poses (8, 3) in the row frame at the anchor."""
    arc, X, Y, TH = path
    px, py, ph = np.interp(arcs, arc, X), np.interp(arcs, arc, Y), np.interp(arcs, arc, TH)
    return np.stack([*to_frame(anchor, px, py), wrap(ph - anchor[2])], -1)


def lateral_read(poses):
    """Lateral acceleration read from the 8 poses (8, >= 2) at 0.5 s: max over interior points of speed x heading rate (segments < 0.2 m ignored)."""
    P = np.r_[np.zeros((1, 2)), np.asarray(poses, np.float64)[:, :2]]
    sg = np.diff(P, axis=0)
    L = np.hypot(sg[:, 0], sg[:, 1])
    h = np.unwrap(np.arctan2(sg[:, 1], sg[:, 0]))
    v, w = (L[1:] + L[:-1]) / 2 / 0.5, np.diff(h) / 0.5
    return float(np.where((L[1:] > 0.2) & (L[:-1] > 0.2), np.abs(v * w), 0.0).max())
