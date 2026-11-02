"""The trajectory handed to the simulator's controller: a reference the car can follow from its state, built from the served plan.

The controller is a position-tracking MPC with no steering-magnitude term: a reference that asks for more deceleration than braking can give is
cheapest to follow by steering, and at speed that is a spin. So the plan is never handed over as it is. Its path is re-timed from the ego's speed
and acceleration within braking and jerk bounds, slowing for the path's own curvature (a lane step, which turns and turns back, does not count as a
curve at highway speed). Only when that path turns too sharply for the speed the car will really have, or the first arc from the car onto a plan
point does, the reference is instead a forward simulation of a path-tracking law with bounded curvature and curvature rate, which widens the turn.
"""
from __future__ import annotations

import numpy as np

from ..common import wrap
from .geometry import excursion

AMIN, AMAX, JLON = -5.0, 3.0, 10.0              # m/s^2, m/s^2, m/s^3: the reference's change of speed and its jerk
ALAT, JLAT = 4.0, 10.0                          # m/s^2, m/s^3: lateral bounds
KMAX, KRATE = 0.2, 0.1                          # 1/m, 1/m/s: curvature at walking pace, curvature rate
KDYN, V_KIN = 0.075, (3.5, 5.0)                 # 1/m at and above V_KIN[1] m/s, KMAX at and below V_KIN[0]: the vehicle model's dynamic regime
V_DROP = 2.0                                    # m/s^2: the curvature cap reads max(v, v0 - V_DROP t), the car slows less than the reference asks
V_MIN = 1.0                                     # m/s: floor of the speed in the curvature limits
TAU_LAT, D_MIN, ZETA = 1.0, 4.0, 0.9            # s, m, -: the tracking law's lateral error dynamics
YAW_TOL = 0.35                                  # rad: plan yaw output against its own chords
GATE, T_GATE, GATE_V = 1.0, 2.0, 2.0            # the tracked reference opens above GATE x the cap within T_GATE s; segments slower than GATE_V m/s do not count
ARC_V = 5.0                                     # m/s: the arc from the car onto a plan point is checked at or above this speed
TILT = 0.3                                      # |(qx, qy)| of a pose above this (about 35 deg of roll or pitch): a ground-mesh defect
STEP_DEG, STEP_V = 15.0, 20.0                   # deg, m/s: lane-step filter of the curvature speed limit, used at or above this speed
STEP_W, STEP_DEV = (10.0, 20.0, 30.0), 2.5      # m: its half windows and largest lateral excursion
DT, N_STEPS, EVERY = 0.05, 80, 2                # s, 4 s of steps, output every 0.1 s


class Path:
    """The plan's path: origin + 8 points, extended 200 m straight along the last chord. Heading at a node = the plan's yaw output unless it disagrees
    with the mean of the adjacent chords by > YAW_TOL, then that mean; linear in arc length between nodes, so curvature is piecewise constant."""

    def __init__(self, poses):
        q = np.asarray(poses, np.float64)
        p, yw = np.concatenate([np.zeros((1, 2)), q[:, :2]]), np.r_[0.0, q[:, 2]]
        ds = np.hypot(*np.diff(p, axis=0).T)
        keep = np.r_[True, ds > 0.05]                                 # repeated points of a stopping plan
        p, yw = p[keep], yw[keep]
        d = np.diff(p, axis=0)
        ds = np.hypot(*d.T)
        if len(ds) == 0:                                              # a plan that does not move: straight ahead
            p, yw, d, ds = np.array([[0.0, 0.0], [1.0, 0.0]]), np.zeros(2), np.array([[1.0, 0.0]]), np.array([1.0])
        ch = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        mean = np.r_[ch[0], (ch[:-1] + ch[1:]) / 2, ch[-1]]
        yw = mean + (yw - mean + np.pi) % (2 * np.pi) - np.pi                 # not mean + wrap(): that sums in another order
        hn = np.where(np.abs(yw - mean) <= YAW_TOL, yw, mean)
        hn[0] = 0.0 if abs(mean[0]) <= YAW_TOL else mean[0]
        self.s = np.r_[0.0, np.cumsum(ds)]
        far = p[-1] + 200.0 * d[-1] / ds[-1]
        self.p, self.s = np.vstack([p, far]), np.r_[self.s, self.s[-1] + 200.0]
        self.hs, self.hv = self.s, np.r_[hn, ch[-1]]

    def jog_curv(self, sg, deg: float, k0: float):
        """Per arc in sg the smallest window-mean curvature over the lane-step windows, inf where there is none. A window turns by < deg, stays within
        STEP_DEV m of its end-to-end line and ends at or before the last plan node; behind the origin the heading continues at the car's curvature k0."""
        L, h0 = self.s[-2], self.hv[0]
        head = lambda s: np.where(s < 0, h0 + k0 * s, np.interp(s, self.hs, self.hv))  # noqa: E731
        pos = lambda s: np.stack([np.where(s < 0, s * np.cos(h0), np.interp(s, self.s, self.p[:, 0])),  # noqa: E731
                                  np.where(s < 0, s * np.sin(h0), np.interp(s, self.s, self.p[:, 1]))], -1)
        kn = np.full(len(sg), np.inf)
        for W in STEP_W:
            j = np.flatnonzero(sg + W <= L)
            if not len(j):
                continue
            s = sg[j]
            D = np.abs(head(s + W) - head(s - W))
            a, b = pos(s - W), pos(s + W)
            dev = excursion(a, b, pos(s[:, None] + np.linspace(-W, W, int(W) + 1)))
            m = (D < np.radians(deg)) & (dev <= STEP_DEV)
            kn[j[m]] = np.minimum(kn[j[m]], D[m] / (2 * W))
        return kn

    def at(self, s):
        """-> x, y on the polyline, heading, curvature at arc length s."""
        x, y = np.interp(s, self.s, self.p[:, 0]), np.interp(s, self.s, self.p[:, 1])
        h = np.interp(s, self.hs, self.hv)
        i = np.clip(np.searchsorted(self.hs, s, side="right") - 1, 0, len(self.hs) - 2)
        k = (self.hv[i + 1] - self.hv[i]) / np.maximum(self.hs[i + 1] - self.hs[i], 1e-6)
        return x, y, h, k


def steps(poses):
    """Segment lengths of the plan: the origin, then the 8 poses at 0.5 s."""
    p = np.concatenate([np.zeros((1, 2)), np.asarray(poses, np.float64)[:, :2]])
    return np.hypot(*np.diff(p, axis=0).T)


def speeds(poses):
    """Segment speeds of the plan."""
    return steps(poses) / 0.5


def back_pass(s, v, dec: float):
    """Speed limit v on the increasing grid s -> the limit reachable decelerating at dec."""
    v = np.array(v, np.float64)
    for j in range(len(v) - 2, -1, -1):
        v[j] = min(v[j], np.sqrt(v[j + 1] ** 2 + 2 * dec * (s[j + 1] - s[j])))
    return v


def kcap(v):
    return np.minimum(np.interp(v, V_KIN, (KMAX, KDYN)), ALAT / np.maximum(v, V_MIN) ** 2)


def curve_limit(path, v0: float, wz: float):
    """The speed limit of the path's curvature ahead (s grid, v), backward pass braking at AMIN."""
    sg = np.arange(0.0, path.s[-1], 0.5)
    ka = np.abs(path.at(sg)[3])
    if v0 >= STEP_V:
        ka = np.minimum(ka, path.jog_curv(sg, STEP_DEG, float(wz) / max(float(v0), V_MIN)))
    va = np.minimum(np.sqrt(ALAT / np.maximum(ka, 1e-4)), np.where(ka <= KDYN, 1e3, np.interp(ka, (KDYN, KMAX), V_KIN[::-1])))
    return sg, back_pass(sg, va, -AMIN)


def over_cap(path, sv, v0: float) -> float:
    """How far the re-timed reference exceeds the curvature cap within T_GATE s. sv: (arc, speed for the cap) of the reference up to T_GATE."""
    sa, vc = np.array(sv).T
    j = np.arange(len(path.hs) - 1)[path.hs[:-1] < sa[-1]]
    ks = np.abs(path.hv[j + 1] - path.hv[j]) / np.maximum(path.hs[j + 1] - path.hs[j], 1e-6)
    vs = np.interp(path.hs[j], sa, vc)
    r = np.where(vs >= GATE_V, ks / kcap(vs), 0.0)
    gate = round(float(r.max()), 3) if len(j) else 0.0
    if v0 >= ARC_V:                                                   # the arc from the car (origin, heading 0) onto each node reached
        q = path.p[1:-1][path.s[1:-1] <= sa[-1]]
        if len(q):
            vq = np.interp(path.s[1:len(q) + 1], sa, vc)
            kq = 2 * np.abs(q[:, 1]) / np.maximum((q ** 2).sum(1), 1e-6)
            gate = max(gate, round(float(np.where(vq >= GATE_V, kq / kcap(vq), 0.0).max()), 3))
    return gate


def roll(path, poses, limit, v0: float, a0: float, tracked: bool):
    """Forward simulation at DT of speed (bounded towards the plan's speed and the curve limit) and position (on the path, or tracked) -> (t, x, y, yaw) (41,)
    and the gate value of a reference on the path."""
    vp = speeds(poses)
    v, s, x, y, th = max(float(v0), 0.0), 0.0, 0.0, 0.0, 0.0
    a, k = float(np.clip(a0, AMIN, AMAX)), None
    out, sv = [(0.0, 0.0, 0.0)], [(0.0, max(v, V_MIN, float(v0)))]
    for i in range(N_STEPS):
        t = i * DT
        vt = min(vp[min(int(t / 0.5), 7)], float(np.interp(s, *limit)))
        a = float(np.clip(np.clip((vt - v) / DT, a - JLON * DT, a + JLON * DT), AMIN, AMAX))
        if tracked:
            px, py, ph, pk = path.at(s)
            ey = -np.sin(ph) * (x - px) + np.cos(ph) * (y - py)
            eh = wrap(th - ph)
            lam = 1.0 / max(TAU_LAT * v, D_MIN)
            kd = pk - lam * lam * ey - 2 * ZETA * lam * eh
            vv = max(v, V_MIN, v0 - V_DROP * t)
            km, dk = float(kcap(vv)), min(JLAT / vv ** 2, KRATE) * DT
            k = float(np.clip(kd if k is None else np.clip(kd, k - dk, k + dk), -km, km))
            v = max(v + a * DT, 0.0)
            ds = v * DT
            s += ds
            th += k * ds
            x += ds * np.cos(th - k * ds / 2)
            y += ds * np.sin(th - k * ds / 2)
        else:
            v = max(v + a * DT, 0.0)
            s += v * DT
            x, y, th, _ = path.at(s)
            if t < T_GATE:
                sv.append((s, max(v, V_MIN, v0 - V_DROP * (t + DT))))
        if (i + 1) % EVERY == 0:
            out.append((x, y, th))
    o = np.array(out)
    return (np.arange(len(o)) * DT * EVERY, o[:, 0], o[:, 1], o[:, 2]), None if tracked else over_cap(path, sv, v0)


def reference(poses, v0: float, wz: float, a0: float):
    """Served plan (8, 3) in the rig frame, ego speed, yaw rate, acceleration -> the reference (t, x, y, yaw) (41,)."""
    path = Path(poses)
    limit = curve_limit(path, v0, wz)
    ref, gate = roll(path, poses, limit, v0, a0, False)
    return ref if gate <= GATE else roll(path, poses, limit, v0, a0, True)[0]


def eight(ref) -> np.ndarray:
    """The reference at 0.5 .. 4 s (8, 3)."""
    t, x, y, h = ref
    i = np.arange(5, 41, 5)
    return np.stack([x[i], y[i], h[i]], 1)


def anchor(xy_yaw, quat):
    """The pose the reference is placed at, quat = (w, x, y, z) of the rig: on a tilted pose the planar yaw 2 atan2(qz, qw), the controller's own,
    instead of the full-quaternion yaw, which there is 0.8-3 rad off the controller's state."""
    w, x, y, z = quat
    if np.hypot(x, y) <= TILT:
        return xy_yaw
    return np.array([xy_yaw[0], xy_yaw[1], 2.0 * float(np.arctan2(z, w))])
