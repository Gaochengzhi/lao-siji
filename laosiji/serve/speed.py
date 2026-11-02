"""The served speed along the plan's path: where along it the served poses sit. No learned part, no simulator truth.

Cruise: from the ego's speed towards a set speed (the speed at the simulator's handoff, or the plan's own 2 .. 4 s speed when higher) with openpilot's
acceleration table, limited by the curvature of the carried route and of the plan (a lateral acceleration cap, and the highest speed the reference
in reference.py can execute unclipped), lane steps of the route not read as curves. While the model's previous plan asked to stop or brake, the
model's own speed profile is the ceiling too. Then the lead limit: openpilot's lead MPC on the model's lead outputs, as a cap that only removes speed.
"""
from __future__ import annotations

import numpy as np

from ..common import wrap
from .geometry import arcs, distinct, excursion, finite
from .lead import T_MPC, LeadPlanner
from .reference import ALAT, GATE_V, KDYN, KMAX, V_KIN, Path, back_pass, speeds, steps

T_TRACK = 1.0                                   # s: the controller reads positions from 1.0 s ahead; the speed profile joins the plan's by then
DT, T_END = 0.05, 4.0
TG = np.arange(DT / 2, T_END, DT)               # profile grid (interval midpoints)
K5 = int(round(0.5 / DT))
T_HAND = 1.6                                    # s since the first call: the simulator's forced replay ends at 1.7 s
A_LAT, A_CURVE, A_DOWN = 2.4, 1.5, 2.5          # m/s^2: curve limit, deceleration into a curve, the profile's own deceleration bound
A_EXEC = 2.0                                    # m/s^2: deceleration into the executable-curvature limit
EXEC_PLAN_V = 20.0                              # m/s: the plan's curvature limits only below this speed
A_CRUISE_V, A_CRUISE = (0.0, 10.0, 25.0, 40.0), (1.6, 1.2, 0.8, 0.6)   # openpilot's cruise acceleration table
CHORD = 3.0                                     # m: half chord of the route heading
K_CLIP = 0.2                                    # 1/m
ROUTE_FAR = 8.0                                 # m: a route farther than this from the ego is not used
STOP_ARC, BRAKE = 2.0, 1.0                      # m, m/s^2: the previous plan's 2 s arc and deceleration that raise the stop guard
JOG_DEG, JOG_W, JOG_DEV = 15.0, (10.0, 20.0, 30.0), 3.0   # lane-step filter of the route: deg, half windows m, lateral excursion m
FAR = 300.0                                     # m: straight extension of the path past the plan's end

# ---------------------------------------------------------------- route and plan curvature
def chord_curvature(pt, sg, L: float, h: float):
    """Curvature on the arc grid sg: heading change of the +-2h chords over 2h, and where both chords are at least h long. pt(s) = route point at arc s."""
    c0, c1 = pt(sg) - pt(np.maximum(sg - 2 * h, 0.0)), pt(np.minimum(sg + 2 * h, L)) - pt(sg)
    dh = wrap(np.arctan2(c1[:, 1], c1[:, 0]) - np.arctan2(c0[:, 1], c0[:, 0]))
    return np.minimum(np.abs(dh) / (2 * h), K_CLIP), (np.hypot(*c0.T) > h) & (np.hypot(*c1.T) > h)


def without_lane_steps(k, pt, sg, L: float):
    """A lane step of the route (an S: curvature of both signs, ~0 net heading) is read by the chords as a sharp curve. Where a whole window +-W turns
    by < JOG_DEG and stays within JOG_DEV m of its end-to-end line, the curvature is lowered to the smallest net curvature over those windows."""
    def th(x):
        c = pt(np.minimum(x + CHORD, L)) - pt(np.maximum(x - CHORD, 0.0))
        return np.arctan2(c[:, 1], c[:, 0])
    W_ = np.asarray(JOG_W)[:, None]
    D = np.stack([wrap(th(sg + W) - th(sg - W)) for W in JOG_W])
    ok = np.stack([(sg - W - CHORD >= 0.0) & (sg + W + CHORD <= L) for W in JOG_W])
    dev = np.stack([excursion(pt(np.clip(sg - W, 0.0, L)), pt(np.clip(sg + W, 0.0, L)), pt(np.clip(sg[:, None] + np.linspace(-W, W, int(W) + 1), 0.0, L)))
                    for W in JOG_W])
    jog_w = ok & (np.abs(D) < np.radians(JOG_DEG)) & (dev <= JOG_DEV)
    return np.where(jog_w.any(0), np.minimum(k, np.where(jog_w, np.abs(D) / (2 * W_), np.inf).min(0)), k)


def executable(k):
    """Curvature -> the highest speed at which the reference executes it unclipped, at least V_KIN[0]."""
    k = np.maximum(np.abs(np.asarray(k, np.float64)), 1e-4)
    v = np.minimum(np.sqrt(ALAT / k), np.where(k <= KDYN, np.inf, np.interp(k, (KDYN, KMAX), V_KIN[::-1])))
    return np.maximum(v, V_KIN[0])


def route_limit(M):
    """Route polyline (n, 2) in the decision's rig frame -> (arc from the ego's projection, a_lat limit with its backward pass, curvature), None when unusable."""
    if M is None:
        return None
    M = distinct(finite(M), 1e-6)
    if len(M) < 2:
        return None
    cum = arcs(M)
    d, L = np.diff(M, axis=0), np.diff(cum)
    u = d / L[:, None]
    t = np.clip(-(M[:-1] * u).sum(1), 0.0, L)
    r = np.hypot(*(M[:-1] + t[:, None] * u).T)
    i = int(np.argmin(r))
    s_e = cum[i] + t[i]
    if i == 0 and t[0] <= 0.0:                        # the route starts ahead (the first decisions)
        s_e, r[i] = float(-(M[0] * u[0]).sum()), abs(float(M[0] @ np.array([-u[0, 1], u[0, 0]])))
    if r[i] > ROUTE_FAR or cum[-1] - max(s_e, 0.0) < 2 * CHORD + 1.0:
        return None
    sg = np.arange(max(s_e, 0.0), cum[-1] + 1e-9, 1.0)
    pt = lambda x: np.stack([np.interp(x, cum, M[:, 0]), np.interp(x, cum, M[:, 1])], -1)  # noqa: E731
    k, ok = chord_curvature(pt, sg, cum[-1], CHORD)
    k = without_lane_steps(np.where(ok, k, 0.0), pt, sg, cum[-1])
    return sg - s_e, back_pass(sg, np.sqrt(A_LAT / np.maximum(k, 1e-4)), A_CURVE), k


def plan_limit(poses, cover):
    """The plan's own path -> (arc grid, limit) inside the plan, backward pass at A_EXEC: everywhere the executable speed of its curvature, where the
    route does not reach (cover = the route's arcs, or None) also the a_lat cap. Segments the plan passes slower than GATE_V do not count; a lane
    step of the plan is not a curve."""
    P = Path(poses)
    L = float(P.s[-2])
    if L < 1.0:
        return None
    sg = np.arange(0.0, L, 0.5)
    seg = speeds(poses)
    cum = np.r_[0.0, np.cumsum(seg * 0.5)]
    slow = seg[np.clip(np.searchsorted(cum, sg, side="right") - 1, 0, len(seg) - 1)] < GATE_V
    k = np.minimum(np.abs(P.at(sg)[3]), P.jog_curv(sg, JOG_DEG, 0.0))
    out = np.ones(len(sg), bool) if cover is None else (sg < cover[0]) | (sg > cover[1])
    v = executable(k)
    v = np.where(out, np.minimum(v, np.sqrt(A_LAT / np.maximum(k, 1e-4))), v)
    return sg, back_pass(sg, np.where(slow, np.inf, v), A_EXEC)


class Cruise:
    """The session's set speed and the model's previous plan (the stop guard)."""

    def __init__(self):
        self.v_hand, self.arc, self.dec = None, np.inf, 0.0

    def profile(self, poses, v0: float, v_model, route, t_s: float):
        """-> speed on TG. v_model = the model's own profile blended from the ego speed."""
        seg = speeds(poses)
        if self.v_hand is None and t_s >= T_HAND:
            self.v_hand = v0
        vset = max(self.v_hand, float(seg[4:].mean())) if self.v_hand is not None else v0
        guard = self.arc < STOP_ARC or self.dec >= BRAKE
        self.arc, self.dec = float(seg[:4].sum() * 0.5), float((seg[0] - seg[3]) / 1.5)   # read by the next decision
        lim = route_limit(route)
        rx = None if lim is None else (lim[0], back_pass(lim[0], executable(lim[2]), A_EXEC))
        px = plan_limit(poses, None if lim is None else (float(lim[0][0]), float(lim[0][-1]))) if v0 < EXEC_PLAN_V else None
        v, s, out = v0, 0.0, np.empty(len(TG))
        for i in range(len(TG)):
            cap = np.inf
            if lim is not None:                       # before the covered part: the backward pass continued; beyond it: no limit
                s0 = lim[0][0]
                cap = np.sqrt(lim[1][0] ** 2 + 2 * A_CURVE * (s0 - s)) if s < s0 else float(np.interp(s, lim[0], lim[1], right=np.inf))
                cap = min(cap, np.sqrt(rx[1][0] ** 2 + 2 * A_EXEC * (s0 - s)) if s < s0 else float(np.interp(s, *rx, right=np.inf)))
            if px is not None:
                cap = min(cap, float(np.interp(s, *px, right=np.inf)))
            v = float(np.clip(min(vset, cap), max(v - A_DOWN * DT, 0.0), v + float(np.interp(v, A_CRUISE_V, A_CRUISE)) * DT))
            out[i] = v
            s += v * DT
        return np.minimum(out, v_model) if guard else out


class Serve:
    """One per session: the model's plan, the ego state and the carried route -> the served poses. The path is the plan's unless `over` replaces it."""

    def __init__(self, cam_to_front: float):
        self.cruise, self.lead = Cruise(), LeadPlanner(cam_to_front)

    def __call__(self, poses, lead, lead_prob, model_v: float, v0: float, a0: float, t_us: int, route, t_s: float, over=None):
        v0 = max(float(v0), 0.0)
        p = np.concatenate([np.zeros((1, 3)), np.asarray(poses, np.float64)])
        ds = steps(poses)
        vp = (ds / 0.5)[np.minimum((TG / 0.5).astype(int), 7)]
        v = self.cruise.profile(poses, v0, v0 + (vp - v0) * np.minimum(TG / T_TRACK, 1.0), route, t_s)
        a_e2e = (float(np.interp(T_TRACK, TG, v)) - v0) / T_TRACK
        vs = self.lead.update(t_us, v0, a0, lead, lead_prob, model_v, a_e2e)
        v = np.minimum(v, np.maximum(v0 + np.interp(TG, T_MPC, vs) - vs[0], 0.0))
        arcs = np.cumsum(np.maximum(v, 0.0) * DT)[K5 - 1::K5]
        if over is not None:
            return over(arcs)
        s = np.concatenate([[0.0], np.cumsum(np.maximum(ds, 1e-6))])
        end = p[-1] + np.array([FAR * np.cos(p[-1, 2]), FAR * np.sin(p[-1, 2]), 0.0])
        P, S = np.concatenate([p, end[None]]), np.concatenate([s, [s[-1] + FAR]])
        return np.stack([np.interp(arcs, S, P[:, 0]), np.interp(arcs, S, P[:, 1]), np.interp(arcs, S, np.unwrap(P[:, 2]))], 1)
