"""The served speed along the plan's path: where along it the served poses sit. No learned part, no simulator truth.

Cruise: from the ego's speed towards a set speed (the speed at the simulator's handoff, or the plan's own 2 .. 4 s speed when higher) with openpilot's
acceleration table, limited by the curvature of the carried route and of the plan (a lateral acceleration cap, and the highest speed the reference
in reference.py can execute unclipped), lane steps of the route not read as curves. While the model's previous plan asked to stop or brake, the
model's own speed profile is the ceiling too. Then the lead limit: openpilot's lead MPC on the model's lead outputs, as a cap that only removes speed.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .reference import ALAT, GATE_V, KDYN, KMAX, V_KIN, Path, speeds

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

# openpilot's lead path (radard, long_mpc, longitudinal_planner) in its own units; the gap law is calibrated to the human steady gap
ACCEL_MIN, ACCEL_MAX, DT_MDL = -3.5, 2.0, 0.05
LEAD_RC, LEAD_PRESENT, LEAD_TAU, FREE_TAU = 0.2, 0.5, 0.3, 1.5
V_RC, V_STANDSTILL = 2.0, 0.1
ACTION_T, STABLE_T = 0.15 + DT_MDL, 0.3
COMFORT, T_FOLLOW, STOP_GAP, MIN_LEAD, DANGER = 2.5, 0.7, 2.7, 0.5, 0.75
W_OBST, W_JERK, W_DA, W_DANGER, W_LIMIT = 3.0, 5.0, 200.0, 100.0, 1e6
N = 12
T_MPC = 10.0 * (np.arange(N + 1) / N) ** 2
H, T_DIFFS = np.diff(T_MPC), np.diff(T_MPC, prepend=[0.0])


def _integrator():
    """States of the triple integrator under piecewise-constant jerk are affine in the jerks: x = x_free + GX j, ..."""
    Gx, Gv, Ga = (np.zeros((N + 1, N)) for _ in range(3))
    for i, h in enumerate(H):
        Ga[i + 1] = Ga[i]
        Ga[i + 1, i] += h
        Gv[i + 1] = Gv[i] + h * Ga[i]
        Gv[i + 1, i] += h * h / 2
        Gx[i + 1] = Gx[i] + h * Gv[i] + h * h / 2 * Ga[i]
        Gx[i + 1, i] += h ** 3 / 6
    return Gx, Gv, Ga


GX, GV, GA = _integrator()
_S_OBS = np.sqrt(np.r_[H, 1.0] * W_OBST)        # a stage cost is scaled by its interval; the terminal cost is not
_S_J, _S_DZ = np.sqrt(H * W_JERK), np.sqrt(H * W_DANGER)
_S_A = np.sqrt(H * W_DA * np.interp(T_MPC[:-1], [0.0, 1.0, 2.0], [1.0, 1.0, 0.0]))
_C = np.concatenate([GV[1:-1], GA[1:-1], -GA[1:-1]])   # v >= 0, a >= ACCEL_MIN, a <= ACCEL_MAX after the fixed first stage


def safe_distance(v):
    return v * v / (2 * COMFORT) + T_FOLLOW * v + STOP_GAP


def obstacle(lead, v_ego):
    """lead None | (distance, speed, acceleration, tau) -> the stopped-equivalent obstacle position (13,). No lead: a fake one 50 m ahead."""
    x, v, a, tau = lead if lead is not None else (50.0, v_ego + 10.0, 0.0, FREE_TAU)
    x = np.clip(x, MIN_LEAD * (v_ego + v) * (v_ego - v) / (-ACCEL_MIN * 2), 1e8)
    a_traj = np.clip(a, -10.0, 5.0) * np.exp(-tau * (T_MPC ** 2) / 2.0)
    vl = np.clip(np.clip(v, 0.0, 1e8) + np.cumsum(T_DIFFS * a_traj), 0.0, 1e8)
    return x + np.cumsum(T_DIFFS * vl) + vl * vl / (2 * COMFORT)


class LeadMpc:
    """openpilot's lead MPC in the 12 jerks, the same least-squares cost; the three limits that carry the slack weight 1e6 there are linear in the
    jerks and enter scipy's SLSQP as constraints. Warm-started, 8 iterations per tick. When the limits cannot all hold from the current state
    (standing with a braking command) the solve is repeated with v >= 0 as the slack penalty."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.j, self.v0, self.a_prev = np.zeros(N), 0.0, np.zeros(N + 1)
        self.v_sol = np.zeros(N + 1)

    def states(self, j, v0, a0):
        return v0 * T_MPC + a0 * T_MPC ** 2 / 2 + GX @ j, v0 + a0 * T_MPC + GV @ j, a0 + GA @ j

    def cost(self, j, v0, a0, xo, wa, soft_v: bool = False):
        x, v, a = self.states(j, v0, a0)
        den = np.maximum(v + 10.0, 1.0)
        dd, d, gap = v / COMFORT + T_FOLLOW, safe_distance(v), xo - x
        e, ez = (gap - d) / den, (gap[:-1] - DANGER * d[:-1]) / den[:-1]
        act = ez < 0
        de_v = (-dd * den - (gap - d)) / den ** 2
        dz_v = (-DANGER * dd[:-1] * den[:-1] - (gap[:-1] - DANGER * d[:-1])) / den[:-1] ** 2
        r = [_S_OBS * e, wa * (a[:-1] - self.a_prev[:-1]), _S_J * j, _S_DZ * ez * act]
        J = [_S_OBS[:, None] * (-GX / den[:, None] + de_v[:, None] * GV), wa[:, None] * GA[:-1], np.diag(_S_J),
             (_S_DZ * act)[:, None] * (-GX[:-1] / den[:-1, None] + dz_v[:, None] * GV[:-1])]
        if soft_v:
            neg = v[:-1] < 0
            r.append(np.sqrt(H * W_LIMIT) * v[:-1] * neg), J.append((np.sqrt(H * W_LIMIT) * neg)[:, None] * GV[:-1])
        r, J = np.concatenate(r), np.concatenate(J)
        return 0.5 * r @ r, J.T @ r

    def update(self, v, a, leads, keep_accel: bool):
        """One planner tick -> speed and acceleration solutions (13,)."""
        if abs(self.v0 - v) > 2.0:                    # the previous solution is no initial guess any more
            self.j = np.zeros(N)
        self.v0 = v
        xo = np.minimum(obstacle(leads[0], v), obstacle(leads[1], v))
        wa = _S_A * float(keep_accel)
        nv = N - 1
        b = np.concatenate([-(v + a * T_MPC[1:-1]), np.full(nv, ACCEL_MIN - a), np.full(nv, a - ACCEL_MAX)])
        res = minimize(self.cost, self.j, args=(v, a, xo, wa), jac=True, method="SLSQP", options={"maxiter": 8, "ftol": 1e-6},
                       constraints=[{"type": "ineq", "fun": lambda j: _C @ j - b, "jac": lambda j: _C}])
        j = res.x
        if not np.all(np.isfinite(j)) or (_C @ j - b).min() < -1e-3:
            Ca, ba = _C[nv:], b[nv:]
            res = minimize(self.cost, np.zeros(N), args=(v, a, xo, wa, True), jac=True, method="SLSQP", options={"maxiter": 40, "ftol": 1e-9},
                           constraints=[{"type": "ineq", "fun": lambda j: Ca @ j - ba, "jac": lambda j: Ca}])
            j = res.x
            if not np.all(np.isfinite(j)):
                self.reset()
                return np.full(N + 1, v), np.zeros(N + 1)
        _, vs, as_ = self.states(j, v, a)
        self.j, self.v_sol = j, vs
        self.a_prev = np.interp(T_MPC + DT_MDL, T_MPC, as_)
        return vs, as_


class LeadPlanner:
    """radard's vision lead and the longitudinal planner's tick at 20 Hz, the model's last output held between decisions."""

    def __init__(self, cam_to_front: float):
        self.front, self.mpc = float(cam_to_front), LeadMpc()
        self.prob, self.t_us = [0.0, 0.0], None
        self.v_des = self.a_out = 0.0

    def update(self, t_us: int, v_ego: float, a_ego: float, lead, lead_prob, model_v: float, a_e2e: float):
        """lead (144,) raw lead output (means 3 x 6 x 4 first), lead_prob (3,) logits, model_v the plan's speed at t = 0 -> the MPC's speed solution (13,)."""
        mu, p = np.asarray(lead, np.float64)[:72].reshape(3, 6, 4), 1 / (1 + np.exp(-np.asarray(lead_prob, np.float64)))
        reset = self.t_us is None
        ticks = 1 if reset else int(np.clip(round((t_us - self.t_us) * 1e-6 / DT_MDL), 1, 20))
        self.t_us = t_us
        if reset:
            self.v_des, self.a_out = v_ego, float(np.clip(a_ego, ACCEL_MIN, ACCEL_MAX))
        alpha_p, alpha_v = DT_MDL / (LEAD_RC + DT_MDL), DT_MDL / (V_RC + DT_MDL)
        for _ in range(ticks):
            for i in range(2):                        # asymmetric filter on the lead probability
                self.prob[i] = p[i] if p[i] > self.prob[i] else (1 - alpha_p) * self.prob[i] + alpha_p * p[i]
            leads = [(mu[i, 0, 0] - self.front, v_ego + mu[i, 0, 2] - model_v, mu[i, 0, 3], LEAD_TAU) if self.prob[i] > LEAD_PRESENT else None for i in range(2)]
            self.v_des = max(0.0, (1 - alpha_v) * self.v_des + alpha_v * v_ego)
            vs, as_ = self.mpc.update(self.v_des, self.a_out, leads, not (reset or v_ego < V_STANDSTILL))
            reset = False
            v_target = vs[0] + (ACTION_T / STABLE_T) * (np.interp(STABLE_T, T_MPC, vs) - vs[0])   # the plan's acceleration at the actuator delay
            a_mpc = float(2 * (v_target - vs[0]) / ACTION_T - as_[0])
            a_new = float(np.clip(min(a_mpc, a_e2e), ACCEL_MIN, ACCEL_MAX))
            self.v_des += DT_MDL * (a_new + self.a_out) / 2.0
            self.a_out = a_new
        return self.mpc.v_sol


# ---------------------------------------------------------------- route and plan curvature
def chord_curvature(pt, sg, L: float, h: float):
    """Curvature on the arc grid sg: heading change of the +-2h chords over 2h, and where both chords are at least h long. pt(s) = route point at arc s."""
    c0, c1 = pt(sg) - pt(np.maximum(sg - 2 * h, 0.0)), pt(np.minimum(sg + 2 * h, L)) - pt(sg)
    dh = (np.arctan2(c1[:, 1], c1[:, 0]) - np.arctan2(c0[:, 1], c0[:, 0]) + np.pi) % (2 * np.pi) - np.pi
    return np.minimum(np.abs(dh) / (2 * h), K_CLIP), (np.hypot(*c0.T) > h) & (np.hypot(*c1.T) > h)


def without_lane_steps(k, pt, sg, L: float):
    """A lane step of the route (an S: curvature of both signs, ~0 net heading) is read by the chords as a sharp curve. Where a whole window +-W turns
    by < JOG_DEG and stays within JOG_DEV m of its end-to-end line, the curvature is lowered to the smallest net curvature over those windows."""
    def th(x):
        c = pt(np.minimum(x + CHORD, L)) - pt(np.maximum(x - CHORD, 0.0))
        return np.arctan2(c[:, 1], c[:, 0])
    W_ = np.asarray(JOG_W)[:, None]
    D = np.stack([(th(sg + W) - th(sg - W) + np.pi) % (2 * np.pi) - np.pi for W in JOG_W])
    ok = np.stack([(sg - W - CHORD >= 0.0) & (sg + W + CHORD <= L) for W in JOG_W])
    dev = []
    for W in JOG_W:
        a, b = pt(np.clip(sg - W, 0.0, L)), pt(np.clip(sg + W, 0.0, L))
        u = (b - a) / np.maximum(np.hypot(*(b - a).T), 1e-9)[:, None]
        Q = np.stack([pt(np.clip(sg + o, 0.0, L)) for o in np.linspace(-W, W, int(W) + 1)], 1) - a[:, None]
        dev.append(np.abs(Q[..., 0] * u[:, None, 1] - Q[..., 1] * u[:, None, 0]).max(1))
    jog_w = ok & (np.abs(D) < np.radians(JOG_DEG)) & (np.stack(dev) <= JOG_DEV)
    return np.where(jog_w.any(0), np.minimum(k, np.where(jog_w, np.abs(D) / (2 * W_), np.inf).min(0)), k)


def back_pass(s, v, dec: float):
    """Speed limit v on the increasing grid s -> the limit reachable decelerating at dec."""
    v = np.array(v, np.float64)
    for j in range(len(v) - 2, -1, -1):
        v[j] = min(v[j], np.sqrt(v[j + 1] ** 2 + 2 * dec * (s[j + 1] - s[j])))
    return v


def executable(k):
    """Curvature -> the highest speed at which the reference executes it unclipped, at least V_KIN[0]."""
    k = np.maximum(np.abs(np.asarray(k, np.float64)), 1e-4)
    v = np.minimum(np.sqrt(ALAT / k), np.where(k <= KDYN, np.inf, np.interp(k, (KDYN, KMAX), V_KIN[::-1])))
    return np.maximum(v, V_KIN[0])


def route_limit(M):
    """Route polyline (n, 2) in the decision's rig frame -> (arc from the ego's projection, a_lat limit with its backward pass, curvature), None when unusable."""
    if M is None:
        return None
    M = np.asarray(M, np.float64).reshape(-1, 2)
    M = M[np.isfinite(M).all(1)]
    if len(M) >= 2:
        M = M[np.r_[True, np.hypot(*np.diff(M, axis=0).T) > 1e-6]]
    if len(M) < 2:
        return None
    cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(M, axis=0).T))]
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
    pt = lambda x: np.stack([np.interp(x, cum, M[:, 0]), np.interp(x, cum, M[:, 1])], 1)  # noqa: E731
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
        p = np.r_[np.zeros((1, 2)), np.asarray(poses, np.float64)[:, :2]]
        seg = np.hypot(*np.diff(p, axis=0).T) / 0.5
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
        ds = np.hypot(*np.diff(p[:, :2], axis=0).T)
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
