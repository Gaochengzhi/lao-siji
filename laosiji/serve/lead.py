"""openpilot's lead path (radard, long_mpc, longitudinal_planner) in its own units, on the model's lead outputs: the lead limit of the served speed.
The gap law is calibrated to the human steady gap."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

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
