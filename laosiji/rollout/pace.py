"""Human-referenced pace labels: how far along the teacher's path a label may run.

Each row falls into one situation, first match:
  YIELD   a pedestrian or rider near the corridor ahead, a moving vehicle crossing or oncoming into it, or the log stops or crawls ahead for a reason no
          in-path lead explains. The label keeps the policy's own pace.
  LAUNCH  below 3 m/s with no lead within 20 m, or the lead moving.
  LEAD    an in-path lead within reach.
  FREE    otherwise.
Off YIELD, a 0.1 s IDM+ rollout toward the target speed (human speed ahead, fastest visible same-direction vehicle, curvature limit) gives a profile. The
label takes it only where it runs ahead of the served plan, never above the curvature cap, the safe gap to in-path leads, or, except on LAUNCH, the human's
position on the same clock + 8 m. Past the log's end that clock runs on at the human's last speed. A change is reverted where it would break the
lateral-acceleration line, overlap an object the plan did not, or close below the hard gap. FOLLOW holds fixed numbers fitted once on logged human driving in
the PAI training scenes: median headway and standstill gap, p5 headway as the hard gap, accelerations, lateral acceleration in turns.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .teacher import A_LAT_LIMIT, lane_return_path, lateral_read, place
from ..common import wrap
from .track import T_LABEL_US

FOLLOW = dict(T=1.782, s0=3.398, T_hard=0.843, a_acc=0.669, b_comf=0.852, a_launch=1.347, a_lat=2.799)
DT, N_STEPS, TAU_S, DELTA, B_MAX, JERK_UP, V_MAX = 0.1, 40, 0.4, 4.0, 6.0, 5.0, 36.0
LEAD_HEADING, VISIBLE_HEADING = np.radians(35.0), np.radians(20.0)
CORRIDOR_M, CONFLICT_M, VRU_M, V_MOVING, V_STATIC = 0.3, 1.0, 2.0, 1.0, 0.5
V_LAUNCH, LAUNCH_GAP_M = 3.0, 20.0
VISIBLE_LAT_M, VISIBLE_AHEAD_M, VISIBLE_OVER = 8.0, 80.0, 3.0
HUMAN_LOOK_M, HARD_GAP_M, CLOCK_MARGIN_M = 30, 1.0, 8.0
REACH_M = 125.0
VEHICLE, VRU = (0, 1), (2, 3)
BOX_TIMES = np.arange(9) * 0.5


def arcs_of(poses):
    P = np.r_[np.zeros((1, 2)), np.asarray(poses, np.float64)[:, :2]]
    return np.cumsum(np.hypot(*np.diff(P, axis=0).T))


class Corridor:
    """A path at 1 m arcs U = -20 .. 100 in the row frame, with the road's curvature from the human path."""
    U = np.arange(-20.0, 101.0)

    def __init__(self, X, path_h):
        self.X = X
        d = np.gradient(X, axis=0)
        self.TH = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        self.t = np.stack([np.cos(self.TH), np.sin(self.TH)], -1)
        self.n = np.stack([-self.t[:, 1], self.t[:, 0]], -1)
        self.kap = gaussian_filter1d(np.gradient(np.unwrap(np.asarray(path_h, np.float64))), 3.0, mode="nearest")

    @classmethod
    def on_human_path(cls, path, path_h, e0, v0):
        """The human path plus the ego's offset e0 decaying over the merge length (e0 = 0: the human path itself)."""
        H = np.unwrap(np.asarray(path_h, np.float64))
        L = float(np.clip(3.0 * v0, 6.0, 80.0))
        t = np.clip(cls.U / L, 0.0, 1.0)
        w = np.where(cls.U <= 0, 1.0, 1 - 10 * t ** 3 + 15 * t ** 4 - 6 * t ** 5)
        return cls(np.asarray(path, np.float64) + np.stack([-np.sin(H), np.cos(H)], -1) * (e0 * w)[:, None], path_h)

    @classmethod
    def on_teacher_path(cls, tpath, anchor, path_h):
        arc, X, Y = tpath[:3]
        c, s = np.cos(anchor[2]), np.sin(anchor[2])
        x, y = c * (X - anchor[0]) + s * (Y - anchor[1]), -s * (X - anchor[0]) + c * (Y - anchor[1])
        th0 = float(np.arctan2(y[4] - y[0], x[4] - x[0]))
        P = np.stack([np.interp(cls.U, arc, x), np.interp(cls.U, arc, y)], -1)
        b = cls.U < 0
        P[b] = np.stack([x[0] + cls.U[b] * np.cos(th0), y[0] + cls.U[b] * np.sin(th0)], -1)
        return cls(P, path_h)

    def project(self, xy):
        """Points (..., 2) -> arc, lateral offset, path heading at the nearest vertex."""
        p = np.asarray(xy, np.float64)
        i = ((p[..., None, :] - self.X) ** 2).sum(-1).argmin(-1)
        r = p - self.X[i]
        return self.U[i] + (r * self.t[i]).sum(-1), (r * self.n[i]).sum(-1), self.TH[i]

    def pose(self, arc):
        a = np.clip(arc, self.U[0], self.U[-1])
        e = np.asarray(arc) - a
        th = np.interp(a, self.U, self.TH)
        return np.stack([np.interp(a, self.U, self.X[:, 0]) + e * np.cos(th), np.interp(a, self.U, self.X[:, 1]) + e * np.sin(th), th], -1)


def _box_velocity(box, ok):
    """(9, K, 2) from valid neighbouring box times only (central, else one-sided); NaN where none or above 50 m/s."""
    p = box[..., :2]
    v = np.full(p.shape, np.nan)
    both = ok[:-2] & ok[2:]
    v[1:-1][both] = (p[2:] - p[:-2])[both]
    step = ok[:-1] & ok[1:]
    fw = (p[1:] - p[:-1]) / 0.5
    m = np.isnan(v[:-1, ..., 0]) & step
    v[:-1][m] = fw[m]
    m = np.isnan(v[1:, ..., 0]) & step
    v[1:][m] = fw[m]
    v[np.hypot(v[..., 0], v[..., 1]) > 50.0] = np.nan
    return v


def actors_on(cor: Corridor, box, ok, cls):
    """Boxes (9, K, 5), valid (9, K), classes (K,) -> (9, K) arrays on the corridor: arc, lateral, heading difference, speeds, half extents along / across."""
    ar, la, th = cor.project(box[..., :2])
    dh = wrap(box[..., 2] - th)
    v = _box_velocity(box, ok)
    sp = np.hypot(v[..., 0], v[..., 1])
    L2, W2 = box[..., 3] / 2, box[..., 4] / 2
    sp0 = np.nanmean(np.where(ok[:3], sp[:3], np.nan), 0) if ok[:3].any() else np.full(box.shape[1], np.nan)
    return dict(ar=ar, la=la, dh=dh, sp=sp, va=v[..., 0] * np.cos(th) + v[..., 1] * np.sin(th), ok=ok, cls=np.asarray(cls), sp0=sp0,
                ea=np.abs(L2 * np.cos(dh)) + np.abs(W2 * np.sin(dh)), ec=np.abs(L2 * np.sin(dh)) + np.abs(W2 * np.cos(dh)))


def in_path_leads(G, front, half_w):
    """Vehicles, same direction or static, in the corridor at a box time -> ([(arc of the rear, in corridor, speed along) per lead], nearest gap at t0)."""
    leads, gap0 = [], np.inf
    for k in range(G["ar"].shape[1]):
        if G["cls"][k] not in VEHICLE or not G["ok"][:, k].any():
            continue
        static = np.nan_to_num(G["sp0"][k], nan=0.0) < V_STATIC
        corridor = np.abs(G["la"][:, k]) < G["ec"][:, k] + half_w + CORRIDOR_M
        inside = G["ok"][:, k] & corridor & ((np.abs(G["dh"][:, k]) < LEAD_HEADING) | static)
        if not inside.any():
            continue
        rear, va = G["ar"][:, k] - G["ea"][:, k], G["va"][:, k]
        va = np.interp(np.arange(9), np.flatnonzero(np.isfinite(va)), va[np.isfinite(va)]) if np.isfinite(va).any() else np.zeros(9)
        leads.append((rear, inside, np.where(static, 0.0, va)))
        if inside[0] and rear[0] - front > -0.5:
            gap0 = min(gap0, rear[0] - front)
    return leads, gap0


def _yields(G, front, half_w, reach):
    ok = G["ok"]
    ahead = (G["ar"] + G["ea"] > front - 2.0) & (G["ar"] - G["ea"] < reach + front)
    vru = np.isin(G["cls"], VRU)[None] & ok & ahead & (np.abs(G["la"]) < G["ec"] + half_w + VRU_M)
    moving = np.nan_to_num(G["sp"], nan=0.0) > V_MOVING
    conflict = np.isin(G["cls"], VEHICLE)[None] & ok & moving & (np.abs(G["dh"]) >= LEAD_HEADING) & ahead & (np.abs(G["la"]) < G["ec"] + half_w + CONFLICT_M)
    return "vru" if vru.any() else "conflict" if conflict.any() else ""


def _visible_speed(G, human_max):
    ok = G["ok"][0] & (G["cls"] == 0) & (np.abs(G["dh"][0]) < VISIBLE_HEADING) & (np.abs(G["la"][0]) <= VISIBLE_LAT_M)
    ok &= (G["ar"][0] > -5.0) & (G["ar"][0] < VISIBLE_AHEAD_M) & (np.nan_to_num(G["sp0"]) > 2.0)
    return min(float(np.nanmax(G["sp0"][ok])) if ok.any() else 0.0, human_max + VISIBLE_OVER)


def _curve_limit(cor):
    return np.sqrt(FOLLOW["a_lat"] / np.maximum(np.abs(cor.kap[20:]), 1e-4))


def _target_speed(cor, path_v, v0, v_visible):
    """Target speed at arcs 0 .. 100 m: the curvature limit with comfortable-braking preview over the human's look-ahead speed, the visible one and v0."""
    pv = path_v[20:]
    n = len(pv)
    human = np.array([pv[i:min(n, i + HUMAN_LOOK_M + 1)].max() for i in range(n)])
    limit = _curve_limit(cor)
    u = np.arange(n, dtype=np.float64)
    cap = np.array([np.min(np.sqrt(limit[i:] ** 2 + 2 * FOLLOW["b_comf"] * (u[i:] - u[i]))) for i in range(n)])
    return np.minimum.reduce([cap, np.maximum.reduce([human, np.full(n, v_visible), np.full(n, v0)]), np.full(n, V_MAX)])


def idm_profile(v0, target, leads, front, accel, clock=None):
    """0.1 s IDM+ on the corridor over 4 s -> arcs at 0.5 .. 4 s. Leads act with a 0.4 s reaction delay; `clock` (9,) is a virtual lead, the human's position."""
    C, nd = FOLLOW, int(round(TAU_S / DT))
    s, v, a_prev = 0.0, float(v0), 0.0
    S, V = [0.0], [v]
    sq = np.sqrt(accel * C["b_comf"])
    for i in range(N_STEPS):
        t, tp = i * DT, i * DT - TAU_S
        sp, vp = (S[i - nd], V[i - nd]) if i >= nd else (v0 * tp, float(v0))
        vt = max(target[int(np.clip(round(s), 0, len(target) - 1))], 0.1)
        free = accel * (1 - (v / vt) ** DELTA)
        a = free if v <= vt else max(-C["b_comf"], free)
        for rear, inside, va in leads:
            if tp >= 0:
                if not inside[min(int(round(tp / 0.5)), 8)]:
                    continue
                r, vl = float(np.interp(tp, BOX_TIMES, rear)), float(np.interp(tp, BOX_TIMES, va))
            else:
                if not inside[0]:
                    continue
                r, vl = float(rear[0] + va[0] * tp), float(va[0])
            g = r - (sp + front)
            if g < -0.5 or g > 150:
                continue
            ss = C["s0"] + max(0.0, vp * C["T"] + vp * (vp - vl) / (2 * sq))
            a = min(a, accel * (1 - (ss / max(g, 0.1)) ** 2)) if g > 0.1 else -B_MAX
        if clock is not None:
            gv = float(np.interp(t, BOX_TIMES, clock)) - s
            vv = float(np.interp(t, BOX_TIMES[1:] - 0.25, np.diff(clock) / 0.5))
            sv = 0.5 + max(0.0, v * 0.3 + v * (v - vv) / (2 * sq))
            a = min(a, accel * (1 - (sv / gv) ** 2) if gv > 0.1 else -C["b_comf"])
        a = float(np.clip(a, -B_MAX, accel))
        if a > a_prev:
            a = min(a, a_prev + JERK_UP * DT)
        vn = max(0.0, v + a * DT)
        a = (vn - v) / DT
        s += 0.5 * (v + vn) * DT
        v, a_prev = vn, a
        S.append(s)
        V.append(v)
    return np.array(S)[5::5]


def _curve_cap(cor, v0):
    """(8,) arcs of the curvature-capped profile from v0 at comfort braking."""
    b, limit = FOLLOW["b_comf"], _curve_limit(cor)
    u = np.arange(len(limit), dtype=np.float64)
    s, v, out = 0.0, float(v0), []
    for i in range(N_STEPS):
        j = int(min(s, 100))
        lim = float(np.min(np.sqrt(limit[j:] ** 2 + 2 * b * np.maximum(u[j:] - s, 0))))
        vn = max(0.0, min(v + 3.0 * DT, max(lim, v - b * DT)) if v > lim else v + 3.0 * DT)
        s += 0.5 * (v + vn) * DT
        v = vn
        if (i + 1) % 5 == 0:
            out.append(s)
    return np.array(out)


def _lead_cap(leads, front):
    """(8,) arcs: front >= hard gap behind every in-path lead that was ahead at t0."""
    cap = np.full(8, np.inf)
    for rear, inside, va in leads:
        if inside[0] and rear[0] - front > -0.5:
            for j in range(1, 9):
                if inside[j]:
                    cap[j - 1] = min(cap[j - 1], rear[j] - front - HARD_GAP_M - FOLLOW["T_hard"] * max(va[j], 0.0))
    return cap


def closes_gap(arcs, leads, front):
    """The arcs close below the hard gap to an in-path lead, where the gap also shrank by more than 0.5 m from t0 (a breach made, not inherited)."""
    v = np.maximum(np.diff(np.r_[0.0, arcs]) / 0.5, 0.0)
    for rear, inside, _ in leads:
        g0 = rear[0] - front
        if not inside[0] or g0 <= -0.5:
            continue
        for j in range(1, 9):
            if inside[j]:
                g = rear[j] - (arcs[j - 1] + front)
                if g < HARD_GAP_M + FOLLOW["T_hard"] * v[j - 1] and g < g0 - 0.5:
                    return True
    return False


def ego_circles(poses, veh):
    """The ego footprint at poses (m, 3) as 3 circles of radius W / 2 -> centres px, py (m, 3)."""
    L, W, off = veh
    h = poses[:, 2]
    k = np.array([-1.0, 0.0, 1.0]) * max(L / 2 - W / 2, 0.0)
    return poses[:, 0, None] + off * np.cos(h)[:, None] + k * np.cos(h)[:, None], poses[:, 1, None] + off * np.sin(h)[:, None] + k * np.sin(h)[:, None]


def box_distance(px, py, b):
    """Signed distance (..., m) of points to the boxes b (..., 5); px, py broadcast against b[..., None]."""
    dx, dy = px - b[..., 0, None], py - b[..., 1, None]
    c, s = np.cos(b[..., 2, None]), np.sin(b[..., 2, None])
    lx, ly = np.abs(c * dx + s * dy) - b[..., 3, None] / 2, np.abs(-s * dx + c * dy) - b[..., 4, None] / 2
    return np.hypot(np.maximum(lx, 0), np.maximum(ly, 0)) + np.minimum(np.maximum(lx, ly), 0)


def overlaps(poses, box, ok, veh):
    """Ego at the 8 poses against the boxes at the same times that were ahead at t0."""
    px, py = ego_circles(poses, veh)
    sdf = box_distance(px[:, None], py[:, None], box[1:9])
    return bool(((sdf < veh[1] / 2).any(-1) & ok[1:9] & (ok[0] & (box[0, :, 0] > 0))[None]).any())


def human_clock(track, t0, s_ego):
    """(9,) the human's arc ahead of the ego at t0 + 0 .. 4 s; past the log it runs on at the human's last speed. None without a station."""
    if not np.isfinite(s_ego):
        return None
    T = int(t0) + np.r_[0, T_LABEL_US]
    _, sq, ok = track.at_time(T)
    last = track.t[-1]
    v_end = float(np.median(track.v[track.t >= last - 1_000_000]))
    return np.where(ok | (T < last), sq, track.s[-1] + max(v_end, 0.0) * (T - last) / 1e6) - s_ego


def pace_label(ref, row, track, horizon, served_arcs, lateral_poses):
    """One row -> (poses (8, 3), situation). The lateral label comes in at the served arcs; it is returned unchanged unless the pace rule moves it."""
    A, v0, veh = row["anchor"], float(row["v0"]), row["veh"]
    front, half_w = float(veh[2] + veh[0] / 2), float(veh[1] / 2)
    box, ok = row["box"].astype(np.float64), row["box_ok"]
    tpath = lane_return_path(ref, A, v0, REACH_M, horizon)
    cor = Corridor.on_teacher_path(tpath, A, row["path_h"])
    G = actors_on(cor, box, ok, row["box_cls"])
    path_v = np.nan_to_num(np.asarray(row["path_v"], np.float64), nan=0.0)
    target = _target_speed(cor, path_v, v0, _visible_speed(G, float(path_v[20:].max())))
    reach = max(30.0, 4.0 * max(v0, float(target[0])) + 15.0)
    leads, gap0 = in_path_leads(G, front, half_w)
    if _yields(G, front, half_w, reach) or track.cue(float(row["s_ego"]), int(row["t0_us"]), v0, gap0):
        return lateral_poses, "YIELD"
    lead_v0 = next((float(va[0]) for rear, inside, va in leads if inside[0] and abs(rear[0] - front - gap0) < 1e-6), np.nan)
    launch = v0 < V_LAUNCH and (gap0 > LAUNCH_GAP_M or np.nan_to_num(lead_v0, nan=0.0) > V_MOVING)
    situation = "LAUNCH" if launch else "LEAD" if gap0 <= reach else "FREE"
    clock = human_clock(track, row["t0_us"], float(row["s_ego"]))
    clock = None if clock is None else clock + CLOCK_MARGIN_M
    usable = clock is not None and np.isfinite(clock).all()
    profile = idm_profile(v0, target, leads, front, FOLLOW["a_launch" if launch else "a_acc"], None if launch or not usable else clock)
    push = np.minimum(profile, _curve_cap(cor, v0)) if launch or usable else np.full(8, -np.inf)
    arcs = np.minimum(np.maximum(served_arcs, push), _lead_cap(leads, front))
    arcs = np.maximum(np.maximum(np.minimum.accumulate(arcs[::-1])[::-1], 0.0), served_arcs)
    if np.abs(arcs - served_arcs).max() <= 1e-4:
        return lateral_poses, situation
    new = place(tpath, arcs, A)
    before = overlaps(lateral_poses, box, ok, veh)
    if lateral_read(new) > A_LAT_LIMIT or (overlaps(new, box, ok, veh) and not before) or not np.isfinite(new).all() or (
            closes_gap(arcs, leads, front) and not closes_gap(served_arcs, leads, front)):
        return lateral_poses, situation
    return new, situation
