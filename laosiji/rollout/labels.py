"""Labels of one rollout's rows, on plain arrays. A row dict `Z` holds per decision t0_us, v0, anchor (3), served (8, 3), s_ego, e0, path (121, 2), path_h,
path_v, path_ok, box (9, 32, 5), box_ok, box_cls, pre (before the scorer's first event and read end), and per rollout veh (length, width, rear axle to box
centre)."""
from __future__ import annotations

import numpy as np

from .pace import Corridor, actors_on, arcs_of, box_distance, closes_gap, ego_circles, in_path_leads, pace_label
from .teacher import A_LAT_LIMIT, HORIZONS_S, lane_return_path, lateral_read, place

V_MIN = 2.0                                  # rows below this fed speed carry no target
CLEAR_M = 0.5


def clearance(poses, box, ok, veh, pose_ok=None):
    """(32,) per object: min over the 8 label times of the gap between the ego footprint at pose j and the box at t0 + 0.5 (j + 1); inf where never valid."""
    px, py = ego_circles(poses, veh)
    v = ok[1:9] & (np.ones(8, bool) if pose_ok is None else pose_ok)[:, None]
    return np.where(v, box_distance(px[:, None], py[:, None], box[1:9]).min(-1) - veh[1] / 2, np.inf).min(0)


def corridor_clearance(poses, box, ok, veh):
    """(32,) per object: min over every human-path pose and any of the 8 object times; > 0 = the object stays out of the human's swept corridor."""
    px, py = ego_circles(poses, veh)
    return np.where(ok[1:9], box_distance(px.reshape(-1), py.reshape(-1), box[1:9]).min(-1) - veh[1] / 2, np.inf).min(0)


def breaks_clearance(label, box, ok, veh, path, path_h, path_ok, v0):
    """The label overlaps an object the human line at the same stations clears, or passes one outside the human's corridor closer than min(the human's
    clearance, 0.5 m)."""
    box, ok, label = box.astype(np.float64), ok & (ok[0] & (box[0, :, 0] > 0))[None], label.astype(np.float64)
    human = Corridor.on_human_path(path, path_h, 0.0, v0)
    u = human.project(label[:, :2])[0]
    at = np.clip(np.round(u - human.U[0]).astype(int), 0, len(human.U) - 1)
    mine = clearance(label, box, ok, veh)
    theirs = clearance(human.pose(u), box, ok, veh, path_ok[at])
    close = (theirs > 0) & np.isfinite(mine) & (mine < np.minimum(theirs, CLEAR_M))
    if ((theirs > 0) & np.isfinite(mine) & (mine < 0)).any():
        return True
    if not close.any():
        return False
    swept = np.arange(0.0, min(float(np.nanmax(u)) + 5.0, float(human.U[-1])) + 1e-6)
    return bool((close & (corridor_clearance(human.pose(swept), box, ok, veh) > 0)).any())


def closes_on_lead(label, served, Z, i):
    """The label closes below the hard gap where the served plan does not."""
    veh, v0 = Z["veh"], float(Z["v0"][i])
    front, half_w = float(veh[2] + veh[0] / 2), float(veh[1] / 2)
    cor = Corridor.on_human_path(Z["path"][i], Z["path_h"][i], float(Z["e0"][i]), v0)
    leads, _ = in_path_leads(actors_on(cor, Z["box"][i].astype(np.float64), Z["box_ok"][i], Z["box_cls"][i]), front, half_w)
    return closes_gap(arcs_of(label), leads, front) and not closes_gap(arcs_of(served), leads, front)


def adaptive_lateral(ref, A, v0, arcs):
    """The lane-return label at the shortest merge horizon whose lateral read stays under the line -> (poses, horizon); None without a label under the line
    at the longest."""
    reads = {}
    for h in HORIZONS_S[::-1]:
        path = lane_return_path(ref, A, v0, arcs[-1], h)
        if path is not None:
            reads[h] = place(path, arcs, A)
    longest = reads.get(HORIZONS_S[-1])
    if longest is None or not np.isfinite(longest).all() or lateral_read(longest) > A_LAT_LIMIT:
        return None, np.nan
    for h in HORIZONS_S:
        if h in reads and np.isfinite(reads[h]).all() and lateral_read(reads[h]) <= A_LAT_LIMIT:
            return reads[h], h
    return longest, HORIZONS_S[-1]


def relabel(Z, ref, track):
    """Every row -> label (n, 8, 3) float32, horizon, situation, flags. A row is usable where keep: fed speed, pre-event, a label under the lateral line, the
    object-clearance filter and the gap filter."""
    n = len(Z["v0"])
    out = dict(label=np.full((n, 8, 3), np.nan, np.float32), horizon=np.full(n, np.nan, np.float32), situation=np.full(n, "", "U6"), drawable=np.zeros(n, bool),
               clear=np.zeros(n, bool), gap=np.zeros(n, bool), changed=np.zeros(n, bool))
    for i in np.flatnonzero(Z["pre"] & (Z["v0"] >= V_MIN)):
        A, v0 = Z["anchor"][i].astype(np.float64), float(Z["v0"][i])
        served = Z["served"][i]
        arcs = arcs_of(served)
        lateral, h = adaptive_lateral(ref, A, v0, arcs)
        if lateral is None:
            continue
        row = {k: Z[k][i] for k in ("anchor", "v0", "s_ego", "t0_us", "path_h", "path_v", "box", "box_ok", "box_cls")} | dict(anchor=A, veh=Z["veh"])
        label, situation = pace_label(ref, row, track, h, arcs, lateral)
        out["drawable"][i], out["horizon"][i], out["situation"][i], out["label"][i] = True, h, situation, label
        out["changed"][i] = label is not lateral
        out["clear"][i] = breaks_clearance(label, Z["box"][i], Z["box_ok"][i], Z["veh"], Z["path"][i], Z["path_h"][i], Z["path_ok"][i], v0)
        out["gap"][i] = closes_on_lead(label, served, Z, i)
    out["keep"] = out["drawable"] & ~out["clear"] & ~out["gap"]
    return out
