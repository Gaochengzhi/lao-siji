"""navtrain and yaw-rate rows and the drivable rasters: everything of a row but its tokens (tokens.py). CPU, AlpaSim environment, from the repository root:

  PYTHONHASHSEED=0 python scripts/data/rows.py [--workers N] [--logs FILE]

AlpaSim's map route search depends on the hash seed. --logs FILE processes only the logs listed there (a test): each row keeps the part it has in the
full build. Reads raw/navtrain/{navtrain.yaml, navsim_logs/trainval, maps} and the nuPlan map cache under scenes/nuplan. Writes stores/navtrain.NN/
{rows.npz, road.npz, render.npz} and stores/yawrate.NN/{rows.npz, render.npz}, NN = 00 .. 11. render.npz is what tokens.py reads.

A navtrain row is a token of the NAVSIM scene filter with a logged future: part = the token's rank in sorted order % 12. The fed row is the NAVSIM agent
input in the rear-axle frame of t0, with the ego velocity taken from the poses: the logs' velocity field reads about 2.7 % above the pose track, the label
and the history come from the poses. It is the slope at t0 of the quadratic through the poses of the last 3 frames (1 s, causal, as a driver can compute
it); below 0.5 m/s, or without those frames, the field scaled by the log's median pose / field speed ratio. Lateral acceleration is fed as 0.

A row's route is the memory a driver would hold had the token been decision k of an 18-decision rollout that follows the log, k = crc32(token) % 18: the
simulator's own map route on the log track, one message per decision at the logged pose.

A yaw-rate row is a navtrain row above 3 m/s whose history is seen from a perturbed pose. The perturbation breaks the plan's continuation of the car's own
turning, which on a log is right and behind a tracker is an undamped loop. Heading error: piecewise linear with knots at the keys, 0 at -1.5 s, increments
a_i ~ N(0, 1 deg) clipped at 2.5 deg; with probability 0.4 only the last increment is drawn (the state one decision after the plan turned the car). Lateral
error: dy at t0, U(+-0.3 m) for those rows, else U(+-1 m), integrating speed x heading error. The target is the logged future in the perturbed frame.
"""
import argparse
import logging
import os
import pickle
import re
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from laosiji import paths  # noqa: E402
from laosiji.serve.frames import ego_row  # noqa: E402
from laosiji.serve.route import finite, in_rig, merge, to_local, window  # noqa: E402

PARTS, FIRST_DECISIONS = 12, 18
LHT = {"sg-one-north"}                                    # left-hand traffic
CITY = {"us-nv-las-vegas-strip": "las_vegas", "us-ma-boston": "boston", "us-pa-pittsburgh-hazelwood": "pittsburgh", "sg-one-north": "singapore"}
SLOW = 0.5                                                # m/s: below it the velocity comes from the field
KEY_T = np.array([-1.5, -1.0, -0.5, 0.0])
SLOT_T = np.round(np.arange(-7, 1) * 0.2, 3)              # the 8 policy slots
ALL_T = np.round(np.union1d(KEY_T, SLOT_T), 3)
SIG, AMAX, P_RECENT, DY_RECENT, DY_WALK, YMAX, VMIN = np.radians(1.0), np.radians(2.5), 0.4, 0.3, 1.0, 2.0, 3.0
TRACK, ROUTE_START = 20, 40.0                             # frames of the log track, AlpaSim's route_start_offset_m
X0, Y0, RES, NH, NW = -8.0, -24.0, 0.5, 128, 96           # raster: x -8 .. 56 m, y -24 .. 24 m, + inside, clipped to +-20 m
FINE, PAD = 0.25, 8.0                                     # the signed distance is taken on a 0.25 m canvas with a margin
CX0, CY0, NX, NY = X0 - PAD, Y0 - PAD, int((NH * RES + 2 * PAD) / FINE), int((NW * RES + 2 * PAD) / FINE)
LAYERS = ("lane_groups_polygons", "intersections", "carpark_areas")   # the surface the NAVSIM scorer's drivable check reads
REACH = 80.0                                              # m around the ego a surface polygon is taken from
RANK, _city = {}, {}                                      # token -> rank, shared with the forked workers; per worker the cities in memory


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def heading(q):
    """Yaw of quaternions (w, x, y, z), the NAVSIM devkit's definition."""
    q = np.asarray(q, np.float64)
    return np.arctan2(2 * (q[:, 0] * q[:, 3] - q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))


def relative(g, G):
    """Poses G (.., 3) -> the frame of pose g (x, y, yaw)."""
    c, s = np.cos(g[2]), np.sin(g[2])
    d = G[..., :2] - g[:2]
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], wrap(G[..., 2] - g[2])], -1)


def in_perturbed(P, dy, dpsi):
    """Poses P (n, k, 3) in the logged t0 frame -> the frame of the perturbed t0 pose (0, dy, dpsi)."""
    dy, dpsi = dy[:, None], dpsi[:, None]
    c, s = np.cos(dpsi), np.sin(dpsi)
    x, y = P[..., 0], P[..., 1] - dy
    return np.stack([c * x + s * y, -s * x + c * y, P[..., 2] - dpsi], -1)


def route_in_perturbed(f, dy, dpsi):
    """Route features (n, 200) in the logged frame -> the perturbed frame."""
    P = f.reshape(-1, 40, 5).copy()
    dy, dpsi = dy[:, None], dpsi[:, None]
    c, s = np.cos(dpsi), np.sin(dpsi)
    x, y, hc, hs, on = P[..., 1] * 20.0, P[..., 2] * 20.0 - dy, P[..., 3].copy(), P[..., 4].copy(), P[..., 0] > 0.5
    P[..., 1:] = np.stack([np.where(on, v, 0) for v in ((c * x + s * y) / 20.0, np.clip((-s * x + c * y) / 20.0, -4, 4), c * hc + s * hs, -s * hc + c * hs)], -1)
    return P.reshape(-1, 200)


def ego_rows(pose, vel, ax, cmd):
    return np.stack([ego_row(p, v[None], (a, 0.0), c) for p, v, a, c in zip(pose, vel, ax, cmd)])


# ---------------------------------------------------------------- drivable surface
def surface(loc):
    """The polygons of a city in map coordinates and their search tree."""
    import geopandas as gpd
    import pyogrio
    from shapely import STRtree
    if loc not in _city.setdefault("surface", {}):
        f = next(paths.data("raw/navtrain/maps", loc).glob("*/map.gpkg"))
        meta = gpd.read_file(f, layer="meta", engine="pyogrio")
        crs = meta[meta["key"] == "projectedCoordSystem"]["value"].iloc[0]
        g = np.concatenate([pyogrio.read_dataframe(f, layer=k).to_crs(crs).geometry.to_numpy() for k in LAYERS])
        _city["surface"][loc] = g, STRtree(g)
    return _city["surface"][loc]


def ring(xy, g):
    p = relative(np.asarray(g), np.c_[np.asarray(xy)[:, :2], np.zeros(len(xy))])
    return np.round(np.stack([(p[:, 1] - CY0) / FINE - 0.5, (p[:, 0] - CX0) / FINE - 0.5], -1) * 16).astype("i4")


def raster(loc, g):
    """Signed distance (NH, NW) to the drivable surface at the pose g (x, y, yaw): cell means of the 0.25 m canvas."""
    import cv2
    from scipy.ndimage import distance_transform_edt as edt
    from shapely import box
    from shapely.ops import unary_union
    polys, tree = surface(loc)
    near = polys[tree.query(box(g[0] - REACH, g[1] - REACH, g[0] + REACH, g[1] + REACH), predicate="intersects")]
    img = np.zeros((NX, NY), np.uint8)
    if len(near):
        u = unary_union(near)
        for p in (u.geoms if hasattr(u, "geoms") else [u]):
            cv2.fillPoly(img, [ring(p.exterior.coords, g)], 1, shift=4)
            for h in p.interiors:
                cv2.fillPoly(img, [ring(h.coords, g)], 0, shift=4)
    ins = img > 0
    if not ins.any():
        return np.full((NH, NW), -20.0, np.float16)
    d = edt(ins) - edt(~ins)
    d = np.where(ins, d - 0.5, d + 0.5) * FINE
    m = int(PAD / FINE)
    return np.clip(d[m:NX - m, m:NY - m].reshape(NH, 2, NW, 2).mean((1, 3)), -20, 20).astype(np.float16)


# ---------------------------------------------------------------- route
class OneStep:
    positions = np.zeros((1, 3))

    def __len__(self):
        return 1


def city_map(loc):
    """The nuPlan map of a city as the simulator holds it, in a local frame -> (VectorMap, origin xy)."""
    import copy
    from alpasim_utils.trajdata_data_source import TrajdataDataSource as Source
    from trajdata.maps import MapAPI
    if loc not in _city.setdefault("route", {}):
        vm = copy.deepcopy(MapAPI(paths.data("scenes/nuplan")).get_map(f"nuplan_test:{CITY[loc]}", incl_road_lanes=True, incl_road_areas=False,
                                                                        incl_ped_crosswalks=False, incl_ped_walkways=False))
        org = np.round(np.asarray(vm.lanes[0].center.points[0, :2], np.float64) / 1000.0) * 1000.0
        world = np.eye(4)
        world[:2, 3] = -org
        stub = SimpleNamespace(_rig=SimpleNamespace(world_to_nre=world), rig=SimpleNamespace(trajectory=OneStep()))
        stub._transform_map_points = lambda *a: Source._transform_map_points(stub, *a)
        Source._apply_coordinate_transform_to_map(stub, vm)
        vm.__post_init__()
        vm.compute_search_indices()
        Source._fix_map_datatypes(stub, vm)
        _city["route"][loc] = vm, org
    return _city["route"][loc]


def route_row(t, p, yaw, i, tok, loc):
    """Route features (200,) of frame i of a log (times t, positions p (n, 3), yaw), or None when the simulator's generator cannot build its route."""
    from alpasim_runtime.route_generator import RouteGenerator, RouteGeneratorMap
    from alpasim_utils.geometry import Pose
    from scipy.interpolate import CubicSpline
    vm, org = city_map(loc)
    k = min(zlib.crc32(f"rm|{tok}".encode()) % FIRST_DECISIONS, i)
    i0, n = i - k, min(TRACK, len(t) - (i - k))
    s = t[i0:i0 + n] - t[i0]
    if n < 2 or np.abs(np.diff(s) - 0.5).max() > 0.05:
        return None
    P = CubicSpline(s, p[i0:i0 + n])(np.arange(int(round(s[-1] / 0.1)) + 1) * 0.1)
    off = np.r_[org, P[0, 2]]
    B = []
    try:
        g = RouteGeneratorMap((P - off).astype(np.float32), vm, route_start_offset_m=ROUTE_START)
        for f in range(i0, i + 1):
            pose = Pose((p[f] - off).astype(np.float32), np.array([0.0, 0.0, np.sin(yaw[f] / 2), np.cos(yaw[f] / 2)], np.float32))
            wp = finite(np.asarray(RouteGenerator.prepare_for_policy(g.generate_route(0, pose)).waypoints, np.float32)[:, :2])
            if len(wp):
                B.append(to_local(np.r_[p[f, :2] - org, yaw[f]], wp))
    except Exception:                                     # noqa: BLE001  off-map and fold-back tracks fail in the simulator as well
        return None
    M = merge(B)
    return window(None if M is None else in_rig(np.r_[p[i, :2] - org, yaw[i]], M)).reshape(-1)


# ---------------------------------------------------------------- one log
def one_log(log):
    """Per row arrays of the log's tokens that have 3 history and 8 future frames."""
    with open(paths.data("raw/navtrain/navsim_logs/trainval", f"{log}.pkl"), "rb") as f:
        L = pickle.load(f)
    t = np.array([x["timestamp"] for x in L], np.int64) * 1e-6
    p = np.array([x["ego2global_translation"] for x in L], np.float64)
    yaw = heading([x["ego2global_rotation"] for x in L])
    G = np.c_[p[:, :2], yaw]
    dyn = np.array([x["ego_dynamic_state"] for x in L], np.float64)
    sp, ch = np.hypot(*dyn[:, :2].T), np.hypot(*np.diff(p[:, :2], axis=0).T) / np.maximum(np.diff(t), 1e-3)
    moving = (sp[:-1] > 2) & (sp[1:] > 2) & (np.diff(t) < 0.6)
    ratio = float(np.median(ch[moving] / (0.5 * (sp[:-1] + sp[1:]))[moving])) if moving.sum() >= 10 else np.nan
    loc = L[0]["map_location"]
    out = []
    for i in range(3, len(L) - 8):
        tok = L[i]["token"]
        if tok not in RANK:
            continue
        v_pose = np.full(2, np.nan)
        if t[i] - t[i - 2] < 1.6:
            a, b = relative(G[i], G[i - 2])[:2], relative(G[i], G[i - 1])[:2]
            ta, tb = t[i - 2] - t[i], t[i - 1] - t[i]
            v_pose = a * (-tb / ((ta - tb) * ta)) + b * (-ta / ((tb - ta) * tb))
        cam = L[i]["cams"]["CAM_F0"]
        route = route_row(t, p, yaw, i, tok, loc)
        try:
            sdf = raster(loc, G[i])
        except Exception:                                 # noqa: BLE001  a broken polygon union: the row has no raster
            sdf = None
        out.append(dict(rank=RANK[tok], token=tok, log=log, lht=loc in LHT, ratio=ratio, v_pose=v_pose, v_field=dyn[i, :2], ax=dyn[i, 2],
                        pose=relative(G[i], G[i - 3:i + 1]), vel=dyn[i - 3:i + 1, :2], fut=relative(G[i], G[i + 1:i + 9]), cmd=np.asarray(L[i]["driving_command"]),
                        paths=[L[j]["cams"]["CAM_F0"]["data_path"] for j in range(i - 3, i + 1)], cam=cam["sensor2lidar_translation"],
                        R=cam["sensor2lidar_rotation"], K=cam["cam_intrinsic"], D=cam["distortion"], route=route, sdf=sdf))
    return out


# ---------------------------------------------------------------- yaw-rate rows
def error_paths(T, a, dy0, v):
    """Lateral and heading error at times T (m,) for increments a (n, 3), final lateral error dy0 (n,), speed v (n,) -> y, psi (n, m)."""
    g = np.linspace(-1.6, 0.0, 161)
    ramp = lambda s: np.clip((np.asarray(s)[None, :, None] - KEY_T[:3]) / 0.5, 0.0, 1.0)  # noqa: E731
    psi = (ramp(g) * a[:, None, :]).sum(-1)
    F = np.concatenate([np.zeros((len(a), 1)), np.cumsum(0.5 * (psi[:, 1:] + psi[:, :-1]) * np.diff(g), 1)], 1)
    Ft = np.stack([np.interp(np.clip(T, -1.6, 0.0), g, f) for f in F])
    return dy0[:, None] - v[:, None] * (F[:, -1:] - Ft), (ramp(np.clip(T, -1.6, 0.0)) * a[:, None, :]).sum(-1)


def perturbation(speed, rng):
    """-> dy, dpsi at t0 (n,) and the errors y, psi at ALL_T (n, 10), redrawn while y leaves +-YMAX."""
    def draw(k):
        recent = rng.random(k) < P_RECENT
        a = np.clip(rng.normal(0.0, SIG, (k, 3)), -AMAX, AMAX)
        a[recent, :2] = 0.0
        return a, rng.uniform(-1.0, 1.0, k) * np.where(recent, DY_RECENT, DY_WALK)
    a, dy = draw(len(speed))
    for _ in range(200):
        bad = np.abs(error_paths(ALL_T, a, dy, speed)[0]).max(1) > YMAX
        if not bad.any():
            break
        a[bad], dy[bad] = draw(int(bad.sum()))
    assert not bad.any()
    return (dy, a.sum(1), *error_paths(ALL_T, a, dy, speed))


def write_part(k, Q, ratio_all):
    """The rows Q of navtrain part k -> its stores and those of its yaw-rate part."""
    get = lambda f, dt=None: np.array([q[f] for q in Q], dt)  # noqa: E731
    v_field, v_pose = get("v_field"), get("v_pose")
    ratio = np.nan_to_num(get("ratio"), nan=ratio_all)
    ok = np.isfinite(v_pose).all(1) & (np.hypot(*np.nan_to_num(v_pose).T) >= SLOW)
    vel = np.where(ok[:, None], v_pose, v_field * ratio[:, None])
    pose, fut, cmd, ax = get("pose"), get("fut"), get("cmd", np.float64), get("ax")
    route = np.stack([np.zeros(200, np.float32) if q["route"] is None else q["route"] for q in Q])
    base = dict(log=get("log"), cam_x=get("cam", np.float32)[:, 0], lht=get("lht", bool))
    render = dict(token=get("token"), paths=np.array([q["paths"] for q in Q]), pose=pose.astype(np.float32), vel=get("vel", np.float32), cam=get("cam", np.float32),
                  R=get("R", np.float32), K=get("K", np.float32), D=get("D", np.float32))
    nav, yr = paths.data("stores", f"navtrain.{k:02d}"), paths.data("stores", f"yawrate.{k:02d}")
    nav.mkdir(parents=True, exist_ok=True), yr.mkdir(parents=True, exist_ok=True)
    np.savez(nav / "rows.npz", ego=np.c_[ego_rows(pose, vel, ax, cmd), route], fut=fut.astype(np.float32), kind="offline", **base)
    n = len(Q)
    has = np.array([q["sdf"] is not None for q in Q])
    ix = np.where(has, np.cumsum(has) - 1, -1).astype("i4")
    np.savez(nav / "road.npz", sdf=np.stack([q["sdf"] for q in Q if q["sdf"] is not None]), ix=ix, geom=np.array([X0, Y0, RES, RES], np.float32))
    np.savez(nav / "render.npz", ys=np.zeros((n, 8), np.float32), ps=np.zeros((n, 8), np.float32), **render)

    speed = np.hypot(*v_field.T)                          # the logged field, as the rows' selection was defined on it
    sel = np.flatnonzero(speed > VMIN)
    dy, dpsi, ys, ps = perturbation(speed[sel], np.random.default_rng([1, k]))
    key, slot = [np.searchsorted(ALL_T, T) for T in (KEY_T, SLOT_T)]
    c, s = np.cos(pose[sel, :, 2]), np.sin(pose[sel, :, 2])
    drift = np.stack([pose[sel, :, 0] - s * ys[:, key], pose[sel, :, 1] + c * ys[:, key], pose[sel, :, 2] + ps[:, key]], -1)
    pose_y = in_perturbed(drift, dy, dpsi)
    ego = np.c_[ego_rows(pose_y, vel[sel], ax[sel], cmd[sel]), route_in_perturbed(route[sel], dy, dpsi)]
    np.savez(yr / "rows.npz", ego=ego, fut=in_perturbed(fut[sel], dy, dpsi).astype(np.float32), kind="yawrate", off=np.c_[dy, dpsi].astype(np.float32), ix=ix[sel],
             road_of=f"navtrain.{k:02d}", **{q: v[sel] for q, v in base.items()})
    np.savez(yr / "render.npz", ys=ys[:, slot].astype(np.float32), ps=ps[:, slot].astype(np.float32), **{q: v[sel] for q, v in render.items()})
    return k, n, len(sel), float((~has).mean()), float(np.mean([q["route"] is not None for q in Q]))


def main():
    logging.disable(logging.WARNING)                      # the route generator warns once per ambiguous lane
    assert os.environ.get("PYTHONHASHSEED") == "0", "set PYTHONHASHSEED=0: AlpaSim's map route search depends on it"
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--logs", type=Path, help="only the logs listed in this file")
    a = ap.parse_args()
    text = paths.data("raw/navtrain/navtrain.yaml").read_text()
    head, tail = text.split("\ntokens:", 1)
    tokens = sorted(re.findall(r"^\s*- '?([^'\s]+)'?\s*$", tail, re.M))
    logs = re.findall(r"^\s*- '?([^'\s]+)'?\s*$", head, re.M)
    if a.logs:
        logs = sorted(set(logs) & set(a.logs.read_text().split()))
    RANK.update({t: i for i, t in enumerate(tokens)})
    print(f"{len(tokens)} tokens, {len(logs)} logs", flush=True)
    by = {k: [] for k in range(PARTS)}
    with ProcessPoolExecutor(a.workers) as ex:
        for n, rows in enumerate(ex.map(one_log, logs)):
            for r in rows:
                by[r["rank"] % PARTS].append(r)
            print(f"{n + 1} / {len(logs)} logs", flush=True)
    ratio_all = float(np.nanmedian([r["ratio"] for Q in by.values() for r in Q]))
    for k, Q in by.items():
        if Q:
            print(write_part(k, sorted(Q, key=lambda r: r["rank"]), ratio_all), flush=True)


if __name__ == "__main__":
    main()
