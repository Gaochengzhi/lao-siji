"""Rasters of a row: where the plan may and may not go, as signed distance fields in the row frame.

Road: the surface the evaluator calls on-road. On PAI scenes this is the component around the ego among the cells no same-level road edge crosses, plus the
lane polygons and road areas; the component grows in 80 m bands because one long canvas escapes through any gap in the edges. On nuPlan scenes the map has
no edges at this level and the surface is the lanes and road areas alone.
Lateral: per heading bin, cells an evaluator would call oncoming, and same-direction cells outside the ego's own lane chain; junctions, grown by 6 m, left out.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.ndimage import distance_transform_edt as edt
from scipy.ndimage import label as components

from .track import wrap

NH, NW, FINE, PAD = 128, 96, 0.25, 8.0
PLAIN = (-8.0, -24.0, 0.5, 0.5)              # x0, y0, cell x, cell y: x -8 .. 56 m
STRETCHED = (-8.0, -24.0, 1.25, 0.5)         # x -8 .. 152 m
BANDS = ((0, 320, 0), (256, 576, 288), (512, 704, 544))   # fine-canvas rows of each 80 m band: lo, hi, rows taken from here on
LEVEL_M, MAP_REACH_M, MARGIN = 3.0, 170.0, 0.3
FRONT, REAR, HALF_W, MID = 4.049, -1.127, 1.1485, 1.461   # nuPlan Pacifica about the rear axle
CORNERS = np.array([[FRONT, HALF_W], [FRONT, -HALF_W], [REAR, HALF_W], [REAR, -HALF_W]])
CORNERS_AND_SIDES = np.r_[CORNERS, [[FRONT, 0.0], [REAR, 0.0], [MID, HALF_W], [MID, -HALF_W]]]
BINS_DEG = np.arange(-90.0, 91.0, 30.0)
SAME, ONCOMING, JUNCTION = np.radians(60.0), np.radians(120.0), np.radians(30.0)
OWN_AHEAD_M, OWN_BEHIND_M, JUNCTION_GROW_M = 100.0, 20.0, 6.0
T_DENSE = np.arange(41) * 0.1


class Canvas:
    """The fine (0.25 m) drawing canvas of one raster geometry, padded on every side."""

    def __init__(self, geom):
        self.geom = geom
        self.x0, self.y0 = geom[0] - PAD, geom[1] - PAD
        self.nx, self.ny = int((NH * geom[2] + 2 * PAD) / FINE), int((NW * geom[3] + 2 * PAD) / FINE)
        self.bx, self.by = int(geom[2] / FINE), int(geom[3] / FINE)

    def ring(self, xy, pose):
        c, s = np.cos(pose[2]), np.sin(pose[2])
        d = np.asarray(xy)[:, :2] - pose[:2]
        x, y = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        return np.round(np.stack([(y - self.y0) / FINE - 0.5, (x - self.x0) / FINE - 0.5], -1) * 16).astype("i4")

    def fill(self, area, pose):
        import cv2
        img = np.zeros((self.nx, self.ny), np.uint8)
        if area is not None:
            for g in (area.geoms if hasattr(area, "geoms") else [area]):
                cv2.fillPoly(img, [self.ring(g.exterior.coords, pose)], 1, shift=4)
                for h in g.interiors:
                    cv2.fillPoly(img, [self.ring(h.coords, pose)], 0, shift=4)
        return img

    def sdf(self, inside):
        """Fine mask -> (NH, NW) float16 signed distance, + inside, block mean of the fine cells, clipped at 20 m."""
        if inside.all():
            return np.full((NH, NW), 20.0, np.float16)
        if not inside.any():
            return np.full((NH, NW), -20.0, np.float16)
        d = edt(inside) - edt(~inside)
        d = np.where(inside, d - 0.5, d + 0.5) * FINE
        p = int(PAD / FINE)
        return np.clip(d[p:self.nx - p, p:self.ny - p].reshape(NH, self.bx, NW, self.by).mean((1, 3)), -20, 20).astype(np.float16)


def road_map(ds, anchors):
    """The scene's surface for rasters near the anchors (m, 2): the union U of lanes and road areas, road-edge polylines E."""
    import shapely
    from eval.scorers.offroad import _get_lane_polygon, _repair_polygonal_geometry
    from shapely.ops import unary_union
    from trajdata.maps.vec_map_elements import MapElementType as MT
    vm, vc = ds.map, ds.rig.vehicle_config
    lo, hi = np.asarray(anchors).min(0) - MAP_REACH_M, np.asarray(anchors).max(0) + MAP_REACH_M
    polys = [_get_lane_polygon(ln) for ln in vm.lanes if ((np.asarray(ln.center.points)[:, :2] >= lo) & (np.asarray(ln.center.points)[:, :2] <= hi)).all(1).any()]
    try:
        for ra in vm.get_road_areas_within(np.r_[(lo + hi) / 2, 0.0], float(np.hypot(*(hi - lo)) / 2)):
            polys.append(_repair_polygonal_geometry(vm.get_road_area_polygon_2d(ra.id)))
    except Exception:  # noqa: BLE001  maps without road areas
        pass
    U = None
    if polys:
        U = _repair_polygonal_geometry(unary_union(polys)).intersection(shapely.box(*lo, *hi)).buffer(0.001).buffer(-0.001)
    edges = [np.asarray(e.polyline.points, float) for e in vm.elements.get(MT.ROAD_EDGE, {}).values()]
    edges = [np.c_[q[:, :2], q[:, 2] if q.shape[1] > 2 else np.full(len(q), np.nan)] for q in edges if len(q) > 1]
    tr = np.asarray(ds.rig.trajectory.positions, float)
    return dict(U=None if U is None or U.is_empty else U, E=edges, P=np.concatenate(edges) if edges else np.zeros((0, 3)),
                id=np.repeat(np.arange(len(edges)), [len(e) for e in edges]), xy=tr[:, :2], z=tr[:, 2] if tr.shape[1] > 2 else np.full(len(tr), np.nan),
                box_x=float(vc.aabb_x_offset_m + vc.aabb_x_m / 2), box_z=float(vc.aabb_z_offset_m + vc.aabb_z_m / 2))


def union_raster(m, pose, canvas=Canvas(PLAIN)):
    """The lanes and road areas alone."""
    return canvas.sdf(canvas.fill(m["U"], pose) > 0)


def evaluator_raster(m, pose, canvas=Canvas(STRETCHED)):
    """The ego's component among the cells no same-level road edge crosses, plus the union."""
    import cv2
    z_ego = m["z"][np.argmin(((m["xy"] - pose[:2]) ** 2).sum(1))] + m["box_z"]
    bar = np.zeros((canvas.nx, canvas.ny), np.uint8)
    d2 = ((m["P"][:, :2] - pose[:2]) ** 2).sum(1)
    near = d2 < MAP_REACH_M ** 2
    if near.any():
        q, dq, zq = m["id"][near], d2[near], m["P"][near, 2]
        o = np.lexsort((dq, q))
        first = o[np.r_[True, np.diff(q[o]) != 0]]                  # each edge's nearest point decides its level
        keep = q[first][~(np.abs(zq[first] - z_ego) > LEVEL_M)].tolist()
        if keep:
            cv2.polylines(bar, [canvas.ring(m["E"][i], pose) for i in keep], False, 1, shift=4)
    free = bar == 0
    lab, _ = components(free[:BANDS[0][1]])
    i0, j0 = int((m["box_x"] - canvas.x0) / FINE), int(-canvas.y0 / FINE)
    w = lab[i0 - 8:i0 + 9, j0 - 8:j0 + 9]
    ii, jj = np.nonzero(w)
    seed = w[ii, jj][np.argmin((ii - 8) ** 2 + (jj - 8) ** 2)] if len(ii) else 0
    comp = (lab == seed) if seed else np.zeros(lab.shape, bool)
    ins = np.zeros_like(free)
    ins[:BANDS[0][1]] = comp
    for (plo, phi, _), (lo, hi, take) in zip(BANDS, BANDS[1:]):
        lab, _ = components(free[lo:hi])
        ids = np.unique(lab[:phi - lo][comp[lo - plo:]])
        comp = np.isin(lab, ids[ids > 0])
        ins[take:hi] = comp[take - lo:]
    if m["U"] is not None:
        ins |= canvas.fill(m["U"], pose) > 0
    return canvas.sdf(ins)


def footprint_margins(sdf, geom, poses, points):
    """sdf (NH, NW), poses (9, 3) [start, 8 poses] -> (41, K) distance of the footprint points at 0 .. 4 s; a point outside the canvas reads +20."""
    t = np.r_[0, 0.5 * np.arange(1, 9)]
    x, y, h = (np.interp(T_DENSE, t, poses[:, j])[:, None] for j in range(3))
    c, s = np.cos(h), np.sin(h)
    px, py = x + c * points[:, 0] - s * points[:, 1], y + s * points[:, 0] + c * points[:, 1]
    u, v = (px - geom[0]) / geom[2] - 0.5, (py - geom[1]) / geom[3] - 0.5
    outside = (u < -0.5) | (u > NH - 0.5) | (v < -0.5) | (v > NW - 0.5)
    u, v = np.clip(u, 0, NH - 1), np.clip(v, 0, NW - 1)
    i, j = np.minimum(u.astype(int), NH - 2), np.minimum(v.astype(int), NW - 2)
    fu, fv, f = u - i, v - j, sdf.astype(np.float32)
    val = (1 - fu) * ((1 - fv) * f[i, j] + fv * f[i, j + 1]) + fu * ((1 - fv) * f[i + 1, j] + fv * f[i + 1, j + 1])
    return np.where(outside, 20.0, val)


ORIGIN = np.zeros((1, 3))


def label_stays_on(sdf, geom, label):
    """The road hinge is meaningful: the ego box is on the surface at t0 and the row's own target stays on it."""
    return bool(footprint_margins(sdf, geom, np.r_[ORIGIN, label], CORNERS_AND_SIDES).min() >= 0)


def human_stays_clear(sdf, geom, log, log_ok):
    """For a row without a target: the ego box is on the surface at t0, and the human's own next seconds (at least 1 s of log) keep the hinge margin."""
    if footprint_margins(sdf, geom, np.zeros((9, 3)), CORNERS)[0].min() < 0:
        return False
    alive = np.cumprod(log_ok[1:]).astype(bool)
    last = alive.sum() * 0.5
    if last < 1.0:
        return False
    P = log.copy()
    for j in range(1, 9):
        if not alive[j - 1]:
            P[j] = P[j - 1]
    return bool(footprint_margins(sdf, geom, P, CORNERS)[T_DENSE <= last + 1e-9].min() >= MARGIN)


class LateralRegions:
    """Oncoming and soft regions of a scene: per row (2, 7, NH, NW) float16 signed distance, + outside, on the plain canvas."""

    def __init__(self, vm):
        import shapely
        from eval.scorers.offroad import _get_center_line_yaw_at_projection, _get_lane_polygon
        self.vm, self.sh, self.polygon, self.yaw, self.cache = vm, shapely, _get_lane_polygon, _get_center_line_yaw_at_projection, {}
        x0, y0, cx, cy = PLAIN
        self.xc, self.yc = np.meshgrid(x0 + cx * (np.arange(NH) + 0.5), y0 + cy * (np.arange(NW) + 0.5), indexing="ij")
        r = int(JUNCTION_GROW_M / cx)
        self.disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) * cx <= JUNCTION_GROW_M

    def lane(self, ln):
        if ln.id not in self.cache:
            p = self.polygon(ln)
            self.sh.prepare(p)
            self.cache[ln.id] = p, self.sh.LineString(np.asarray(ln.center.points)[:, :2])
        return self.cache[ln.id]

    def own_chain(self, x, y, z, psi):
        """Lanes holding the rear axle at t0 within 60 deg of the heading, their successors up to 100 m and predecessors up to 20 m of centre line."""
        pt = self.sh.Point(float(x), float(y))
        seed = []
        for ln in self.vm.get_lanes_within(np.array([x, y, z], float), 10.0):
            poly, line = self.lane(ln)
            if poly.contains(pt) and abs(wrap(float(self.yaw(line, pt)) - psi)) < SAME:
                seed.append(ln.id)
        own = set(seed)
        for attr, cap in (("next_lanes", OWN_AHEAD_M), ("prev_lanes", OWN_BEHIND_M)):
            front, seen = [(i, 0.0) for i in seed], set(seed)
            while front:
                i, dist = front.pop()
                if dist >= cap:
                    continue
                try:
                    ln = self.vm.get_road_lane(i)
                except Exception:  # noqa: BLE001  a neighbour outside the loaded map
                    continue
                L = float(np.hypot(*np.diff(np.asarray(ln.center.points)[:, :2], axis=0).T).sum())
                for j in getattr(ln, attr):
                    if j not in seen:
                        seen.add(j)
                        own.add(j)
                        front.append((j, dist + L))
        return own, bool(seed)

    def raster(self, a, z):
        sh = self.sh
        c, s = np.cos(a[2]), np.sin(a[2])
        X, Y = self.xc.ravel(), self.yc.ravel()
        P = np.c_[a[0] + c * X - s * Y, a[1] + s * X + c * Y]
        n, bins = len(P), np.radians(BINS_DEG)
        same, onc = np.zeros((len(bins), n), bool), np.zeros((len(bins), n), bool)
        first, junction, in_own = np.full(n, np.nan), np.zeros(n, bool), np.zeros(n, bool)
        own, found = self.own_chain(a[0], a[1], z, a[2])
        for ln in self.vm.get_lanes_within(np.array([P[:, 0].mean(), P[:, 1].mean(), z], float), 60.0):
            poly, line = self.lane(ln)
            inn = sh.contains_xy(poly, P[:, 0], P[:, 1])
            if not inn.any():
                continue
            dd = sh.line_locate_point(line, sh.points(P[inn]))
            q1 = sh.get_coordinates(sh.line_interpolate_point(line, np.minimum(dd + 0.01, line.length)))
            q0 = sh.get_coordinates(sh.line_interpolate_point(line, np.maximum(dd - 0.01, 0)))
            hd = np.arctan2(q1[:, 1] - q0[:, 1], q1[:, 0] - q0[:, 0]) - a[2]
            ii = np.flatnonzero(inn)
            for b, pb in enumerate(bins):
                d = np.abs(wrap(hd - pb))
                same[b, ii] |= d < SAME
                onc[b, ii] |= d > ONCOMING
            prev = first[ii]
            fresh = np.isnan(prev)
            junction[ii[~fresh]] |= np.abs(wrap(hd[~fresh] - prev[~fresh])) > JUNCTION
            first[ii[fresh]] = hd[fresh]
            if ln.id in own:
                in_own[ii] = True
        junction = binary_dilation(junction.reshape(NH, NW), structure=self.disk).ravel()   # the whole intersection
        out = np.zeros((2, len(bins), NH, NW), np.float16)
        for b in range(len(bins)):
            out[0, b] = self.distance((onc[b] & ~same[b] & ~junction).reshape(NH, NW))
            out[1, b] = self.distance((same[b] & ~in_own & ~junction).reshape(NH, NW) if found else np.zeros((NH, NW), bool))
        return out

    @staticmethod
    def distance(mask):
        if not mask.any():
            return np.full(mask.shape, 20.0, np.float32)
        return np.where(mask, -(edt(mask) - 0.5), edt(~mask) - 0.5) * PLAIN[2]
