"""The two geometric hinges on a plan: footprint on a drivable raster, footprint against the logged object boxes.

Both interpolate the 8 plan poses (rear axle, left +, 0.5 .. 4 s) together with the origin to 0.1 s and place a nuPlan Pacifica on every step.

Drivable: signed-distance rasters per row (rear-axle frame at t0, x -8 .. 56 m, y -24 .. 24 m, 0.5 m cells, + inside), sampled at the footprint
points (bilinear, border clamp); mean(relu(margin - sdf)). A row may be given in a perturbed frame (the yaw-rate rows): off = (dy, dpsi) of its t0
pose in the raster's frame; the plan is mapped back before sampling. A label file may hold deduplicated rasters (ix, sdf_file) and its own canvas
(geom = x0, y0, cell x, cell y): footprint points outside such a canvas read +20 (no hinge).

Agent: object boxes per row (rear-axle frame at t0, 9 annotated times, K objects), interpolated in time. Ego box = the Pacifica with its front edge
moved forward by `margin`. Signed distance = min(SDF of the 4 ego corners to the object box, SDF of the 4 object corners to the ego box). Only objects
ahead count; per step relu(margin - min distance).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

X0, Y0, NH, NW = -8.0, -24.0, 128, 96
GEOM0 = (X0, Y0, 0.5, 0.5)                            # the plain raster's canvas: x0, y0, cell x, cell y
FRONT, REAR, HALF_W = 4.049, -1.127, 1.1485           # nuPlan Pacifica about the rear axle
CORNERS = np.array([[FRONT, HALF_W], [FRONT, -HALF_W], [REAR, HALF_W], [REAR, -HALF_W]])
# the corners + the 4 side midpoints, so a box side over a convex road-edge corner reads negative too
PACIFICA_MID = np.r_[CORNERS, [[FRONT, 0.0], [REAR, 0.0], [1.461, HALF_W], [1.461, -HALF_W]]]
FOOTPRINTS = {"pacifica": CORNERS, "pacifica_mid": PACIFICA_MID}
T_POSE, T_DENSE = np.arange(1, 9) * 0.5, np.arange(0, 41) * 0.1
LAT_MAX = 3.0                                         # objects further to the side do not count, unless overlapping
NT = 9                                                # annotated times t0 + 0, 0.5 .. 4 s


def interp_matrix() -> np.ndarray:
    """(41, 9): linear interpolation of [origin, 8 poses] onto the 0.1 s grid."""
    t = np.r_[0, T_POSE]
    M = np.zeros((41, 9))
    for k, tt in enumerate(T_DENSE):
        j = min(np.searchsorted(t, tt, side="right") - 1, 7)
        f = (tt - t[j]) / (t[j + 1] - t[j])
        M[k, j], M[k, j + 1] = 1 - f, f
    return M


class RowBank:
    """Rasters held once per distinct label instead of once per row: bank[rows] reads and bank[rows] = v writes like a dense (n, 1, NH, NW) tensor."""

    def __init__(self, n, dev):
        self.pos = torch.zeros(n, dtype=torch.long, device=dev)
        self.t = torch.empty((0, 1, NH, NW), dtype=torch.float16, device=dev)

    def _append(self, v):
        self.t = torch.cat([self.t, v]) if len(self.t) else v
        if self.t is not v and self.t.is_cuda:
            torch.cuda.empty_cache()                          # the replaced block goes back to the card, not to the allocator's cache

    def add(self, rows, slot, rasters):
        """rows (m,) take the slots `slot` (m,) of the new `rasters` (k, NH, NW) (numpy)."""
        self.pos[torch.as_tensor(rows, device=self.t.device)] = torch.as_tensor(slot, device=self.t.device) + len(self.t)
        self._append(torch.from_numpy(rasters).to(self.t.device)[:, None])

    def __getitem__(self, rows):
        return self.t[self.pos[rows]]

    def __setitem__(self, rows, v):
        self.pos[rows] = torch.arange(len(v), device=self.t.device) + len(self.t)
        self._append(v.to(self.t))


class DrivableHinge:
    """Rasters aligned to a row order `tokens` ("" = no label needed); __call__(x, y, psi, rows) -> mean footprint hinge over the labelled rows.
    `files` and `footprints` are one entry per label source: a row takes the first source that labels it, and that source's footprint."""

    def __init__(self, files, footprints, tokens, off, dev, margin: float = 0.3):
        n = len(tokens)
        self.sdf = RowBank(n, dev)
        ok_all, src, geo = np.zeros(n, bool), np.zeros(n, np.int64), []
        for s, f in enumerate(files):
            z = np.load(f)
            geo.append(tuple(float(v) for v in z["geom"]) if "geom" in z.files else None)
            pos = {t: i for i, t in enumerate(z["tokens"].tolist())}
            idx = np.array([pos.get(t, -1) for t in tokens.tolist()])
            ok = (idx >= 0) & z["ok"][np.maximum(idx, 0)] & ~ok_all
            if "ix" in z.files:                                                  # deduplicated file: token i reads raster ix[i] of the sdf_file next to it
                sdf = np.load(Path(f).parent / str(z["sdf_file"]), mmap_mode="r")
                idx = np.where(idx >= 0, z["ix"][np.maximum(idx, 0)], -1)
            else:
                sdf = z["sdf"]
            rows = np.flatnonzero(ok)
            u, inv = np.unique(idx[rows], return_inverse=True)
            self.sdf.add(rows, inv, sdf[u])
            ok_all |= ok
            src[ok] = s
        self.ok = torch.as_tensor(ok_all, device=dev)
        self.src = torch.as_tensor(src, device=dev)
        self.M = torch.as_tensor(interp_matrix(), dtype=torch.float32, device=dev)
        fpa = [FOOTPRINTS[f] for f in footprints]
        kmax = max(len(c) for c in fpa)                                          # mixed point counts: the smaller footprints repeat whole (same mean / min)
        fpa = [np.tile(c, (kmax // len(c), 1)) if len(c) < kmax else c for c in fpa]
        self.C = torch.as_tensor(np.stack(fpa), dtype=torch.float32, device=dev)   # (S, K, 2)
        self.margin = margin
        self.off = torch.as_tensor(off, dtype=torch.float32, device=dev)
        self.w = None                                                            # per-row weight of the hinge, set by the caller
        self.geo = None if all(g is None for g in geo) else torch.tensor(        # (S, 5): x0, y0, cell x, cell y, mask outside
            [[*(g or GEOM0), float(g is not None)] for g in geo], dtype=torch.float32, device=dev)

    def _sample(self, xy, rows):
        """xy (B, K, 2) footprint points -> (B, K) SDF of each row's raster (bilinear, border clamp; a `geom` canvas: +20 outside it)."""
        g = torch.stack([(xy[..., 1] - Y0) / 24.0 - 1.0, (xy[..., 0] - X0) / 32.0 - 1.0], -1)
        if self.geo is not None:                                                 # rows of a `geom` source take its canvas; every other row keeps the
            G = self.geo[self.src[rows]][:, None]                                # expression above (a tensor divisor rounds differently from a scalar)
            gx = (xy[..., 0] - G[..., 0]) / (G[..., 2] * (NH / 2)) - 1.0
            gy = (xy[..., 1] - G[..., 1]) / (G[..., 3] * (NW / 2)) - 1.0
            m = G[..., 4] > 0
            g = torch.where(m[..., None], torch.stack([gy, gx], -1), g)
        v = torch.nn.functional.grid_sample(self.sdf[rows].float(), g[:, :, None], mode="bilinear", padding_mode="border", align_corners=False)[:, 0, :, 0]
        return v if self.geo is None else v.masked_fill(((gx.abs() > 1) | (gy.abs() > 1)) & m, 20.0)

    def margins(self, x, y, psi, rows):
        """x, y, psi (B, 8) in each row's own frame -> sdf at the interpolated footprint points (B, 41 K)."""
        o = self.off[rows]
        dy, dp = o[:, :1], o[:, 1:]
        c, s = torch.cos(dp), torch.sin(dp)
        P = torch.stack([c * x - s * y, dy + s * x + c * y, psi + dp], -1)
        P0 = torch.cat([torch.stack([torch.zeros_like(dy), dy, dp], -1), P], 1)  # the interpolation starts at the perturbed pose
        d = torch.einsum("kj,bjc->bkc", self.M, P0)
        C = self.C[self.src[rows]]
        c, s = torch.cos(d[..., 2:3]), torch.sin(d[..., 2:3])
        cx = d[..., :1] + c * C[:, None, :, 0] - s * C[:, None, :, 1]
        cy = d[..., 1:2] + s * C[:, None, :, 0] + c * C[:, None, :, 1]
        xy = torch.stack([cx, cy], -1).reshape(len(P), -1, 2)
        return self._sample(xy, rows)

    def __call__(self, x, y, psi, rows):
        ok = self.ok[rows]
        if not ok.any():
            return x.sum() * 0.0
        v = self.margins(x[ok], y[ok], psi[ok], rows[ok])
        return torch.relu(self.margin - v).mean()


def box_sdf(px, py, cx, cy, yaw, hl, hw):
    """Signed distance of points (px, py) to oriented boxes (centre cx, cy, heading yaw, half extents hl, hw); broadcasting tensors."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    dx, dy = px - cx, py - cy
    qx = (c * dx + s * dy).abs() - hl
    qy = (-s * dx + c * dy).abs() - hw
    return torch.sqrt(qx.clamp_min(0) ** 2 + qy.clamp_min(0) ** 2 + 1e-12) + torch.maximum(qx, qy).clamp_max(0)


def box_corners(cx, cy, yaw, hl, hw):
    """(..., ) box params -> (..., 4) corner x, y."""
    c, s = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]
    u = torch.tensor([1.0, 1.0, -1.0, -1.0], device=cx.device) * hl[..., None]
    v = torch.tensor([1.0, -1.0, 1.0, -1.0], device=cx.device) * hw[..., None]
    return cx[..., None] + c * u - s * v, cy[..., None] + s * u + c * v


class AgentHinge:
    """Object boxes aligned to a row order `tokens` ("" = none) on `dev`. side_margin: the margin of objects outside the ego's lateral corridor."""

    def __init__(self, label_file, tokens, dev, margin: float, side_margin=None):
        z = np.load(label_file)
        pos = {t: i for i, t in enumerate(z["tokens"].tolist())}
        idx = np.array([pos.get(t, -1) for t in np.asarray(tokens).tolist()])
        ok = (idx >= 0) & z["ok"][np.maximum(idx, 0)]
        n, k = len(idx), z["valid"].shape[2]
        self.box = torch.zeros((n, NT, k, 5), dtype=torch.float32, device=dev)
        self.val = torch.zeros((n, NT, k), dtype=torch.bool, device=dev)
        rows = np.flatnonzero(ok)
        box, val = z["box"], z["valid"]
        for i in range(0, len(rows), 8192):
            r = rows[i:i + 8192]
            rt = torch.as_tensor(r, device=dev)
            self.box[rt] = torch.from_numpy(box[idx[r]]).to(dev)
            self.val[rt] = torch.from_numpy(val[idx[r]]).to(dev)
        self.ok = torch.as_tensor(ok, device=dev)
        M = interp_matrix()
        self.M = torch.as_tensor(M, dtype=torch.float32, device=dev)
        self.Mv = torch.as_tensor(M > 0, dtype=torch.float32, device=dev)
        self.margin = margin
        self.side_margin = margin if side_margin is None else side_margin
        f = FRONT + margin
        self.e_off, self.e_hl, self.e_hw = (f + REAR) / 2, (f - REAR) / 2, HALF_W
        self.c_off = (FRONT + REAR) / 2                       # centre of the unextended box: the front half plane is taken about it

    def boxes(self, rows):
        """-> object boxes (B, 41, K, 5) and their validity (B, 41, K) on the 0.1 s grid."""
        return torch.einsum("kj,bjoc->bkoc", self.M, self.box[rows]), torch.einsum("kj,bjo->bko", self.Mv, (~self.val[rows]).float()) < 0.5

    def distances(self, x, y, psi, rows):
        """x, y, psi (B, 8) plan poses -> signed distance (B, 41, K) of the extended ego box to each object box, counted mask (B, 41, K), in-corridor
        mask (B, 41, K): the object box overlaps the ego's lateral extent |y| < half width in the ego frame of that step."""
        P = torch.stack([x, y, psi], -1)
        d = torch.einsum("kj,bjc->bkc", self.M, torch.cat([torch.zeros_like(P[:, :1]), P], 1))          # (B, 41, 3)
        bx, valid = self.boxes(rows)
        ex, ey, eps = d[..., 0:1], d[..., 1:2], d[..., 2:3]                                             # (B, 41, 1)
        c, s = torch.cos(eps), torch.sin(eps)
        ecx, ecy = ex + c * self.e_off, ey + s * self.e_off
        hl_e, hw_e = torch.full_like(ecx, self.e_hl), torch.full_like(ecx, self.e_hw)
        ox, oy, oyaw, ohl, ohw = bx[..., 0], bx[..., 1], bx[..., 2], bx[..., 3] / 2, bx[..., 4] / 2
        qx, qy = box_corners(ecx, ecy, eps, hl_e, hw_e)                                                 # ego corners (B, 41, 1, 4)
        d1 = box_sdf(qx, qy, ox[..., None], oy[..., None], oyaw[..., None], ohl[..., None], ohw[..., None]).amin(-1)
        px, py = box_corners(ox, oy, oyaw, ohl, ohw)                                                    # object corners (B, 41, K, 4)
        d2 = box_sdf(px, py, ecx[..., None], ecy[..., None], eps[..., None], hl_e[..., None], hw_e[..., None]).amin(-1)
        dist = torch.minimum(d1, d2)
        rx, ry = ox - (ex + c * self.c_off), oy - (ey + s * self.c_off)
        lon, lat = c * rx + s * ry, -s * rx + c * ry
        counted = valid & (lon > 0) & ((lat.abs() < LAT_MAX) | (dist < 0))
        lc = -s[..., None] * (px - ex[..., None]) + c[..., None] * (py - ey[..., None])
        corridor = (lc.amax(-1) > -HALF_W) & (lc.amin(-1) < HALF_W)
        return dist, counted, corridor

    def per_step(self, x, y, psi, rows):
        """(B, 41) max over counted objects of relu(m - distance), m = margin in the corridor, side_margin outside it."""
        dist, counted, corridor = self.distances(x, y, psi, rows)
        m = torch.where(corridor, self.margin, self.side_margin) if self.side_margin != self.margin else self.margin
        return (m - dist).clamp_min(0).masked_fill(~counted, 0.0).amax(-1)
