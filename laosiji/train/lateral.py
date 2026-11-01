"""Lateral terms of the pool rows: no target pose and no pull toward a centre line, only regions the plan must stay out of.

Kerb and vehicle contact are the existing road and agent hinges. Three more terms act on every pool row, each moving the plan's poses only across
their own heading (`shape_only`):

  oncoming  the rear axle inside an opposite-direction lane, judged per plan point at the plan's own heading. A raster holds per row and per heading
            bin (-90 .. +90 deg in 30 deg steps, the row's t0 heading = 0) the signed distance (m, + outside) to the cells an evaluator would call
            oncoming at that heading, junction cells left out; the point reads the bin of its own heading. relu(-sdf), mean over the 40 dense steps.
  soft      the same on same-direction lanes that are not the ego's own lane chain.
  side      logged objects outside the ego's lateral corridor and not behind it, plain ego box: relu(buffer - distance), max over objects, mean over
            the 40 dense steps.

Each term enters as 10 x weight x value: the trainer multiplies by the pool-row weight and sums over the pool rows / imitation rows. The raster may
cover only the pool's first rows and stays a host memmap, gathered per batch.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .hinges import AgentHinge, box_corners, box_sdf, interp_matrix

BIN_DEG = 30.0


def shape_only(x, y, psi):
    """Poses (n, K) -> (x~, y~) with the same values and d(x~, y~) / d(x, y) = n n^T, n = unit normal of the detached heading: a hinge on these poses
    can move the path sideways and turn it but cannot pull a pose back along the path. The yaw is not touched."""
    xd, yd, pd = x.detach(), y.detach(), psi.detach()
    nx, ny = -torch.sin(pd), torch.cos(pd)
    s = nx * (x - xd) + ny * (y - yd)                     # 0 in value, carries the cross-heading gradient
    return xd + nx * s, yd + ny * s


def gather(raster, rows):
    """raster[rows] of a host memmap; rows past its end read its last row (their `ok` is False)."""
    ri = np.minimum(rows.detach().cpu().numpy(), len(raster) - 1)
    u, inv = np.unique(ri, return_inverse=True)
    t = torch.from_numpy(np.ascontiguousarray(raster[u])).to(rows.device, non_blocking=True)
    return t[torch.as_tensor(inv.reshape(-1), device=rows.device)]


class LateralTerms:
    def __init__(self, raster_dir, pool_dir, names, dev, oncoming, soft, side, buffer):
        names = np.asarray(names).astype(str)
        self.w_onc, self.w_soft, self.w_side, self.buffer = oncoming, soft, side, buffer
        self.M = torch.as_tensor(interp_matrix(), dtype=torch.float32, device=dev)
        z = np.load(raster_dir / "meta.npz")
        nr = len(z["names"])
        assert np.array_equal(z["names"].astype(str), names[:nr]), f"{raster_dir}: rows != the pool's"
        assert np.array_equal(z["bins"], np.arange(-90.0, 91.0, BIN_DEG)), "heading bins"
        self.bins = len(z["bins"])
        self.ok = torch.as_tensor(np.r_[z["ok"].astype(bool), np.zeros(len(names) - nr, bool)], device=dev)
        self.onc, self.soft = (np.load(raster_dir / f"{k}.npy", mmap_mode="r") for k in ("onc", "soft"))
        self.agents = AgentHinge(pool_dir / "agent.npz", names, dev, 0.0)

    def dense(self, poses):
        """(n, 8, 3) rear-axle poses -> (n, 41, 3) shape-only poses at 0 .. 4 s every 0.1 s."""
        x, y, psi = poses[..., 0], poses[..., 1], poses[..., 2]
        xs, ys = shape_only(x, y, psi)
        P0 = torch.cat([torch.zeros_like(poses[:, :1]), torch.stack([xs, ys, psi], -1)], 1)
        return torch.einsum("kj,bjc->bkc", self.M, P0)

    def region(self, d, rows, raster):
        """Dense poses (n, 41, 3) -> (n,) mean over steps 1 .. 40 of relu(-sdf) of the rear axle, each step read at its heading's bin."""
        P, h = d[:, 1:, :2], d[:, 1:, 2].detach()
        b = torch.round(torch.rad2deg(h).clamp(-90.0, 90.0) / BIN_DEG).long() + self.bins // 2
        g = torch.stack([(P[..., 1] + 24.0) / 24.0 - 1.0, (P[..., 0] + 8.0) / 32.0 - 1.0], -1)[:, :, None]   # the drivable raster's canvas
        m = F.grid_sample(gather(raster, rows).float(), g, mode="bilinear", padding_mode="border", align_corners=False)[..., 0]   # (n, bins, 40)
        return torch.relu(-m.gather(1, b[:, None]).squeeze(1)).mean(1) * self.ok[rows].float()

    def side_distance(self, d, rows):
        """Dense poses -> (n, 40) distance of the plain ego box to the nearest side object at steps 1 .. 40 (1e3 when none is counted)."""
        ah = self.agents
        bx, valid = ah.boxes(rows)
        ex, ey, eps = d[..., 0:1], d[..., 1:2], d[..., 2:3]
        c, s = torch.cos(eps), torch.sin(eps)
        ecx, ecy = ex + c * ah.e_off, ey + s * ah.e_off
        hl_e, hw_e = torch.full_like(ecx, ah.e_hl), torch.full_like(ecx, ah.e_hw)
        ox, oy, oyaw, ohl, ohw = bx[..., 0], bx[..., 1], bx[..., 2], bx[..., 3] / 2, bx[..., 4] / 2
        qx, qy = box_corners(ecx, ecy, eps, hl_e, hw_e)
        d1 = box_sdf(qx, qy, ox[..., None], oy[..., None], oyaw[..., None], ohl[..., None], ohw[..., None]).amin(-1)
        px, py = box_corners(ox, oy, oyaw, ohl, ohw)
        d2 = box_sdf(px, py, ecx[..., None], ecy[..., None], eps[..., None], hl_e[..., None], hw_e[..., None]).amin(-1)
        dist = torch.minimum(d1, d2)
        lon = c * (ox - ecx) + s * (oy - ecy)
        lc = -s[..., None] * (px - ex[..., None]) + c[..., None] * (py - ey[..., None])
        corridor = (lc.amax(-1) > -ah.e_hw) & (lc.amin(-1) < ah.e_hw)
        counted = valid & ~corridor & (lon > -(ah.e_hl + ohl))
        return dist.masked_fill(~counted, 1e3).amin(-1)[:, 1:]

    def __call__(self, poses, rows):
        """poses (n, 8, 3), rows (n,) pool rows -> {term: (n,)}, weighted."""
        d = self.dense(poses)
        onc = self.region(d, rows, self.onc)
        soft = self.region(d, rows, self.soft)
        side = (self.buffer - self.side_distance(d, rows)).clamp_min(0).mean(1) * self.agents.ok[rows].float()
        return {"lat_onc": 10.0 * self.w_onc * onc, "lat_soft": 10.0 * self.w_soft * soft, "lat_side": 10.0 * self.w_side * side}
