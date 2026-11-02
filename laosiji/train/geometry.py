"""Plan geometry: the 0.1 s grid, the car's footprint on a raster, the car against object boxes.

A plan is 8 rear-axle poses (left +) at 0.5 .. 4 s. With the origin it is interpolated to 41 steps and a nuPlan Pacifica
is placed on every step.

Rasters hold signed distance in a row's frame at t0, cells (NH, NW) along x and y. A row may be fed in a perturbed frame
(the yaw-rate rows): off = (dy, dpsi) of its t0 pose in the raster's frame, and the plan is mapped back before sampling.
The rollouts read the same rasters in numpy (rollout/surface.footprint_margins, another environment): both take the time
grids and footprint points from laosiji/common.py and the canvas from laosiji/store.py, and read cell centres
bilinearly with border padding, FAR off the canvas.

Objects: the signed distance of two boxes is the smaller of the corner-to-box distances, both ways round.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..common import CORNERS, FRONT, HALF_W, REAR, SIDE_MIDPOINTS, T_DENSE, T_PLAN
from ..store import FAR, LATERAL_BINS_DEG, NH, NW, PLAIN

FOOTPRINTS = torch.tensor([CORNERS + CORNERS, CORNERS + SIDE_MIDPOINTS])     # [4 corners, repeated | 8 points] (2, 8, 2)
LATERAL_REACH = 3.0                                          # objects further to the side do not count, unless overlapping
BIN_DEG = float(LATERAL_BINS_DEG[1] - LATERAL_BINS_DEG[0])


def _interpolation() -> torch.Tensor:
    """(41, 9): linear interpolation of T_PLAN [origin, 8 poses] onto T_DENSE."""
    t = T_PLAN
    M = np.zeros((len(T_DENSE), len(t)), np.float32)
    for k, tt in enumerate(T_DENSE):
        j = min(np.searchsorted(t, tt, side="right") - 1, 7)
        f = (tt - t[j]) / (t[j + 1] - t[j])
        M[k, j], M[k, j + 1] = 1 - f, f
    return torch.from_numpy(M)


INTERP = _interpolation()


def densify(poses, weights=INTERP):
    """(B, 9, ...) [origin, 8 poses] or annotated times -> (B, 41, ...) on the 0.1 s grid."""
    return torch.tensordot(weights.to(poses), poses.transpose(0, 1), 1).transpose(0, 1)


def densify_valid(valid):
    """(B, 9, K) bool -> (B, 41, K): a step is valid when every annotated time it reads is."""
    return densify((~valid).float(), INTERP > 0) < 0.5


def shape_only(x, y, yaw):
    """Poses (B, K) -> (x~, y~) with the same values and d(x~, y~) / d(x, y) = n n^T, n the unit normal of the detached
    heading: a hinge on these poses can move the path sideways and turn it but cannot pull a pose back along the path."""
    xd, yd, yawd = x.detach(), y.detach(), yaw.detach()
    nx, ny = -torch.sin(yawd), torch.cos(yawd)
    s = nx * (x - xd) + ny * (y - yd)                        # 0 in value, carries the cross-heading gradient
    return xd + nx * s, yd + ny * s


def canvas_grid(xy, x0, y0, cell_x, cell_y):
    """Points (..., 2) on a canvas of NH x NW cells -> grid_sample coordinates gx, gy (...), -1 .. 1 from edge to edge."""
    return (xy[..., 0] - x0) / (cell_x * (NH / 2)) - 1.0, (xy[..., 1] - y0) / (cell_y * (NW / 2)) - 1.0


def sample_sdf(raster, xy, geom):
    """raster (B, NH, NW), xy (B, P, 2), geom (B, 4) x0, y0, cell x, cell y -> (B, P) bilinear reads, FAR off the canvas."""
    gx, gy = canvas_grid(xy, *geom[:, :, None].unbind(1))
    grid = torch.stack([gy, gx], -1)[:, :, None]
    v = F.grid_sample(raster[:, None].float(), grid, mode="bilinear", padding_mode="border", align_corners=False)[:, 0, :, 0]
    return v.masked_fill((gx.abs() > 1) | (gy.abs() > 1), FAR)


def footprint_sdf(x, y, yaw, off, points, raster, geom):
    """x, y, yaw (B, 8) in each row's own frame, points (B, K, 2) -> sdf at the footprint on the 41 steps (B, 41 K)."""
    dy, dyaw = off[:, :1], off[:, 1:]
    c, s = torch.cos(dyaw), torch.sin(dyaw)
    poses = torch.stack([c * x - s * y, dy + s * x + c * y, yaw + dyaw], -1)
    start = torch.stack([torch.zeros_like(dy), dy, dyaw], -1)      # the plan starts at the perturbed pose
    d = densify(torch.cat([start, poses], 1))
    c, s = torch.cos(d[..., 2:3]), torch.sin(d[..., 2:3])
    px = d[..., :1] + c * points[:, None, :, 0] - s * points[:, None, :, 1]
    py = d[..., 1:2] + s * points[:, None, :, 0] + c * points[:, None, :, 1]
    return sample_sdf(raster, torch.stack([px, py], -1).flatten(1, 2), geom)


def box_sdf(px, py, cx, cy, yaw, half_l, half_w):
    """Signed distance of points to oriented boxes (centre, heading, half extents); broadcasting."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    dx, dy = px - cx, py - cy
    qx = (c * dx + s * dy).abs() - half_l
    qy = (-s * dx + c * dy).abs() - half_w
    return torch.sqrt(qx.clamp_min(0) ** 2 + qy.clamp_min(0) ** 2 + 1e-12) + torch.maximum(qx, qy).clamp_max(0)


def box_corners(cx, cy, yaw, half_l, half_w):
    """Box parameters (...) -> corner x, y (..., 4)."""
    c, s = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]
    u = cx.new_tensor([1.0, 1.0, -1.0, -1.0]) * half_l[..., None]
    v = cx.new_tensor([1.0, -1.0, 1.0, -1.0]) * half_w[..., None]
    return cx[..., None] + c * u - s * v, cy[..., None] + s * u + c * v


def ego_to_objects(d, box, extend):
    """d (B, 41, 3) ego poses, box (B, 41, K, 5) x, y, yaw, length, width; the ego box has its front edge moved forward by `extend`.

    -> gap (B, 41, K) signed distance of the two boxes; lon, lat of the object's centre about the plain ego box;
    half_l of the object; corridor: the object overlaps the car's lateral extent in the ego frame of that step."""
    ex, ey, eyaw = d[..., :1], d[..., 1:2], d[..., 2:3]
    c, s = torch.cos(eyaw), torch.sin(eyaw)
    centre = (FRONT + extend + REAR) / 2
    ecx, ecy = ex + c * centre, ey + s * centre
    hl, hw = torch.full_like(ecx, (FRONT + extend - REAR) / 2), torch.full_like(ecx, HALF_W)
    ox, oy, oyaw, ohl, ohw = box[..., 0], box[..., 1], box[..., 2], box[..., 3] / 2, box[..., 4] / 2
    qx, qy = box_corners(ecx, ecy, eyaw, hl, hw)
    ego_in_object = box_sdf(qx, qy, ox[..., None], oy[..., None], oyaw[..., None], ohl[..., None], ohw[..., None]).amin(-1)
    px, py = box_corners(ox, oy, oyaw, ohl, ohw)
    object_in_ego = box_sdf(px, py, ecx[..., None], ecy[..., None], eyaw[..., None], hl[..., None], hw[..., None]).amin(-1)
    rx, ry = ox - (ex + c * (FRONT + REAR) / 2), oy - (ey + s * (FRONT + REAR) / 2)
    side = -s[..., None] * (px - ex[..., None]) + c[..., None] * (py - ey[..., None])
    corridor = (side.amax(-1) > -HALF_W) & (side.amin(-1) < HALF_W)
    return torch.minimum(ego_in_object, object_in_ego), c * rx + s * ry, -s * rx + c * ry, ohl, corridor


def agent_hinge(d, box, valid, margin):
    """(B,) over the 41 steps of the worst counted object: ahead of the car, in reach or overlapping; the margin holds in
    the corridor, beside it only contact counts."""
    gap, lon, lat, _, corridor = ego_to_objects(d, box, margin)
    counted = valid & (lon > 0) & ((lat.abs() < LATERAL_REACH) | (gap < 0))
    return (torch.where(corridor, margin, 0.0) - gap).clamp_min(0).masked_fill(~counted, 0.0).amax(-1).mean(1)


def side_hinge(d, box, valid, buffer):
    """(B,) over steps 1 .. 40 of relu(buffer - distance) to the nearest object outside the corridor and not behind the car."""
    gap, lon, _, ohl, corridor = ego_to_objects(d, box, 0.0)
    counted = valid & ~corridor & (lon > -((FRONT - REAR) / 2 + ohl))
    return (buffer - gap.masked_fill(~counted, 1e3).amin(-1)[:, 1:]).clamp_min(0).mean(1)


def region_depth(raster, d):
    """raster (B, 7, NH, NW) signed distance on the plain canvas, + outside, per heading bin; d (B, 41, 3) -> (B,) mean over
    steps 1 .. 40 of how deep the rear axle is inside the region, each step read at the bin of its own heading."""
    xy, heading = d[:, 1:, :2], d[:, 1:, 2].detach()
    bin_ = torch.round(torch.rad2deg(heading).clamp(-90.0, 90.0) / BIN_DEG).long() + raster.shape[1] // 2
    gx, gy = canvas_grid(xy, *PLAIN)
    grid = torch.stack([gy, gx], -1)[:, :, None]
    v = F.grid_sample(raster.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)[..., 0]
    return torch.relu(-v.gather(1, bin_[:, None]).squeeze(1)).mean(1)
