"""The training loss. A batch holds four kinds of rows:

  imitation  navtrain and yaw-rate rows, relabeled pool rows: the plan to their target poses. Navtrain and yaw-rate rows
             also carry the footprint's drivable hinge.
  anchor     normal rows with the new inputs zeroed: plan to the shipped plan on the same tokens, so the unconditioned
             model stays where it was.
  hinge      pool rows with no target: the state is the policy's own and only the penalty below applies.
  every row  every non-plan head distilled to the shipped model, plan columns too on rows without an imitation or hinge
             term, normalised by the shipped std and the output count, divided by the non-hinge rows.

Pool rows, hinge and relabeled, carry a penalty on the plan's shape only (`shape_only`): the agent hinge, the road hinge
and the lateral terms (oncoming and soft regions, side objects). No target pose, no pull along the path. The penalty is
summed over the pool rows and divided by the imitation rows, so a pool row counts like an imitation row, times `pool_weight`.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..common import T_POSES
from ..model.policy import rear, t_weights
from .geometry import agent_hinge, densify, densify_valid, region_depth, shape_only, side_hinge
from ..store import HINGE, RELABELED, YAWRATE

SIGMA = np.stack([0.3 + 0.2 * T_POSES, 0.1 + 0.1 * T_POSES, np.radians(1.0 + 1.0 * T_POSES)])   # x (m), y (m), yaw (rad) per pose


class Loss:
    def __init__(self, store, recipe):
        self.s, self.r = store, recipe
        dev = store.dev
        self.W = torch.as_tensor(t_weights(T_POSES), device=dev)
        self.sigma = torch.as_tensor(SIGMA, dtype=torch.float32, device=dev)
        self.di, self.pi = torch.as_tensor(store.di, device=dev), torch.as_tensor(store.pi, device=dev)
        self.plan_columns = torch.as_tensor(np.isin(store.di, store.pi), device=dev)

    def pose_error(self, x, y, yaw, tx, ty, tyaw):
        """Huber on the scaled errors of x, y, yaw (B, 8) to their targets -> (B,)."""
        huber = lambda e, sigma: F.huber_loss(e / sigma, torch.zeros_like(e), reduction="none", delta=1.0)  # noqa: E731
        return (huber(x - tx, self.sigma[0]) + huber(y - ty, self.sigma[1]) + huber(yaw - tyaw, self.sigma[2])).mean(1)

    def pool_penalty(self, x, y, yaw, rows, lateral):
        """x, y, yaw (P, 8), rows (P,) store rows -> agent, road and lateral terms, each (P,) and unweighted by `pool_weight`."""
        s, r = self.s, self.r
        xs, ys = shape_only(x, y, yaw)
        d = densify(torch.cat([torch.zeros_like(x[:, :1, None]).expand(-1, -1, 3), torch.stack([xs, ys, yaw], -1)], 1))
        local = rows - s.pool_start
        box, valid = densify(s.box[local]), densify_valid(s.valid[local])

        agent = agent_hinge(d, box, valid, r.agent_margin) * s.agent_ok[local]
        road_weight = torch.where(s.kind[rows] == RELABELED, r.road_weight_relabeled, 1.0) * (s.road_ix[rows] >= 0)
        road = torch.relu(r.margin - s.road_sdf(xs, ys, yaw, rows)).mean(1) * road_weight
        oncoming, soft = (region_depth(lateral[:, k], d) for k in range(2))
        side = side_hinge(d, box, valid, r.side_buffer) * s.agent_ok[local]
        return agent, road, r.oncoming * oncoming + r.soft * soft + r.side * side

    def __call__(self, out, batch):
        """out (128, n) outputs -> total loss, {term: value} for the log."""
        s, r, rows, anchor = self.s, self.r, batch.rows, batch.anchor
        out = out.float()
        x, y, yaw = rear(out[:, self.pi].view(-1, 33, 15), s.cam_x[rows], self.W)
        hinge_row = s.kind[rows] == HINGE
        imitation = ~hinge_row & ~anchor & s.has_target[rows]
        n_imitation = imitation.sum().clamp_min(1)

        tx, ty, tyaw = s.fut[rows].unbind(-1)
        imitate = self.pose_error(x, y, yaw, tx, ty, tyaw)[imitation].sum() / n_imitation
        with torch.no_grad():
            ade = torch.hypot(x - tx, y - ty)[imitation].mean()

        ax, ay, ayaw = rear(s.shipped[rows][:, self.plan_columns].view(-1, 33, 15), s.cam_x[rows], self.W)
        consistency = self.pose_error(x, y, yaw, ax, ay, ayaw)[anchor].sum() / anchor.sum().clamp_min(1)

        e = ((out[:, self.di] - s.shipped[rows]) / s.shipped_std).pow(2)
        plan_too = (~imitation & ~hinge_row).float()
        distill = e[:, ~self.plan_columns].sum(1) + plan_too * e[:, self.plan_columns].sum(1)
        distill = distill.sum() / e.shape[1] / (~hinge_row).sum().clamp_min(1)

        on_raster = imitation & (s.kind[rows] <= YAWRATE) & (s.road_ix[rows] >= 0)
        drivable = torch.relu(r.margin - s.road_sdf(x[on_raster], y[on_raster], yaw[on_raster], rows[on_raster])).mean()

        total = imitate + r.consistency * consistency + r.distillation * distill + r.drivable * drivable
        terms = dict(imitation=imitate, anchor=consistency, distillation=distill, drivable=drivable, ade=ade)
        pool = rows >= s.pool_start
        if pool.any():
            agent, road, lateral = (v.sum() / n_imitation for v in self.pool_penalty(x[pool], y[pool], yaw[pool], rows[pool], batch.lateral))
            total = total + r.pool_weight * r.hinge * (agent + road + lateral)
            terms |= dict(agent=agent, road=road, lateral=lateral)
        return total, terms | dict(total=total)
