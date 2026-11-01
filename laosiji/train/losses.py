"""The training loss.

Every batch holds three kinds of rows:

  imitation  plan -> the logged 8 poses (x, y, yaw at 0.5 .. 4 s), Huber on residuals scaled by a time-growing sigma; every non-plan head distilled to
             the shipped model; the footprint's drivable hinge (rows are in their own frame, so the yaw-rate rows reuse their base token's raster)
  anchor     the new inputs zeroed; plan and every head distilled to the shipped model on the same tokens: the guard that keeps the unconditioned
             model where it was
  pool       rows from closed-loop rollouts, of two kinds by the tab's `mode`:
               self   no imitation target, the state is the policy's own: the road and agent hinges on the own plan (shape only), non-plan heads
                      distilled. These are the hinge-only rows below.
               both   rollout rows with a teacher target: imitation plus the two hinges.
             The lateral terms (lateral.py) act on every pool row.

Weights: the hinges of a pool row are summed over the pool rows and divided by the number of imitation rows, so a pool row counts like an imitation
row, times the pool weight `ho_w`. Logged per step: <term>_mean, _pos (share of rows with a non-zero hinge), _posmean, per row group.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..model.policy import T8, rear, t_weights
from .lateral import shape_only

SIG_X, SIG_Y, SIG_PSI = 0.3 + 0.2 * T8, 0.1 + 0.1 * T8, np.radians(1.0 + 1.0 * T8)


def row_stats(v: torch.Tensor, pre: str) -> dict:
    """v (n,) per-row hinge -> the logged numbers (module docstring)."""
    if not len(v):
        return {}
    pos = v > 0
    out = {f"{pre}_mean": v.mean().detach(), f"{pre}_pos": pos.float().mean()}
    if pos.any():
        out[f"{pre}_posmean"] = v[pos].mean().detach()
    return out


class ImitationLoss:
    def __init__(self, cfg, tstd, di, pi, dev, hinge):
        self.cfg, self.hinge, self.tstd = cfg, hinge, tstd
        self.W = torch.as_tensor(t_weights(T8), device=dev)
        self.s = [torch.as_tensor(x, dtype=torch.float32, device=dev) for x in (SIG_X, SIG_Y, SIG_PSI)]
        self.di = torch.as_tensor(di, device=dev)
        self.pi = torch.as_tensor(pi, device=dev)
        self.plan_cols = torch.as_tensor(np.isin(di, pi), device=dev)

    def dist(self, plan, cam_x, tx, ty, tpsi):
        x, y, psi = rear(plan, cam_x, self.W)
        h = lambda z: F.huber_loss(z, torch.zeros_like(z), reduction="none", delta=1.0)  # noqa: E731
        return (h((x - tx) / self.s[0]) + (h((y - ty) / self.s[1]) + h((psi - tpsi) / self.s[2]))).mean(1)

    def __call__(self, out, S, rows, anchor):
        c, out = self.cfg, out.float()
        plan = out[:, self.pi].view(-1, 33, 15)
        imit = ~anchor & S.has_fut[rows]
        Ls = {}
        if imit.any():
            f = S.fut[rows][imit]
            Ls["imit"] = self.dist(plan[imit], S.cam_x[rows][imit], f[..., 0], f[..., 1], f[..., 2]).mean()
            Ls["hinge"] = self.hinge(*rear(plan[imit], S.cam_x[rows][imit], self.W), rows[imit])
        if anchor.any():
            tx, ty, tpsi = rear(S.t_plan[rows][anchor], S.cam_x[rows][anchor], self.W)
            Ls["cons"] = self.dist(plan[anchor], S.cam_x[rows][anchor], tx, ty, tpsi).mean()
        e = ((out[:, self.di] - S.t_out[rows]) / self.tstd).pow(2)
        num = e[:, ~self.plan_cols].sum(1) + (~imit).float() * e[:, self.plan_cols].sum(1)
        Ls["distill"] = (num / e.shape[1]).mean()
        total = c.lam_i * Ls.get("imit", 0.0) + c.lam_c * Ls.get("cons", 0.0) + c.lam_d * Ls["distill"]
        if "hinge" in Ls:
            total = total + c.hinge_lam * Ls["hinge"]
        return total, Ls


class PoolLoss(ImitationLoss):
    """ImitationLoss + the pool rows. on (n_store,) marks the pool rows, ho the hinge-only (`self`) ones. agent = AgentHinge of the hinge-only rows,
    both_ok its label mask on all pool rows, road = DrivableHinge of the pool rows, lateral = LateralTerms, on0 = the first pool row."""

    def __init__(self, cfg, tstd, di, pi, dev, hinge, agent, both_ok, road, lateral, on, ho, on0):
        super().__init__(cfg, tstd, di, pi, dev, hinge)
        self.agent, self.both_ok, self.road, self.lateral, self.on, self.ho, self.on0 = agent, both_ok, road, lateral, on, ho, on0

    def road_row(self, xs, ys, psi, rows, ok):
        """(n,) road hinge of rows, zero where not ok."""
        rv = torch.zeros(len(rows), device=xs.device)
        if ok.any():
            rv[ok] = torch.relu(self.road.margin - self.road.margins(xs[ok], ys[ok], psi[ok], rows[ok])).mean(1)
        return rv

    def __call__(self, out, S, rows, anchor):
        c, h = self.cfg, self.ho[rows]
        n = ~h
        total, Ls = super().__call__(out[n], S, rows[n], anchor[n])
        o = out.float()
        plan = o[:, self.pi].view(-1, 33, 15)
        imit = n & ~anchor & S.has_fut[rows]
        n_imit = imit.sum().clamp_min(1)
        x, y, psi = rear(plan, S.cam_x[rows], self.W)
        xs, ys = shape_only(x, y, psi)
        if imit.any():                                        # logging only: the drivable term per row
            m = imit & self.hinge.ok[rows]
            if m.any():
                Ls |= row_stats(torch.relu(self.hinge.margin - self.hinge.margins(x[m], y[m], psi[m], rows[m])).mean(1), "imit/hinge")

        m = (imit | h) & self.agent.ok[rows]                  # the agent hinge of the hinge-only rows; no imitation row carries it
        av = torch.zeros(len(rows), device=o.device)
        if m.any():
            av[m] = self.agent.per_step(xs[m], ys[m], psi[m], rows[m]).mean(1)
        mi = imit & self.agent.ok[rows]
        Ls["agent"] = av[mi].mean() if mi.any() else av.sum() * 0.0
        total = total + c.agent_lam * Ls["agent"]
        Ls |= row_stats(av[mi], "imit/agent")
        if h.any():
            Ls["agent_ho"] = av[h].sum() / n_imit
            total = total + c.ho_w * c.agent_lam * Ls["agent_ho"]
            Ls["agent_ho_pos"] = (av[h] > 0).float().mean()
        allpos = av[(imit | h)]
        Ls["agent_pos"] = (allpos > 0).float().mean() if len(allpos) else av.sum() * 0.0
        if (allpos > 0).any():
            Ls["agent_posmean"] = allpos[allpos > 0].mean().detach()
        if h.any():                                           # non-plan heads distilled to shipped on the same tokens, the road hinge
            e = ((o[h][:, self.di] - S.t_out[rows[h]]) / self.tstd).pow(2)
            Ls["distill_ho"] = (e[:, ~self.plan_cols].sum(1) / e.shape[1]).sum() / n.sum().clamp_min(1)
            total = total + c.lam_d * Ls["distill_ho"]
            rv = self.road_row(xs, ys, psi, rows, h & self.road.ok[rows])
            if self.road.w is not None:
                rv = rv * self.road.w[rows]
            Ls["road_ho"] = rv[h].sum() / n_imit
            total = total + c.ho_w * c.road_lam * Ls["road_ho"]
            Ls["road_ho_pos"] = (rv[h] > 0).float().mean()
            Ls |= row_stats(av[h], "on/agent")
            Ls |= row_stats(rv[h], "on/road")

        m = self.on[rows]
        if not m.any():
            return total, Ls
        r = rows[m]                                           # lateral terms on every pool row
        xp, yp, pp = rear(o[m][:, self.pi].view(-1, 33, 15), S.cam_x[r], self.W)
        for q, v in self.lateral(torch.stack([xp, yp, pp], -1), r - self.on0).items():
            Ls[f"on/{q}_ho"] = v.sum() / n_imit
            total = total + c.ho_w * Ls[f"on/{q}_ho"]
            Ls |= row_stats(v, f"on/{q}")

        m = m & ~h                                            # the `both` rows: the two hinges on rows that are imitation rows
        if not m.any():
            return total, Ls
        hg = (imit & self.hinge.ok[rows]) | ((imit | h) & self.agent.ok[rows]) | (h & self.road.ok[rows])
        r = rows[m]
        x, y, psi = rear(o[m][:, self.pi].view(-1, 33, 15), S.cam_x[r], self.W)
        Ls["on/n_imit"] = (m & imit).sum().float()
        with torch.no_grad():
            f = S.fut[r]
            Ls["on/imit"] = self.dist(o[m][:, self.pi].view(-1, 33, 15), S.cam_x[r], f[..., 0], f[..., 1], f[..., 2]).mean()
            Ls["on/ade"] = torch.hypot(x - f[..., 0], y - f[..., 1]).mean()
        xs, ys = shape_only(x, y, psi)
        av = torch.zeros(len(r), device=x.device)
        ok = self.both_ok[r]
        if ok.any():
            av[ok] = self.agent.per_step(xs[ok], ys[ok], psi[ok], r[ok]).mean(1)
        ko = self.road.ok[r]
        rv = self.road_row(xs, ys, psi, r, ko)
        if self.road.w is not None:
            wr = self.road.w[r]
            rv, ko = rv * wr, ko & (wr > 0)
        Ls["on/agent_ho"], Ls["on/road_ho"] = av.sum() / n_imit, rv.sum() / n_imit
        total = total + c.ho_w * (c.agent_lam * Ls["on/agent_ho"] + c.road_lam * Ls["on/road_ho"])
        Ls |= row_stats(av, "on/agent") | row_stats(rv, "on/road")
        hg = hg.clone()
        hg[m] |= ok | ko
        Ls["on/n_hinge"] = (m & hg).sum().float()
        Ls["on/off_agent_rows"] = (~m & self.agent.ok[rows]).sum().float()
        return total, Ls
