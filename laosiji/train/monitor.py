"""Everything a training measures without touching the update: dev metrics, the pool slices, per-term gradient norms, the route reliance read."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..model.adapter import EGO_DIM
from ..model.policy import rear
from .lateral import shape_only

EPS, BETA, V_MIN, DT = 1e-6, 0.5, 0.5, 0.5
KINDS = ("cruise", "brake", "stop", "launch", "still")   # row kinds by the human's segment speeds v_1 .. v_8 (m/s)


# ---------------------------------------------------------------- dev metrics
@torch.no_grad()
def dev_eval(model, S, rows, W, bs=128) -> dict:
    """ADE of the 8 poses to the log (inputs on) and drift to the shipped plan (inputs on / off)."""
    pi = torch.as_tensor(S.pi, device=S.front.device)
    acc = {"ade": [], "drift_on": [], "drift_off": []}
    for i in range(0, len(rows), bs):
        r = torch.as_tensor(rows[i:i + bs], device=S.front.device)
        tx, ty, _ = rear(S.t_plan[r], S.cam_x[r], W)
        for on in (True, False):
            p = model(S.front[r], S.ego[r], S.tc[r], inputs_on=on).float()[:, pi].view(-1, 33, 15)
            x, y, _ = rear(p, S.cam_x[r], W)
            d = torch.hypot(x - tx, y - ty).mean(1)
            acc["drift_on" if on else "drift_off"].append(d)
            if on:
                ok = S.has_fut[r]
                acc["ade"].append(torch.hypot(x - S.fut[r][..., 0], y - S.fut[r][..., 1]).mean(1)[ok])
    return {k: float(torch.cat(v).mean()) for k, v in acc.items()}


def rows_ade(model, S, rows, W, mask, bs=256):
    """Per-row ADE of the 8 poses to the log, route memory on or masked."""
    pi = torch.as_tensor(S.pi, device=S.ego.device)
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            r = torch.as_tensor(rows[i:i + bs], device=S.ego.device)
            ego = S.ego[r].clone()
            if mask:
                ego[:, EGO_DIM:] = 0
            p = model(S.front[r], ego, S.tc[r]).float()[:, pi].view(-1, 33, 15)
            x, y, _ = rear(p, S.cam_x[r], W)
            out.append(torch.hypot(x - S.fut[r][..., 0], y - S.fut[r][..., 1]).mean(1).cpu().numpy())
    return np.concatenate(out)


def route_reliance(model, S, dev_rows, W, jdist, turn) -> dict:
    """Does the policy use the route where it matters? delta = ADE(memory masked) - ADE(on) per dev row, junction rows (a junction within 40 m on the
    route) vs straight rows (none within 60 m, < 5 deg route turn over 40 m), log-clustered bootstrap of the difference of their means."""
    model.eval()
    has = S.has_fut[torch.as_tensor(dev_rows, device=S.ego.device)].cpu().numpy().astype(bool)
    r = dev_rows[has]
    on, off = rows_ade(model, S, r, W, False), rows_ade(model, S, r, W, True)
    d, jd, tu, lg = off - on, jdist[r], turn[r], np.asarray(S.logs)[r]
    J = np.isfinite(jd) & (jd <= 40)
    St = ~np.isfinite(jd) & np.isfinite(tu) & (tu < 5)
    ul = np.unique(lg)
    li = np.searchsorted(ul, lg)
    rng = np.random.default_rng(0)
    bj, bs = np.zeros(10000), np.zeros(10000)
    sj, nj = np.bincount(li[J], d[J], len(ul)), np.bincount(li[J], minlength=len(ul))
    ss, ns = np.bincount(li[St], d[St], len(ul)), np.bincount(li[St], minlength=len(ul))
    for b in range(10000):
        c = np.bincount(rng.integers(0, len(ul), len(ul)), minlength=len(ul))
        bj[b], bs[b] = (c * sj).sum() / max((c * nj).sum(), 1), (c * ss).sum() / max((c * ns).sum(), 1)
    diff = bj - bs
    return dict(rows=int(len(r)), logs=int(len(ul)), ade_on=float(on.mean()), ade_masked=float(off.mean()), junction_rows=int(J.sum()), straight_rows=int(St.sum()),
                d_junction=float(d[J].mean()), d_straight=float(d[St].mean()), d_all=float(d.mean()),
                diff=float(d[J].mean() - d[St].mean()), diff_lo=float(np.quantile(diff, 0.025)), diff_hi=float(np.quantile(diff, 0.975)),
                ade_on_junction=float(on[J].mean()), ade_on_straight=float(on[St].mean()))


# ---------------------------------------------------------------- pool slices
def arc(x, y):
    """(n, 8) -> (n, 8) cumulative arc from the origin; finite gradient at a standing plan."""
    dx = torch.diff(x, dim=1, prepend=torch.zeros_like(x[:, :1]))
    dy = torch.diff(y, dim=1, prepend=torch.zeros_like(y[:, :1]))
    return (torch.sqrt(dx * dx + dy * dy + EPS) - EPS ** 0.5).cumsum(1)


def human_arc(fut):
    """(N, 8, >=2) poses -> (N, 8) cumulative polyline arc from the origin."""
    P = np.concatenate([np.zeros((len(fut), 1, 2)), np.asarray(fut, np.float64)[..., :2]], 1)
    return np.cumsum(np.hypot(*np.diff(P, axis=1).transpose(2, 0, 1)), 1)


def arc_labels(pool_dir: Path, names, dev) -> dict:
    """The pool rows' target arc (s_h), which rows have one (ok: all but the still ones) and their kind, from the tab's target `fut` and logged `fut_reg`."""
    z = np.load(pool_dir / "tab.npz")
    assert np.array_equal(z["names"].astype(str), np.asarray(names).astype(str)), "tab rows != the pool's"
    s_h, s_r = human_arc(z["fut"]), human_arc(z["fut_reg"])
    seg = np.diff(np.concatenate([np.zeros((len(s_r), 1)), s_r], 1), axis=1) / DT
    fin = np.isfinite(s_h).all(1) & np.isfinite(s_r).all(1)
    stop = seg.min(1) < V_MIN
    with np.errstate(invalid="ignore"):
        still = seg.max(1) < V_MIN
        kind = np.select([still, seg[:, 0] < V_MIN, stop, seg[:, -1] < 0.7 * seg[:, 0]], [4, 3, 2, 1], 0).astype(np.int8)
    kind[~fin] = -1
    t = lambda x: torch.as_tensor(x, device=dev)  # noqa: E731
    return dict(s_h=t(np.nan_to_num(s_h).astype(np.float32)), ok=t(fin & ~still), kind=t(kind))


class PoolSlices:
    """Fixed pool rows scored in eval mode at every dev eval: the held-out `self` rows, a fitted slice of the same size, and probe rows from the
    standing / launch draw groups. Per slice the pool terms (mean and active share) and the plan's 4 s arc against the target."""

    def __init__(self, model, S, loss, labels, held, fit, probes):
        self.model, self.S, self.L, self.labels, self.held, self.fit, self.probes = model, S, loss, labels, held, fit, probes

    def forward(self, g):
        S, L = self.S, self.L
        rt = torch.as_tensor(g, device=S.ego.device)
        o = self.model(S.front[g], S.ego[rt], S.tc[rt]).float()
        return (rt, *rear(o[:, L.pi].view(-1, 33, 15), S.cam_x[rt], L.W))

    def terms(self, rt, x, y, psi) -> dict:
        L = self.L
        xs, ys = shape_only(x, y, psi)
        ok, av = L.both_ok[rt], torch.zeros(len(rt), device=rt.device)
        if ok.any():
            av[ok] = L.agent.per_step(xs[ok], ys[ok], psi[ok], rt[ok]).mean(1)
        rv = L.road_row(xs, ys, psi, rt, L.road.ok[rt])
        if L.road.w is not None:
            rv = rv * L.road.w[rt]
        return dict(agent=av, road=rv) | L.lateral(torch.stack([x, y, psi], -1), rt - L.on0)

    @torch.no_grad()
    def __call__(self) -> dict:
        L, lab, res = self.L, self.labels, {}
        self.model.eval()
        for nm, rr in (("held", self.held), ("fit", self.fit)):
            acc, n_, d4, dk = {}, 0, [], []
            for j in range(0, len(rr), 128):
                g = L.on0 + rr[j:j + 128]
                rt, x, y, psi = self.forward(g)
                for q, v in self.terms(rt, x, y, psi).items():
                    acc[q + "_mean"] = acc.get(q + "_mean", 0.0) + float(v.sum())
                    acc[q + "_pos"] = acc.get(q + "_pos", 0.0) + float((v > 0).sum())
                pr, sp = rt - L.on0, arc(x, y)[:, -1]
                s4 = lab["s_h"][pr][:, -1]
                d4.append(torch.stack([sp - s4, s4], 1)[lab["ok"][pr]])
                dk.append(torch.stack([sp - s4, lab["kind"][pr].float()], 1))
                n_ += len(g)
            res |= {f"pool_{nm}/{q}": v / n_ for q, v in acc.items()}
            D_, K_ = torch.cat(d4), torch.cat(dk)
            sh = D_[:, 1].clamp_min(1e-3)
            res |= {f"pool_{nm}/arc4_bias": float(D_[:, 0].mean()), f"pool_{nm}/slow08": float(((D_[:, 0] + sh) < 0.8 * sh).float().mean()),
                    f"pool_{nm}/fast12": float(((D_[:, 0] + sh) > 1.2 * sh).float().mean())}
            for ki, kn in enumerate(KINDS):
                m_ = K_[:, 1] == ki
                res |= {f"pool_{nm}/n_{kn}": float(m_.sum())} | ({f"pool_{nm}/arc4_bias_{kn}": float(K_[m_, 0].mean())} if m_.any() else {})
        for nm, rr in self.probes.items():
            a4, h4, ad = [], [], []
            for j in range(0, len(rr), 128):
                rt, x, y, _ = self.forward(L.on0 + rr[j:j + 128])
                f = self.S.fut[rt].float()
                a4.append(arc(x, y)[:, -1]), h4.append(arc(f[..., 0], f[..., 1])[:, -1])
                ad.append(torch.hypot(x - f[..., 0], y - f[..., 1]).mean(1))
            A4, H4, AD = torch.cat(a4), torch.cat(h4), torch.cat(ad)
            res |= {f"probe_{nm}/arc4": float(A4.mean()), f"probe_{nm}/stay1m": float((A4 < 1.0).float().mean()),
                    f"probe_{nm}/human_arc4": float(H4.mean()), f"probe_{nm}/ade": float(AD.mean())}
        self.model.train()
        return res


# ---------------------------------------------------------------- gradients
ACTIVE = {"agent_ho_pos": "act/pool_agent", "road_ho_pos": "act/pool_road", "on/lat_onc_pos": "act/pool_lat_onc", "on/lat_soft_pos": "act/pool_lat_soft",
          "on/lat_side_pos": "act/pool_lat_side", "imit/hinge_pos": "act/nav_drivable"}


def gradient_norms(Ls, cfg, scaler, params) -> dict:
    """Per-term gradient norms of the network and the ego adapter, on the scaled terms before the step's backward; the optimizer's .grad is untouched."""
    term = lambda q: Ls[q] if q in Ls and torch.is_tensor(Ls[q]) and Ls[q].requires_grad else None  # noqa: E731
    parts = dict(imit=[(1.0, term("imit"))], nav_hinge=[(cfg.hinge_lam, term("hinge"))],
                 pool_hinge=[(cfg.ho_w * cfg.agent_lam, term("agent_ho")), (cfg.ho_w * cfg.road_lam, term("road_ho"))],
                 lat=[(cfg.ho_w, term(f"on/lat_{q}_ho")) for q in ("onc", "soft", "side")])
    sc, out, G = float(scaler.get_scale()), {}, {}
    for k, lst in parts.items():
        v = [w * t for w, t in lst if t is not None]
        if not v:
            continue
        gr = torch.autograd.grad(scaler.scale(sum(v)), params, retain_graph=True, allow_unused=True)
        G[k] = [None if q is None else q.float() / sc for q in gr]
        out[f"grad/{k}"] = float(torch.sqrt(sum((q * q).sum() for q in G[k] if q is not None)))
    pk = [k for k in ("pool_hinge", "lat") if k in G]
    if pk:
        P = [sum(G[k][i] for k in pk if G[k][i] is not None) if any(G[k][i] is not None for k in pk) else None for i in range(len(params))]
        out["grad/pool"] = float(torch.sqrt(sum((q * q).sum() for q in P if q is not None)))
        if "imit" in G:
            dot = sum((u * w).sum() for u, w in zip(G["imit"], P) if u is not None and w is not None)
            out["grad/cos_imit_pool"] = float(dot / max(out["grad/imit"] * out["grad/pool"], 1e-30))
    return out
