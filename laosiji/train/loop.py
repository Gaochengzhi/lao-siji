"""The training loop. One optimizer with three parameter groups (network, ego adapter, route branch), AMP with a gradient scaler, gradient clip 1.0.

Row streams are independent numpy generators, so each kind of row keeps its draws whatever the others do:

  [seed, 0]       normal rows, yaw-rate rows, anchor bits
  [seed, 0, 53]   pool rows from the pool's start step
  [seed, 0, 191]  pool rows before it
  [seed, 0, 89]   route memory drop

Batch order: normal, yaw-rate, pool. The pool rows replace normal rows.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import torch

from .. import paths
from ..model.adapter import EGO_DIM
from .config import as_dict
from .data import build
from .monitor import ACTIVE, PoolSlices, dev_eval, gradient_norms, route_reliance, rows_ade
from .run import Run, write_json
from .store import Prefetch


class Batches:
    """draw() -> (store rows, anchor bits, running hash of the pool draws). Called once per step, in step order."""

    def __init__(self, cfg, d):
        self.cfg, self.d, self.n_drawn = cfg, d, 0
        self.k_yr = int(round(cfg.batch * cfg.yaw_share))
        self.k_on = cfg.pool.rows if cfg.pool else 0
        self.k_early = cfg.pool.early_rows if cfg.pool else 0
        self.start = cfg.pool.start if cfg.pool else 0
        self.n_normal = cfg.batch - self.k_yr - self.k_on
        assert self.n_normal > 0 and len(d.tr_t) >= self.k_yr
        self.rng = np.random.default_rng([cfg.seed, 0])
        self.pool_rng = np.random.default_rng([cfg.seed, 0, 53])
        self.early_rng = np.random.default_rng([cfg.seed, 0, 191])
        self.sha = hashlib.sha1()

    def __call__(self):
        d, rng, early = self.d, self.rng, self.n_drawn < self.start
        k = self.k_early if early else self.k_on
        self.n_drawn += 1
        n = self.n_normal + self.k_on - k
        r = np.concatenate([rng.choice(d.tr_o, n, replace=len(d.tr_o) < n), rng.choice(d.tr_t, self.k_yr, replace=False)])
        an = rng.random(self.cfg.batch - k) < self.cfg.anchor_share
        an[n:] = False                                    # only normal rows are anchors
        if k:
            sr, p = (self.early_rng, d.draw.p_early) if early else (self.pool_rng, d.draw.p)
            i = sr.choice(d.n_on, k, replace=True, p=p)
            self.sha.update(i.astype("<i8").tobytes())
            r, an = np.concatenate([r, d.on0 + i]), np.concatenate([an, np.zeros(k, bool)])
        return r, an, self.sha.hexdigest()[:16]


def learning_rates(opt, cfg, step):
    cos = 0.5 * (1 + np.cos(np.pi * step / cfg.steps))
    for g in opt.param_groups:
        g["lr"] = g["base"] * min(1.0, (step + 1) / g["wu"]) * cos
    s = cfg.second
    if s and step >= s.at:
        k = step - s.at
        cos2 = s.floor + (1.0 - s.floor) * 0.5 * (1 + np.cos(np.pi * k / (cfg.steps - s.at)))
        for g in opt.param_groups:
            g["lr"] = g["base2"] * min(1.0, (k + 1) / g["wu2"]) * cos2


def save(path, model, cfg, step):
    torch.save({"model": model.state(), "config": as_dict(cfg), "step": step}, path)


def train(cfg, name: str, stop_after: int = 0):
    dev = torch.device("cuda")
    out = paths.data("runs", name)
    assert not (out / "ckpt-final.pt").exists(), f"{out}: a run is never overwritten"
    d = build(cfg, dev)
    S, model, LS = d.S, d.model, d.loss
    base, new, route = model.groups()
    groups = [{"params": base, "lr": cfg.lr, "base": cfg.lr, "wu": cfg.warmup}, {"params": new, "lr": cfg.lr_new, "base": cfg.lr_new, "wu": cfg.warmup},
              {"params": route, "lr": cfg.lr_route, "base": cfg.lr_route, "wu": cfg.route_warmup}]
    opt = torch.optim.AdamW(groups, weight_decay=cfg.wd)
    if cfg.second:
        s = cfg.second
        for g, (b_, w_) in zip(opt.param_groups, [(cfg.lr * s.scale, s.warmup), (cfg.lr_new * s.scale, s.warmup), (cfg.lr_route, cfg.route_warmup)], strict=True):
            g["base2"], g["wu2"] = b_, w_
    scaler = torch.amp.GradScaler()
    draw = Batches(cfg, d)
    drop_rng = np.random.default_rng([cfg.seed, 0, 89])
    slices = PoolSlices(model, S, LS, d.labels, d.draw.held, d.draw.fit, d.draw.probes) if cfg.pool else None
    trunk = [p for p in base + new if p.requires_grad]
    keep_route = torch.zeros(S.n, dtype=torch.bool, device=dev)   # the `self` rows' route is what they were driven with: never dropped
    if cfg.pool:
        keep_route[d.on0:] = torch.as_tensor(d.draw.self_rows, device=dev)

    def dev_metrics():
        ev = dev_eval(model.eval(), S, d.dv_o, LS.W)
        ev |= {"ot_" + q: v for q, v in dev_eval(model, S, d.dv_t, LS.W).items()}
        has = S.has_fut[torch.as_tensor(d.dv_o, device=dev)].cpu().numpy()
        ev["ade_nomem"] = float(rows_ade(model, S, d.dv_o[has], LS.W, True).mean())
        model.train()
        return ev

    with Run(out, as_dict(cfg)) as run:
        run.info(f"{name}: train {len(d.tr_o)} normal + {len(d.tr_t)} yaw-rate rows, dev {len(d.dv_o)} + {len(d.dv_t)}; per batch {draw.n_normal} normal, "
                 f"{draw.k_yr} yaw-rate, {draw.k_on} pool from step {draw.start} ({draw.k_early} before); {json.dumps(d.rec)}; rows with a route {json.dumps(d.route_ok)}")
        if cfg.pool:
            run.info(f"pool: {json.dumps(d.draw.rec)}")
            pe = slices()
            run.scalars(pe, 0)
        ev = dev_metrics()
        run.scalars({f"dev/{q}": v for q, v in ev.items()}, 0)
        run.info("dev @ 0: " + ", ".join(f"{q} {v:.4f}" for q, v in ev.items()))
        run.summary.update({f"dev0_{q}": v for q, v in ev.items()})
        if cfg.compile and cfg.diagnostics:               # gradient_norms retains the graph: compiled backwards must not donate buffers
            import torch._functorch.config as functorch_config
            functorch_config.donated_buffer = False
        fwd = torch.compile(model, dynamic=False) if cfg.compile else model    # the training forward only; everything else stays eager
        pre = Prefetch(draw, lambda dr: (dr, S.front[dr[0]]), cfg.steps)
        t0, hist, hsh = time.time(), [], ""
        for step in range(cfg.steps):
            (r, an, hsh), front = pre.get()
            rows, anchor = torch.as_tensor(r, device=dev), torch.as_tensor(an, device=dev)
            learning_rates(opt, cfg, step)
            ego = S.ego[rows] * (~anchor)[:, None].float()
            keep = torch.as_tensor(drop_rng.random(len(r)) >= cfg.route_drop, device=dev) | keep_route[rows]
            ego[:, EGO_DIM:] = ego[:, EGO_DIM:] * keep[:, None].float()
            out_ = fwd(front, ego, S.tc[rows])
            total, Ls = LS(out_, S, rows, anchor)
            if not torch.isfinite(total):
                raise FloatingPointError(f"non-finite loss at step {step}: { {q: float(v) for q, v in Ls.items()} }")
            opt.zero_grad(set_to_none=True)
            if cfg.diagnostics and (step + 1) % 100 == 0:
                Ls |= gradient_norms(Ls, cfg, scaler, trunk)
            scaler.scale(total).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(base + new + route, 1.0)
            scaler.step(opt)
            scaler.update()
            if cfg.diagnostics:
                if torch.isfinite(gn):
                    Ls["grad/global"], Ls["grad/clip"] = gn.detach(), (gn > 1.0).float()
                Ls |= {ACTIVE[q]: Ls[q] for q in ACTIVE if q in Ls}
            if cfg.pool:
                Ls["on/batch_pool_rows"] = float((r >= d.on0).sum())
            hist.append({q: float(v.detach()) if torch.is_tensor(v) else v for q, v in Ls.items()})
            done = step + 1
            if done % 25 == 0 or done == cfg.steps:
                keys = sorted({q for h in hist for q in h})
                mm = {q: float(np.mean([h[q] for h in hist if q in h])) for q in keys}
                hist = []
                el = time.time() - t0
                rn = float(model.adapter.route.out.weight.norm())
                run.scalars({f"loss/{q}": v for q, v in mm.items()} | {"throughput/steps_per_s": done / el, "route/out_norm": rn}
                            | ({f"lr/g{i}": g["lr"] for i, g in enumerate(opt.param_groups)} if cfg.second else {}), done)
                if done % 100 == 0 or done == cfg.steps:
                    run.info(f"step {done}: " + ", ".join(f"{q} {v:.4f}" for q, v in mm.items() if "/" not in q) + f"; route out |W| {rn:.4f}; pool draws {hsh}; "
                             f"{done / el:.2f} it/s, {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GB")
                    run.status(f"step {done}/{cfg.steps}")
            if cfg.pool and (done == 60 or done % 1000 == 0 or done == cfg.steps):
                run.summary[f"pool_hash_{done}"] = hsh
            if done in cfg.snapshot_steps and done < cfg.steps:
                save(out / f"ckpt-{done}.pt", model, cfg, done)
                run.info(f"snapshot @ {done}")
            if done % cfg.eval_every == 0 or done == cfg.steps:
                ev = dev_metrics()
                run.scalars({f"dev/{q}": v for q, v in ev.items()}, done)
                run.info(f"dev @ {done}: " + ", ".join(f"{q} {v:.4f}" for q, v in ev.items()))
                run.summary.update({f"dev_{q}": v for q, v in ev.items()})
                if cfg.pool:
                    pe = slices()
                    run.scalars(pe, done)
                    run.summary.update({q.replace("/", "_"): v for q, v in pe.items()})
            if done == stop_after:
                run.info(f"stopped after step {done}: no checkpoint")
                return
        save(out / "ckpt-final.pt", model, cfg, cfg.steps)
        rr = route_reliance(model, S, d.dv_o, LS.W, d.jdist, d.turn)
        run.info(f"route reliance: {json.dumps(rr)}")
        write_json(out / "route_reliance.json", rr)
        run.summary.update(steps=cfg.steps, train_s=time.time() - t0, pool_hash=hsh, route_reliance=rr, gpu_peak_gb=torch.cuda.max_memory_reserved() / 2 ** 30)
