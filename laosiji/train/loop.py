"""One training: shipped weights, a fresh adapter, the rows of the pools so far (docs/layout.md, Recipe).

One optimizer with three parameter groups (network, ego adapter, route branch), a gradient scaler, gradient clip 1.0, a
compiled forward. A run directory holds log.txt, tb/ and events.jsonl (curves), DONE or ERROR, and ckpt-final.pt; a finished
run is never overwritten.
"""
from __future__ import annotations

import json
import logging
import math
import time
import tomllib
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .. import paths
from ..model.adapter import EGO_DIM
from ..model.policy import Policy
from .loss import Loss
from .store import Draws, Store, prefetched

RECIPE = Path(__file__).resolve().parents[2] / "configs" / "recipe.toml"
log = logging.getLogger("train")


def param_groups(model, r) -> list:
    net, adapter, route = model.groups()
    return [dict(params=net, base=r.lr_net, warmup=r.warmup, second=r.lr_net * r.second_scale, second_warmup=r.second_warmup),
            dict(params=adapter, base=r.lr_adapter, warmup=r.warmup, second=r.lr_adapter * r.second_scale, second_warmup=r.second_warmup),
            dict(params=route, base=r.lr_route, warmup=r.warmup_route, second=r.lr_route, second_warmup=r.warmup_route)]


def learning_rate(group, step, total, second_from, floor) -> float:
    """A warm-up and a cosine over the whole training; with pools, from `second_from` on a second cosine down to a floor."""
    if step < second_from:
        return group["base"] * min(1.0, (step + 1) / group["warmup"]) * 0.5 * (1 + math.cos(math.pi * step / total))
    k = step - second_from
    cosine = floor + (1.0 - floor) * 0.5 * (1 + math.cos(math.pi * k / (total - second_from)))
    return group["second"] * min(1.0, (k + 1) / group["second_warmup"]) * cosine


class Curves:
    """Mean loss terms, learning rates and pool rows per batch every `EVERY` steps: TensorBoard under tb/, one JSON line in events.jsonl."""
    EVERY = 25

    def __init__(self, out):
        from torch.utils.tensorboard import SummaryWriter
        self.tb, self.events = SummaryWriter(str(out / "tb")), open(out / "events.jsonl", "a", buffering=1)

    def add(self, step, scalars):
        for k, v in scalars.items():
            self.tb.add_scalar(k, v, step)
        self.events.write(json.dumps(dict(step=step, **scalars)) + "\n")

    def close(self):
        self.tb.close()
        self.events.close()


def fit(out, pools, seed, steps, start, r):
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    store = Store(pools, dev)
    model = Policy(paths.data("models", "driving_model.ort.onnx")).to(dev)
    loss_of = Loss(store, r)
    total = r.steps_with_pools if pools else r.steps_offline
    second_from = r.hinge_from if pools else total
    opt = torch.optim.AdamW(param_groups(model, r), weight_decay=r.weight_decay)
    scaler = torch.amp.GradScaler()
    params = [p for g in opt.param_groups for p in g["params"]]
    forward = torch.compile(model, dynamic=False)
    log.info(f"{store.n} rows, {pools or 'no pools'}, seed {seed}, {total} steps")

    t0, running, curves, draws = time.time(), [], Curves(out), Draws(store, r, seed)
    last = min(total, start + steps) if steps else total
    for step, batch in prefetched(draws, store.fetch, range(start, last)):
        for g in opt.param_groups:
            g["lr"] = learning_rate(g, step, total, second_from, r.second_floor)
        ego = store.ego[batch.rows] * (~batch.anchor)[:, None].float()
        ego[:, EGO_DIM:] *= batch.keep_route[:, None].float()
        loss, terms = loss_of(forward(batch.front, ego, store.tc[batch.rows]), batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"step {step}: non-finite loss, {({k: float(v) for k, v in terms.items()})}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, r.grad_clip)
        scaler.step(opt)
        scaler.update()

        running.append({k: v.detach() for k, v in terms.items()})
        if (step + 1) % Curves.EVERY == 0 or step + 1 == last:
            keys = sorted({k for row in running for k in row})
            means = {k: float(np.mean([float(row[k]) for row in running if k in row])) for k in keys}
            curves.add(step + 1, {f"loss/{k}": v for k, v in means.items()} | {f"lr/{n}": g["lr"] for n, g in zip(("net", "adapter", "route"), opt.param_groups)}
                       | {f"rows/{p.name}": k for p, k, first in draws.quotas if step >= first})
            if (step + 1) % 100 == 0 or step + 1 == last:
                speed = (step + 1 - start) / (time.time() - t0)
                log.info(f"step {step + 1}: " + ", ".join(f"{k} {v:.4f}" for k, v in means.items()) + f"; {speed:.2f} it/s")
            running = []
    curves.close()
    torch.save({**model.state(), "step": last}, out / "ckpt-final.pt")


def train(name, pools, seed, steps=0, start=0):
    out = paths.data("runs", name)
    assert not (out / "DONE").exists(), f"{out}: a finished run is never overwritten"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ERROR").unlink(missing_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.FileHandler(out / "log.txt"), logging.StreamHandler()])
    with open(RECIPE, "rb") as f:
        recipe = SimpleNamespace(**tomllib.load(f))
    try:
        fit(out, pools, seed, steps, start, recipe)
    except BaseException:
        (out / "ERROR").write_text(traceback.format_exc())
        log.exception("failed")
        raise
    (out / "DONE").write_text(f"{time.strftime('%F %T')}\n")
    log.info("done")
