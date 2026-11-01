"""The shipped model with its vision encoder frozen: cached hidden tokens -> adapter bias -> trainable plan pathway -> outputs.

The encoder never runs in training; its hidden tokens come from the row store. The policy's off-policy temporal summarizer and plan head are fine
tuned (fp32 masters, fp16 compute) and the adapter's bias is added to the 9 context frames. Every other head stays at its shipped weights.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .adapter import build_adapter
from .graph import OnnxGraph

CONTEXT = 9                                           # the policy reads the current and the 8 previous 5 Hz hidden states (1.6 s)
H_SHAPE = (32, 512)
ACTION_T = (0.275, 0.525)                             # the policy's action_t input
PLAN_NODES = (479, 665)                               # graph nodes of the off-policy temporal summarizer and its plan head
T_IDXS = np.array([10.0 * (i / 32) ** 2 for i in range(33)])   # the plan's time grid (s)
T8 = 0.5 * np.arange(1, 9)                            # the 8 poses a plan is scored on (s)


def plan_weights(path) -> list[str]:
    """Float initializers (rank >= 1) consumed by the plan pathway."""
    import onnx
    g = onnx.load(str(path), load_external_data=False).graph
    fl = {t.name for t in g.initializer if t.data_type in (1, 10, 11, 16) and len(t.dims) >= 1}
    return sorted({i for n in g.node[PLAN_NODES[0]:PLAN_NODES[1]] for i in n.input if i in fl})


def t_weights(ts, grid=T_IDXS) -> np.ndarray:
    """(len(ts), 33) linear-interpolation weights of the plan's time grid at times ts."""
    W = np.zeros((len(ts), len(grid)), np.float32)
    for i, t in enumerate(ts):
        j = int(np.clip(np.searchsorted(grid, t) - 1, 0, len(grid) - 2))
        w = (t - grid[j]) / (grid[j + 1] - grid[j])
        W[i, j], W[i, j + 1] = 1 - w, w
    return W


def rear(plan: torch.Tensor, cam_x: torch.Tensor, W: torch.Tensor):
    """plan (B, 33, 15) camera frame (x forward, y right, channel 11 yaw) -> rear-axle x, y (left +), yaw (left +) at the grid of W (K, 33)."""
    c = cam_x[:, None]
    x, y, psi = (plan[..., k] @ W.T for k in (0, 1, 11))
    psi = -psi
    return x + c - c * torch.cos(psi), -y - c * torch.sin(psi), psi


def policy_feeds(net: OnnxGraph, ctx: torch.Tensor, traffic: torch.Tensor) -> dict:
    """ctx (B, 9, 32, 512) hidden states [H_{t-8}, ..., H_t], traffic (B, 2) traffic convention -> the batched feeds of the policy part."""
    B, dt, dev = ctx.shape[0], net.dtype, ctx.device
    past = torch.cat([ctx.new_zeros(B, 1, 24, *H_SHAPE), ctx[:, None, :-1]], 2)   # (B, 1, 32, 32, 512): 24 unused slots
    return {"_to_copy_1": past.to(dt), "view_39": ctx[:, None, -1].to(dt),
            "_to_copy": torch.zeros(B, 1, 33, 8, dtype=dt, device=dev),
            "_to_copy_2": traffic.to(dt)[:, None], "_to_copy_3": torch.tensor([ACTION_T], dtype=dt, device=dev).expand(B, 1, 2)}


class Policy(nn.Module):
    def __init__(self, path, dtype=torch.float16):
        super().__init__()
        self.net = OnnxGraph(path, dtype, trainable=plan_weights(path))
        self.adapter = build_adapter()

    def forward(self, front, ego, tc, inputs_on=True):
        """front (B, 8, 32, 512) hidden tokens of the 8 newest policy slots (the oldest of the 9 is zero and invalid), ego (B, 220) the fed row,
        tc (B, 2) -> outputs (B, n_out). inputs_on False: the adapter's bias is not added, i.e. the fine-tuned network alone."""
        B, n = front.shape[:2]
        H = torch.cat([front.new_zeros(B, CONTEXT - n, *front.shape[2:]), front], 1).to(self.net.dtype)
        valid = torch.zeros(B, CONTEXT, dtype=torch.bool, device=H.device)
        valid[:, CONTEXT - n:] = True
        if inputs_on:
            H = self.adapter.add_bias(H, ego)
        H = H * valid[:, :, None, None].to(H.dtype)
        feeds = policy_feeds(self.net, H, tc.to(self.net.dtype))
        return self.net.run_batched(feeds, ["outputs"])["outputs"].reshape(B, -1)

    def groups(self):
        """Parameter groups: the fine-tuned network, the ego adapter, the route branch."""
        route = list(self.adapter.route.parameters())
        ids = {id(p) for p in route}
        return [p for p in self.net.params.values() if p.requires_grad], [p for p in self.adapter.parameters() if id(p) not in ids], route

    def state(self) -> dict:
        return {"net": {k: p.detach().cpu() for k, p in self.net.params.items() if p.requires_grad}, "adapter": self.adapter.state_dict()}
