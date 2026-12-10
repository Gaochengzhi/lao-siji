"""The shipped model with its vision encoder frozen: hidden tokens -> adapter bias -> trainable plan pathway -> outputs.

The encoder never runs in training; its hidden tokens come from the row store. The off-policy temporal summarizer and
plan head are fine tuned (float32 masters, float16 compute). Every other head stays at its shipped weights.
"""
from __future__ import annotations

import numpy as np
import onnx
import torch
import torch.nn as nn

from ..common import T_IDXS
from .adapter import Adapter
from .graph import DTYPE, OnnxGraph

ACTION_T = (0.275, 0.525)                                    # the policy's action_t input
PLAN_NODES = (479, 665)                                      # graph nodes of the off-policy temporal summarizer and its plan head


def plan_weights(path) -> set:
    """Float initializers (rank >= 1) consumed by the plan pathway. path: the .onnx or its loaded model."""
    graph = (path if isinstance(path, onnx.ModelProto) else onnx.load(str(path), load_external_data=False)).graph
    floats = {t.name for t in graph.initializer if t.data_type in (1, 10, 11, 16) and len(t.dims) >= 1}
    return {i for n in graph.node[PLAN_NODES[0]:PLAN_NODES[1]] for i in n.input if i in floats}


def t_weights(ts, grid=T_IDXS) -> np.ndarray:
    """(len(ts), 33) linear-interpolation weights of the plan's time grid at times ts."""
    W = np.zeros((len(ts), len(grid)), np.float32)
    for i, t in enumerate(ts):
        j = int(np.clip(np.searchsorted(grid, t) - 1, 0, len(grid) - 2))
        w = (t - grid[j]) / (grid[j + 1] - grid[j])
        W[i, j], W[i, j + 1] = 1 - w, w
    return W


def rear(plan: torch.Tensor, cam_x: torch.Tensor, W: torch.Tensor):
    """plan (B, 33, 15) camera frame (x forward, y right, channel 11 yaw) -> rear-axle x, y (left +), yaw (left +) at the grid of W."""
    c = cam_x[:, None]
    x, y, yaw = (plan[..., k] @ W.T for k in (0, 1, 11))
    yaw = -yaw
    return x + c - c * torch.cos(yaw), -y - c * torch.sin(yaw), yaw


class Policy(nn.Module):
    def __init__(self, path, only=None):
        """path: the .onnx or its loaded model; only: as OnnxGraph, for inference."""
        super().__init__()
        self.net = OnnxGraph(path, trainable=plan_weights(path), only=only)
        self.adapter = Adapter()

    def forward(self, front, ego, tc, inputs_on=True):
        """front (B, 8, 32, 512) hidden tokens of the 8 newest policy slots, ego (B, 220) the fed row, tc (B, 2) -> the graph's
        output vector (B, n). inputs_on False: no adapter bias, the fine-tuned network alone.

        The policy reads 9 context frames, the oldest stays zero; the graph's history input holds 24 more unused frames."""
        B = len(front)
        hidden = front.to(DTYPE)
        if inputs_on:
            hidden = hidden + self.adapter(ego)[:, None].to(DTYPE)
        unused = hidden.new_zeros(B, 1, 25, *hidden.shape[2:])
        feeds = {"_to_copy_1": torch.cat([unused, hidden[:, None, :-1]], 2), "view_39": hidden[:, None, -1],
                 "_to_copy": hidden.new_zeros(B, 1, 33, 8), "_to_copy_2": tc.to(DTYPE)[:, None],
                 "_to_copy_3": hidden.new_tensor([ACTION_T]).expand(B, 1, 2)}
        return self.net.run_batched(feeds, ["outputs"])["outputs"].reshape(B, -1)

    def groups(self):
        """Parameter groups: the fine-tuned network, the ego adapter, the route branch."""
        route = set(self.adapter.route.parameters())
        return ([p for p in self.net.params.values() if p.requires_grad],
                [p for p in self.adapter.parameters() if p not in route], list(route))

    def state(self) -> dict:
        return {"net": {k: p.detach().cpu() for k, p in self.net.params.items() if p.requires_grad},
                "adapter": self.adapter.state_dict()}

    def load_state(self, ckpt) -> None:
        """ckpt: a training's ckpt-final.pt, its path or its loaded content."""
        state = ckpt if isinstance(ckpt, dict) else torch.load(ckpt, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for k, v in state["net"].items():
                self.net.params[k].copy_(v)
        self.adapter.load_state_dict(state["adapter"])
