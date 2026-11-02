"""The shipped model's vision encoder: camera frame pairs -> hidden tokens. The training never runs it: its tokens come from the row store."""
from __future__ import annotations

import torch

from .graph import OnnxGraph


class Vision(OnnxGraph):
    """The graph up to the hidden tokens, with the ops only that part uses."""

    def encode(self, prev, cur):
        """prev, cur (B, 2, 6, 128, 256) uint8 model frames, each pair a frame and the one 0.2 s before it -> tokens (B, 32, 512)."""
        pair = torch.cat([prev, cur], 2)
        return self.run_batched({"_unsafe_view": pair[:, 0:1], "_unsafe_view_1": pair[:, 1:2]}, ["view_39"])["view_39"].reshape(-1, 32, 512)

    def op_Identity(self, x, at, ins):
        return x[0]

    def op_Slice(self, x, at, ins):
        d, st, en = x[0], self._ints(ins[1], x[1]), self._ints(ins[2], x[2])
        ax = self._ints(ins[3], x[3]) if len(x) > 3 and x[3] is not None else list(range(len(st)))
        sp = self._ints(ins[4], x[4]) if len(x) > 4 and x[4] is not None else [1] * len(st)
        idx = [slice(None)] * d.dim()
        for s, e, a, p in zip(st, en, ax, sp):
            n = d.shape[a]
            idx[a] = slice(max(0, min(n, s + n if s < 0 else s)), max(0, min(n, e + n if e < 0 else e)), p)
        return d[tuple(idx)]

    def op_ReduceMax(self, x, at, ins):
        return torch.amax(x[0], dim=self._ints(ins[1], x[1]), keepdim=bool(at.get("keepdims", 1)))

    def op_Sub(self, x, at, ins):
        a, b = self._bin(x)
        return a - b

    def op_Div(self, x, at, ins):
        a, b = self._bin(x)
        return a / b

    def op_Conv(self, x, at, ins):
        p = at.get("pads", [0, 0, 0, 0])
        b = x[2].to(x[0].dtype) if len(x) > 2 else None
        return torch.nn.functional.conv2d(x[0], x[1].to(x[0].dtype), b, at.get("strides", [1, 1]), p[:2], at.get("dilations", [1, 1]), at.get("group", 1))
