"""The shipped ONNX model as a PyTorch module: a direct interpreter of the graph.

Every node runs as the matching torch op and initializers become parameters, so the numerics follow the graph exactly and any value the graph
names can be fed or read. It is written for one sample, the graph's own batch-1 shapes; batching is `torch.func.vmap` over the sample axis
(`run_batched`), which also keeps the hard-coded batch-1 reshapes valid. Only the ops of the policy part (after the vision encoder) are implemented.

  dtype      compute dtype of the graph's float16 values; graph float32 values stay float32
  trainable  initializer names that become requires_grad parameters (fp32 master copies)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper

ONNX_TO_TORCH = {1: torch.float32, 10: torch.float16, 7: torch.int64, 9: torch.bool, 2: torch.uint8, 6: torch.int32}


def _key(name: str) -> str:
    return name.replace(".", "__").replace("/", "_")


class OnnxGraph(torch.nn.Module):
    def __init__(self, path: str | Path, dtype=torch.float16, trainable=()):
        super().__init__()
        g = onnx.load(str(path)).graph
        self.dtype = dtype
        self.params = torch.nn.ParameterDict()
        self.cnames: set[str] = set()
        self.ints: dict[str, list] = {}
        trainable = set(trainable)
        for t in g.initializer:
            a = numpy_helper.to_array(t)
            if a.dtype.kind == "f":
                tr = t.name in trainable
                self.params[_key(t.name)] = torch.nn.Parameter(torch.from_numpy(a.astype(np.float32)).to(torch.float32 if tr else self._fdt(a)),
                                                               requires_grad=tr)
            else:
                self.register_buffer("c_" + _key(t.name), torch.from_numpy(a.copy()), persistent=False)
                self.cnames.add(t.name)
                if a.dtype.kind in "iu" and a.ndim <= 1:
                    self.ints[t.name] = a.reshape(-1).tolist()
        self.fnames = {t.name for t in g.initializer if numpy_helper.to_array(t).dtype.kind == "f"}
        self.nodes = [(n.op_type, list(n.input), list(n.output),
                       {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}) for n in g.node]
        self.producer = {o: k for k, n in enumerate(self.nodes) for o in n[2]}
        self._plans, self._drops = {}, {}

    def _fdt(self, a):
        return self.dtype if a.dtype == np.float16 else torch.float32

    # ---- graph slicing ----
    def plan(self, have: tuple, want: tuple):
        """The nodes needed to compute `want` from the fed values `have`, in graph order."""
        key = (have, want)
        if key not in self._plans:
            have_s, need, stack = set(have), set(), list(want)
            while stack:
                v = stack.pop()
                if v in have_s or v in self.fnames or v in self.cnames or v == "" or v in need:
                    continue
                if v not in self.producer:
                    raise KeyError(f"value {v} is neither fed nor produced")
                need.add(v)
                stack.extend(self.nodes[self.producer[v]][1])
            self._plans[key] = sorted({self.producer[v] for v in need})
        return self._plans[key]

    def _drop(self, key):
        """Per node of plan(*key): the values no later node reads. run forgets them there, so a pass holds its live values only."""
        if key not in self._drops:
            last, want, d = {}, set(key[1]), {}
            for k in self.plan(*key):
                last.update(dict.fromkeys(self.nodes[k][1], k))
                for o in self.nodes[k][2]:
                    last.setdefault(o, k)
            for v, k in last.items():
                if v and v not in want:
                    d.setdefault(k, []).append(v)
            self._drops[key] = d
        return self._drops[key]

    def _w(self, name):
        return self.params[_key(name)] if name in self.fnames else self._c(name)

    def _c(self, name):
        return getattr(self, "c_" + _key(name))

    def run(self, feeds: dict, want: list[str]) -> dict:
        """One sample: feeds {value name: tensor} -> {name: tensor} for the wanted values."""
        env, key = dict(feeds), (tuple(sorted(feeds)), tuple(want))
        drop = self._drop(key)
        for k in self.plan(*key):
            op, ins, outs, at = self.nodes[k]
            x = [env[i] if i in env else (self._w(i) if i else None) for i in ins]
            y = getattr(self, "op_" + op)(x, at, ins)
            if not isinstance(y, (list, tuple)):
                y = [y]
            env.update(zip(outs, y))
            del x, y
            for v in drop.get(k, ()):
                env.pop(v, None)
        return {w: env[w] for w in want}

    def run_batched(self, feeds: dict, want: list[str]) -> dict:
        """vmap of run over dim 0 of every fed tensor."""
        names = sorted(feeds)
        f = lambda *xs: self.run(dict(zip(names, xs)), want)  # noqa: E731
        return torch.func.vmap(f, in_dims=(0,) * len(names))(*[feeds[n] for n in names])

    # ---- ops (one sample, ONNX semantics) ----
    def _ints(self, name, x):
        return self.ints[name] if name in self.ints else x.reshape(-1).tolist()

    def op_Cast(self, x, at, ins):
        dt = ONNX_TO_TORCH[at["to"]]
        return x[0].to(self.dtype if dt == torch.float16 else dt)

    def op_Unsqueeze(self, x, at, ins):
        y = x[0]
        axes = sorted(a % (y.dim() + len(self._ints(ins[1], x[1]))) for a in self._ints(ins[1], x[1]))
        for a in axes:
            y = y.unsqueeze(a)
        return y

    def op_Squeeze(self, x, at, ins):
        y = x[0]
        for a in sorted((a % y.dim() for a in self._ints(ins[1], x[1])), reverse=True):
            y = y.squeeze(a)
        return y

    def op_Concat(self, x, at, ins):
        dt = x[0].dtype
        return torch.cat([t.to(dt) for t in x], at["axis"])

    def op_Reshape(self, x, at, ins):
        sh = self._ints(ins[1], x[1])
        if not at.get("allowzero", 0):
            sh = [x[0].shape[i] if s == 0 else s for i, s in enumerate(sh)]
        return x[0].reshape(sh)

    def op_Gather(self, x, at, ins):
        d, ax = x[0], at.get("axis", 0)
        i = x[1]
        if i.dim() == 0:
            v = self.ints[ins[1]][0] if ins[1] in self.ints else int(i)
            return d.select(ax, v % d.shape[ax])
        i = torch.where(i < 0, i + d.shape[ax], i).to(d.device)
        return torch.index_select(d, ax, i.reshape(-1)).reshape(*d.shape[:ax], *i.shape, *d.shape[ax + 1:])

    def op_GatherND(self, x, at, ins):
        assert at.get("batch_dims", 0) == 0
        i = x[1]
        assert i.shape[-1] == 1
        return x[0][i[..., 0].to(x[0].device)]

    def op_ReduceMean(self, x, at, ins):
        axes = self._ints(ins[1], x[1])
        return torch.mean(x[0], dim=axes, keepdim=bool(at.get("keepdims", 1)))

    def op_Transpose(self, x, at, ins):
        return x[0].permute(*at["perm"])

    def _bin(self, x):
        a, b = x
        if a.dtype != b.dtype:                                               # a trainable fp32 master or a float constant meets the compute path
            a, b = a.to(self.dtype), b.to(self.dtype)
        return a, b

    def op_Add(self, x, at, ins):
        a, b = self._bin(x)
        return a + b

    def op_Mul(self, x, at, ins):
        a, b = self._bin(x)
        return a * b

    def op_LayerNormalization(self, x, at, ins):
        assert at.get("axis", -1) == -1
        y = x[0]
        n = y.shape[-1]
        out = F.layer_norm(y.float(), (n,), x[1].float(), x[2].float() if len(x) > 2 else None, at["epsilon"])
        return out.to(y.dtype)

    def op_MatMul(self, x, at, ins):
        a, b = x
        return torch.matmul(a, b.to(a.dtype))

    def op_Gemm(self, x, at, ins):
        a, b = x[0], x[1]
        if at.get("transA", 0):
            a = a.transpose(-1, -2)
        if at.get("transB", 0):
            b = b.transpose(-1, -2)
        y = at.get("alpha", 1.0) * torch.matmul(a, b.to(a.dtype))
        if len(x) > 2 and x[2] is not None:
            y = y + at.get("beta", 1.0) * x[2].to(a.dtype)
        return y

    def op_Gelu(self, x, at, ins):
        ap = at.get("approximate", b"none")
        return F.gelu(x[0], approximate=ap.decode() if isinstance(ap, bytes) else ap)

    def op_Sigmoid(self, x, at, ins):
        return torch.sigmoid(x[0])

    def op_Softmax(self, x, at, ins):
        return torch.softmax(x[0].float(), at.get("axis", -1)).to(x[0].dtype)

    def op_Not(self, x, at, ins):
        return ~x[0]

    def op_Where(self, x, at, ins):
        c, a, b = x
        a = a.to(b.dtype) if torch.is_tensor(a) else a
        return torch.where(c.to(b.device), a.to(b.device), b)

    def op_Expand(self, x, at, ins):
        sh = self._ints(ins[1], x[1])
        return x[0].expand(torch.broadcast_shapes(tuple(x[0].shape), tuple(sh)))

    def op_Split(self, x, at, ins):
        ax = at.get("axis", 0)
        if len(x) > 1 and x[1] is not None:
            return list(torch.split(x[0], self._ints(ins[1], x[1]), ax))
        return list(torch.chunk(x[0], at["num_outputs"], ax))
