"""The shipped ONNX model as a PyTorch module: a direct interpreter of the graph.

Every node runs as the matching torch op and initializers become parameters, so the numerics follow the graph and any
value it names can be fed or read. `run` is written for one sample, the graph's own batch-1 shapes; batching is vmap over
the sample axis (`run_batched`), which also keeps the hard-coded batch-1 reshapes valid. Graph float16 values are computed
in float16, float32 values stay float32, trainable weights are float32 masters. Only the ops of the policy part (after
the vision encoder) are implemented.
"""
from __future__ import annotations

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper

DTYPE = torch.float16


def _key(name: str) -> str:
    return name.replace(".", "__").replace("/", "_")


def load(model) -> onnx.ModelProto:
    """A path, or a model already loaded (read once, shared by several graphs)."""
    return model if isinstance(model, onnx.ModelProto) else onnx.load(str(model))


class OnnxGraph(torch.nn.Module):
    def __init__(self, path, trainable=(), only=None):
        """path: the .onnx or its loaded model. only: (fed names, wanted names), for inference: the initializers that computing the wanted
        values from the fed ones never reads are not kept."""
        super().__init__()
        graph = load(path).graph
        self.nodes = [(n.op_type, list(n.input), list(n.output), {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute})
                      for n in graph.node]
        self.producer = {name: k for k, node in enumerate(self.nodes) for name in node[2]}
        self.plans = {}
        used = None if only is None else {i for k in self.plan(tuple(sorted(only[0])), tuple(only[1])) for i in self.nodes[k][1]}
        self.params = torch.nn.ParameterDict()
        self.ints = {}
        for t in graph.initializer:
            if used is not None and t.name not in used:
                continue
            a = numpy_helper.to_array(t)
            if a.dtype.kind == "f":
                dtype = DTYPE if a.dtype == np.float16 and t.name not in trainable else torch.float32
                w = torch.from_numpy(a.astype(np.float32)).to(dtype)
                self.params[_key(t.name)] = torch.nn.Parameter(w, requires_grad=t.name in trainable)
            else:
                self.register_buffer("c_" + _key(t.name), torch.from_numpy(a.copy()), persistent=False)
                if a.dtype.kind in "iu" and a.ndim <= 1:
                    self.ints[t.name] = a.reshape(-1).tolist()

    def plan(self, have: tuple, want: tuple) -> list:
        """The nodes needed to compute `want` from the fed values `have`, in graph order."""
        if (have, want) not in self.plans:
            needed, stack = set(), list(want)
            while stack:
                name = stack.pop()
                if name in self.producer and name not in have and self.producer[name] not in needed:
                    needed.add(self.producer[name])
                    stack.extend(self.nodes[self.producer[name]][1])
            self.plans[have, want] = sorted(needed)
        return self.plans[have, want]

    def _constant(self, name):
        key = _key(name)
        return self.params[key] if key in self.params else getattr(self, "c_" + key)

    def run(self, feeds: dict, want: list) -> dict:
        """One sample: {value name: tensor} -> {name: tensor} for the wanted values."""
        values = dict(feeds)
        for k in self.plan(tuple(sorted(feeds)), tuple(want)):
            op, inputs, outputs, attrs = self.nodes[k]
            args = [values[i] if i in values else self._constant(i) if i else None for i in inputs]
            result = getattr(self, "op_" + op)(args, attrs, inputs)
            values.update(zip(outputs, result if isinstance(result, (list, tuple)) else [result]))
        return {name: values[name] for name in want}

    def run_batched(self, feeds: dict, want: list) -> dict:
        """vmap of `run` over dim 0 of every fed tensor."""
        return torch.func.vmap(lambda f: self.run(f, want))(feeds)

    # ops, one sample, ONNX semantics
    def _ints(self, name, x):
        return self.ints[name] if name in self.ints else x.reshape(-1).tolist()

    def _bin(self, x):
        a, b = x
        return (a, b) if a.dtype == b.dtype else (a.to(DTYPE), b.to(DTYPE))   # a trainable master or a float constant meets the compute path

    def op_Cast(self, x, at, ins):
        return x[0].to(torch.from_numpy(np.empty(0, onnx.helper.tensor_dtype_to_np_dtype(at["to"]))).dtype)

    def op_Unsqueeze(self, x, at, ins):
        y, axes = x[0], self._ints(ins[1], x[1])
        for a in sorted(a % (y.dim() + len(axes)) for a in axes):
            y = y.unsqueeze(a)
        return y

    def op_Squeeze(self, x, at, ins):
        y = x[0]
        for a in sorted((a % y.dim() for a in self._ints(ins[1], x[1])), reverse=True):
            y = y.squeeze(a)
        return y

    def op_Concat(self, x, at, ins):
        return torch.cat([t.to(x[0].dtype) for t in x], at["axis"])

    def op_Reshape(self, x, at, ins):
        shape = self._ints(ins[1], x[1])
        if not at.get("allowzero", 0):
            shape = [x[0].shape[i] if s == 0 else s for i, s in enumerate(shape)]
        return x[0].reshape(shape)

    def op_Gather(self, x, at, ins):
        data, axis, index = x[0], at.get("axis", 0), x[1]
        if index.dim() == 0:
            return data.select(axis, self._ints(ins[1], index)[0] % data.shape[axis])
        index = torch.where(index < 0, index + data.shape[axis], index).to(data.device)
        return torch.index_select(data, axis, index.reshape(-1)).reshape(*data.shape[:axis], *index.shape, *data.shape[axis + 1:])

    def op_GatherND(self, x, at, ins):
        return x[0][x[1][..., 0].to(x[0].device)]

    def op_ReduceMean(self, x, at, ins):
        return torch.mean(x[0], dim=self._ints(ins[1], x[1]), keepdim=bool(at.get("keepdims", 1)))

    def op_Transpose(self, x, at, ins):
        return x[0].permute(*at["perm"])

    def op_Add(self, x, at, ins):
        a, b = self._bin(x)
        return a + b

    def op_Mul(self, x, at, ins):
        a, b = self._bin(x)
        return a * b

    def op_LayerNormalization(self, x, at, ins):
        y = x[0]
        bias = x[2].float() if len(x) > 2 else None
        return F.layer_norm(y.float(), (y.shape[-1],), x[1].float(), bias, at["epsilon"]).to(y.dtype)

    def op_MatMul(self, x, at, ins):
        return torch.matmul(x[0], x[1].to(x[0].dtype))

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
        approximate = at.get("approximate", b"none")
        return F.gelu(x[0], approximate=approximate.decode())

    def op_Sigmoid(self, x, at, ins):
        return torch.sigmoid(x[0])

    def op_Softmax(self, x, at, ins):
        return torch.softmax(x[0].float(), at.get("axis", -1)).to(x[0].dtype)

    def op_Not(self, x, at, ins):
        return ~x[0]

    def op_Where(self, x, at, ins):
        c, a, b = x
        return torch.where(c.to(b.device), a.to(b), b)

    def op_Expand(self, x, at, ins):
        return x[0].expand(torch.broadcast_shapes(tuple(x[0].shape), tuple(self._ints(ins[1], x[1]))))

    def op_Split(self, x, at, ins):
        axis = at.get("axis", 0)
        if len(x) > 1 and x[1] is not None:
            return list(torch.split(x[0], self._ints(ins[1], x[1]), axis))
        return list(torch.chunk(x[0], at["num_outputs"], axis))
