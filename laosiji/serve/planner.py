"""The encoder and the policy on the card: 8 policy slots and the fed row -> hidden tokens, plan and lead outputs, one forward at a time.

The forwards are launch bound: the ONNX graph is interpreted node by node under vmap, and the card idles between the small kernels. On a card the
whole forward is therefore captured once as a CUDA graph and replayed. Replaying the captured kernels gives the bits that running them eagerly
gives; the start checks that on one input and serves eagerly, with a warning, if it does not hold.
"""
from __future__ import annotations

import logging
import threading

import numpy as np
import torch
from torch.overrides import TorchFunctionMode

from .. import paths
from ..model.graph import OnnxGraph
from ..model.policy import Policy
from ..model.vision import Vision
from .frames import FRAME

PLAN, LEAD, LEAD_PROB = slice(917, 917 + 495), slice(1907, 2051), slice(2051, 2054)   # means of the plan, lead outputs in the output vector
SLOTS = 8

log = logging.getLogger(__name__)


def fold_ints(g: OnnxGraph) -> None:
    """Every small integer value the graph computes from its initializers alone (shapes, axes, slice bounds) goes into the interpreter's table of
    known integers, so it is never read back from the card: a read-back is a host sync, which a CUDA graph capture forbids."""
    def initializer(name):
        try:
            g._constant(name)
            return True
        except AttributeError:
            return False
    const = set()
    for _, ins, outs, _ in g.nodes:                                   # graph order: a node is constant when all its inputs are
        if all(not i or i in const or (i not in g.producer and initializer(i)) for i in ins):
            const.update(outs)
    with torch.no_grad():
        for name, v in g.run({}, sorted(const)).items():
            if name not in g.ints and isinstance(v, torch.Tensor) and not v.is_floating_point() and v.dim() <= 1:
                g.ints[name] = v.reshape(-1).tolist()


class HostConstants(TorchFunctionMode):
    """Tensor.new_tensor of host data, made once and then kept on the card: the copy from the host is a sync, which a CUDA graph capture forbids."""

    def __init__(self):
        super().__init__()
        self.made = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not torch.Tensor.new_tensor:
            return func(*args, **kwargs)
        key = (repr(args[1:]), repr(sorted(kwargs.items())), args[0].dtype, args[0].device)
        if key not in self.made:
            self.made[key] = func(*args, **kwargs)
        return self.made[key]


class Planner:
    """Encoder and policy on the card, one forward at a time."""

    def __init__(self, ckpt: str, dev: str = "cuda", graph: bool = True):
        onnx_path = paths.model()
        self.dev, self.lock = torch.device(dev), threading.Lock()
        self.policy = Policy(onnx_path)
        self.policy.load_state(ckpt)
        self.policy.to(self.dev).eval()
        self.vision = Vision(onnx_path).to(self.dev).eval()
        self.traffic = torch.tensor([[1.0, 0.0]], device=self.dev)    # right-hand traffic: the simulator does not say
        self.prev = torch.zeros((SLOTS,) + FRAME, dtype=torch.uint8, device=self.dev)   # the inputs of a forward stay in place for the graph
        self.cur, self.row = torch.zeros_like(self.prev), torch.zeros((1, 220), device=self.dev)
        self.graph = self.capture() if graph and self.dev.type == "cuda" else None

    @torch.no_grad()
    def forward(self):
        """The forward on the input buffers -> tokens (8, 32, 512), output vector (n,) float32."""
        H = self.vision.encode(self.prev, self.cur).reshape(1, SLOTS, 32, 512)
        return H[0], self.policy(H, self.row, self.traffic).float()[0]

    def capture(self):
        """The forward as a CUDA graph with its outputs, or None when replaying it does not give the eager bits."""
        for g in (self.vision, self.policy.net):
            fold_ints(g)
        rng = np.random.default_rng(0)
        cur = rng.integers(0, 256, (SLOTS,) + FRAME, dtype=np.uint8)
        row = rng.normal(size=220).astype(np.float32)
        row[0] = 1.0
        self.load(cur, row)
        with HostConstants():
            eager = [x.clone() for x in self.forward()]
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):                             # warm-up on a side stream, as capture requires
                for _ in range(2):
                    self.forward()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = self.forward()
        self.load(np.zeros_like(cur), np.zeros_like(row))
        self.load(cur, row)
        graph.replay()
        if not all(torch.equal(a, b) for a, b in zip(eager, outputs)):
            log.warning("the captured forward does not give the eager bits: serving eagerly")
            return None
        return graph, outputs

    def load(self, cur: np.ndarray, row: np.ndarray) -> None:
        self.cur.copy_(torch.from_numpy(cur))
        self.prev[1:].copy_(self.cur[:-1])                            # the oldest slot's pair starts from a zero image
        self.row.copy_(torch.from_numpy(row[None]))

    @torch.no_grad()
    def __call__(self, cur: np.ndarray, row: np.ndarray, keep_tokens: bool):
        """Slots (8, 2, 6, 128, 256), fed row (220,) -> tokens (8, 32, 512) or None, plan (33, 15), lead, lead_prob."""
        with self.lock:
            self.load(cur, row)
            if self.graph is None:
                H, out = self.forward()
            else:
                self.graph[0].replay()
                H, out = self.graph[1]
            return H.cpu().numpy() if keep_tokens else None, out[PLAN].reshape(33, 15).cpu().numpy(), out[LEAD].cpu().numpy(), out[LEAD_PROB].cpu().numpy()
