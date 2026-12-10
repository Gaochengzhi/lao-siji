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
from ..model.graph import load
from ..model.policy import Policy
from ..model.vision import Vision
from .frames import FRAME

PLAN, LEAD, LEAD_PROB = slice(917, 917 + 495), slice(1907, 2051), slice(2051, 2054)   # means of the plan, lead outputs in the output vector
SLOTS = 8
POLICY_FEEDS, VISION_FEEDS = ("_to_copy", "_to_copy_1", "_to_copy_2", "_to_copy_3", "view_39"), ("_unsafe_view", "_unsafe_view_1")   # graph inputs, as fed

log = logging.getLogger(__name__)


class HostConstants(TorchFunctionMode):
    """Tensor.new_tensor of host data (Policy.forward makes its action_t input so), made once and then kept on the card: the copy from the host is a
    sync, which a CUDA graph capture forbids."""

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

    def __init__(self, ckpt: str, dev: str = "cuda", graph: bool = True, onnx_path=None, lean: bool = True):
        """lean: read the graph once, keep only the weights each part reads, and return the cached blocks of the forwards run before and
        during the capture: the same bits, 2.6 GB less on the card (docs/serve.md, Acceleration). lean=False keeps the whole model in
        each part."""
        onnx_path = onnx_path or paths.model()
        self.dev, self.lock, self.lean = torch.device(dev), threading.Lock(), lean
        if lean:                                                       # read the graph once, keep what each part reads
            model = load(onnx_path)
            self.policy = Policy(model, only=(POLICY_FEEDS, ["outputs"]))
            self.vision = Vision(model, only=(VISION_FEEDS, ["view_39"]))
            del model
        else:
            self.policy, self.vision = Policy(onnx_path), Vision(onnx_path)
        self.policy.load_state(ckpt)
        self.policy.to(self.dev).eval()
        self.vision.to(self.dev).eval()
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
        rng = np.random.default_rng(0)
        cur = rng.integers(0, 256, (SLOTS,) + FRAME, dtype=np.uint8)
        row = rng.normal(size=220).astype(np.float32)
        row[0] = 1.0
        self.load(cur, row)
        with HostConstants():
            eager = [x.clone() for x in self.forward()]
            self.release()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):                             # warm-up on a side stream, as capture requires
                for _ in range(2):
                    self.forward()
            torch.cuda.current_stream().wait_stream(side)
            self.release()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = self.forward()
        self.load(np.zeros_like(cur), np.zeros_like(row))
        self.load(cur, row)
        graph.replay()
        self.release()
        if not all(torch.equal(a, b) for a, b in zip(eager, outputs)):
            log.warning("the captured forward does not give the eager bits: serving eagerly")
            return None
        return graph, outputs

    def release(self):
        """lean: return the cached blocks of finished forwards to the card (each stream and the graph keep their own)."""
        if self.lean:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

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
