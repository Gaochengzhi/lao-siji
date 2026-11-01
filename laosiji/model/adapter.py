"""The inputs the shipped model never had, as one bias (32, 512) on its hidden tokens.

The fed row is ego (20) ++ route (200):

  ego    [present, command L / S / R, vx / 10, vy / 10, ax / 3, ay / 3, 4 poses x / 10, y / 10, yaw (rad)] in the rear-axle
         frame of the current pose, oldest pose first
  route  40 points of the route the driver has received, at the arc offsets -6, -4, .., +72 m from the ego's projection,
         each [valid, x / 20, y / 20, cos(heading), sin(heading)] in the current rear-axle frame, zeros where invalid

Both branches are 32 learned slot queries reading a memory through a 2-layer pre-norm transformer decoder, then a linear
map to 512 that starts at zero: the untrained adapter adds exactly 0, i.e. the model is the shipped one. `present`
multiplies the bias, so present = 0 (anchor rows) is the unconditioned model for any weights.
"""
from __future__ import annotations

import torch
import torch.nn as nn

EGO_DIM = 20
EGO_TOKENS = 4
ROUTE_POINTS, POINT_DIM = 40, 5


class SlotDecoder(nn.Module):
    def __init__(self, d, heads, layers=2, slots=32, out=512):
        super().__init__()
        self.null = nn.Parameter(torch.zeros(1, 1, d))       # always-present memory token: attention stays defined when all else is masked
        self.q = nn.Parameter(0.02 * torch.randn(slots, d))
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, out)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def decode(self, memory, masked):
        """memory (B, M, d), masked (B, M) -> (B, slots, out)."""
        B = len(memory)
        memory = torch.cat([self.null.expand(B, -1, -1), memory], 1)
        masked = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=memory.device), masked], 1)
        return self.out(self.norm(self.dec(self.q.expand(B, -1, -1), memory, memory_key_padding_mask=masked)))


class RouteBranch(SlotDecoder):
    def __init__(self, d=128):
        super().__init__(d, heads=4)
        self.pt = nn.Sequential(nn.Linear(POINT_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(0.02 * torch.randn(ROUTE_POINTS, d))
        self.ego = nn.Sequential(nn.Linear(EGO_DIM - 1, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, ego, route):
        points = route.view(len(ego), ROUTE_POINTS, POINT_DIM)
        memory = torch.cat([self.ego(ego[:, 1:])[:, None], self.pt(points) + self.pos], 1)
        masked = torch.cat([torch.zeros_like(points[:, :1, 0], dtype=torch.bool), points[..., 0] < 0.5], 1)
        return self.decode(memory, masked)


class Adapter(SlotDecoder):
    def __init__(self, d=256):
        super().__init__(d, heads=8)
        self.ego = nn.Sequential(nn.Linear(EGO_DIM - 1, d), nn.GELU(), nn.Linear(d, EGO_TOKENS * d))
        self.route = RouteBranch()

    def forward(self, row):
        """row (B, 220) -> bias (B, 32, 512) float32."""
        ego, route = row.float().split([EGO_DIM, ROUTE_POINTS * POINT_DIM], 1)
        memory = self.ego(ego[:, 1:]).view(len(ego), EGO_TOKENS, -1)
        bias = self.decode(memory, torch.zeros_like(memory[..., 0], dtype=torch.bool))
        return (bias + self.route(ego, route)) * ego[:, :1, None]
