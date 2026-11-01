"""The inputs the shipped model never had, as a bias on its hidden tokens.

The shipped policy reads 9 context frames of hidden tokens (32, 512) from its frozen vision encoder. The adapter adds ONE bias (32, 512) to all 9:

  ego     20 numbers: [present, command L / S / R, vx / 10, vy / 10, ax / 3, ay / 3, 4 poses x / 10, y / 10, yaw (rad)] in the rear-axle frame of
          the current pose, oldest pose first -> 4 memory tokens through an MLP
  bias    32 learned slot queries, a 2-layer pre-norm transformer decoder over the ego tokens, a linear map to 512 that starts at zero: the
          untrained adapter adds exactly 0, i.e. the model is the shipped one. `present` (ego[:, 0]) multiplies the bias, so present = 0
          (anchor rows) is the unconditioned model for any weights.
  route   RouteHead: a smaller decoder of the same shape whose memory is [null, ego token, the valid route points]. The fed row is
          ego (20) ++ route features (200). Its bias is added to the ego adapter's and is multiplied by `present` too.

Route features: 40 points of the route the driver has received, at the arc offsets -6, -4, .., +72 m from the ego's projection on the merged
route, each [valid, x / 20, y / 20, cos(heading), sin(heading)] in the current rear-axle frame, zeros where invalid.
"""
from __future__ import annotations

import torch
import torch.nn as nn

EGO_DIM = 20
N_EGO_TOK = 4
N_PT, NF = 40, 5
ROUTE_DIM = N_PT * NF
ROUTE_SEED = 1234                                     # the route branch's init draws never touch the training streams


class EgoAdapter(nn.Module):
    def __init__(self, d=256, layers=2, heads=8, T=32, D=512):
        super().__init__()
        self.ego = nn.Sequential(nn.Linear(EGO_DIM - 1, d), nn.GELU(), nn.Linear(d, N_EGO_TOK * d))
        self.null = nn.Parameter(torch.zeros(1, 1, d))        # always-present memory token (keeps attention defined when all else is masked)
        self.q = nn.Parameter(0.02 * torch.randn(T, d))
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, D)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, ego):
        """ego (B, 20) -> bias (B, 32, 512) fp32."""
        ego = ego.float()
        B, d = ego.shape[0], self.q.shape[1]
        mem, pad = [self.null.expand(B, 1, d)], [torch.zeros(B, 1, dtype=torch.bool, device=ego.device)]
        mem.append(self.ego(ego[:, 1:]).view(B, N_EGO_TOK, d))
        pad.append(torch.zeros(B, N_EGO_TOK, dtype=torch.bool, device=ego.device))
        h = self.dec(self.q[None].expand(B, -1, -1), torch.cat(mem, 1), memory_key_padding_mask=torch.cat(pad, 1))
        return self.out(self.norm(h)) * ego[:, :1, None]

    def add_bias(self, H, ego):
        """H (B, 9, 32, 512) hidden tokens -> H + bias on every context frame (H's dtype)."""
        return H + self(ego)[:, None].to(H.dtype)


class RouteHead(nn.Module):
    def __init__(self, d=128, layers=2, heads=4, T=32, D=512):
        super().__init__()
        self.pt = nn.Sequential(nn.Linear(NF, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(0.02 * torch.randn(N_PT, d))
        self.ego = nn.Sequential(nn.Linear(EGO_DIM - 1, d), nn.GELU(), nn.Linear(d, d))
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.q = nn.Parameter(0.02 * torch.randn(T, d))
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, D)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, ego, f):
        B, d = ego.shape[0], self.q.shape[1]
        P = f.float().view(B, N_PT, NF)
        e = self.ego(ego[:, 1:].float())
        pad = P[..., 0] < 0.5
        mem = torch.cat([self.null.expand(B, 1, d), e[:, None], self.pt(P) + self.pos[None]], 1)
        pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=ego.device), pad], 1)
        h = self.dec(self.q[None].expand(B, -1, -1), mem, memory_key_padding_mask=pad)
        return self.out(self.norm(h))


class RouteAdapter(EgoAdapter):
    def __init__(self):
        super().__init__()
        self.route = RouteHead()

    def forward(self, ego):
        ego = ego.float()
        e, f = ego[:, :EGO_DIM], ego[:, EGO_DIM:]
        b = super().forward(e)
        return b + self.route(e, f) * e[:, :1, None]


def build_adapter() -> RouteAdapter:
    """The ego weights from the global stream, the route branch from its own seed (it starts at an exact zero output either way)."""
    ego = EgoAdapter()
    state = torch.random.get_rng_state()
    torch.manual_seed(ROUTE_SEED)
    adapter = RouteAdapter()
    torch.random.set_rng_state(state)
    miss = adapter.load_state_dict(ego.state_dict(), strict=False)
    assert not miss.unexpected_keys and all(k.startswith("route.") for k in miss.missing_keys), miss
    return adapter
