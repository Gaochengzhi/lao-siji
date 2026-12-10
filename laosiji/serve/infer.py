"""One decision from still camera images, a turn command and the ego speed, without a simulator.

    from laosiji.serve.infer import Infer
    net = Infer("ckpt-final.pt")                      # the shipped model from $LAOSIJI_DATA/models, or onnx=PATH
    out = net.plan(["f0.jpg", "f1.jpg", "f2.jpg", "f3.jpg"], command="left", speed=8.0)

The driver's path: each image becomes openpilot's road and wide model frames (frames.ModelFrames), the 8 policy slots are filled along the ego
track (frames.slots_warped for images 0.5 s apart, else frames.slots_rendered), the ego row holds the command and a straight constant-speed
history, the route numbers are zeros, and Planner runs the encoder and the policy. The result:

- `model`: the policy's plan at the rear axle, x forward, y left (m), yaw left (rad) at 0.5 .. 4 s, and its own forward speed.
- `served`: speed.Serve, the rule-based speed layer (cruise and curve limits, openpilot's lead MPC on the model's lead outputs), re-timing the
  model's path. The controller reference and the route hold and takeover rules are simulator-side and not run.

A camera is a dict: K (3, 3), D (5,) OpenCV distortion, R (3, 3) camera -> rig axes (x forward, y left, z up), t (3,) camera position in the
rear-axle frame (m). NUPLAN_F0 is nuPlan's front camera.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..common import FRONT, T_IDXS, T_POSES
from . import frames as F
from .planner import Planner
from .reference import speeds
from .speed import T_HAND, Serve

KEEP = 16                                    # model frames kept, by image content: a stream sends each image once, as the driver converts it
COMMANDS = ("left", "straight", "right")     # the one-hot order of route.command: [left, straight, right, unknown]
NUPLAN_F0 = dict(K=[[1545.0, 0.0, 960.0], [0.0, 1545.0, 560.0], [0.0, 0.0, 1.0]], D=[-0.356, 0.173, -0.002, 0.0, -0.052],
                 R=[[0.0, -0.025, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, -0.025]], t=[1.656, 0.0, 1.522])


def load_image(img) -> bytes:
    return img if isinstance(img, bytes) else Path(img).read_bytes()


def project(cam: dict):
    """camera dict -> frames.pinhole projection (rays in the camera frame, image size -> pixels)."""
    K, D = np.asarray(cam["K"], np.float64), np.asarray(cam.get("D", [0.0] * 5), np.float64)
    return F.pinhole(SimpleNamespace(focal_length_x=K[0, 0], focal_length_y=K[1, 1], principal_point_x=K[0, 2], principal_point_y=K[1, 2],
                                     radial_coeffs=D[[0, 1, 4]], tangential_coeffs=D[2:4]))


def to_pixels(cam: dict, xy, wh):
    """Ground points (n, 2) in the rear-axle frame -> pixels (n, 2) on an image of size wh, NaN behind the camera."""
    R, t = np.asarray(cam["R"], np.float64), np.asarray(cam["t"], np.float64)
    p = np.c_[np.asarray(xy, np.float64), np.zeros(len(xy))] - t
    rays = p @ R                                                       # rig axes -> camera frame, as ModelFrames
    uv = project(cam)(rays, wh).astype(np.float64)
    uv[rays[:, 2] <= 0.1] = np.nan
    return uv


class Infer:
    def __init__(self, ckpt, device: str = "cuda", onnx=None, camera: dict | None = None):
        self.cam = camera or NUPLAN_F0
        self.planner = Planner(str(ckpt), device, graph=device.startswith("cuda"), onnx_path=onnx)
        self.maps, self.frames = {}, {}

    def frame(self, img) -> np.ndarray:
        """An image -> its model frames (2, 6, 128, 256), converted once per content."""
        data = load_image(img)
        key = hashlib.blake2b(data, digest_size=16).digest()
        if key not in self.frames:
            ycc = F.decode(data)
            wh = ycc.shape[1::-1]
            if wh not in self.maps:
                self.maps[wh] = F.ModelFrames(project(self.cam), np.asarray(self.cam["R"], np.float64), wh)
            self.frames[key] = self.maps[wh](ycc)
            while len(self.frames) > KEEP:
                del self.frames[next(iter(self.frames))]
        return self.frames[key]

    def plan(self, images, command: str = "straight", speed: float = 0.0, accel: float = 0.0, dt: float = 0.5) -> dict:
        """images: paths or JPEG bytes, oldest first, dt s apart, the last one now. command: left, straight or right. speed m/s, accel m/s^2.
        `ms` of the result: input (decode, model frames, slots), forward (encoder and policy), serve."""
        t0 = time.perf_counter()
        P, V = F.fill_history([[0.0, 0.0, 0.0]], [[speed, 0.0]], 0.0)       # a straight constant-speed history
        frames = [self.frame(i) for i in images]
        cam_t = np.asarray(self.cam["t"], np.float64)
        if abs(dt - 0.5) < 1e-6:
            slots = F.slots_warped(frames[-4:], P, V, cam_t)
        else:
            slots = F.slots_rendered({-int(round(k * dt * 1e6)): f for k, f in enumerate(frames[::-1])}, 0, P, V, cam_t)
        cmd = np.eye(4, dtype=np.float32)[COMMANDS.index(command)]
        row = np.r_[F.ego_row(P, V, [accel, 0.0], cmd), np.zeros(200, np.float32)]
        t1 = time.perf_counter()
        _, mu, lead, lead_prob = self.planner(slots, row, False)
        t2 = time.perf_counter()
        model = F.to_rear(mu, cam_t[:2])
        model_v = np.interp(T_POSES, T_IDXS, mu[:, 3])
        served = Serve(FRONT - cam_t[0])(model, lead, lead_prob, float(mu[0, 3]), speed, accel, 0, None, T_HAND)
        t3 = time.perf_counter()
        r = lambda a: np.round(np.asarray(a, np.float64), 3).tolist()  # noqa: E731
        return dict(command=command, speed=speed, ms=dict(input=r(1e3 * (t1 - t0)), forward=r(1e3 * (t2 - t1)), serve=r(1e3 * (t3 - t2))), t=r(T_POSES),
                    model=dict(x=r(model[:, 0]), y=r(model[:, 1]), yaw=r(model[:, 2]), v=r(model_v)),
                    served=dict(x=r(served[:, 0]), y=r(served[:, 1]), yaw=r(served[:, 2]), v=r(speeds(served))))
