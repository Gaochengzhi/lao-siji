"""The policy as an AlpaSim driver: a gRPC service, one session per rollout. `--track pai` is the 10 Hz f-theta path with the full serving layer, `--track nuplan`
the 2 Hz pinhole path with the plan passed through. The sim launcher starts it; a call whose inputs are incomplete or whose inference raises fails the rollout.

Under `--sessions DIR` every closed session writes DIR/<scene>.npz from what the policy actually read (docs/layout.md, "Driver dump").
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import math
import signal
import sys
import threading
import tomllib
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .. import paths
from ..model.graph import OnnxGraph
from ..model.policy import Policy
from . import frames as F
from .reference import anchor, eight, reference
from .route import RouteHold, RouteMemory, RouteTakeover, command, window
from .speed import Serve

CAMERA = {"pai": "camera_front_wide_120fov", "nuplan": "CAM_F0"}
PLAN, LEAD, LEAD_PROB = slice(917, 917 + 495), slice(1907, 2051), slice(2051, 2054)   # means of the plan, lead outputs in the output vector
WORKERS = 8
KEEP_US = 1_650_000                             # frames kept on the 10 Hz track
STEP_US, TOL_US = 100_000, 30_000               # 10 Hz track
KEY_STEP_US, KEY_TOL_US = 500_000, 2_000        # 2 Hz track


def stubs():
    """AlpaSim's gRPC stubs from the pinned checkout, without its package metadata."""
    src = paths.data("third_party", "alpasim", "src", "grpc")
    pkg = types.ModuleType("alpasim_grpc")
    pkg.__path__ = [str(src / "alpasim_grpc")]
    sys.modules["alpasim_grpc"] = pkg
    version = tomllib.loads((src / "pyproject.toml").read_text())["project"]["version"]
    return tuple(int(v) for v in version.split("."))


API = stubs()
import grpc  # noqa: E402
from alpasim_grpc.v0 import common_pb2, egodriver_pb2, egodriver_pb2_grpc  # noqa: E402


class Vision(OnnxGraph):
    """The shipped model's vision encoder: the graph up to the hidden tokens, with the ops only that part uses."""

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


class Planner:
    """Encoder and policy on the card, one forward at a time."""

    def __init__(self, ckpt: str, dev: str = "cuda"):
        onnx_path = paths.data("models", "cinque.ort.onnx")
        self.dev, self.lock = torch.device(dev), threading.Lock()
        self.policy = Policy(onnx_path)
        self.policy.load_state(ckpt)
        self.policy.to(self.dev).eval()
        self.vision = Vision(onnx_path).to(self.dev).eval()
        self.traffic = torch.tensor([[1.0, 0.0]], device=self.dev)    # right-hand traffic: the simulator does not say

    @torch.no_grad()
    def __call__(self, cur: np.ndarray, row: np.ndarray, keep_tokens: bool):
        """Slots (8, 2, 6, 128, 256), fed row (220,) -> tokens (8, 32, 512) or None, plan (33, 15), lead, lead_prob."""
        prev = np.concatenate([np.zeros((1,) + F.FRAME, np.uint8), cur[:-1]])         # the oldest slot's pair starts from a zero image
        with self.lock:
            pair = torch.cat([torch.from_numpy(prev).to(self.dev), torch.from_numpy(cur).to(self.dev)], 2)
            H = self.vision.run_batched({"_unsafe_view": pair[:, 0:1], "_unsafe_view_1": pair[:, 1:2]}, ["view_39"])["view_39"].reshape(1, 8, 32, 512)
            out = self.policy(H, torch.from_numpy(row[None]).to(self.dev), self.traffic).float()[0]
            return H[0].cpu().numpy() if keep_tokens else None, out[PLAN].reshape(33, 15).cpu().numpy(), out[LEAD].cpu().numpy(), out[LEAD_PROB].cpu().numpy()


class Dump:
    """The session file: per decision what was fed and planned, tokens stored once per distinct content."""

    def __init__(self, path: Path, scene: str, session: str, cam_x: float):
        self.path, self.head, self.index, self.tokens = path, dict(scene=scene, session=session, cam_x=cam_x, lht=False), {}, []
        self.rows = {k: [] for k in ("t_us", "slots", "ego", "route", "anchor", "model", "served", "speed")}

    def add(self, tokens, **row):
        slots = []
        for t in tokens:
            key = hashlib.blake2b(t.tobytes(), digest_size=16).digest()
            if key not in self.index:
                self.index[key] = len(self.tokens)
                self.tokens.append(t)
            slots.append(self.index[key])
        for k, v in dict(row, slots=slots).items():
            self.rows[k].append(v)

    def save(self):
        r = self.rows
        np.savez(self.path, **self.head, t_us=np.array(r["t_us"], np.int64), tokens=np.stack(self.tokens).astype(np.float16), slots=np.array(r["slots"], "i4"),
                 ego=np.stack(r["ego"]).astype(np.float32), route=np.stack(r["route"]).astype(np.float32), anchor=np.array(r["anchor"], np.float64),
                 model=np.stack(r["model"]).astype(np.float32), served=np.stack(r["served"]).astype(np.float32), speed=np.array(r["speed"], np.float32))


def quat_R(q) -> np.ndarray:
    w, x, y, z = q.w, q.x, q.y, q.z
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def xy_of(p) -> np.ndarray:
    return np.array([p.pose.vec.x, p.pose.vec.y])


def trajectory(t0: int, plan, pose, z: float, now: int):
    """plan (t, x, y, yaw) relative to pose (x, y, yaw) at time t0 -> the trajectory of the samples at or after now, on a 0.1 s grid fixed to the plan's clock."""
    t, x, y, h = plan
    c, s = np.cos(pose[2]), np.sin(pose[2])
    X, Y, yaw = pose[0] + c * x - s * y, pose[1] + s * x + c * y, np.unwrap(pose[2] + np.asarray(h))
    first, last = math.ceil(max(0.0, (now - t0) * 1e-6) / 0.1 - 1e-9), math.floor(float(t[-1]) / 0.1 + 1e-9)
    out = common_pb2.Trajectory()
    grid = np.arange(first, last + 1, dtype=np.float64) * 0.1
    for g, a, b, e in zip(grid, np.interp(grid, t, X), np.interp(grid, t, Y), np.interp(grid, t, yaw)):
        out.poses.append(common_pb2.PoseAtTime(timestamp_us=t0 + int(round(float(g) * 1e6)), pose=common_pb2.Pose(
            vec=common_pb2.Vec3(x=float(a), y=float(b), z=z), quat=common_pb2.Quat(w=math.cos(0.5 * e), x=0.0, y=0.0, z=math.sin(0.5 * e)))))
    return out


class Session:
    """What one rollout has received. The subclasses are the two tracks' decisions."""

    def __init__(self, req, track: str, planner: Planner, sessions: Path | None):
        c = {c.logical_id: c for c in req.rollout_spec.vehicle.available_cameras}[CAMERA[track]]
        t = c.rig_to_camera.vec
        self.cam_t, self.R, self.planner = np.array([t.x, t.y, t.z], np.float64), quat_R(c.rig_to_camera.quat), planner
        self.project = self.projection(c.intrinsics)
        self.scene = req.debug_info.scene_id
        self.maps, self.frames, self.poses, self.states, self.memory = None, {}, {}, {}, RouteMemory()
        self.cmd, self.lock = np.array([0, 0, 0, 1], np.float32), threading.Lock()
        self.dump = None if sessions is None else Dump(sessions / f"{self.scene}.npz", self.scene, req.session_uuid, t.x)

    def image(self, im):
        ycc = F.decode(im.image_bytes)
        self.maps = self.maps or F.ModelFrames(self.project, self.R, ycc.shape[1::-1])
        fr, ts = self.maps(ycc), int(im.frame_end_us)
        with self.lock:
            self.frames[ts] = fr
            self.prune(ts)

    def egomotion(self, P, D):
        with self.lock:
            for p, d in zip(P, D, strict=True):
                ts = int(p.timestamp_us)
                self.poses[ts] = p
                self.states[ts] = (np.array([d.linear_velocity.x, d.linear_velocity.y]), np.array([d.linear_acceleration.x, d.linear_acceleration.y]),
                                   float(d.angular_velocity.z))
            self.prune_poses()

    def route(self, r):
        ts, wp = int(r.timestamp_us), [[w.x, w.y] for w in r.waypoints]
        self.cmd = command(wp)
        with self.lock:
            self.memory.add(ts, wp)
            self.seen_route(ts, wp)

    def prune_poses(self):
        pass

    def seen_route(self, ts, wp):
        pass

    def close(self):
        if self.dump is not None and self.dump.tokens:
            self.dump.save()


class PaiSession(Session):
    """10 Hz: the slots are rendered frames, poses are interpolated, and the plan goes through the serving layer."""

    def __init__(self, req, track, planner, sessions):
        super().__init__(req, track, planner, sessions)
        vehicle = req.rollout_spec.vehicle
        self.serve = Serve(vehicle.rig_to_bounding_box.vec.x + vehicle.bounding_box.size_x / 2 - self.cam_t[0])
        self.hold, self.takeover = RouteHold(), RouteTakeover()
        self.unseen, self.route_pose, self.cmd_ts, self.t_first = {}, {}, None, None   # messages whose pose is not known yet; the pose of each message

    @staticmethod
    def projection(i):
        return F.ftheta(i.ftheta_param, (i.resolution_w, i.resolution_h))

    def prune(self, ts):
        for k in [k for k in self.frames if k < ts - KEEP_US]:
            del self.frames[k]

    def prune_poses(self):
        for k in [k for k in self.poses if k < max(self.poses) - 2 * KEEP_US]:
            del self.poses[k], self.states[k]

    def seen_route(self, ts, wp):
        self.unseen[ts], self.cmd_ts = wp, ts

    def pose_at(self, ts: int):
        """(x, y, yaw) of the rig, linear between the two nearest egomotion samples; None outside them."""
        t = np.array(sorted(self.poses), np.int64)
        if not len(t) or ts < t[0] - TOL_US or ts > t[-1] + TOL_US:
            return None
        xy = np.array([xy_of(self.poses[k]) for k in t])
        yaw = np.unwrap([yaw_of(self.poses[k].pose.quat) for k in t])
        return np.array([np.interp(ts, t, xy[:, 0]), np.interp(ts, t, xy[:, 1]), np.interp(ts, t, yaw)])

    def velocity(self, ts: int):
        """Body velocity, acceleration, yaw rate of the sample nearest ts; rotated by the pose yaw when that matches the pose difference better (a state can arrive unrotated)."""
        k = min(self.states, key=lambda t: abs(t - ts))
        v, a, w = self.states[k]
        p1, p0 = self.pose_at(k), self.pose_at(k - STEP_US)
        if p1 is None or p0 is None or k - STEP_US < min(self.poses):
            return v, a, w
        Rz = F.rot(p1[2])
        fd = Rz.T @ ((p1[:2] - p0[:2]) / (STEP_US * 1e-6))
        return (Rz @ v, Rz @ a, w) if np.linalg.norm(Rz @ v - fd) + 0.5 < np.linalg.norm(v - fd) else (v, a, w)

    def take_routes(self, t0: int):
        """Messages up to t0 whose pose is known now go to the takeover raw and to the memory as fed."""
        for ts in sorted(t for t in self.unseen if t <= t0):
            pose = self.pose_at(ts)
            if pose is not None:
                self.route_pose[ts] = pose
                self.takeover.add(ts, pose, np.round(self.unseen.pop(ts), 4))
                self.hold.feed(ts, pose, self.memory)

    def decide(self, now: int):
        with self.lock:
            self.t_first = now if self.t_first is None else self.t_first
            ts = [t for t in self.frames if t <= now + TOL_US]
            t0 = max(ts) if ts else None
            p0 = self.pose_at(t0) if ts else None
            if p0 is None or now - t0 > STEP_US + TOL_US:
                raise RuntimeError(f"no frame with an ego pose at drive time {now} (latest frame {t0})")
            keys = [p for p in (self.pose_at(t0 + int(d)) for d in F.KEY_US) if p is not None]
            R0 = F.rot(p0[2]).T
            pose = np.array([[*(R0 @ (p[:2] - p0[:2])), (p[2] - p0[2] + np.pi) % (2 * np.pi) - np.pi] for p in keys])
            dyn = [self.velocity(t0 + int(d)) for d in F.KEY_US[4 - len(keys):]]
            P, V = F.fill_history(pose, np.array([d[0] for d in dyn]), dyn[0][2])
            frames, cmd = dict(self.frames), self.cmd.copy()
            self.take_routes(t0)
            if self.cmd_ts is not None and self.cmd_ts not in self.unseen and self.cmd_ts in self.memory.routes:
                cmd = command(self.memory.routes[self.cmd_ts])   # the command of the route as fed, once it is fed
            route = self.memory.polyline(t0, self.route_pose.get, p0)
        rf = window(route).reshape(-1)
        acc, wz, v = dyn[-1][1], float(dyn[-1][2]), float(np.hypot(*V[-1]))
        ego = F.ego_row(P, V, acc, cmd)
        tokens, mu, lead, lead_prob = self.planner(F.slots_rendered(frames, t0, P, V, self.cam_t), np.r_[ego, rf], self.dump is not None)
        model = F.to_rear(mu, self.cam_t[:2])
        over = self.takeover.step(p0, v, t0)
        poses = self.serve(model, lead, lead_prob, float(mu[0, 3]), v, float(acc[0]), t0, route, (now - self.t_first) * 1e-6, over)
        near = self.poses[min(self.poses, key=lambda t: abs(t - t0))]
        ref, ax = reference(poses, v, wz, float(acc[0])), anchor(p0, near.pose.quat)
        if self.dump is not None:
            served = eight(ref)                                  # in the frame of p0, not of the tilted anchor
            d = ax[2] - p0[2]
            self.dump.add(tokens, t_us=t0, ego=ego, route=rf, anchor=p0, model=model, speed=v,
                          served=np.c_[served[:, :2] @ F.rot(d).T, served[:, 2] + d] if d else served)
        return trajectory(t0, ref, ax, near.pose.vec.z, now)


class NuplanSession(Session):
    """2 Hz: the slots are warped from keyframes, the plan is passed through."""

    @staticmethod
    def projection(i):
        return F.pinhole(i.opencv_pinhole_param)

    def prune(self, ts):
        for k in sorted(self.frames)[:-4]:
            del self.frames[k]

    def pose_of(self, t: int):
        near = min(self.poses, key=lambda q: abs(q - t), default=None)
        if near is None or abs(near - t) > KEY_TOL_US:
            return None
        return (*xy_of(self.poses[near]), yaw_of(self.poses[near].pose.quat))

    def velocity(self, ts: int):
        """As PaiSession.velocity, the pose difference to the nearest other sample."""
        v, a, w = self.states[ts]
        near = [t for t in self.poses if t != ts and abs(t - ts) <= KEY_STEP_US + KEY_TOL_US]
        if not near:
            return v, a, w
        o = min(near, key=lambda t: (abs(t - ts), t))
        Rz = F.rot(yaw_of(self.poses[ts].pose.quat))
        fd = Rz.T @ ((xy_of(self.poses[ts]) - xy_of(self.poses[o])) / ((ts - o) * 1e-6))
        return (Rz @ v, Rz @ a, w) if np.linalg.norm(Rz @ v - fd) + 0.5 < np.linalg.norm(v - fd) else (v, a, w)

    def decide(self, now: int):
        with self.lock:
            ts = [t for t in self.poses if t <= now and t in self.frames]
            t0 = max(ts) if ts else None
            if t0 is None or now - t0 > KEY_TOL_US:
                raise RuntimeError(f"no frame and ego pose at drive time {now} (latest pair {t0})")
            keys = [t0]
            while len(keys) < 4 and (k := next((t for t in self.frames if abs(t - (keys[-1] - KEY_STEP_US)) <= KEY_TOL_US and t in self.poses), None)) is not None:
                keys.append(k)
            keys = keys[::-1]
            p0 = self.pose_of(t0)
            R0 = F.rot(p0[2]).T
            pose = np.array([[*(R0 @ (xy_of(self.poses[k]) - p0[:2])), yaw_of(self.poses[k].pose.quat) - p0[2]] for k in keys])
            pose[:, 2] = (pose[:, 2] + np.pi) % (2 * np.pi) - np.pi
            dyn = [self.velocity(k) for k in keys]
            P, V = F.fill_history(pose, np.array([d[0] for d in dyn]), dyn[0][2])
            rf = window(self.memory.polyline(t0, self.pose_of, p0)).reshape(-1)
            keyframes, cmd, z = [self.frames[k] for k in keys], self.cmd.copy(), self.poses[t0].pose.vec.z
        ego = F.ego_row(P, V, dyn[-1][1], cmd)
        tokens, mu, _, _ = self.planner(F.slots_warped(keyframes, P, V, self.cam_t), np.r_[ego, rf], self.dump is not None)
        model = F.to_rear(mu, self.cam_t[:2])
        if self.dump is not None:
            self.dump.add(tokens, t_us=t0, ego=ego, route=rf, anchor=p0, model=model, served=model, speed=float(np.hypot(*V[-1])))
        plan = np.r_[np.zeros((1, 3)), np.asarray(model, np.float64)]
        return trajectory(t0, (np.arange(9, dtype=np.float64) * 0.5, *plan.T), p0, z, now)


class Driver(egodriver_pb2_grpc.EgodriverServiceServicer):
    def __init__(self, track: str, planner: Planner, sessions: Path | None):
        self.track, self.planner, self.dir, self.sessions = track, planner, sessions, {}

    def start_session(self, req, ctx):
        self.sessions[req.session_uuid] = (PaiSession if self.track == "pai" else NuplanSession)(req, self.track, self.planner, self.dir)
        return common_pb2.SessionRequestStatus()

    def close_session(self, req, ctx):
        self.sessions.pop(req.session_uuid).close()
        return common_pb2.Empty()

    def submit_image_observation(self, req, ctx):
        if req.camera_image.logical_id == CAMERA[self.track]:
            self.sessions[req.session_uuid].image(req.camera_image)
        return common_pb2.Empty()

    def submit_egomotion_observation(self, req, ctx):
        self.sessions[req.session_uuid].egomotion(req.trajectory.poses, req.dynamic_states)
        return common_pb2.Empty()

    def submit_route(self, req, ctx):
        self.sessions[req.session_uuid].route(req.route)
        return common_pb2.Empty()

    def submit_recording_ground_truth(self, req, ctx):
        return common_pb2.Empty()

    def drive(self, req, ctx):
        return egodriver_pb2.DriveResponse(trajectory=self.sessions[req.session_uuid].decide(int(req.time_now_us)))

    def get_version(self, req, ctx):
        major, minor, patch = API
        return common_pb2.VersionId(version_id="laosiji", git_hash="local", grpc_api_version=common_pb2.VersionId.APIVersion(major=major, minor=minor, patch=patch))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--track", choices=CAMERA, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--sessions", type=Path)
    a = ap.parse_args()
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.sessions:
        a.sessions.mkdir(parents=True, exist_ok=True)
    server = grpc.server(ThreadPoolExecutor(max_workers=WORKERS))
    egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(Driver(a.track, Planner(a.ckpt), a.sessions), server)
    server.add_insecure_port(f"127.0.0.1:{a.port}")
    server.start()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: server.stop(grace=0.0))
    server.wait_for_termination()


if __name__ == "__main__":
    main()
