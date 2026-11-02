"""What one rollout has received, and its decisions: the two tracks without gRPC. Inputs and outputs are plain values, so a session replays offline
with any planner (a callable as planner.Planner).

`--track pai` (PaiSession) is the 10 Hz f-theta path with the full serving layer, `--track nuplan` (NuplanSession) the 2 Hz pinhole path with the plan
passed through. A decision raises when its inputs are incomplete.
"""
from __future__ import annotations

import hashlib
import math
import threading
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..common import rot, wrap
from . import frames as F
from .geometry import to_local
from .hold import RouteHold
from .reference import anchor, eight, reference
from .route import RouteMemory, command, window
from .speed import Serve
from .takeover import RouteTakeover

KEEP_US = 1_650_000                             # frames kept on the 10 Hz track
STEP_US, TOL_US = 100_000, 30_000               # 10 Hz track
KEY_STEP_US, KEY_TOL_US = 500_000, 2_000        # 2 Hz track


class Camera(NamedTuple):
    project: object                             # rays (..., 3) in the camera frame, image size -> pixels (..., 2): frames.ftheta, frames.pinhole
    R: np.ndarray                               # camera -> rig rotation (3, 3)
    t: np.ndarray                               # camera position in the rig frame (3,)


class Pose(NamedTuple):
    """One egomotion sample of the rig, in the rollout's local frame."""
    xy: np.ndarray
    yaw: float
    z: float
    quat: tuple                                 # (w, x, y, z)
    v: np.ndarray                               # body velocity, as received (a state can arrive unrotated)
    a: np.ndarray
    wz: float


class Decision(NamedTuple):
    """The served trajectory, rollout local frame: sample times (us), x, y, yaw, and the height of the rig."""
    t_us: list
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    z: float


def yaw_of(w: float, x: float, y: float, z: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def oriented(state, yaw: float, step, dt: float):
    """A dynamic state (body velocity, acceleration, yaw rate), the rig's yaw and its displacement over the dt before -> the state, rotated by the yaw
    when that matches the displacement better (a state can arrive unrotated)."""
    v, a, w = state
    Rz = rot(yaw)
    fd = Rz.T @ (step / dt)
    return (Rz @ v, Rz @ a, w) if np.linalg.norm(Rz @ v - fd) + 0.5 < np.linalg.norm(v - fd) else (v, a, w)


def history(keys, dyn):
    """Local poses (x, y, yaw) of the m <= 4 newest history keys, oldest first and the last at t0, and their (velocity, acceleration, yaw rate) ->
    P (4, 3), V (4, 2) in the t0 frame (frames.fill_history)."""
    p0 = keys[-1]
    R0 = rot(p0[2]).T
    pose = np.array([[*(R0 @ (p[:2] - p0[:2])), p[2] - p0[2]] for p in keys])
    pose[:, 2] = wrap(pose[:, 2])
    return F.fill_history(pose, np.array([d[0] for d in dyn]), dyn[0][2])


def world(t0: int, plan, pose, now: int):
    """plan (t, x, y, yaw) relative to pose (x, y, yaw) at time t0 -> the samples at or after now, on a 0.1 s grid fixed to the plan's clock: times (us),
    x, y, yaw."""
    t, x, y, h = plan
    X, Y = to_local(pose, np.c_[x, y]).T
    yaw = np.unwrap(pose[2] + np.asarray(h))
    first, last = math.ceil(max(0.0, (now - t0) * 1e-6) / 0.1 - 1e-9), math.floor(float(t[-1]) / 0.1 + 1e-9)
    grid = np.arange(first, last + 1, dtype=np.float64) * 0.1
    return [t0 + int(round(float(g) * 1e6)) for g in grid], np.interp(grid, t, X), np.interp(grid, t, Y), np.interp(grid, t, yaw)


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


class Session:
    """What one rollout has received. The subclasses are the two tracks' decisions. dump: the session file's directory, or None."""

    def __init__(self, camera: Camera, scene: str, session: str, planner, dump: Path | None):
        self.cam, self.scene, self.planner = camera, scene, planner
        self.maps, self.frames, self.poses, self.memory = None, {}, {}, RouteMemory()
        self.cmd, self.lock = np.array([0, 0, 0, 1], np.float32), threading.Lock()
        self.dump = None if dump is None else Dump(dump / f"{scene}.npz", scene, session, float(camera.t[0]))

    def image(self, ts: int, jpeg: bytes):
        ycc = F.decode(jpeg)
        self.maps = self.maps or F.ModelFrames(self.cam.project, self.cam.R, ycc.shape[1::-1])
        fr = self.maps(ycc)
        with self.lock:
            self.frames[ts] = fr
            self.prune(ts)

    def egomotion(self, samples):
        """samples: (time us, Pose) pairs."""
        with self.lock:
            for ts, p in samples:
                self.poses[ts] = p
            self.prune_poses()

    def route(self, ts: int, wp):
        """A route message: rig-frame waypoints [[x, y], ..] at time ts."""
        self.cmd = command(wp)
        with self.lock:
            self.memory.add(ts, wp)
            self.seen_route(ts, wp)

    def prune_poses(self):
        pass

    def seen_route(self, ts, wp):
        pass

    def infer(self, slots, P, V, acc, cmd, rf):
        """-> the fed ego row, tokens (or None), the raw plan and lead outputs, and the plan at the rear axle (8, 3)."""
        ego = F.ego_row(P, V, acc, cmd)
        tokens, mu, lead, lead_prob = self.planner(slots, np.r_[ego, rf], self.dump is not None)
        return ego, tokens, mu, lead, lead_prob, F.to_rear(mu, self.cam.t[:2])

    def close(self):
        if self.dump is not None and self.dump.tokens:
            self.dump.save()


class PaiSession(Session):
    """10 Hz: the slots are rendered frames, poses are interpolated, and the plan goes through the serving layer. front: camera to the box front (m)."""

    def __init__(self, camera, scene, session, planner, dump, front: float):
        super().__init__(camera, scene, session, planner, dump)
        self.serve = Serve(front)
        self.hold, self.takeover = RouteHold(), RouteTakeover()
        self.unseen, self.route_pose, self.cmd_ts, self.t_first = {}, {}, None, None   # messages whose pose is not known yet; the pose of each message
        self.track = None                                             # the egomotion samples as arrays, built when first read

    def prune(self, ts):
        for k in [k for k in self.frames if k < ts - KEEP_US]:
            del self.frames[k]

    def prune_poses(self):
        for k in [k for k in self.poses if k < max(self.poses) - 2 * KEEP_US]:
            del self.poses[k]
        self.track = None

    def seen_route(self, ts, wp):
        self.unseen[ts], self.cmd_ts = wp, ts

    def pose_at(self, ts: int):
        """(x, y, yaw) of the rig, linear between the two nearest egomotion samples; None outside them."""
        if not self.poses:
            return None
        if self.track is None:
            t = np.array(sorted(self.poses), np.int64)
            self.track = t, np.array([self.poses[k].xy for k in t]), np.unwrap([self.poses[k].yaw for k in t])
        t, xy, yaw = self.track
        if ts < t[0] - TOL_US or ts > t[-1] + TOL_US:
            return None
        return np.array([np.interp(ts, t, xy[:, 0]), np.interp(ts, t, xy[:, 1]), np.interp(ts, t, yaw)])

    def velocity(self, ts: int):
        """Body velocity, acceleration, yaw rate of the sample nearest ts (oriented())."""
        k = min(self.poses, key=lambda t: abs(t - ts))
        state = self.poses[k].v, self.poses[k].a, self.poses[k].wz
        p1, p0 = self.pose_at(k), self.pose_at(k - STEP_US)
        if p1 is None or p0 is None or k - STEP_US < min(self.poses):
            return state
        return oriented(state, p1[2], p1[:2] - p0[:2], STEP_US * 1e-6)

    def take_routes(self, t0: int):
        """Messages up to t0 whose pose is known now go to the takeover raw and to the memory as fed."""
        for ts in sorted(t for t in self.unseen if t <= t0):
            pose = self.pose_at(ts)
            if pose is not None:
                self.route_pose[ts] = pose
                self.takeover.add(ts, pose, np.round(self.unseen.pop(ts), 4))
                self.hold.feed(ts, pose, self.memory)

    def decide(self, now: int) -> Decision:
        with self.lock:
            self.t_first = now if self.t_first is None else self.t_first
            ts = [t for t in self.frames if t <= now + TOL_US]
            t0 = max(ts) if ts else None
            p0 = self.pose_at(t0) if ts else None
            if p0 is None or now - t0 > STEP_US + TOL_US:
                raise RuntimeError(f"no frame with an ego pose at drive time {now} (latest frame {t0})")
            keys = [p for p in (self.pose_at(t0 + int(d)) for d in F.KEY_US) if p is not None]
            dyn = [self.velocity(t0 + int(d)) for d in F.KEY_US[4 - len(keys):]]
            P, V = history(keys, dyn)
            frames, cmd = dict(self.frames), self.cmd.copy()
            self.take_routes(t0)
            if self.cmd_ts is not None and self.cmd_ts not in self.unseen and self.cmd_ts in self.memory.routes:
                cmd = command(self.memory.routes[self.cmd_ts])   # the command of the route as fed, once it is fed
            route = self.memory.polyline(t0, self.route_pose.get, p0)
        rf = window(route).reshape(-1)
        acc, wz, v = dyn[-1][1], float(dyn[-1][2]), float(np.hypot(*V[-1]))
        ego, tokens, mu, lead, lead_prob, model = self.infer(F.slots_rendered(frames, t0, P, V, self.cam.t), P, V, acc, cmd, rf)
        over = self.takeover.step(p0, v, t0)
        poses = self.serve(model, lead, lead_prob, float(mu[0, 3]), v, float(acc[0]), t0, route, (now - self.t_first) * 1e-6, over)
        near = self.poses[min(self.poses, key=lambda t: abs(t - t0))]
        ref, ax = reference(poses, v, wz, float(acc[0])), anchor(p0, near.quat)
        if self.dump is not None:
            served = eight(ref)                                  # in the frame of p0, not of the tilted anchor
            d = wrap(ax[2] - p0[2])
            self.dump.add(tokens, t_us=t0, ego=ego, route=rf, anchor=p0, model=model, speed=v,
                          served=np.c_[served[:, :2] @ rot(d).T, served[:, 2] + d] if d else served)
        return Decision(*world(t0, ref, ax, now), near.z)


class NuplanSession(Session):
    """2 Hz: the slots are warped from keyframes, the plan is passed through."""

    def prune(self, ts):
        for k in sorted(self.frames)[:-4]:
            del self.frames[k]

    def pose_of(self, t: int):
        near = min(self.poses, key=lambda q: abs(q - t), default=None)
        if near is None or abs(near - t) > KEY_TOL_US:
            return None
        return (*self.poses[near].xy, self.poses[near].yaw)

    def velocity(self, ts: int):
        """As PaiSession.velocity, the displacement from the nearest other sample."""
        p = self.poses[ts]
        near = [t for t in self.poses if t != ts and abs(t - ts) <= KEY_STEP_US + KEY_TOL_US]
        if not near:
            return p.v, p.a, p.wz
        o = min(near, key=lambda t: (abs(t - ts), t))
        return oriented((p.v, p.a, p.wz), p.yaw, p.xy - self.poses[o].xy, (ts - o) * 1e-6)

    def decide(self, now: int) -> Decision:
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
            dyn = [self.velocity(k) for k in keys]
            P, V = history([np.r_[self.poses[k].xy, self.poses[k].yaw] for k in keys], dyn)
            rf = window(self.memory.polyline(t0, self.pose_of, p0)).reshape(-1)
            keyframes, cmd, z = [self.frames[k] for k in keys], self.cmd.copy(), self.poses[t0].z
        ego, tokens, mu, _, _, model = self.infer(F.slots_warped(keyframes, P, V, self.cam.t), P, V, dyn[-1][1], cmd, rf)
        if self.dump is not None:
            self.dump.add(tokens, t_us=t0, ego=ego, route=rf, anchor=p0, model=model, served=model, speed=float(np.hypot(*V[-1])))
        plan = np.r_[np.zeros((1, 3)), np.asarray(model, np.float64)]
        return Decision(*world(t0, (np.arange(9, dtype=np.float64) * 0.5, *plan.T), p0, now), z)
