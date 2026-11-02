"""The policy as an AlpaSim driver: the gRPC service, one session.py session per rollout. It converts the simulator's messages to plain values and the
session's decision to a trajectory message; everything else is in session.py. The sim launcher starts it; a call whose inputs are incomplete or whose
inference raises fails the rollout.

Under `--sessions DIR` every closed session writes DIR/<scene>.npz from what the policy actually read (docs/layout.md, "Driver dump").
"""
from __future__ import annotations

import argparse
import logging
import math
import signal
import sys
import tomllib
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .. import paths
from . import CAMERA
from . import frames as F
from .planner import Planner
from .session import Camera, Decision, NuplanSession, PaiSession, Pose, yaw_of

WORKERS = 8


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


def quat_R(q) -> np.ndarray:
    w, x, y, z = q.w, q.x, q.y, q.z
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def session(req, track: str, planner: Planner, dump: Path | None):
    """A session start -> the track's session."""
    c = {c.logical_id: c for c in req.rollout_spec.vehicle.available_cameras}[CAMERA[track]]
    t, i = c.rig_to_camera.vec, c.intrinsics
    project = F.ftheta(i.ftheta_param, (i.resolution_w, i.resolution_h)) if track == "pai" else F.pinhole(i.opencv_pinhole_param)
    camera = Camera(project, quat_R(c.rig_to_camera.quat), np.array([t.x, t.y, t.z], np.float64))
    args = camera, req.debug_info.scene_id, req.session_uuid, planner, dump
    if track == "nuplan":
        return NuplanSession(*args)
    vehicle = req.rollout_spec.vehicle
    return PaiSession(*args, front=vehicle.rig_to_bounding_box.vec.x + vehicle.bounding_box.size_x / 2 - camera.t[0])


def pose(p, d) -> tuple[int, Pose]:
    """An egomotion pose and its dynamic state -> (time us, Pose)."""
    q = p.pose.quat
    return int(p.timestamp_us), Pose(np.array([p.pose.vec.x, p.pose.vec.y]), yaw_of(q.w, q.x, q.y, q.z), p.pose.vec.z, (q.w, q.x, q.y, q.z),
                                     np.array([d.linear_velocity.x, d.linear_velocity.y]), np.array([d.linear_acceleration.x, d.linear_acceleration.y]),
                                     float(d.angular_velocity.z))


def trajectory(d: Decision):
    out = common_pb2.Trajectory()
    for ts, x, y, e in zip(d.t_us, d.x, d.y, d.yaw):
        out.poses.append(common_pb2.PoseAtTime(timestamp_us=ts, pose=common_pb2.Pose(
            vec=common_pb2.Vec3(x=float(x), y=float(y), z=d.z), quat=common_pb2.Quat(w=math.cos(0.5 * e), x=0.0, y=0.0, z=math.sin(0.5 * e)))))
    return out


class Driver(egodriver_pb2_grpc.EgodriverServiceServicer):
    def __init__(self, track: str, planner: Planner, sessions: Path | None):
        self.track, self.planner, self.dir, self.sessions = track, planner, sessions, {}

    def start_session(self, req, ctx):
        self.sessions[req.session_uuid] = session(req, self.track, self.planner, self.dir)
        return common_pb2.SessionRequestStatus()

    def close_session(self, req, ctx):
        self.sessions.pop(req.session_uuid).close()
        return common_pb2.Empty()

    def submit_image_observation(self, req, ctx):
        if req.camera_image.logical_id == CAMERA[self.track]:
            self.sessions[req.session_uuid].image(int(req.camera_image.frame_end_us), req.camera_image.image_bytes)
        return common_pb2.Empty()

    def submit_egomotion_observation(self, req, ctx):
        self.sessions[req.session_uuid].egomotion(pose(p, d) for p, d in zip(req.trajectory.poses, req.dynamic_states, strict=True))
        return common_pb2.Empty()

    def submit_route(self, req, ctx):
        self.sessions[req.session_uuid].route(int(req.route.timestamp_us), [[w.x, w.y] for w in req.route.waypoints])
        return common_pb2.Empty()

    def submit_recording_ground_truth(self, req, ctx):
        return common_pb2.Empty()

    def drive(self, req, ctx):
        return egodriver_pb2.DriveResponse(trajectory=trajectory(self.sessions[req.session_uuid].decide(int(req.time_now_us))))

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
