"""Synthetic rollout against the driver in this container, as a check that it serves: the version, a session, then 10 Hz steps at 8 m/s on a straight road. The image is noise
over a gradient, so the plans mean nothing; decode and inference cost is real. `--skip N` withholds the drive call of the first N steps, as a hosted run does through force-GT.
Prints one JSON line; a bad response raises.

  docker exec <container> python /app/probe.py [--steps 30] [--skip 17]
"""
from __future__ import annotations

import argparse
import io
import json
import time

import numpy as np
from PIL import Image

from laosiji.serve import CAMERA
from laosiji.serve.driver import common_pb2 as C, egodriver_pb2 as E, egodriver_pb2_grpc, grpc

CAM, W, H = CAMERA["pai"], 1920, 1080
FTHETA = dict(principal_point_x=962.35, principal_point_y=750.88, reference_poly="PIXELDIST_TO_ANGLE", max_angle=1.349,
              pixeldist_to_angle_poly=[0.0, 1.0563e-3, 2.1567e-8, -4.2522e-11, 9.1091e-14, -3.6005e-17],
              angle_to_pixeldist_poly=[0.0, 945.86, -10.742, 12.077, -43.497, 17.640])


def session(uuid: str) -> E.DriveSessionRequest:
    """A session start with the front wide camera of a PAI vehicle."""
    req = E.DriveSessionRequest(session_uuid=uuid)
    v = req.rollout_spec.vehicle
    c = v.available_cameras.add(logical_id=CAM)
    c.intrinsics.logical_id, c.intrinsics.resolution_w, c.intrinsics.resolution_h = CAM, W, H
    c.intrinsics.ftheta_param.MergeFrom(type(c.intrinsics.ftheta_param)(**FTHETA))
    c.rig_to_camera.vec.x, c.rig_to_camera.vec.y, c.rig_to_camera.vec.z = 1.785, -0.05, 1.214
    q = c.rig_to_camera.quat
    q.w, q.x, q.y, q.z = -0.5004, 0.4918, -0.498, 0.5096
    v.bounding_box.size_x, v.bounding_box.size_y, v.bounding_box.size_z = 4.688, 1.999, 1.439
    v.rig_to_bounding_box.vec.x, v.rig_to_bounding_box.vec.z = 1.312, 0.7195
    return req


def jpeg(seed: int) -> bytes:
    noise = np.random.default_rng(seed).normal(0, 12, (H, W, 3))
    b = io.BytesIO()
    Image.fromarray((np.linspace(40, 200, W)[None, :, None] + noise).clip(0, 255).astype(np.uint8)).save(b, "JPEG", quality=90)
    return b.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=6789)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--skip", type=int, default=0)
    a = ap.parse_args()
    stub = egodriver_pb2_grpc.EgodriverServiceStub(grpc.insecure_channel(f"127.0.0.1:{a.port}"))
    v = stub.get_version(C.Empty(), timeout=60)
    uuid, images, t0, late = "probe", [jpeg(k) for k in range(4)], 16_131_107_056, []
    stub.start_session(session(uuid), timeout=60)
    for k in range(a.steps):
        t = t0 + k * 100_000
        x = 8.0 * k * 0.1
        stub.submit_image_observation(E.RolloutCameraImage(session_uuid=uuid, camera_image=E.RolloutCameraImage.CameraImage(
            frame_start_us=t - 30_000, frame_end_us=t, image_bytes=images[k % 4], logical_id=CAM)), timeout=60)
        stub.submit_egomotion_observation(E.RolloutEgoTrajectory(session_uuid=uuid, trajectory=C.Trajectory(poses=[C.PoseAtTime(timestamp_us=t, pose=C.Pose(
            vec=C.Vec3(x=x), quat=C.Quat(w=1.0)))]), dynamic_states=[C.DynamicState(linear_velocity=C.Vec3(x=8.0))]), timeout=60)
        stub.submit_route(E.RouteRequest(session_uuid=uuid, route=E.Route(timestamp_us=t, waypoints=[C.Vec3(x=x + 10.0 + 4.0 * i) for i in range(20)])), timeout=120)
        if k >= a.skip:
            s = time.perf_counter()
            r = stub.drive(E.DriveRequest(session_uuid=uuid, time_now_us=t, time_query_us=t + 100_000), timeout=120)
            late.append(time.perf_counter() - s)
            ts = [p.timestamp_us for p in r.trajectory.poses]
            assert ts and ts[0] >= t and ts[-1] >= t + 100_000 and ts == sorted(set(ts)), f"step {k}: bad timestamps {ts[:2]} .. {ts[-1:]}"
            assert all(np.isfinite([p.pose.vec.x, p.pose.vec.y]).all() for p in r.trajectory.poses), f"step {k}: non-finite pose"
    stub.close_session(E.DriveSessionCloseRequest(session_uuid=uuid), timeout=60)
    print(json.dumps({"version": v.version_id, "api": [v.grpc_api_version.major, v.grpc_api_version.minor, v.grpc_api_version.patch], "steps": a.steps, "drives": len(late),
                      "drive_ms_p50": round(1e3 * float(np.median(late[1:])), 1), "drive_ms_max": round(1e3 * max(late[1:]), 1), "drive_ms_first": round(1e3 * late[0], 1)}))


if __name__ == "__main__":
    main()
