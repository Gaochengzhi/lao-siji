"""The image's process: `python -m laosiji.serve.driver --track pai` on the address the challenge names, the checkpoint baked into the image.

A hosted run sets skip_driver_during_force_gt: the runtime sends every step's observations through the 1.7 s force-GT but calls drive only from the handoff on, so the
serving state the local preset builds in those 17 calls would be missing at the handoff. This driver decides such a step itself, once its route came and no drive call
followed, at the first message of the next step and before that message is stored, and discards the output. The decision sees exactly what a drive call would have seen.
It is always on: when the runtime calls drive every step it never fires.
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import threading
from concurrent.futures import ThreadPoolExecutor

from laosiji import paths
from laosiji.serve import CAMERA
from laosiji.serve.driver import WORKERS, Driver, Planner, egodriver_pb2_grpc, grpc

TRACK = "pai"


class HostedDriver(Driver):
    def start_session(self, req, ctx):
        status = super().start_session(req, ctx)
        s = self.sessions[req.session_uuid]
        s.pending, s.step_lock, s.silent = None, threading.Lock(), 0        # the latest step without a drive call yet; steps decided here
        return status

    def catch_up(self, uuid: str, ts: int, drive: bool = False) -> None:
        """Before an observation or a drive call of time ts is taken in: an older pending step is decided on the state as it stands; a drive call at the pending step clears it."""
        s = self.sessions[uuid]
        with s.step_lock:
            if s.pending is not None and s.pending < ts:
                step, s.pending = s.pending, None
                s.silent += 1
                s.decide(step)
            elif drive and s.pending == ts:
                s.pending = None

    def submit_image_observation(self, req, ctx):
        if req.camera_image.logical_id == CAMERA[TRACK]:
            self.catch_up(req.session_uuid, int(req.camera_image.frame_end_us))
        return super().submit_image_observation(req, ctx)

    def submit_egomotion_observation(self, req, ctx):
        if req.trajectory.poses:
            self.catch_up(req.session_uuid, max(int(p.timestamp_us) for p in req.trajectory.poses))
        return super().submit_egomotion_observation(req, ctx)

    def submit_route(self, req, ctx):
        ts = int(req.route.timestamp_us)
        self.catch_up(req.session_uuid, ts)
        done = super().submit_route(req, ctx)
        s = self.sessions[req.session_uuid]
        with s.step_lock:
            s.pending = ts
        return done

    def drive(self, req, ctx):
        self.catch_up(req.session_uuid, int(req.time_now_us), drive=True)
        return super().drive(req, ctx)

    def close_session(self, req, ctx):
        s = self.sessions[req.session_uuid]
        logging.info("session %s, scene %s: %d steps decided without a drive call", req.session_uuid, s.scene, s.silent)
        return super().close_session(req, ctx)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="load everything on the CPU and exit")
    a = ap.parse_args()
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ckpt = str(paths.data("runs", "final", "ckpt-final.pt"))
    if a.check:
        Planner(ckpt, "cpu")
        return
    address = f"{os.environ['ALPASIM_DRIVER_HOST']}:{os.environ['ALPASIM_DRIVER_PORT']}"
    server = grpc.server(ThreadPoolExecutor(max_workers=WORKERS))
    egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(HostedDriver(TRACK, Planner(ckpt), None), server)
    server.add_insecure_port(address)
    server.start()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: server.stop(grace=0.0))
    logging.info("listening on %s, replica %s of %s", address, os.environ.get("ALPASIM_CONTESTANT_REPLICA_INDEX", "-"), os.environ.get("ALPASIM_CONTESTANT_REPLICAS", "-"))
    server.wait_for_termination()


if __name__ == "__main__":
    main()
