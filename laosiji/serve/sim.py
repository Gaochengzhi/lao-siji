"""One AlpaSim run of one scene list, every service a host process on the one card in CUDA_VISIBLE_DEVICES:

  python -m laosiji.serve.sim --out DIR --scenes FILE --ckpt PT --track pai|nuplan [--dump]

The wizard runs as shipped with `wizard.run_method=NONE`, which writes the compose file and every service config into DIR; each compose service is then started
as a plain process with its container mount points rewritten to host paths. The driver starts first and warms up meanwhile, the runtime starts last, and its exit
ends the run. Only the driver's camera is rendered at full size, so the eval video is off and the other cameras are tiny or absent. Exit 0 needs a scored rollout
for every listed scene (the runtime itself exits 0 with failed rollouts); under --dump 10 % may be missing.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

from .. import paths
from . import CAMERA

ROLLOUTS = 4                                    # concurrent rollouts of one stack
TINY, ONCE_US = 64, 100_000_000                 # the cameras nobody reads: px height, frame interval longer than a rollout
WORKER_CRASH = re.compile(rb"Worker \d+ died with exit code[^\n]*|Result pump failed[^\n]*")   # the runtime stays alive but stuck after these


def wizard_args(track: str, src: Path) -> list[str]:
    def rollouts(*services):
        return [f"runtime.endpoints.{s}.n_concurrent_rollouts={ROLLOUTS}" for s in services]
    if track == "pai":
        return ["+e2e_challenge=dev", f"scenes.scene_cache={paths.data('scenes', 'nurec')}",
                f"scenes.scenes_csv=[{src}/data/scenes/sim_scenes.csv,{src}/data/scenes/sim_scenes_2604.csv]", "services.renderer.gpus=[0]", "services.physics.gpus=[0]",
                *rollouts("renderer", "driver", "physics", "controller"), f"defines.nre_cache_size={ROLLOUTS + 1}", "controller.gains.rel_front_steering_angle_weight=10"]
    key = "runtime.scene_provider.trajdata"
    return ["+e2e_challenge_nuplan=full", "runtime.nr_workers=2", *rollouts("renderer", "driver", "controller"), f"defines.nre_cache_size={ROLLOUTS + 1}",
            f"{key}.cache_location={paths.data('scenes', 'nuplan_after160')}", f"{key}.dataset.extra_params.num_timesteps_after=160"]


def preset_cameras(cfg_dir: Path, rel: str):
    """The runtime cameras a wizard config ends up with: its own entry, else the last of its defaults that sets one."""
    d = yaml.safe_load(open(cfg_dir / f"{rel}.yaml")) or {}
    own, found = ((d.get("runtime") or {}).get("simulation_config") or {}).get("cameras"), None
    for e in d.get("defaults") or []:
        if isinstance(e, dict):
            (k, v), = e.items()
            k = k.replace("override ", "").strip().lstrip("/")
            if isinstance(v, str) and (cfg_dir / k / f"{v}.yaml").exists():
                found = preset_cameras(cfg_dir, f"{k}/{v}") or found
    return own or found


def fast_cameras(track: str, src: Path) -> list[str]:
    """PAI: every preset camera stays, because the rollout clock is anchored on the first frame end over all of them, the unread ones tiny and once per rollout.
    nuPlan: the clock is synthetic and the renderer draws every camera anyway, so the driver's camera alone."""
    rel = "e2e_challenge/dev" if track == "pai" else "e2e_challenge_nuplan/full"
    keep = []
    for c in preset_cameras(src / "src" / "wizard" / "configs", rel):
        if c["logical_id"] != CAMERA[track]:
            if track == "nuplan":
                continue
            c = dict(c, height=TINY, width=-(-c["width"] * TINY // c["height"]) // 2 * 2, frame_interval_us=ONCE_US)
        keep.append("{" + ",".join(f"{k}:{v}" for k, v in c.items()) + "}")
    return [f"runtime.simulation_config.cameras=[{','.join(keep)}]", "eval.video.render_video=false"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


class Services:
    def __init__(self, out: Path):
        self.logs, self.p = out / "native-logs", {}
        self.logs.mkdir(parents=True, exist_ok=True)

    def start(self, name: str, cmd: str, env: dict, cwd) -> None:
        log = open(self.logs / f"{name}.log", "w")
        log.write(f"$ {cmd}\n")
        log.flush()
        self.p[name] = subprocess.Popen(["bash", "-c", cmd], env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def wait_port(self, name: str, port: int, timeout: float = 900.0) -> None:
        end = time.time() + timeout
        while not port_open(port):
            if self.p[name].poll() is not None or time.time() > end:
                raise RuntimeError(f"{name} is not listening on {port} (exit code {self.p[name].poll()})")
            time.sleep(0.5)

    def kill_all(self) -> None:
        for sig, wait in ((signal.SIGTERM, 10), (signal.SIGKILL, 2)):
            live = [p for p in self.p.values() if p.poll() is None]
            for p in live:
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    pass
            end = time.time() + wait
            while time.time() < end and any(p.poll() is None for p in live):
                time.sleep(0.2)


def mounts(*services: dict) -> dict:
    """Container path -> host path of the services' volumes."""
    return {cont: host for svc in services for host, cont in (v.rsplit(":", 1) for v in svc.get("volumes", []))}


def to_host(text: str, mounts: dict) -> str:
    """Container paths in text replaced by their host paths, the longest first."""
    for cont in sorted(mounts, key=len, reverse=True):
        text = text.replace(cont, mounts[cont])
    return text


def host_command(svc: dict, src: Path, renderer_root: Path, out: Path) -> str:
    """The compose command with container paths replaced by the host paths of its volumes, the renderer unpacked, its Harmonizer off, the checkout's venv instead of uv."""
    cmd = svc["command"][-1].replace("umask 0000\n", "", 1).replace("$$", "$")
    cmd = cmd.replace("uv run ", f"{src}/.venv/bin/").replace(" --enable-harmonizer", "").replace("/app/", f"{renderer_root}/app/")
    return to_host(cmd.replace("/tmp/nre-cache-dir", str(out / "nre-cache")), mounts(svc))


def rewrite_configs(services: dict, out: Path) -> None:
    """The generated configs name container paths too (the runtime's data dir)."""
    m = mounts(*services.values())
    for f in out.glob("*.yaml"):
        if f.name != "docker-compose.yaml":
            f.write_text(to_host(f.read_text(), m))


def run(a, src: Path, scenes: list[str]) -> int:
    out, venv = a.out, src / ".venv" / "bin"
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TMPDIR": str(a.tmp), "PYTHONUNBUFFERED": "1", "VIRTUAL_ENV": str(src / ".venv"),
           "PATH": f"{venv}:{os.environ['PATH']}", "ALPASIM_NUPLAN_ROOT": str(paths.data("scenes", "nuplan"))}
    procs, port, code = Services(out), free_port(), 1
    try:
        repo = Path(__file__).resolve().parents[2]
        dump = ["--sessions", str(out / "sessions")] if a.dump else []
        procs.start("driver", " ".join([sys.executable, "-m", "laosiji.serve.driver", "--ckpt", str(a.ckpt), "--track", a.track, "--port", str(port), *dump]),
                    dict(env, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2"), repo)
        ids = ",".join(f'"{s}"' for s in scenes)
        wizard = [str(venv / "alpasim_wizard"), *wizard_args(a.track, src), *fast_cameras(a.track, src), f"scenes.scene_ids=[{ids}]", "scenes.limit_to_first_n=0",
                  "wizard.run_method=NONE", f"wizard.log_dir={out}", f"wizard.baseport={random.randrange(20000, 30000)}"]   # first free ports at or above a random one
        with open(procs.logs / "wizard.log", "w") as log:
            subprocess.run(wizard, cwd=src, stdout=log, stderr=subprocess.STDOUT, check=True, env=dict(env, ALPASIM_DRIVER_HOST="localhost", ALPASIM_DRIVER_PORT=str(port)))
        services = yaml.safe_load(open(out / "docker-compose.yaml"))["services"]
        rewrite_configs(services, out)
        runtime = next(n for n in services if n.startswith("runtime"))
        root = paths.data("third_party", "nre-rootfs")
        for name in [n for n in services if n != runtime]:
            svc = services[name]
            procs.start(name, host_command(svc, src, root, out), dict(env, **dict(e.split("=", 1) for e in svc.get("environment", []))), src)
            for p in svc.get("ports", []):
                procs.wait_port(name, int(str(p).split(":")[0]))
        procs.wait_port("driver", port)
        procs.start(runtime, host_command(services[runtime], src, root, out), env, src)
        rt_log = procs.logs / f"{runtime}.log"
        while (code := procs.p[runtime].poll()) is None:
            dead = [n for n, p in procs.p.items() if n != runtime and p.poll() is not None]
            crash = WORKER_CRASH.search(rt_log.read_bytes())
            if dead or crash:
                raise RuntimeError(f"services {dead} died, runtime log: {crash and crash.group(0)}")
            time.sleep(5)
    except Exception as e:
        print(f"ERROR {e}", flush=True)
        code = code or 1
    finally:
        procs.kill_all()
    return code


def finish(a, scenes: list[str]) -> list[str]:
    """Drops what a run does not keep -> the listed scenes without a scored rollout."""
    out = a.out
    for d in (out / "nre-cache", a.tmp):
        shutil.rmtree(d, ignore_errors=True)
    for f in glob.glob(f"{out}/rollouts/**/*.mp4", recursive=True):
        os.remove(f)
    try:
        rows = json.load(open(out / "aggregate" / "results-summary.json"))["rollouts"]
    except (OSError, ValueError, KeyError):
        return scenes
    if not a.dump:
        for r in rows:
            if (r.get("score") or 0) > 0:
                for f in glob.glob(f"{out}/rollouts/{r['clipgt_id']}/*/rollout.asl"):
                    os.remove(f)
    scored = {r["clipgt_id"] for r in rows if r.get("metrics") and "error" not in r["metrics"]}   # a failed rollout's metrics hold only the error; a lost one has no row
    return [s for s in dict.fromkeys(scenes) if s not in scored]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scenes", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--track", choices=CAMERA, required=True)
    ap.add_argument("--dump", action="store_true")
    a = ap.parse_args()
    a.out, a.ckpt = a.out.resolve(), a.ckpt.resolve()
    shutil.rmtree(a.out, ignore_errors=True)                 # a run restarts its whole list
    a.out.mkdir(parents=True)
    a.tmp = Path(tempfile.mkdtemp(prefix="sim-"))            # the services' TMPDIR, in the caller's temp dir: a Unix socket path in it must stay under 108 bytes, which a deep --out breaks
    scenes, src = a.scenes.read_text().split(), paths.data("third_party", "alpasim")
    code = run(a, src, scenes)
    missing = finish(a, scenes)
    print(f"runtime exit {code}, {len(scenes) - len(missing)} of {len(scenes)} scenes scored, missing: {missing}", flush=True)
    return 0 if code == 0 and len(missing) <= (len(scenes) // 10 if a.dump else 0) else 1   # a sweep tolerates a few lost rollouts, an exam none


if __name__ == "__main__":
    sys.exit(main())
