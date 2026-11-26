"""python -m tests.test_pinka_mode from the repo root (or pytest). CPU only, Linux or macOS; skipped without pinka >= 0.2.1 (`pinka` on PATH,
or PINKA=command). scripts/run_list.sh --pinka end to end: a local pinka dispatcher on a temporary state dir with a fake 24 GB card, a tiny
list in the laosiji.chain format (a GPU job, jobs after it, the data root reaching the jobs), resubmit of a finished list, and a failure."""
import json
import os
import shlex
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PINKA = os.environ.get("PINKA") or shutil.which("pinka")


def available():
    if not PINKA:
        return False
    r = subprocess.run([*shlex.split(PINKA), "submit", "--help"], capture_output=True, text=True)
    return "--list" in r.stdout


def daemon(home: Path):
    home.mkdir(parents=True)
    (home / "config.json").write_text(json.dumps(dict(poll_s=0.3, idle_s=0, memory_source="none", pin_cpus=False, hist_min_wall_s=0)))
    env = dict(os.environ, PINKA_HOME=str(home), PINKA_GPU_BACKEND="fake:1x24")
    return subprocess.Popen([*shlex.split(PINKA), "daemon"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True), env


def run_list(env, root, lst, logs):
    return subprocess.run(["bash", "scripts/run_list.sh", "--pinka", str(root), str(lst), str(logs)], cwd=REPO, env=dict(env, PINKA=PINKA, PINKA_POLL="1"),
                          capture_output=True, text=True, timeout=180)


def test_run_list_through_pinka():
    if not available():
        print("skip: no pinka >= 0.2.1")
        return
    tmp = Path(tempfile.mkdtemp(prefix="laosiji-pinka-test-"))
    root, work = tmp / "root", tmp / "work"
    root.mkdir()
    work.mkdir()
    proc, env = daemon(tmp / "pinka")
    try:
        end = time.time() + 30                                  # its first round, so `pinka status` has a status file
        while not (tmp / "pinka/status.json").exists() and time.time() < end:
            time.sleep(0.2)
        jobs = [dict(name="train", cmd=["bash", "-c", "sleep 1; echo trained > $LAOSIJI_DATA/ckpt"], gpu_gb=4, cpus=1, ram_gb=1, after=[], timeout_h=1),
                dict(name="roll-a", cmd=["bash", "-c", "cat $LAOSIJI_DATA/ckpt > $LAOSIJI_DATA/a"], gpu_gb=2, cpus=1, ram_gb=1, after=["train"], timeout_h=1),
                dict(name="clean-a", cmd=["bash", "-c", "echo clean"], gpu_gb=0, cpus=1, ram_gb=1, after=["roll-a"])]
        lst = work / "chain.json"
        lst.write_text(json.dumps(jobs))
        r = run_list(env, root, lst, work / "chain-logs")
        assert r.returncode == 0, r.stdout + r.stderr
        assert (root / "a").read_text() == "trained\n"
        assert (work / "chain-logs/clean-a/DONE").exists() and (work / "chain-logs/clean-a/log.txt").read_text().endswith("\nclean\n")
        ids = json.loads((work / "chain.pinka.ids.json").read_text())["ids"]
        assert list(ids) == ["train", "roll-a", "clean-a"]
        tries = {j["name"]: j["tries"] for j in json.loads((work / "chain.pinka.json").read_text())}
        assert set(tries.values()) == {2}                       # laosiji.cluster's retry
        r = run_list(env, root, lst, work / "chain-logs")       # finished: nothing is submitted again
        assert r.returncode == 0 and r.stdout.count(" kept ") == 3, r.stdout + r.stderr
        bad = work / "bad.json"
        bad.write_text(json.dumps([dict(name="fails", cmd=["false"]), dict(name="after-fails", cmd=["true"], after=["fails"])]))
        r = run_list(env, root, bad, work / "bad-logs")
        assert r.returncode == 1 and "failed" in r.stdout, r.stdout + r.stderr
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)


if __name__ == "__main__":
    test_run_list_through_pinka()
    print("ok test_run_list_through_pinka")
