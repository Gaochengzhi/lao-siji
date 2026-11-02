"""python -m tests.test_cluster from the repo root. The job pool without a GPU: a fake nvidia-smi on PATH reports two 85 GB cards.

Linux only (the pool finds a job's processes through /proc). Most tests run the real command line, so a test takes a few pool ticks.
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from laosiji.cluster import procs
from laosiji.cluster.cards import Card, room, visible_cards
from laosiji.cluster.jobs import Job

REPO = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="test_cluster."))
SMI = "0, GPU-aaaa1111, 85651, 85651\n1, GPU-bbbb2222, 85651, 85651\n"


def fake_env():
    """PATH with a fake nvidia-smi first; no card mask."""
    bin_dir = TMP / "bin"
    if not bin_dir.exists():
        bin_dir.mkdir()
        (bin_dir / "nvidia-smi").write_text(f"#!/bin/sh\nprintf '{SMI}'\n")
        (bin_dir / "nvidia-smi").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", procs.VAR)}
    return env | {"PATH": f"{bin_dir}:{env['PATH']}", "PYTHONPATH": str(REPO)}


def case(name):
    d = TMP / name
    d.mkdir()
    return d


def write_jobs(d, jobs):
    path = d / "jobs.json"
    path.write_text(json.dumps([dict(dict(gpu_gb=0, cpus=1, ram_gb=1, after=[]), **j) for j in jobs]))
    return path


def pool(d, wait=True, retry_failed=False):
    """The runner on d/jobs.json with logs in d/logs: its completed process, or the running one."""
    cmd = [sys.executable, "-m", "laosiji.cluster", "run", str(d / "jobs.json"), "--log-dir", str(d / "logs"), "--cpus", "8", "--ram-gb", "16"]
    cmd += ["--retry-failed"] if retry_failed else []
    if wait:
        return subprocess.run(cmd, env=fake_env(), cwd=REPO, capture_output=True, text=True, timeout=180)
    return subprocess.Popen(cmd, env=fake_env(), cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def sh(script):
    return ["bash", "-c", script]


def wait_for(path, timeout=60):
    end = time.time() + timeout
    while not path.exists():
        assert time.time() < end, f"{path} never appeared"
        time.sleep(0.1)


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


SPAWN = """import os, signal, subprocess, sys, time
if sys.argv[1] == "parent":                 # start a child in a session of its own, as the simulator starts its services
    subprocess.Popen([sys.executable, __file__, "child", *sys.argv[2:]], start_new_session=True)
else:
    if "ignore-term" in sys.argv:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    open(sys.argv[2], "w").write(str(os.getpid()))
    time.sleep(300)
"""


def own_session_child(pid_file, ignore_term=False):
    """A shell command that leaves `sleep 300` running in a session of its own and records its pid in pid_file."""
    script = TMP / "spawn.py"
    if not script.exists():
        script.write_text(SPAWN)
    return f"{sys.executable} {script} parent {pid_file}" + (" ignore-term" if ignore_term else "")


def test_unknown_field_is_named():
    d = case("unknown_field")
    write_jobs(d, [dict(name="t0", cmd=["true"], train=True)])
    r = pool(d)
    assert r.returncode != 0 and "'t0'" in r.stderr and "unknown field train" in r.stderr, r.stderr


def test_cycle_and_unknown_after():
    d = case("cycle")
    write_jobs(d, [dict(name="a", cmd=["true"], after=["b"]), dict(name="b", cmd=["true"], after=["a"])])
    r = pool(d)
    assert r.returncode != 0 and "dependency cycle" in r.stderr, r.stderr
    d = case("unknown_after")
    write_jobs(d, [dict(name="a", cmd=["true"], after=["nope"])])
    r = pool(d)
    assert r.returncode != 0 and "'a'" in r.stderr and "nope" in r.stderr, r.stderr
    assert not list((d / "logs").glob("*.log")), "nothing may start"


def test_mask_honoured():
    env, fake = os.environ.copy(), fake_env()
    try:
        os.environ.clear()
        os.environ.update(fake)
        assert sorted(visible_cards()) == ["0", "1"]
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
        assert sorted(visible_cards()) == ["1"]
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-aaaa"
        assert sorted(visible_cards()) == ["GPU-aaaa"] and round(visible_cards()["GPU-aaaa"].total_gb, 1) == 83.6
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        assert visible_cards() == {}
    finally:
        os.environ.clear()
        os.environ.update(env)


def test_room_rule():
    card = Card(total_gb=80, free_gb=50)
    old, young = Job("old", ["true"], gpu_gb=20), Job("young", ["true"], gpu_gb=10)
    old.card = young.card = "0"
    old.t0, young.t0 = time.time() - 600, time.time()
    assert room("0", card, []) == 50                    # 30 GB in use by someone else
    assert room("0", card, [old]) == 50                 # 80 - 20 booked = 60, free 50 already shows the old job
    assert room("0", card, [old, young]) == 40          # the young job has not allocated yet: it counts against free in full
    assert room("1", card, [old, young]) == 50          # bookings on another card do not count


def test_placement_two_cards():
    """Three 44 GB jobs on two 83.6 GB cards: two start at once on different cards, the third waits for one of them."""
    d = case("placement")
    write_jobs(d, [dict(name=n, cmd=sh("sleep 4"), gpu_gb=44) for n in "abc"])
    r = pool(d)
    assert r.returncode == 0, r.stdout + r.stderr
    cards = {n: json.loads((d / "logs" / f"{n}.done").read_text())["card"] for n in "abc"}
    assert {cards["a"], cards["b"]} == {"0", "1"}, cards
    lines = r.stdout.splitlines()
    start_c = next(i for i, x in enumerate(lines) if "start c " in x)
    assert any(f"done {n} " in x for n in "ab" for x in lines[:start_c]), r.stdout


def test_retry_blocked_and_resume():
    d = case("retry")
    flag, fixed = d / "flaky.ran", d / "bad.fixed"
    write_jobs(d, [dict(name="flaky", cmd=sh(f"test -e {flag} || {{ touch {flag}; exit 3; }}")),
                   dict(name="after_flaky", cmd=["true"], after=["flaky"]),
                   dict(name="bad", cmd=sh(f"test -e {fixed}")),
                   dict(name="after_bad", cmd=["true"], after=["bad"])])
    r = pool(d)
    logs = d / "logs"
    assert r.returncode == 1, r.stdout + r.stderr
    assert (logs / "flaky.done").exists() and (logs / "after_flaky.done").exists()
    assert (logs / "bad.failed").exists() and not (logs / "after_bad.done").exists() and "blocked after_bad" in r.stdout
    assert (logs / "bad.log").read_text().count("# ") == 2 and (logs / "flaky.log").read_text().count("# ") == 2

    r = pool(d)                                         # rerun: done jobs skipped, the failed one gets one more try
    assert r.returncode == 1 and "2 already done" in r.stdout, r.stdout
    assert (logs / "bad.log").read_text().count("# ") == 3 and (logs / "flaky.log").read_text().count("# ") == 2

    r = pool(d, retry_failed=True)                      # --retry-failed: every try again
    assert r.returncode == 1 and (logs / "bad.log").read_text().count("# ") == 5, r.stdout

    fixed.touch()                                       # rerun after the fix: the blocked job runs too
    r = pool(d)
    assert r.returncode == 0 and (logs / "after_bad.done").exists() and not (logs / "bad.failed").exists(), r.stdout


def test_command_change_reruns():
    d = case("changed")
    write_jobs(d, [dict(name="a", cmd=sh("true"))])
    assert pool(d).returncode == 0
    write_jobs(d, [dict(name="a", cmd=sh("true; true"))])
    r = pool(d)
    assert r.returncode == 0 and "command changed" in r.stdout and (d / "logs" / "a.log").read_text().count("# ") == 2


def test_timeout_kills_the_tree_and_retries():
    d = case("timeout")
    pids = d / "child"
    write_jobs(d, [dict(name="slow", cmd=sh(f"{own_session_child(pids)}; echo try >> {d}/tries; sleep 300"), timeout_h=3 / 3600),
                   dict(name="after_slow", cmd=["true"], after=["slow"])])
    t0 = time.time()
    r = pool(d)
    assert r.returncode == 1 and time.time() - t0 < 60, r.stdout
    assert r.stdout.count("timeout slow") == 2 and (d / "tries").read_text().count("try") == 2 and "blocked after_slow" in r.stdout
    assert (d / "logs" / "slow.failed").exists()
    assert not alive(int(pids.read_text())), "the child in its own session outlived the timeout"


def test_stop_kills_the_tree():
    """SIGTERM to the runner: the job and a child in its own session that ignores SIGTERM are gone when the runner exits."""
    d = case("stop")
    pid_file = d / "child"
    write_jobs(d, [dict(name="long", cmd=sh(f"{own_session_child(pid_file, ignore_term=True)}; sleep 300"))])
    runner = pool(d, wait=False)
    wait_for(pid_file)
    child = int(pid_file.read_text())
    runner.send_signal(signal.SIGTERM)
    out = runner.communicate(timeout=60)[0]
    assert runner.returncode == 128 + signal.SIGTERM, out
    assert not alive(child), "a child that ignores SIGTERM must get SIGKILL"
    assert not procs.tagged(f"\0{procs.VAR}={(d / 'logs').resolve()}/".encode())


def test_rerun_after_kill9_reaps():
    """kill -9 of the runner leaves the job and its own-session child running; the rerun kills them and runs the job again."""
    d = case("kill9")
    pid_file, second = d / "child", d / "second"
    write_jobs(d, [dict(name="job", cmd=sh(f"test -e {second} && exit 0; touch {second}; {own_session_child(pid_file)}; sleep 300"))])
    runner = pool(d, wait=False)
    wait_for(pid_file)
    child = int(pid_file.read_text())
    runner.kill()
    runner.wait()
    time.sleep(0.5)
    assert alive(child), "the orphan should still be running before the rerun"
    other = subprocess.Popen(["sleep", "300"], env=os.environ | {procs.VAR: f"{d / 'other'}/job"})   # another runner's job of the same name
    try:
        r = pool(d)
        assert r.returncode == 0 and (d / "logs" / "job.done").exists(), r.stdout + r.stderr
        assert not alive(child) and "processes an earlier runner left running" in r.stdout, r.stdout
        assert other.poll() is None, "a job of another log dir must survive"
    finally:
        other.kill()
        other.wait()


def test_jobs_pinned_to_own_cores():
    """Two jobs at once get as many cores as they book, none shared."""
    d = case("pinned")
    probe = "import os, sys, time; open(sys.argv[1], 'w').write(' '.join(map(str, sorted(os.sched_getaffinity(0))))); time.sleep(1)"
    write_jobs(d, [dict(name=n, cmd=[sys.executable, "-c", probe, str(d / n)], cpus=c) for n, c in (("a", 3), ("b", 5))])
    r = pool(d)
    assert r.returncode == 0, r.stdout + r.stderr
    a, b = ({int(c) for c in (d / n).read_text().split()} for n in ("a", "b"))
    assert len(a) == 3 and len(b) == 5 and not a & b, (a, b)


def test_tag_matches_whole_entries():
    base = TMP / "tags"
    spawn = [subprocess.Popen(["sleep", "300"], env=os.environ | {procs.VAR: tag}) for tag in (f"{base}/a", f"{base}/ab", f"{base}x/a")]
    try:
        assert procs.kill_job(base, "a") == ([spawn[0].pid], [])
        time.sleep(0.2)
        assert [p.poll() is None for p in spawn] == [False, True, True]
        assert procs.kill_pool(base) == ([spawn[1].pid], [])
        time.sleep(0.2)
        assert [p.poll() is None for p in spawn] == [False, False, True]
    finally:
        for p in spawn:
            p.kill()
            p.wait()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            test()
            print(f"ok {name} ({time.time() - t0:.0f} s)", flush=True)
