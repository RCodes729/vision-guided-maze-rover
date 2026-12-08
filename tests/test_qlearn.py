"""Q-learning tests: policy quality, helper-process training, no orphan process.

Run:  python tests/test_qlearn.py     (or pytest tests/test_qlearn.py)
"""
import ctypes
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ai import search                      # noqa: E402
from ai.mazes import generate, TYPES       # noqa: E402
from ai.qtrain import QTrainer, run_training   # noqa: E402

# Honest bound: on 72 mazes (6 kinds x small/medium x 6 seeds, hazards on) 69 policies
# were exactly optimal and the worst was 1.077 x the UCS cost.
MAX_RATIO = 1.10


def _spec(a, seed=0, episodes=1500):
    return dict(grid=a.grid, cost=a.cost, start=a.start, goal=a.goal, seed=seed, episodes=episodes)


def _alive(pid):
    """True while a process with this pid is running (Windows and POSIX, never signals it)."""
    if pid is None:
        return False
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.OpenProcess.restype = ctypes.c_void_p
        h = k.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k.GetExitCodeProcess(ctypes.c_void_p(h), ctypes.byref(code))
        k.CloseHandle(ctypes.c_void_p(h))
        return code.value == 259                       # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _wait_gone(pid, timeout=8.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not _alive(pid):
            return True
        time.sleep(0.1)
    return not _alive(pid)


def test_policy_quality():
    worst = 1.0
    for kind in TYPES:
        for size in ("small", "medium"):
            for seed in (1, 2):
                a = generate(kind, size, seed, True)
                out = []
                run_training(_spec(a, seed), out.append)
                m = out[-1]
                assert m["done"] and m["converged"], (kind, size, seed)
                opt = search.ucs(a.grid, a.cost, a.start, a.goal).path_cost
                ratio = m["policy_cost"] / opt
                assert abs(m["optimality"] - ratio) < 1e-3
                assert ratio <= MAX_RATIO, (kind, size, seed, ratio)
                worst = max(worst, ratio)
    print(f"  policy quality: worst cost ratio vs UCS = {worst:.3f} (bound {MAX_RATIO})")


def test_relearn_after_block():
    """Keep learning from the middle of the route after a box appeared on it."""
    a = generate("braided", "medium", 4, True)
    out = []
    run_training(_spec(a, 4), out.append)
    first = out[-1]
    path, ok = _greedy(first["Q"], a)
    assert ok
    block, rc = path[len(path) // 2], path[len(path) // 4]
    grid = a.grid.copy()
    grid[block] = 1
    grid[rc] = 0
    spec = dict(grid=grid, cost=a.cost, start=rc, goal=a.goal, seed=5, episodes=600,
                Q0=first["Q"], episode0=first["episode"], eps_start=0.4, eps_end=0.03)
    out = []
    run_training(spec, out.append)
    m = out[-1]
    opt = search.ucs(grid, a.cost, rc, a.goal).path_cost
    assert m["converged"] and m["policy_cost"] / opt <= MAX_RATIO, (m["policy_cost"], opt)
    assert m["episode"] >= first["episode"] + 600


def _greedy(Q, a):
    from ai.qlearning import QLearner
    q = QLearner(a.grid, a.cost, a.start, a.goal)
    q.Q[:] = Q
    return q.greedy_path()


def test_worker_equals_in_process():
    a = generate("weighted", "small", 3, True)
    spec = _spec(a, seed=7, episodes=600)
    ref = []
    run_training(spec, ref.append)
    got, done = [], []
    tr = QTrainer()
    try:
        tr.submit(spec, lambda j, m: (got.append(m), done.append(m["done"]) if m.get("done") else None))
        t0 = time.time()
        while not done and time.time() - t0 < 60:
            time.sleep(0.05)
        assert done, "worker never finished"
        assert tr.proc is not None, "test would not have used the helper process"
        assert len(got) == len(ref)
        assert np.array_equal(got[-1]["Q"], ref[-1]["Q"])
        assert got[-1]["episode"] == ref[-1]["episode"] and got[-1]["policy_cost"] == ref[-1]["policy_cost"]
        pid = tr.pid
    finally:
        tr.close()
    assert _wait_gone(pid), "helper process still running after close()"


def test_cancel_leaves_no_orphan_and_no_stale_messages():
    a = generate("braided", "medium", 4, True)
    tr = QTrainer()
    got = []
    try:
        tr.submit(_spec(a, 1, episodes=200000), lambda j, m: got.append((j, m["episode"])))
        t0 = time.time()
        while not got and time.time() - t0 < 30:
            time.sleep(0.05)
        assert got, "no progress from the helper process"
        pid = tr.pid
        tr.cancel()                                   # what reset / new maze does
        time.sleep(0.5)
        n = len(got)
        time.sleep(1.0)
        assert len(got) == n, "messages of a cancelled job were still delivered"
        # the helper is free again: a new small job completes quickly
        done = []
        tr.submit(_spec(a, 2, episodes=100), lambda j, m: done.append(m) if m.get("done") else None)
        t0 = time.time()
        while not done and time.time() - t0 < 30:
            time.sleep(0.05)
        assert done and done[0]["episode"] >= 100
    finally:
        tr.close()
    assert _wait_gone(pid), "helper process still running after close()"


def test_helper_exits_when_parent_dies():
    code = ("import sys, os, time; sys.path.insert(0, %r)\n"
            "from ai.qtrain import QTrainer\n"
            "from ai.mazes import generate\n"
            "a = generate('braided','medium',4,True)\n"
            "t = QTrainer()\n"
            "t.submit(dict(grid=a.grid,cost=a.cost,start=a.start,goal=a.goal,seed=1,episodes=200000), lambda j,m: None)\n"
            "while t.pid is None: time.sleep(0.05)\n"
            "print(t.pid, flush=True)\n"
            "time.sleep(0.5)\n"
            "os._exit(0)\n") % ROOT
    p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    pid = int(p.stdout.split()[-1])
    assert _wait_gone(pid), "helper process outlived its parent"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.1f}s)")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
