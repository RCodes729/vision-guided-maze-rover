"""Q-learning training, run OFF the main interpreter.

Why: the brain, the simulation, the camera/vision code and the web server all
run as threads of one Python process and share one GIL. A pure-Python training
loop in yet another thread only gets a small share of the CPU there (it was
15-30x slower than the same training run alone). So the training runs in a
small helper process (`python -m ai.qtrain`), which talks to the brain over
pipes with pickled messages and streams its progress back once per chunk.

  run_training()   the one training routine (used by the helper process, by the
                   in-thread fallback and by the tests - so all give the same Q)
  QTrainer         owns the helper process: submit / cancel / close
"""
import atexit
import os
import pickle
import queue
import subprocess
import sys
import threading
import time

import numpy as np

from ai import search
from ai.qlearning import QLearner

CHUNK = 50          # episodes between progress messages
STABLE_N = 4        # greedy-path cost must stay the same for this many chunks
NEAR_OPT = 1.001    # "optimal enough": policy cost / UCS cost


def run_training(spec, emit, cancelled=lambda: False):
    """Train a Q-table and report after every chunk.

    spec keys: grid, cost, start, goal, seed, episodes, [Q0, history0, episode0,
    eps_start, eps_end, refine_max, chunk].  Phase 1 runs `episodes` episodes
    with the usual epsilon schedule.  Phase 2 keeps training at the final low
    epsilon (bounded by `refine_max`, default = `episodes`) until the greedy
    path cost has been the same for STABLE_N chunks and is within NEAR_OPT of the
    uniform-cost-search optimum. `emit(msg)` gets one dict per chunk."""
    grid, cost, start, goal = spec["grid"], spec["cost"], tuple(spec["start"]), tuple(spec["goal"])
    episodes = int(spec["episodes"])
    chunk = int(spec.get("chunk", CHUNK))
    eps_start, eps_end = spec.get("eps_start", 1.0), spec.get("eps_end", 0.02)
    refine_eps = spec.get("refine_eps", eps_end)
    refine_max = int(spec.get("refine_max", episodes))
    q = QLearner(grid, cost, start, goal, alpha=spec.get("alpha", 0.4), gamma=spec.get("gamma", 0.97),
                 seed=spec.get("seed", 0))
    if spec.get("Q0") is not None and spec["Q0"].shape == q.Q.shape:
        q.Q[:] = spec["Q0"]
        q.episode = int(spec.get("episode0", 0))
    ucs = search.ucs(grid, cost, start, goal)
    opt = float(ucs.path_cost) if ucs.found else None
    t0 = time.perf_counter()
    costs = []

    def report(phase, done, steps_before):
        path, ok = q.greedy_path()
        pc = float(search.path_cost(cost, path)) if ok else None
        ratio = round(pc / opt, 4) if (ok and opt) else None
        emit({"Q": q.Q.copy(), "episode": q.episode, "epsilon": q.epsilon,
              "hist": q.history[steps_before:], "converged": ok,
              "policy_len": len(path) - 1 if ok else None, "policy_cost": pc,
              "optimal_cost": opt, "optimality": ratio, "phase": phase,
              "train_s": round(time.perf_counter() - t0, 2), "done": done})
        return ok, pc, ratio

    done_eps = 0
    while done_eps < episodes and not cancelled():
        n = min(chunk, episodes - done_eps)
        h0 = len(q.history)
        q.train(n, eps_start=eps_start, eps_end=eps_end, phase_total=episodes, phase_done=done_eps)
        done_eps += n
        ok, pc, ratio = report("learning", False, h0)
        costs.append(pc if ok else None)
    refined = 0
    while not cancelled():
        recent = costs[-STABLE_N:]
        stable = len(recent) == STABLE_N and recent[0] is not None and all(c == recent[0] for c in recent)
        good = opt is None or (recent and recent[-1] is not None and recent[-1] <= opt * NEAR_OPT)
        if (stable and good) or refined >= refine_max:
            break
        h0 = len(q.history)
        q.train(chunk, eps_start=refine_eps, eps_end=refine_eps, phase_total=chunk)
        refined += chunk
        ok, pc, ratio = report("refining", False, h0)
        costs.append(pc if ok else None)
    if not cancelled():
        h0 = len(q.history)
        report("done", True, h0)


# ---------------------------------------------------------------- helper process
def _send(out, obj):
    pickle.dump(obj, out, protocol=pickle.HIGHEST_PROTOCOL)
    out.flush()


def _worker_main():
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr                 # a stray print must never corrupt the pipe
    jobs = queue.Queue()
    cancelled = [0]

    def reader():
        try:
            while True:
                m = pickle.load(inp)
                if m[0] == "job":
                    jobs.put(m[1])
                elif m[0] == "cancel":
                    cancelled[0] = max(cancelled[0], m[1])
                elif m[0] == "quit":
                    break
        except Exception:                   # EOF: the parent is gone -> exit, never linger
            pass
        os._exit(0)

    threading.Thread(target=reader, daemon=True).start()
    _send(out, ("ready", os.getpid()))
    while True:
        spec = jobs.get()
        jid = spec["job"]
        if jid <= cancelled[0]:
            continue
        try:
            run_training(spec, lambda msg, jid=jid: _send(out, (jid, msg)), lambda jid=jid: jid <= cancelled[0])
        except Exception as e:
            _send(out, (jid, {"error": repr(e)}))


class QTrainer:
    """Runs training jobs in a helper process (falls back to a thread if the
    process cannot be started). One job at a time matters to the caller: it
    ignores messages whose job id is not the current one."""

    def __init__(self):
        self.proc = None
        self.pid = None
        self.job = 0
        self.cancel_upto = 0
        self.lock = threading.RLock()
        self.callbacks = {}                 # job -> (spec, on_msg)
        self.closed = False
        self.use_process = True
        atexit.register(self.close)

    # -------------------------------------------------------------- process
    def start(self):
        """Start the helper process now (so the first job does not pay the start-up)."""
        with self.lock:
            if self.closed or not self.use_process or (self.proc and self.proc.poll() is None):
                return
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "ABOVE_NORMAL_PRIORITY_CLASS", 0)
            try:
                self.proc = subprocess.Popen([sys.executable, "-m", "ai.qtrain", "--worker"], cwd=root,
                                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=subprocess.DEVNULL, creationflags=flags)
            except OSError:
                self.proc, self.use_process = None, False
                return
            proc = self.proc
            threading.Thread(target=self._read, args=(proc,), daemon=True).start()

    def _read(self, proc):
        try:
            while True:
                m = pickle.load(proc.stdout)
                if m[0] == "ready":
                    self.pid = m[1]
                    continue
                jid, msg = m
                with self.lock:
                    entry = self.callbacks.get(jid)
                    if entry and (msg.get("done") or "error" in msg):
                        self.callbacks.pop(jid, None)
                if entry and jid > self.cancel_upto:
                    entry[1](jid, msg)
        except Exception:
            pass
        # the helper died (or was closed): rerun unfinished jobs in a thread
        with self.lock:
            if self.proc is proc:
                self.proc = None
            if self.closed:
                return
            pending = [(j, e) for j, e in self.callbacks.items() if j > self.cancel_upto]
        for jid, (spec, cb) in pending:
            self._run_thread(jid, spec, cb)

    def _run_thread(self, jid, spec, cb):
        def work():
            try:
                run_training(spec, lambda msg: cb(jid, msg), lambda: jid <= self.cancel_upto or self.closed)
            except Exception as e:
                cb(jid, {"error": repr(e)})
            with self.lock:
                self.callbacks.pop(jid, None)
        threading.Thread(target=work, daemon=True).start()

    # -------------------------------------------------------------- API
    def submit(self, spec, on_msg):
        """Queue a job; on_msg(job_id, msg) is called from a helper thread."""
        with self.lock:
            self.job += 1
            jid = self.job
            spec = dict(spec, job=jid)
            self.callbacks[jid] = (spec, on_msg)
            self.start()
            if self.proc is not None:
                try:
                    _send(self.proc.stdin, ("job", spec))
                    return jid
                except (OSError, ValueError):
                    pass
            self._run_thread(jid, spec, on_msg)
            return jid

    def cancel(self):
        """Abort every job submitted so far (no more callbacks for them)."""
        with self.lock:
            self.cancel_upto = self.job
            self.callbacks = {j: e for j, e in self.callbacks.items() if j > self.cancel_upto}
            if self.proc is not None:
                try:
                    _send(self.proc.stdin, ("cancel", self.cancel_upto))
                except (OSError, ValueError):
                    pass

    def close(self):
        with self.lock:
            self.closed = True
            proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            _send(proc.stdin, ("quit",))
        except Exception:
            pass
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(2)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
