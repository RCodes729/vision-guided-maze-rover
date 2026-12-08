"""The laptop-side AI ("brain"). Runs locally and decides how the rover moves.

Three modes
  plan     The overhead camera sees the whole maze. The chosen search
           algorithm plans a route; the camera keeps watching and the plan is
           repaired when obstacles appear.
  explore  The maze is UNKNOWN. The camera is used only to locate the rover
           (like GPS). The rover maps walls with its ultrasonic sensors and the
           chosen algorithm replans every time it discovers something.
           (Unknown cells are assumed free - the "freespace assumption".)
           D* Lite shines here because it repairs its previous search.
  qlearn   A Q-learning agent learns the maze by trial and error (in a fast
           grid twin of what the camera sees), then the rover drives the
           learned policy. If the route gets blocked it keeps learning from
           where it is.

Every loop (CAM_FPS): camera frame -> vision -> (re)plan if needed ->
UDP vector command {camera pose, target waypoint, path} -> rover firmware.
"""
import json
import math
import socket
import threading
import time

import cv2
import numpy as np

from ai import search
from ai.aria import AriaPlanner
from ai.dstar_lite import DStarLite
from ai.qlearning import QLearner
from ai.qtrain import QTrainer
from ai.risk import RiskModel
from ai.vision import Vision
from sim import config as C
from sim.world import cell_center, cell_of

ADVANCE_R = 0.12
AXIS_VEC = ((-1, 0), (0, 1), (1, 0), (0, -1))     # N E S W


class Brain(threading.Thread):
    def __init__(self, world):
        super().__init__(daemon=True)
        self.world = world                     # used ONLY for camera frames + arena size/mission
        self.vision = Vision(C.ARUCO_ID, C.ROVER_RADIUS)
        self.lock = threading.RLock()
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        C.bind_udp(self.rx, C.PORT_TELEM)
        self.rx.setblocking(False)
        self.cmd_addr = (C.HOST, C.PORT_CMD)
        self.alive = True
        self.mode = "plan"
        self.algo = "astar"
        self.seq = 0
        self.epoch = 0
        self.telem = {}
        self.history = []                       # finished runs (for the comparison table)
        self.debug_jpeg = None
        self.perc_ms = 0.0
        self.compare = None
        self.compare_version = 0
        self.compare_results = {}
        self.trainer = QTrainer()               # Q-learning runs in a helper process
        self.q_job = 0
        self.q_runs = 0
        self.new_arena()

    # ================================================================ setup
    def new_arena(self):
        with self.lock:
            a = self.world.arena
            self.G = a.grid.shape[0]
            self.start_cell, self.goal = a.start, a.goal
            self.map_grid = None
            self.map_cost = None
            self.pose = None
            self.compare = None
            self.compare_results = {}
            self.compare_version += 1
            old = getattr(self, "risk", None)
            self.risk = RiskModel(self.G)              # experience does not carry over to a different arena
            if old is not None:
                self.risk.weight, self.risk.learn = old.weight, old.learn
            self.path_safety = None
            self.reset_run()

    def reset_run(self):
        with self.lock:
            self.running = False
            self.status = "ready - press Start"
            self.path = []
            self.target_idx = 1
            self.plan_version = getattr(self, "plan_version", 0) + 1
            self.viz = None                     # last search (order, pruned) for the 3D view
            self.replans = 0
            self.reasons = {}
            self.total_expanded = 0
            self.total_plan_ms = 0.0
            self.hold_until = 0.0
            self.plan_msg = None
            self.plan_grid = None
            self.plan_risk_seen = np.zeros((self.G, self.G), np.float32)
            self.run_t0 = None
            self.run_odom0 = 0.0
            self.epoch += 1
            # explore mode belief
            self.score = np.zeros((self.G, self.G), np.int8)       # >0 wall, <0 free
            self.seen = np.zeros((self.G, self.G), bool)
            self.score[0, :] = self.score[-1, :] = self.score[:, 0] = self.score[:, -1] = 6
            self.seen[0, :] = self.seen[-1, :] = self.seen[:, 0] = self.seen[:, -1] = True
            self.belief_version = getattr(self, "belief_version", 0) + 1
            self.dstar = None
            self.aria = None
            self.alert_cells = []
            # Q-learning (a job still running for the old maze must not deliver its table)
            self.trainer.cancel()
            self.q_job = -1
            self.q = None
            self.q_training = False
            self.q_progress = {}
            self.q_version = getattr(self, "q_version", 0) + 1

    # ================================================================ commands from the UI
    def set_mode(self, mode):
        with self.lock:
            self.mode = mode
            self.reset_run()
            if mode == "qlearn":
                self.trainer.start()            # have the helper process ready before Start is pressed

    def close(self):
        self.alive = False
        self.trainer.close()

    def set_algo(self, algo):
        with self.lock:
            self.algo = algo
            if self.running and self.mode != "qlearn":
                self.dstar = None
                self.aria = None
                self._replan("algorithm changed")

    def set_risk(self, weight=None, learn=None):
        with self.lock:
            if weight is not None:
                self.risk.weight = max(0.0, min(3.0, float(weight)))
            if learn is not None:
                self.risk.learn = bool(learn)
            self.risk.version += 1
            if self.running and self.mode != "qlearn" and self.path and self.pose is not None:
                self._replan("risk settings changed")

    def forget_risk(self):
        with self.lock:
            self.risk.forget()
            self.plan_risk_seen[:] = 0

    def start_run(self):
        with self.lock:
            if self.running:
                return
            self.running = True
            self.status = "starting"
            self.run_t0 = self.world.sim_t
            self.run_odom0 = self.world.odom
            self.path = []
            self.plan_grid = None
            self.dstar = None
            self.aria = None

    def pause(self):
        with self.lock:
            self.running = False
            self.status = "paused"

    # ================================================================ planning core
    def _base_grid(self):
        if self.mode == "explore":
            return (self.score > 0).astype(np.uint8), np.ones((self.G, self.G), np.float32)
        return self.map_grid.copy(), self.map_cost

    def _planning_grid(self):
        """(grid, cost) the planner really uses: terrain cost + risk penalty."""
        grid, base = self._base_grid()
        return grid, self.risk.effective_cost(grid, base)

    def _replan(self, reason):
        """(Re)plan from the rover's current cell with the selected algorithm."""
        if self.pose is None:
            return
        rc = cell_of(self.pose[0], self.pose[1])
        grid, cost = self._planning_grid()
        grid[rc] = 0
        t0 = time.perf_counter()
        if self.algo == "dstar":
            if (self.dstar is None or self.dstar.grid.shape != grid.shape
                    or not np.array_equal(self.dstar.cost, cost)):      # risk changed the costs -> rebuild
                self.dstar = DStarLite(grid, cost, rc, self.goal)
                before = 0
            else:
                before = self.dstar.expanded
                self.dstar.move_start(rc)
                changes = [((int(r), int(c)), int(grid[r, c])) for r, c in zip(*np.nonzero(grid != self.dstar.grid))]
                self.dstar.update_cells(changes)
            self.dstar.compute()
            p = self.dstar.path()
            res = search.SearchResult("D* Lite", status="found" if p else "failed", path=p,
                                      expanded=self.dstar.expanded - before,
                                      max_frontier=self.dstar.max_queue,
                                      order=[(r, c, 1) for r, c in self.dstar.order])
            if p:
                res.path_cost = search.path_cost(cost, p)
            res.time_ms = (time.perf_counter() - t0) * 1e3
            res.note = "incremental repair" if before else "initial search"
        elif self.algo == "aria":
            # persistent hybrid planner: diffs grid / cost / start itself, so learned-risk
            # cost changes are repaired instead of rebuilt
            if self.aria is None or self.aria.goal != tuple(self.goal):
                self.aria = AriaPlanner(self.goal)
            res = self.aria.plan(grid, cost, rc)
        else:
            res = search.run(self.algo, grid, cost, rc, self.goal)
        self.plan_msg = None
        self.total_expanded += res.expanded
        self.total_plan_ms += res.time_ms
        self.replans += 1
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        self.plan_grid = grid
        self.plan_risk_seen = self.risk.learned.copy()
        self.path = res.path
        self.path_safety = self.risk.path_safety(grid, self._base_grid()[1], res.path) if res.path else None
        self.target_idx = 1
        self.plan_version += 1
        self.viz = {"algo": self.algo, "name": search.ALGORITHMS[self.algo][2], "reason": reason,
                    "order": res.order[:6000], "pruned": [list(p) for p in res.pruned],
                    "summary": res.summary(), "from": list(rc)}
        if res.status in ("stuck", "limit") and res.path:
            self.plan_msg = f"{res.name}: {res.note or res.status} - driving to where it got stuck"
        elif not res.found:
            if self.mode == "explore" and not getattr(self, "_forgetting", False):
                # the map says "no way through" - maybe a wall was mis-seen.
                # forget walls seen only once and try again
                weak = (self.score > 0) & (self.score <= 2)
                weak[0, :] = weak[-1, :] = weak[:, 0] = weak[:, -1] = False
                if weak.any():
                    self.score[weak] = 0
                    self.belief_version += 1
                    self._forgetting = True
                    try:
                        self._replan("re-check uncertain walls")
                    finally:
                        self._forgetting = False
                    return
            self.status = f"{res.name}: no path found ({res.note or res.status})"
            self.path = []

    def _need_replan(self, rc, alert):
        if not self.path:
            return "initial" if self.replans == 0 else None
        if alert:
            return "ultrasonic alert"
        if self.risk.learn:
            ahead = self.path[self.target_idx:]
            if any(self.risk.learned[p] > self.plan_risk_seen[p] + 0.15 for p in ahead):
                return "learned risk"           # the rover found a hazard on its route
        grid, _ = self._base_grid()
        grid[rc] = 0
        if self.plan_grid is not None and (grid != self.plan_grid).any():
            changed = set(zip(*np.nonzero(grid != self.plan_grid)))
            if any(p in changed for p in self.path[self.target_idx - 1:]):
                return "path blocked"
            if (grid < self.plan_grid).any() and self.mode == "plan":
                return "map opened"
            self.plan_grid = grid
        if rc not in self.path:
            return "off path"
        return None

    # ================================================================ explore mode: mapping
    def _integrate_scan(self, m):
        r, c = m["cell"]
        axis = m["axis"]
        changed = False
        for key, off in (("f", 0), ("r", 1), ("l", 3)):
            d = m[key]
            dr, dc = AXIS_VEC[(axis + off) % 4]
            if d >= C.SONAR_MAX - 0.05:
                n_free, wall = int(C.SONAR_MAX - 0.5), False
            else:
                n = int(round(d - 0.5))
                if n >= 0 and abs(d - (n + 0.5)) < 0.15:
                    n_free, wall = n, True            # echo from a cell boundary: a real wall
                else:                                 # oblique / clipped echo: trust only the free part
                    n_free, wall = max(0, int(math.floor(d - 0.5))), False
            for k in range(1, n_free + 1):
                rr, cc = r + dr * k, c + dc * k
                if not (0 <= rr < self.G and 0 <= cc < self.G):
                    break
                old = self.score[rr, cc] > 0
                self.score[rr, cc] = max(-4, self.score[rr, cc] - 1)
                self.seen[rr, cc] = True
                changed |= old != (self.score[rr, cc] > 0)
            if wall:
                rr, cc = r + dr * (n_free + 1), c + dc * (n_free + 1)
                if 0 <= rr < self.G and 0 <= cc < self.G:
                    old = self.score[rr, cc] > 0
                    self.score[rr, cc] = min(6, self.score[rr, cc] + 2)
                    self.seen[rr, cc] = True
                    changed |= old != (self.score[rr, cc] > 0)
        self.seen[r, c] = True
        self.score[r, c] = min(self.score[r, c], -1)
        self.belief_version += 1

    # ================================================================ path following
    def _command(self):
        x, y, th = self.pose
        p = self.path
        if len(p) < 2:
            return None
        rc = cell_of(x, y)
        if rc in p:
            i = p.index(rc)
            if i > self.target_idx:
                self.target_idx = min(i + 1, len(p) - 1)
        tx, ty = cell_center(p[self.target_idx])
        if math.hypot(tx - x, ty - y) < ADVANCE_R and self.target_idx < len(p) - 1:
            self.target_idx += 1
            tx, ty = cell_center(p[self.target_idx])
        j = self.target_idx
        if j + 1 < len(p):
            d = (p[j][0] - p[j - 1][0], p[j][1] - p[j - 1][1])
            while j + 1 < len(p) and (p[j + 1][0] - p[j][0], p[j + 1][1] - p[j][1]) == d:
                j += 1
        ex, ey = cell_center(p[j])
        return {"target": [tx, ty], "dist_end": math.hypot(ex - x, ey - y),
                "final": self.target_idx == len(p) - 1}

    def _send(self, cmd):
        self.seq += 1
        msg = {"type": "cmd", "seq": self.seq, "epoch": self.epoch, "t_sent": time.time(),
               "pose": [round(v, 4) for v in self.pose] if self.pose else None,
               "pose_t": getattr(self, "frame_t", None),
               "path_ver": self.plan_version, "path": [list(c) for c in self.path]}
        msg.update(cmd)
        try:
            self.tx.sendto(json.dumps(msg).encode(), self.cmd_addr)
        except OSError:
            pass

    # ================================================================ Q-learning
    def train_q(self, episodes=1500, from_cell=None, keep=False):
        if self.map_grid is None or self.q_training:
            return
        grid, cost = self._planning_grid()
        start = from_cell or (cell_of(self.pose[0], self.pose[1]) if self.pose else self.start_cell)
        grid[start] = 0
        old = self.q if keep else None
        self.q_runs += 1
        seed = self.epoch * 1000 + self.q_runs
        q = QLearner(grid, cost, start, self.goal, seed=seed)       # holds the result in this process
        spec = {"grid": grid, "cost": cost, "start": start, "goal": self.goal, "seed": seed, "episodes": episodes}
        base = 0
        if old is not None and old.Q.shape == q.Q.shape:            # keep what was learned
            q.Q[:] = old.Q
            q.history = list(old.history)
            q.episode = base = old.episode
            spec.update(Q0=old.Q.copy(), episode0=old.episode, eps_start=0.4, eps_end=0.03)
        planned = episodes + base

        def on_msg(job, msg):
            with self.lock:
                if job != self.q_job:                               # reset / new maze / newer job
                    return
                if "error" in msg:
                    self.q_training = False
                    self.status = "Q-learning failed: " + msg["error"]
                    self.q_version += 1
                    return
                q.Q[:] = msg["Q"]
                q.episode, q.epsilon = msg["episode"], msg["epsilon"]
                q.history.extend(msg["hist"])
                h = q.history
                self.q = q
                self.q_progress = {"episode": q.episode, "planned": max(planned, q.episode),
                                   "epsilon": round(q.epsilon, 3), "phase": msg["phase"],
                                   "curve": [[i + 1, s, rw] for i, (s, rw, _) in enumerate(h)][::max(1, len(h) // 300)],
                                   "converged": msg["converged"], "train_s": msg["train_s"],
                                   "policy_len": msg["policy_len"], "policy_cost": msg["policy_cost"],
                                   "optimal_cost": msg["optimal_cost"], "optimality": msg["optimality"]}
                if msg["done"]:
                    self.q_training = False
                self.q_version += 1

        with self.lock:
            self.q_training = True
            self.q_job = self.trainer.submit(spec, on_msg)

    # ================================================================ comparison (known map)
    def run_compare(self):
        if self.map_grid is None:
            return
        grid = self.map_grid.copy()
        rc = self.start_cell
        grid[rc] = 0
        results, opt = search.compare_all(grid, self.risk.effective_cost(grid, self.map_cost), rc, self.goal)
        table = []
        for key, r in results.items():
            row = r.summary(opt)
            row["safety"] = self.risk.path_safety(grid, self.map_cost, r.path) if r.found else None
            row["key"] = key
            row["group"] = search.ALGORITHMS[key][1]
            table.append(row)
        with self.lock:
            self.compare_results = {k: {"algo": k, "name": search.ALGORITHMS[k][2], "reason": "comparison",
                                        "order": r.order[:6000], "pruned": [list(p) for p in r.pruned],
                                        "path": [list(p) for p in r.path], "summary": table[i], "from": list(rc)}
                                    for i, (k, r) in enumerate(results.items())}
            self.compare = {"optimal_cost": opt, "table": table, "kind": self.world.arena.kind}
            self.compare_version += 1

    # ================================================================ main loop
    def _drain(self):
        alerts, scans = [], []
        while True:
            try:
                data, _ = self.rx.recvfrom(65535)
            except (BlockingIOError, InterruptedError):
                break
            except (ConnectionResetError, OSError):
                break
            try:
                m = json.loads(data.decode())
            except ValueError:
                continue
            t = m.get("type")
            if t == "telem":
                self.telem = m
            elif t == "alert":
                alerts.append(m)
            elif t == "scan":
                scans.append(m)
        return alerts, scans

    def run(self):
        period = 1.0 / C.CAM_FPS
        n = 0
        while self.alive:
            t_loop = time.time()
            try:
                self.tick(n)
            except Exception as e:                    # keep the demo alive, report the problem
                import traceback
                traceback.print_exc()
                self.status = f"brain error: {e}"
            n += 1
            time.sleep(max(0.0, period - (time.time() - t_loop)))

    def tick(self, n):
        alerts, scans = self._drain()
        frame, self.frame_t = self.world.camera_frame()
        k = self.world.cam_cell
        tp = time.perf_counter()
        pose = self.vision.locate(frame, k)
        with self.lock:
            if pose is not None:
                self.pose = pose
            grid, cost, _ = self.vision.classify(frame, self.G, k, pose)
            if pose is not None or self.map_grid is None:
                self.map_grid, self.map_cost = grid, cost
            self.perc_ms = 0.9 * self.perc_ms + 0.1 * (time.perf_counter() - tp) * 1e3
            if n % 3 == 0:
                view = self.vision.debug_view(frame, pose, k, self.path)
                ok, buf = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    self.debug_jpeg = buf.tobytes()

            if pose is not None and self.telem and self.map_grid is not None:
                moving = self.running and bool(self.path) and time.time() >= self.hold_until
                self.risk.observe(self.frame_t, pose, self.telem, lambda c: float(self.map_cost[c]),
                                  self.map_grid, moving)
            if n % 6 == 0 and self.path and self.map_grid is not None:
                self.path_safety = self.risk.path_safety(self._base_grid()[0], self._base_grid()[1], self.path)
            for s in scans:
                if self.mode == "explore":
                    self._integrate_scan(s)
            alert = bool(alerts) and self.running
            for a in alerts:
                if self.mode == "explore":
                    rr, cc = a["ahead"]
                    if 0 <= rr < self.G and 0 <= cc < self.G:
                        self.score[rr, cc] = min(6, self.score[rr, cc] + 2)
                        self.seen[rr, cc] = True
                        self.belief_version += 1

            if not self.running or pose is None:
                if self.running and pose is None:
                    self.status = "rover not visible to camera - holding"
                self._send({"stop": True})
                return

            rc = cell_of(pose[0], pose[1])
            gx, gy = cell_center(self.goal)
            if math.hypot(pose[0] - gx, pose[1] - gy) < 0.25:
                self._finish("goal reached")
                return

            if self.mode == "qlearn":
                self._tick_q(rc, alert)
            else:
                reason = self._need_replan(rc, alert)
                if reason:
                    self._replan(reason)
                    if reason == "initial":
                        self.hold_until = time.time() + 1.6     # let the 3D view animate the search
                if self.path:
                    self.status = self.plan_msg or "driving"

            if time.time() < self.hold_until or not self.path:
                self._send({"stop": True})
                if not self.path and self.replans and self.mode != "qlearn" and not self.q_training:
                    self._finish(self.status if "no path" in self.status else "no path")
                return
            cmd = self._command()
            if cmd is None:
                # end of a partial path (local search got stuck)
                self._send({"stop": True})
                if self.path and self.path[-1] != self.goal:
                    self._finish("stuck (local minimum)")
                return
            if cmd["final"] and self.path[-1] != self.goal:
                tx, ty = cmd["target"]
                if math.hypot(tx - pose[0], ty - pose[1]) < 0.2:
                    self._send({"stop": True})
                    self._finish("stuck (local minimum)")
                    return
            cmd["stop"] = False
            self._send(cmd)

    def _tick_q(self, rc, alert):
        if self.q is None or (self.q_training and not self.path):
            if not self.q_training:
                self.train_q()
            self.status = "Q-learning: training..."
            self.path = []
            return
        if not self.path:
            path, ok = self.q.greedy_path()
            if not ok:
                if not self.q_training:
                    self.status = "Q policy not converged - training more"
                    self.train_q(800, from_cell=self.q.start, keep=True)
                return
            self.path = path
            self.target_idx = 1
            self.plan_version += 1
            self.replans += 1
            self.plan_grid = self.map_grid.copy()
            self.status = "driving learned policy"
            return
        # blocked by a new obstacle -> keep learning from the current cell
        blocked = any(self.map_grid[p] for p in self.path[self.target_idx - 1:])
        if (blocked or alert) and not self.q_training:
            self.reasons["path blocked"] = self.reasons.get("path blocked", 0) + 1
            self.status = "route blocked - Q-agent re-learning from here"
            self.path = []
            self.train_q(600, from_cell=rc, keep=True)

    def _finish(self, result):
        self.running = False
        self.status = result
        self._send({"stop": True})
        sim_t = self.world.sim_t - (self.run_t0 or 0)
        a = self.world.arena
        self.history.append({
            "mode": self.mode, "maze": a.kind, "size": int(a.grid.shape[0]), "seed": a.seed,
            "algo": "Q-learning" if self.mode == "qlearn" else search.ALGORITHMS[self.algo][2],
            "result": result, "time_s": round(sim_t, 1),
            "distance_m": round((self.world.odom - self.run_odom0) * C.CELL_CM / 100, 2),
            "replans": self.replans, "expanded_total": self.total_expanded,
            "plan_ms_total": round(self.total_plan_ms, 2),
            "q_episodes": self.q.episode if self.q else None,
            "obstacles": len(self.world.obstacles), "bumps": self.world.bumps,
            "scrapes": self.world.scrapes, "slick_s": round(self.world.slick_time, 2),
            "risk_w": self.risk.weight, "learn": self.risk.learn,
        })
        self.history = self.history[-40:]

    # ================================================================ state for the UI
    def state(self):
        with self.lock:
            t = self.telem
            return {
                "mode": self.mode, "algo": self.algo, "running": self.running, "status": self.status,
                "pose": [round(v, 3) for v in self.pose] if self.pose else None,
                "target_idx": self.target_idx,
                "metrics": {
                    "perception_ms": round(self.perc_ms, 2), "replans": self.replans, "reasons": self.reasons,
                    "expanded_total": self.total_expanded, "plan_ms_total": round(self.total_plan_ms, 2),
                    "cmd_latency_ms": t.get("cmd_latency_ms"), "replan_latency_ms": t.get("replan_latency_ms", []),
                    "sonar_cm": t.get("sonar_cm"), "speed_cms": t.get("speed_cms"), "alert": t.get("alert"),
                    "run_time_s": round(self.world.sim_t - self.run_t0, 1) if (self.run_t0 is not None and self.running) else None,
                },
                "risk": {"weight": self.risk.weight, "learn": self.risk.learn,
                         "slip_est": round(self.risk.slip_est, 2),
                         "learned_cells": int((self.risk.learned > 0.25).sum()),
                         "path_safety": self.path_safety},
                "versions": {"risk": f"{self.risk.version}-{self.belief_version}-{self.world.map_version}",
                             "plan": self.plan_version, "belief": self.belief_version, "q": self.q_version,
                             "compare": self.compare_version, "history": len(self.history)},
            }

    def plan_payload(self):
        with self.lock:
            return {"version": self.plan_version, "path": [list(p) for p in self.path], "viz": self.viz}

    def belief_payload(self):
        with self.lock:
            if self.mode != "explore":
                return {"version": self.belief_version, "active": False}
            walls = [[int(r), int(c)] for r, c in zip(*np.nonzero(self.score > 0))]
            seen = [[int(r), int(c)] for r, c in zip(*np.nonzero(self.seen))]
            return {"version": self.belief_version, "active": True, "walls": walls, "seen": seen}

    def risk_payload(self):
        with self.lock:
            if self.map_grid is None:
                return {"version": "", "rows": self.G, "risk": [], "learned": []}
            grid, base = self._base_grid()
            comb = self.risk.combined(grid, base)
            return {"version": f"{self.risk.version}-{self.belief_version}-{self.world.map_version}",
                    "rows": self.G, "risk": np.round(comb, 2).tolist(),
                    "learned": np.round(self.risk.learned, 2).tolist()}

    def q_payload(self):
        with self.lock:
            return {"version": self.q_version, "training": self.q_training, "progress": self.q_progress,
                    "policy": self.q.policy_view() if self.q is not None else []}
