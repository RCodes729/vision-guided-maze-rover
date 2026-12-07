"""Risk-aware planning + risk learned from the rover's own experience.

Two sources of risk are combined into one number per cell, 0 (safe) .. 1 (bad):

  STATIC risk   known in advance from the map: narrow corridors / cells hugging
                walls and boxes (scrape risk) and soft terrain (sand, mud).
  LEARNED risk  discovered while driving ("experience-learned risk map"):
                  * SLIP: wheel encoders say the rover moves at speed v_enc,
                    the overhead camera says it really moves at v_cam.
                    slip = 1 - v_cam / v_enc.  Slip that the terrain class does
                    not explain (the camera sees plain floor!) is a hidden
                    hazard such as oil or loose gravel.
                  * CONTACT: the IMU shock counter ticks -> a scrape at this cell.
                The evidence is also spread to the 4 neighbours, because hazards
                are spatially correlated (a puddle is rarely one tile).

The planner turns risk into extra cost:

    cost'(cell) = cost(cell) + w_static * 10 * static + w_learn * 12 * learned

so every cost-aware algorithm (UCS, A*, Weighted A*, A*+AC-3, D* Lite, the
Q-learner) becomes risk-aware without any change.  BFS / DFS / Greedy ignore
costs, so they stay blind - which is itself a nice thing to show.
The heuristic stays admissible because cost' >= cost >= min cost.

Idea in the literature: Mars rovers predict slip from terrain and compare
visual odometry with wheel odometry to detect it (Spirit was lost in hidden
soft sand).  Here the same loop closes on a laptop AI + overhead camera.
"""
from collections import deque

import numpy as np

STATIC_GAIN = 10.0
LEARN_GAIN = 12.0
EXPECTED_SLIP = {1.0: 0.0, 2.0: 0.35, 5.0: 0.65}     # terrain model: what slip each known terrain explains
WINDOW_MIN, WINDOW_MAX = 0.30, 0.55                   # sim-seconds over which encoder and camera distance are compared


def static_risk(grid, cost):
    """Tightness of the cell (walls around it) + terrain softness. Wall cells get 0."""
    g = np.asarray(grid, np.float32)
    p = np.pad(g, 1, constant_values=1)
    n4 = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    nd = p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:]
    tight = np.clip((2.0 * n4 + nd) / 12.0, 0, 1)
    terr = np.where(cost >= 5, 0.7, np.where(cost >= 2, 0.35, 0.0))
    r = 1 - (1 - 0.7 * tight) * (1 - terr)
    r[g > 0] = 0
    return r.astype(np.float32)


class RiskModel:
    def __init__(self, G):
        self.G = G
        self.weight = 0.0            # "safety weight" slider: static risk -> cost
        self.learn = True            # use learned risk in planning
        self.learned = np.zeros((G, G), np.float32)
        self.version = 0
        self.slip_est = 0.0          # last measured slip (for the UI)
        self._poses = deque()        # (sim_t, x, y, theta, cell) from the camera
        self._tel = deque()          # (sim_t, encoder odometer) from the rover
        self._contacts = None
        self._last_contact = -1e9

    def forget(self):
        self.learned[:] = 0
        self._poses.clear()
        self._tel.clear()
        self._contacts = None
        self.slip_est = 0.0
        self.version += 1

    # ------------------------------------------------------------ planning
    def combined(self, grid, cost):
        s = static_risk(grid, cost)
        if self.learn:
            return 1 - (1 - s) * (1 - self.learned)
        return s

    def effective_cost(self, grid, cost):
        c = cost.astype(np.float32)
        if self.weight > 0:
            c = c + self.weight * STATIC_GAIN * static_risk(grid, cost)
        if self.learn and self.learned.any():
            c = c + LEARN_GAIN * self.learned
        return c

    def path_safety(self, grid, cost, path):
        """Safety score of a path in %: 100 = never near a wall / soft ground / known hazard."""
        if len(path) < 2:
            return 100.0
        r = self.combined(grid, cost)
        v = [r[p] for p in path[1:]]
        return round(100.0 * (1.0 - float(np.mean(v))), 1)

    # ------------------------------------------------------------ learning
    def _bump(self, rc, e, grid, spread=0.45):
        r, c = rc
        changed = False
        if e > self.learned[r, c] + 0.02:
            self.learned[r, c] = min(1.0, e)
            changed = True
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < self.G and 0 <= cc < self.G and not grid[rr, cc] and spread * e > self.learned[rr, cc] + 0.02:
                self.learned[rr, cc] = spread * e
                changed = True
        if changed:
            self.version += 1
        return changed

    def observe(self, frame_t, pose, telem, terrain_of, grid, moving):
        """Call once per camera frame.

        frame_t   simulation time at which the camera frame was taken
        pose      (x, y, theta) the camera measured
        telem     latest rover telemetry (wheel-encoder odometer, shock counter, sim time)
        terrain_of(cell) -> terrain cost the camera sees there
        grid      current wall map (learning is not spread into walls)
        Returns True when the learned map changed.
        """
        changed = False
        x, y, th = pose
        cell = (int(np.floor(y)), int(np.floor(x)))
        self._poses.append((frame_t, x, y, th, cell))
        while self._poses and frame_t - self._poses[0][0] > 2.5:
            self._poses.popleft()
        contacts = telem.get("contacts", 0)
        if self._contacts is None:
            self._contacts = contacts
        if contacts > self._contacts:
            self._contacts = contacts
            self._last_contact = telem.get("sim_t", frame_t)
            changed |= self._bump(cell, 0.5, grid, spread=0.4)
        tt, odo = telem.get("sim_t"), telem.get("enc_odo")
        if tt is None or odo is None:
            return changed
        if not self._tel or tt > self._tel[-1][0]:
            self._tel.append((tt, odo))
            while self._tel and tt - self._tel[0][0] > 2.5:
                self._tel.popleft()
        else:
            return changed                                  # no new telemetry sample -> nothing new to compare
        if not moving or len(self._tel) < 3 or len(self._poses) < 3:
            return changed
        tb, ob = self._tel[-1]
        a = [s for s in self._tel if WINDOW_MIN <= tb - s[0] <= WINDOW_MAX]
        if not a:
            return changed
        ta, oa = a[0]
        if ta < self._poses[0][0] or tb > self._poses[-1][0] or ta < self._last_contact + 0.3:
            return changed
        tm = (ta + tb) / 2
        om = float(np.interp(tm, [s[0] for s in self._tel], [s[1] for s in self._tel]))
        v1, v2 = (om - oa) / (tm - ta), (ob - om) / (tb - tm)
        enc = (ob - oa) / (tb - ta)
        if enc < 0.7 or abs(v1 - v2) > 0.25 * enc:           # slow, turning on the spot, speeding up / braking
            return changed
        P = np.array([[p[0], p[1], p[2], p[3]] for p in self._poses])
        px = lambda t, k: float(np.interp(t, P[:, 0], P[:, k]))
        dth = abs((px(tb, 3) - px(ta, 3) + np.pi) % (2 * np.pi) - np.pi)
        if dth > 0.4:                                          # curving: chord < path length
            return changed
        d_cam = float(np.hypot(px(tb, 1) - px(ta, 1), px(tb, 2) - px(ta, 2)))
        slip = float(np.clip(1.0 - (d_cam / (tb - ta)) / enc, 0.0, 1.0))
        self.slip_est = 0.7 * self.slip_est + 0.3 * slip
        inwin = [p[4] for p in self._poses if ta <= p[0] <= tb]
        mid = (int(np.floor(px(tm, 2))), int(np.floor(px(tm, 1))))
        same = sum(1 for c in inwin if c == mid) / max(1, len(inwin))
        surprise = slip - EXPECTED_SLIP.get(float(terrain_of(mid)), 0.0)
        if surprise > 0.2 and same >= 0.5:
            changed |= self._bump(mid, float(np.clip((surprise - 0.1) / 0.4, 0.0, 1.0)), grid)
        return changed
