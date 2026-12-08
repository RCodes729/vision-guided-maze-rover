"""ARIA*: Adaptive Risk-aware Incremental A*  (hybrid planner).

One planner that combines four existing ideas and keeps the path OPTIMAL for the
current grid + cost at every replan:

  1. MAZE ANALYSIS   dead-end ratio and openness of the free space (numpy, cheap).
  2. AC-3 PRUNING    CSP dead-end elimination (search.ac3_prune). Pruned cells are
                     treated as blocked. New walls propagate the pruning locally
                     (same AC-3 rule); an opened cell or a start inside a pruned
                     cell triggers a full AC-3 run and only the differences are
                     sent to the search as cell updates.
  3. INCREMENTAL     D* Lite with update_costs(): when the cost of entering a cell
     SEARCH          changes (learned risk!) only the affected neighbours are
                     repaired; the old code rebuilt the whole search.
  4. ADAPTIVE SWITCH maps where AC-3 prunes a lot (perfect mazes) -> forward A*
                     (goal-ward tie-break, from scratch, thin tree left); all
                     other maps -> pruned incremental D* Lite. Re-evaluated only
                     after the map changed a lot.

Correctness argument (tested in tests/test_aria.py):
  * AC-3 never removes a cell of a simple start->goal path (see search.ac3_prune).
    A pruning computed for start s stays sound for a new start s' as long as s'
    is not itself pruned (the first removed cell of any simple s'->goal path
    would be an interior cell with two useful path neighbours, a contradiction),
    and it stays sound when cells are blocked. Opened cells can invalidate it,
    so they force a full re-run.
  * D* Lite is exact for the heuristic in use; the heuristic Manhattan * h_min is
    admissible as long as every cost >= h_min. A cost below h_min forces a rebuild.
"""
import heapq
import time

import numpy as np

from ai import search
from ai.dstar_lite import DStarLite, INF, MOVES

# ---- switch threshold, picked from data (benchmark_aria.py E3, README):
# the share of free cells that AC-3 removes separates the two regimes cleanly:
# perfect mazes lose 21-77 % of their cells, every other maze type <= 15 %.
# With that much pruned, a from-scratch A* only walks the thin surviving tree and
# beats repairing; with little pruned, incremental repair does 2-5x less work.
# (Dead-end ratio and openness are exposed and reported, but did NOT predict the
# winner: open fields and perfect mazes have the same leaf-cell ratio.)
PRUNE_MIN = 0.18       # pruned share >= this -> forward A* mode, else incremental D* Lite
REEVAL_FRACTION = 0.10 # re-evaluate only after this fraction of the free cells changed


def analyze(grid):
    """(dead_end_ratio, openness) of the free space.
    dead end = free cell with exactly 1 free neighbour; open = >= 3 free neighbours."""
    free = (np.asarray(grid) == 0)
    n = int(free.sum())
    if n == 0:
        return 0.0, 0.0
    p = np.pad(free, 1, constant_values=False).astype(np.int8)
    nb = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    dead_end = int((free & (nb == 1)).sum())
    openc = int((free & (nb >= 3)).sum())
    return dead_end / n, openc / n


class AriaDStar(DStarLite):
    """D* Lite plus cost-change repair.

    NOTE on tie-breaking: forward A* prefers the larger g among equal f. The
    analogous change in D* Lite (prefer larger g among equal k1) is NOT safe:
    the second key k2 = min(g, rhs) must stay ascending so that an
    under-consistent state with k1 equal to the start's is expanded before the
    search stops; reversing it can leave stale low g values on the route. So the
    goal-ward tie-break is used in the A* mode only.
    """

    def update_costs(self, changes):
        """changes: iterable of ((r, c), new_cost) where cost = cost of ENTERING
        the cell. Changing cost[b] changes rhs of the neighbours of b only.
        Returns False (and changes nothing) if a new cost is below the h_min
        the heuristic uses; the caller must then rebuild."""
        changes = [(cell, float(v)) for cell, v in changes if float(self.cost[cell]) != float(v)]
        if any(v < self.h_min for _, v in changes):
            return False
        for cell, v in changes:
            self.cost[cell] = v
        for cell, _ in changes:
            for p in self._nbrs(cell):
                self._update_vertex(p)
        return True


class AriaPlanner:
    def __init__(self, goal, mode=None):
        """mode: None = adaptive, or force "astar" / "dstar" (used by benchmarks)."""
        self.goal = (int(goal[0]), int(goal[1]))
        self.forced_mode = mode
        self.raw = None            # last grid seen (1 = blocked)
        self.cost = None           # last cost seen
        self.start = None
        self.dead = None           # AC-3 pruned cells (free but useless)
        self.dstar = None
        self.mode = mode or "astar"
        self.dead_end_ratio = 0.0
        self.openness = 0.0
        self.pruned_ratio = 0.0
        self._since_eval = 0
        self._cached = None        # last A* route, valid for the grid/cost in _cached_raw/_cached_cost
        self._cached_raw = self._cached_cost = None
        self.stats = {"plans": 0, "full_ac3": 0, "local_ac3": 0, "rebuilds": 0,
                      "mode_switches": 0, "expanded": 0}

    # ------------------------------------------------------------ pruning
    def _need(self, cell):
        return 1 if cell == self.start or cell == self.goal else 2

    def _full_prune(self):
        useful, _ = search.ac3_prune(self.raw, self.start, self.goal)
        mask = np.zeros(self.raw.shape, bool)
        if useful:
            rr, cc = zip(*useful)
            mask[list(rr), list(cc)] = True
        self.dead = (self.raw == 0) & ~mask
        self.stats["full_ac3"] += 1

    def _live_nbrs(self, cell):
        r, c = cell
        H, W = self.raw.shape
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and not self.raw[nr, nc] and not self.dead[nr, nc]:
                yield (nr, nc)

    def _propagate(self, seeds):
        """AC-3 revise loop started from `seeds` (cells whose support may have dropped)."""
        queue = list(seeds)
        queued = set(queue)
        while queue:
            cell = queue.pop()
            queued.discard(cell)
            if self.raw[cell] or self.dead[cell]:
                continue
            if sum(1 for _ in self._live_nbrs(cell)) < self._need(cell):
                self.dead[cell] = True
                for nb in self._live_nbrs(cell):
                    if nb not in queued:
                        queue.append(nb)
                        queued.add(nb)
        self.stats["local_ac3"] += 1

    def _raw_nbrs(self, cell):
        r, c = cell
        H, W = self.raw.shape
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W:
                yield (nr, nc)

    # ------------------------------------------------------------ switch
    def _evaluate(self):
        self.dead_end_ratio, self.openness = analyze(self.raw)
        n_free = int((self.raw == 0).sum())
        self.pruned_ratio = float(self.dead.sum()) / n_free if n_free else 0.0
        self._since_eval = 0
        if self.forced_mode:
            new = self.forced_mode
        else:
            new = "astar" if self.pruned_ratio >= PRUNE_MIN else "dstar"
        if new != self.mode:
            self.mode = new
            self.stats["mode_switches"] += 1
        self.dstar = None if self.mode == "astar" else self.dstar
        self._cached = None

    # ------------------------------------------------------------ main entry
    def plan(self, grid, cost, start):
        """Plan from `start` on (grid, cost); diffs against the previous call."""
        t0 = time.perf_counter()
        start = (int(start[0]), int(start[1]))
        grid = np.asarray(grid)
        res = search.SearchResult("ARIA*")
        self.stats["plans"] += 1
        if grid[start] or grid[self.goal]:
            self.raw, self.cost = grid.astype(np.uint8), np.array(cost, copy=True)
            self.start, self.dead, self.dstar, self._cached = start, None, None, None
            res.note = "ARIA*: start or goal blocked"
            res.time_ms = (time.perf_counter() - t0) * 1e3
            return res

        fresh = (self.raw is None or self.dead is None or self.raw.shape != grid.shape)
        changed_cost = False
        if fresh:
            self.raw = grid.astype(np.uint8)
            self.cost = np.array(cost, copy=True)
            self.dstar = self._cached = None           # state of another grid size is useless
            old_start, self.start = None, start
            self._full_prune()
            self._evaluate()
            changed = 0
        else:
            diff = grid != self.raw
            changed = int(diff.sum())
            newly_blocked = diff & (grid != 0)
            opened = diff & (grid == 0)
            cost_diff = cost != self.cost
            changed_cost = bool(cost_diff.any())
            old_start = self.start
            self.raw = grid.astype(np.uint8)
            self.start = start
            self._since_eval += changed
            if opened.any() or self.dead[start]:
                self._full_prune()
            elif changed or old_start != start:
                self.dead[newly_blocked] = False
                seeds = set()
                for cell in zip(*np.nonzero(newly_blocked)):
                    for nb in self._raw_nbrs((int(cell[0]), int(cell[1]))):
                        seeds.add(nb)
                if old_start is not None and old_start != start:
                    seeds.add(old_start)
                self._propagate(seeds)
            if self._since_eval >= max(4, REEVAL_FRACTION * int((self.raw == 0).sum())):
                self._evaluate()
        eff = self.raw.copy()
        eff[self.dead] = 1
        eff[start] = self.raw[start]
        eff[self.goal] = self.raw[self.goal]
        res.pruned = [(int(r), int(c)) for r, c in zip(*np.nonzero(self.dead))]
        info = (f"pruned {self.pruned_ratio * 100:.0f}%, dead ends {self.dead_end_ratio * 100:.0f}%, "
                f"open {self.openness * 100:.0f}%")

        if start == self.goal:
            res.path, res.status = [start], "found"
            res.note = "ARIA*: already at the goal"
            self._cached = None
            self.cost = np.array(cost, copy=True)
            return self._done(res, t0, cost)
        if self.dead[start] or self.dead[self.goal]:
            self._cached = None
            self.cost = np.array(cost, copy=True)
            res.note = f"ARIA*: AC-3 + {'D* Lite' if self.mode == 'dstar' else 'A*'} - unreachable (proved by AC-3)"
            return self._done(res, t0, cost)

        if self.mode == "dstar":
            res = self._plan_dstar(res, eff, cost, start, info)
        else:
            res = self._plan_astar(res, eff, cost, start, info)
        self.cost = np.array(cost, copy=True)
        return self._done(res, t0, cost)

    def _done(self, res, t0, cost):
        if res.path:
            res.path_cost = search.path_cost(cost, res.path)
        self.stats["expanded"] += res.expanded
        res.time_ms = (time.perf_counter() - t0) * 1e3
        return res

    # ------------------------------------------------------------ D* Lite mode
    def _plan_dstar(self, res, eff, cost, start, info):
        what = "initial search"
        d = self.dstar
        if d is not None and float(cost.min()) < d.h_min:
            d = None                                   # heuristic would be inadmissible
            self.stats["rebuilds"] += 1
            what = "rebuild (cost below h_min)"
        if d is None:
            d = self.dstar = AriaDStar(eff, np.array(cost, dtype=float), start, self.goal)
            before = 0
        else:
            before = d.expanded
            d.move_start(start)
            idx = np.nonzero(cost != d.cost)
            cost_changes = [((int(r), int(c)), float(cost[r, c])) for r, c in zip(*idx)]
            ok = d.update_costs(cost_changes)
            assert ok, "h_min check above guarantees update_costs succeeds"
            idx = np.nonzero(eff != d.grid)
            cell_changes = [((int(r), int(c)), int(eff[r, c])) for r, c in zip(*idx)]
            d.update_cells(cell_changes)
            what = "incremental repair" + (" (cost repair)" if cost_changes else "")
        d.compute()
        p = d.path()
        res.expanded = d.expanded - before
        res.max_frontier = d.max_queue
        res.order = [(r, c, 1) for r, c in d.order]
        if p:
            res.path, res.status = p, "found"
        res.note = f"ARIA*: incremental D* Lite + AC-3 ({info}) - {what}"
        return res

    # ------------------------------------------------------------ A* mode
    def _plan_astar(self, res, eff, cost, start, info):
        # The rest of an optimal route is optimal. It stays optimal when, compared with
        # the grid and costs the route was PLANNED on (not with the previous call),
        # nothing got better (no opened cell, no cost decrease) and no cell of the
        # rest of the route changed: every other route can only be worse or equal.
        if self._cached and start in self._cached and self._cached_raw.shape == self.raw.shape:
            rest = self._cached[self._cached.index(start):]
            changed_since = (self.raw != self._cached_raw) | (cost != self._cached_cost)
            better = bool(((self.raw == 0) & (self._cached_raw == 1)).any() or (cost < self._cached_cost).any())
            if not better and not any(changed_since[cell] for cell in rest):
                res.path, res.status = rest, "found"
                res.note = f"ARIA*: A* + AC-3 ({info}) - route still optimal, reused"
                return res
        H, W = eff.shape
        h_min = float(cost.min())
        goal = self.goal
        gx, gy = goal
        g = {start: 0.0}
        parent = {start: None}
        closed = set()
        k = 0
        # tie-break: among equal f prefer the larger g (deeper, closer to the goal)
        heap = [(h_min * (abs(start[0] - gx) + abs(start[1] - gy)), 0.0, k, start)]
        while heap:
            res.max_frontier = max(res.max_frontier, len(heap))
            _, _, _, cur = heapq.heappop(heap)
            if cur in closed:
                continue
            closed.add(cur)
            res.expanded += 1
            res.order.append((cur[0], cur[1], 0))
            if cur == goal:
                break
            r, c = cur
            gc = g[cur]
            for dr, dc in MOVES:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and not eff[nr, nc]:
                    nb = (nr, nc)
                    if nb in closed:
                        continue
                    ng = gc + float(cost[nb])
                    if ng < g.get(nb, INF):
                        g[nb] = ng
                        parent[nb] = cur
                        k += 1
                        heapq.heappush(heap, (ng + h_min * (abs(nr - gx) + abs(nc - gy)), -ng, k, nb))
        if goal in closed:
            p = [goal]
            while parent[p[-1]] is not None:
                p.append(parent[p[-1]])
            res.path, res.status = p[::-1], "found"
        self._cached = list(res.path) if res.path else None
        self._cached_raw = self.raw.copy()
        self._cached_cost = np.array(cost, copy=True)
        res.note = f"ARIA*: A* + AC-3 ({info})"
        return res


def aria_once(grid, cost, start, goal, **_):
    """One-shot version used by the algorithm registry / compare table. Nothing
    changes afterwards, so there is nothing to repair: it runs the A* mode."""
    p = AriaPlanner(goal, mode="astar")
    res = p.plan(grid, cost, start)
    return res
