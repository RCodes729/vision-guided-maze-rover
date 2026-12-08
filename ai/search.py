"""Search algorithm library for the maze rover.

Every algorithm has the same signature

    fn(grid, cost, start, goal, **options) -> SearchResult

  grid  : numpy uint8 array, 1 = wall / obstacle, 0 = free
  cost  : numpy float array, cost of ENTERING a cell (1 = floor, 2 = sand, 5 = mud)
  start, goal : (row, col)

and records the same metrics, so they can be compared fairly:
  expanded      nodes taken off the frontier (the "work" done)
  max_frontier  peak frontier size (memory)
  path_cost     sum of terrain costs along the path
  order         the cells in the order they were expanded (for the 3D "search wave")

Syllabus groups
  Uninformed : BFS, DFS, Uniform-Cost (Dijkstra), Iterative Deepening DFS, Bidirectional BFS
  Informed   : Greedy Best-First, A*, Weighted A*, A* + AC-3 pruning (CSP)
  Dynamic    : D* Lite (incremental replanning, see dstar_lite.py)
  Hybrid     : ARIA* (AC-3 pruning + incremental D* Lite + A*, see aria.py)
  Local      : Hill Climbing, Simulated Annealing
"""
import heapq
import math
import random
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))     # N, E, S, W
INF = float("inf")


@dataclass
class SearchResult:
    name: str
    status: str = "failed"          # found | failed | stuck | limit
    path: list = field(default_factory=list)
    path_cost: float = 0.0
    expanded: int = 0
    max_frontier: int = 0
    time_ms: float = 0.0
    order: list = field(default_factory=list)   # [(r, c, tag)], tag 1 = backward search
    pruned: list = field(default_factory=list)  # cells removed by AC-3
    note: str = ""

    @property
    def found(self):
        return self.status == "found"

    @property
    def length(self):
        return max(0, len(self.path) - 1)

    def summary(self, optimal_cost=None):
        d = {"name": self.name, "status": self.status, "expanded": self.expanded,
             "max_frontier": self.max_frontier, "path_len": self.length,
             "path_cost": round(self.path_cost, 2), "time_ms": round(self.time_ms, 3),
             "pruned": len(self.pruned), "note": self.note}
        if optimal_cost is not None and self.found:
            d["optimal"] = abs(self.path_cost - optimal_cost) < 1e-6
            d["cost_ratio"] = round(self.path_cost / optimal_cost, 3) if optimal_cost else 1.0
        return d


# ------------------------------------------------------------------ helpers
def neighbors(grid, cell, allowed=None):
    r, c = cell
    h, w = grid.shape
    for dr, dc in MOVES:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] == 0:
            if allowed is None or (nr, nc) in allowed:
                yield (nr, nc)


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def heuristic(cost):
    """Manhattan distance times the cheapest terrain cost -> admissible."""
    m = float(cost.min()) if cost is not None else 1.0
    return lambda a, b: manhattan(a, b) * m


def path_cost(cost, path):
    return float(sum(cost[p] for p in path[1:]))


def _reconstruct(parent, goal):
    path = [goal]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


def _finish(res, t0, cost, parent=None, goal=None):
    if parent is not None and goal is not None and goal in parent:
        res.path = _reconstruct(parent, goal)
        res.status = "found"
    if res.path:
        res.path_cost = path_cost(cost, res.path)
    res.time_ms = (time.perf_counter() - t0) * 1e3
    return res


def _invalid(grid, start, goal):
    return grid[start] != 0 or grid[goal] != 0


# ================================================================== UNINFORMED
def bfs(grid, cost, start, goal, allowed=None, **_):
    t0 = time.perf_counter()
    res = SearchResult("BFS")
    if _invalid(grid, start, goal):
        return _finish(res, t0, cost)
    parent = {start: None}
    q = deque([start])
    while q:
        res.max_frontier = max(res.max_frontier, len(q))
        cur = q.popleft()
        res.expanded += 1
        res.order.append((cur[0], cur[1], 0))
        if cur == goal:
            return _finish(res, t0, cost, parent, goal)
        for nb in neighbors(grid, cur, allowed):
            if nb not in parent:
                parent[nb] = cur
                q.append(nb)
    return _finish(res, t0, cost)


def dfs(grid, cost, start, goal, **_):
    t0 = time.perf_counter()
    res = SearchResult("DFS")
    if _invalid(grid, start, goal):
        return _finish(res, t0, cost)
    parent = {start: None}
    stack = [start]
    closed = set()
    while stack:
        res.max_frontier = max(res.max_frontier, len(stack))
        cur = stack.pop()
        if cur in closed:
            continue
        closed.add(cur)
        res.expanded += 1
        res.order.append((cur[0], cur[1], 0))
        if cur == goal:
            return _finish(res, t0, cost, parent, goal)
        for nb in reversed(list(neighbors(grid, cur))):   # keeps N,E,S,W priority
            if nb not in closed:
                parent[nb] = cur
                stack.append(nb)
    return _finish(res, t0, cost)


def ucs(grid, cost, start, goal, **_):
    """Uniform-Cost Search (Dijkstra): optimal for any non-negative terrain costs."""
    t0 = time.perf_counter()
    res = SearchResult("Uniform-Cost")
    if _invalid(grid, start, goal):
        return _finish(res, t0, cost)
    g = {start: 0.0}
    parent = {start: None}
    heap = [(0.0, 0, start)]
    closed = set()
    k = 0
    while heap:
        res.max_frontier = max(res.max_frontier, len(heap))
        d, _, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        closed.add(cur)
        res.expanded += 1
        res.order.append((cur[0], cur[1], 0))
        if cur == goal:
            return _finish(res, t0, cost, parent, goal)
        for nb in neighbors(grid, cur):
            nd = d + cost[nb]
            if nd < g.get(nb, INF):
                g[nb] = nd
                parent[nb] = cur
                k += 1
                heapq.heappush(heap, (nd, k, nb))
    return _finish(res, t0, cost)


def iddfs(grid, cost, start, goal, max_expansions=400000, **_):
    """Iterative deepening DFS (graph version: a node is revisited only if it
    is reached at a shallower depth than before)."""
    t0 = time.perf_counter()
    res = SearchResult("Iterative Deepening")
    if _invalid(grid, start, goal):
        return _finish(res, t0, cost)
    n_free = int((grid == 0).sum())
    for limit in range(0, n_free + 1):
        best = {start: 0}
        parent = {start: None}
        stack = [(start, 0)]
        found = False
        while stack:
            res.max_frontier = max(res.max_frontier, len(stack))
            cur, depth = stack.pop()
            res.expanded += 1
            if limit == 0 or len(res.order) < 20000:
                res.order.append((cur[0], cur[1], 0))
            if cur == goal:
                found = True
                break
            if res.expanded > max_expansions:
                res.status = "limit"
                res.note = f"stopped after {max_expansions} expansions"
                return _finish(res, t0, cost)
            if depth == limit:
                continue
            for nb in reversed(list(neighbors(grid, cur))):
                if depth + 1 < best.get(nb, 1 << 30):
                    best[nb] = depth + 1
                    parent[nb] = cur
                    stack.append((nb, depth + 1))
        if found:
            res.note = f"depth limit reached {limit}"
            return _finish(res, t0, cost, parent, goal)
        # keep only the last iteration's order for the visualisation
        res.order = []
    return _finish(res, t0, cost)


def bidirectional_bfs(grid, cost, start, goal, **_):
    t0 = time.perf_counter()
    res = SearchResult("Bidirectional BFS")
    if _invalid(grid, start, goal):
        return _finish(res, t0, cost)
    if start == goal:
        res.path, res.status = [start], "found"
        return _finish(res, t0, cost)
    pf, pb = {start: None}, {goal: None}
    qf, qb = deque([start]), deque([goal])
    meet = None
    while qf and qb and meet is None:
        res.max_frontier = max(res.max_frontier, len(qf) + len(qb))
        forward = len(qf) <= len(qb)                 # expand the smaller side
        q, mine, other, tag = (qf, pf, pb, 0) if forward else (qb, pb, pf, 1)
        for _ in range(len(q)):                      # one full layer
            cur = q.popleft()
            res.expanded += 1
            res.order.append((cur[0], cur[1], tag))
            for nb in neighbors(grid, cur):
                if nb not in mine:
                    mine[nb] = cur
                    q.append(nb)
                    if nb in other:
                        meet = nb
                        break
            if meet:
                break
    if meet:
        a = [meet]
        while pf[a[-1]] is not None:
            a.append(pf[a[-1]])
        b = []
        n = pb[meet]
        while n is not None:
            b.append(n)
            n = pb[n]
        res.path = a[::-1] + b
        res.status = "found"
    return _finish(res, t0, cost)


# ================================================================== INFORMED
def _best_first(name, grid, cost, start, goal, w_g, w_h, allowed=None):
    """Generic best-first search: f = w_g * g + w_h * h.
       Greedy: (0, 1)   A*: (1, 1)   Weighted A*: (1, w)"""
    t0 = time.perf_counter()
    res = SearchResult(name)
    if _invalid(grid, start, goal):
        return _finish(res, t0, cost)
    h = heuristic(cost)
    g = {start: 0.0}
    parent = {start: None}
    k = 0
    heap = [(w_h * h(start, goal), 0.0, k, start)]
    closed = set()
    while heap:
        res.max_frontier = max(res.max_frontier, len(heap))
        _, neg_g, _, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        closed.add(cur)
        res.expanded += 1
        res.order.append((cur[0], cur[1], 0))
        if cur == goal:
            return _finish(res, t0, cost, parent, goal)
        for nb in neighbors(grid, cur, allowed):
            if nb in closed:
                continue
            ng = g[cur] + cost[nb]
            if ng < g.get(nb, INF):
                g[nb] = ng
                parent[nb] = cur
                k += 1
                # tie-break towards deeper nodes (larger g)
                heapq.heappush(heap, (w_g * ng + w_h * h(nb, goal), -ng, k, nb))
    return _finish(res, t0, cost)


def greedy(grid, cost, start, goal, **_):
    return _best_first("Greedy Best-First", grid, cost, start, goal, 0.0, 1.0)


def astar(grid, cost, start, goal, allowed=None, **_):
    return _best_first("A*", grid, cost, start, goal, 1.0, 1.0, allowed)


def weighted_astar(grid, cost, start, goal, weight=2.0, **_):
    r = _best_first(f"Weighted A* (w={weight:g})", grid, cost, start, goal, 1.0, weight)
    r.note = f"cost <= {weight:g} x optimal"
    return r


def ac3_prune(grid, start, goal):
    """CSP arc-consistency pruning (dead-end elimination).

    Variables : X_c for every free cell
    Domain    : {USEFUL, DEAD}
    Constraint: X_c = USEFUL needs >= 2 USEFUL neighbours (one way in, one out);
                start and goal need >= 1.
    AC-3 loop : a queue of cells to REVISE; when a cell loses USEFUL its
                neighbours go back on the queue. The fixed point removes every
                dead-end corridor but never a cell of a simple start->goal path,
                so the optimal path survives.
    """
    useful = set(zip(*np.nonzero(grid == 0)))
    useful = {(int(r), int(c)) for r, c in useful}
    queue = deque(useful)
    queued = set(queue)
    removed = []
    while queue:
        cell = queue.popleft()
        queued.discard(cell)
        if cell not in useful:
            continue
        need = 1 if cell in (start, goal) else 2
        if sum(1 for _ in neighbors(grid, cell, useful)) < need:
            useful.discard(cell)
            removed.append(cell)
            for nb in neighbors(grid, cell, useful):
                if nb not in queued:
                    queue.append(nb)
                    queued.add(nb)
    return useful, removed


def astar_ac3(grid, cost, start, goal, **_):
    t0 = time.perf_counter()
    if _invalid(grid, start, goal):
        return _finish(SearchResult("A* + AC-3"), t0, cost)
    useful, removed = ac3_prune(grid, start, goal)
    t_prune = (time.perf_counter() - t0) * 1e3
    if start not in useful or goal not in useful:
        r = SearchResult("A* + AC-3", pruned=removed, note="goal unreachable (proved by AC-3)")
        return _finish(r, t0, cost)
    r = _best_first("A* + AC-3", grid, cost, start, goal, 1.0, 1.0, useful)
    r.pruned = removed
    r.time_ms += t_prune
    r.note = f"AC-3 removed {len(removed)} dead-end cells"
    return r


# ================================================================== LOCAL SEARCH
def hill_climbing(grid, cost, start, goal, max_steps=5000, **_):
    """Steepest-descent on the heuristic h(n). No backtracking: stops at the
    first local minimum (a dead end or a wall facing the goal)."""
    t0 = time.perf_counter()
    res = SearchResult("Hill Climbing")
    if _invalid(grid, start, goal):
        return _finish(res, t0, cost)
    cur = start
    path = [cur]
    visited = {cur}
    while cur != goal and res.expanded < max_steps:
        res.expanded += 1
        res.order.append((cur[0], cur[1], 0))
        cands = [nb for nb in neighbors(grid, cur) if nb not in visited]
        res.max_frontier = max(res.max_frontier, len(cands))
        if not cands:
            res.status, res.note = "stuck", "dead end - no unvisited neighbour"
            break
        best = min(cands, key=lambda n: (manhattan(n, goal), cost[n]))
        if manhattan(best, goal) >= manhattan(cur, goal):
            res.status, res.note = "stuck", "local minimum - every move goes uphill"
            break
        cur = best
        visited.add(cur)
        path.append(cur)
    if cur == goal:
        res.status = "found"
        res.order.append((cur[0], cur[1], 0))
    res.path = path
    return _finish(res, t0, cost)


def simulated_annealing(grid, cost, start, goal, max_steps=30000, t0_temp=4.0, alpha=0.9993, seed=0, **_):
    """Random walk that prefers moves towards the goal; uphill moves are
    accepted with probability exp(-delta / T). T cools every step.
    The final path is the walk with loops erased."""
    t0 = time.perf_counter()
    res = SearchResult("Simulated Annealing")
    if _invalid(grid, start, goal):
        return _finish(res, t0, cost)
    rng = random.Random(seed)
    cur = start
    walk = [cur]
    temp = t0_temp
    while cur != goal and res.expanded < max_steps:
        res.expanded += 1
        if len(res.order) < 20000:
            res.order.append((cur[0], cur[1], 0))
        nbs = list(neighbors(grid, cur))
        if not nbs:
            break
        nxt = rng.choice(nbs)
        delta = manhattan(nxt, goal) - manhattan(cur, goal) + 0.3 * (cost[nxt] - 1)
        if delta <= 0 or rng.random() < math.exp(-delta / max(temp, 1e-3)):
            cur = nxt
            walk.append(cur)
        temp = max(0.05, temp * alpha)
    res.max_frontier = 1
    if cur == goal:
        res.status = "found"
        # loop erasure
        pos, path = {}, []
        for c in walk:
            if c in pos:
                del path[pos[c] + 1:]
                pos = {p: i for i, p in enumerate(path)}
            else:
                pos[c] = len(path)
                path.append(c)
        res.path = path
        res.note = f"walk of {len(walk)} moves, loop-erased to {len(path) - 1}"
    else:
        res.status = "limit"
        res.note = f"did not reach goal in {max_steps} steps"
        res.path = walk[-200:]
    return _finish(res, t0, cost)


# ================================================================== registry
def _dstar_once(grid, cost, start, goal, **_):
    from ai.dstar_lite import DStarLite
    t0 = time.perf_counter()
    d = DStarLite(grid, cost, start, goal)
    d.compute()
    res = SearchResult("D* Lite", expanded=d.expanded, max_frontier=d.max_queue,
                       order=[(r, c, 1) for r, c in d.order])
    p = d.path()
    if p:
        res.path, res.status = p, "found"
    res.note = "searches backwards from the goal; reuses work when the map changes"
    return _finish(res, t0, cost)


def _aria_once(grid, cost, start, goal, **_):
    from ai.aria import aria_once
    return aria_once(grid, cost, start, goal)


ALGORITHMS = {
    # key: (function, group, display name, short explanation)
    "bfs": (bfs, "Uninformed", "BFS", "Explores in rings. Fewest steps, ignores terrain cost."),
    "dfs": (dfs, "Uninformed", "DFS", "Dives down one corridor at a time. Little memory, path not optimal."),
    "ucs": (ucs, "Uninformed", "Uniform-Cost (Dijkstra)", "Cheapest path for weighted terrain, but no sense of direction."),
    "iddfs": (iddfs, "Uninformed", "Iterative Deepening", "DFS with growing depth limit: BFS-optimal steps, DFS memory, repeats work."),
    "bibfs": (bidirectional_bfs, "Uninformed", "Bidirectional BFS", "Searches from both ends and meets in the middle."),
    "greedy": (greedy, "Informed", "Greedy Best-First", "Always heads for the goal. Very fast, can be fooled by traps."),
    "astar": (astar, "Informed", "A*", "g + h: optimal and focused. The all-rounder."),
    "wastar": (weighted_astar, "Informed", "Weighted A* (w=2)", "Trades optimality for speed: cost at most 2x optimal."),
    "astar_ac3": (astar_ac3, "Informed", "A* + AC-3 (CSP)", "Prunes dead ends by arc consistency, then runs A*."),
    "dstar": (_dstar_once, "Dynamic", "D* Lite", "Incremental: repairs the old plan when obstacles appear."),
    "hill": (hill_climbing, "Local", "Hill Climbing", "Greedy local moves, no memory: gets stuck in local minima."),
    "anneal": (simulated_annealing, "Local", "Simulated Annealing", "Random moves, sometimes uphill; escapes traps slowly."),
    "aria": (_aria_once, "Hybrid", "ARIA* (hybrid)", "AC-3 dead-end pruning + incremental D* Lite or A*, chosen per map. Optimal, repairs cost changes."),
}


def run(key, grid, cost, start, goal, **opts):
    fn = ALGORITHMS[key][0]
    return fn(grid, cost, start, goal, **opts)


def compare_all(grid, cost, start, goal):
    results = {k: run(k, grid, cost, start, goal) for k in ALGORITHMS}
    opt = results["ucs"].path_cost if results["ucs"].found else None
    return results, opt
