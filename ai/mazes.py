"""Maze / arena generators. Each type is designed so that a different search
algorithm shows its strength (or weakness).

All arenas are block grids: grid[r, c] = 1 wall, 0 free; cost[r, c] = cost of
entering the cell (1 floor, 2 sand, 5 mud).
"""
import random
from dataclasses import dataclass, field

import numpy as np

SAND, MUD = 2.0, 5.0

TYPES = {
    "perfect": {
        "name": "Perfect maze",
        "desc": "Classic maze with exactly one route and many dead ends.",
        "best": "A* + AC-3 on a known map; D* Lite in Explore mode (about 2x less work than A*)",
        "watch": "AC-3 shades the dead ends purple. In Explore mode compare A* vs D* Lite in Run history.",
    },
    "braided": {
        "name": "Braided maze (loops)",
        "desc": "Maze with loops, so there are several routes.",
        "best": "A* (optimal and focused); Greedy / Weighted A* if speed matters more than cost",
        "watch": "Drop obstacles on the route and watch the plan being repaired (replan latency).",
    },
    "open": {
        "name": "Open field",
        "desc": "Open arena with scattered boxes.",
        "best": "Greedy Best-First and Weighted A* (heuristic points straight at the goal)",
        "watch": "BFS / Uniform-Cost expand a huge diamond; Greedy goes almost straight.",
    },
    "weighted": {
        "name": "Weighted terrain",
        "desc": "Mud (cost 5) and sand (cost 2) patches. The rover is slower on them.",
        "best": "Uniform-Cost and A* (cheapest path); BFS and Greedy wade through mud",
        "watch": "Compare path COST, not length: BFS finds the shortest path, not the cheapest.",
    },
    "trap": {
        "name": "Heuristic trap",
        "desc": "A big cup-shaped wall facing the start, right on the straight line to the goal.",
        "best": "A* / Uniform-Cost. Greedy and Hill Climbing walk into the trap",
        "watch": "Hill Climbing gets stuck in the cup; Greedy has to back out; A* stays optimal.",
    },
    "rooms": {
        "name": "Rooms and doors",
        "desc": "Building floor plan: rooms connected by narrow doors.",
        "best": "Bidirectional BFS (two small searches meet in the middle), A*",
        "watch": "Bidirectional BFS expands far fewer cells than BFS for the same optimal path.",
    },
}

SIZES = {"small": 7, "medium": 10, "large": 13}     # rooms per side -> grid 2n+1


@dataclass
class Arena:
    grid: np.ndarray
    cost: np.ndarray
    start: tuple
    goal: tuple
    kind: str
    seed: int
    slick: frozenset = field(default_factory=frozenset)   # hidden low-grip cells (not visible to the camera)

    def to_json(self):
        info = TYPES[self.kind]
        return {"grid": self.grid.tolist(), "cost": self.cost.tolist(), "start": list(self.start),
                "goal": list(self.goal), "kind": self.kind, "seed": self.seed, "rows": int(self.grid.shape[0]),
                "cols": int(self.grid.shape[1]), "info": info,
                "hidden_hazards": sorted([list(c) for c in self.slick])}


# ------------------------------------------------------------------ builders
def _carve_perfect(n, rng):
    g = 2 * n + 1
    grid = np.ones((g, g), np.uint8)
    visited = {(0, 0)}
    stack = [(0, 0)]
    grid[1, 1] = 0
    while stack:
        r, c = stack[-1]
        nbrs = [(r + dr, c + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= r + dr < n and 0 <= c + dc < n and (r + dr, c + dc) not in visited]
        if not nbrs:
            stack.pop()
            continue
        nr, nc = rng.choice(nbrs)
        grid[2 * r + 1 + (nr - r), 2 * c + 1 + (nc - c)] = 0
        grid[2 * nr + 1, 2 * nc + 1] = 0
        visited.add((nr, nc))
        stack.append((nr, nc))
    return grid


def _braid(grid, frac, rng):
    g = grid.shape[0]
    cands = [(r, c) for r in range(1, g - 1) for c in range(1, g - 1)
             if grid[r, c] == 1 and ((r % 2 == 1 and c % 2 == 0) or (r % 2 == 0 and c % 2 == 1))]
    rng.shuffle(cands)
    for r, c in cands[: int(len(cands) * frac)]:
        grid[r, c] = 0


def _border(g):
    grid = np.zeros((g, g), np.uint8)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 1
    return grid


def _reachable(grid, s, t):
    from collections import deque
    if grid[s] or grid[t]:
        return False
    seen = {s}
    q = deque([s])
    while q:
        r, c = q.popleft()
        if (r, c) == t:
            return True
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            n = (r + dr, c + dc)
            if 0 <= n[0] < grid.shape[0] and 0 <= n[1] < grid.shape[1] and not grid[n] and n not in seen:
                seen.add(n)
                q.append(n)
    return False


def _open_field(g, rng, density=0.2):
    grid = _border(g)
    for r in range(1, g - 1):
        for c in range(1, g - 1):
            if rng.random() < density:
                grid[r, c] = 1
    # a few short wall segments
    for _ in range(g // 3):
        r, c = rng.randrange(2, g - 2), rng.randrange(2, g - 2)
        horiz = rng.random() < 0.5
        for k in range(rng.randrange(2, 5)):
            rr, cc = (r, c + k) if horiz else (r + k, c)
            if 0 < rr < g - 1 and 0 < cc < g - 1:
                grid[rr, cc] = 1
    return grid


def _trap(g, rng):
    """Start on the left, goal on the right, and a deep C-shaped wall opening
    towards the start right on the straight line between them."""
    grid = _open_field(g, rng, density=0.05)
    mid = g // 2
    k = g // 3                                # half-height of the cup
    cx = g - 1 - g // 4                       # x of the cup's back wall
    depth = g // 2 - 1                        # how far the arms reach back
    grid[mid - k:mid + k + 1, cx - depth:cx + 1] = 0   # clean interior
    grid[mid - k:mid + k + 1, cx] = 1                  # back wall
    grid[mid - k, cx - depth:cx + 1] = 1               # top arm
    grid[mid + k, cx - depth:cx + 1] = 1               # bottom arm
    grid[mid, 1:cx - depth] = 0                        # clear the straight run-up
    return grid


def _rooms(g, rng):
    grid = _border(g)
    step = 4 if g < 20 else 5
    lines = list(range(step, g - 1, step))
    for x in lines:
        grid[x, :] = 1
        grid[:, x] = 1
    bounds = [0] + lines + [g - 1]
    # one door in every wall segment between two rooms (+ a few extra)
    for i in range(len(bounds) - 1):
        lo, hi = bounds[i] + 1, bounds[i + 1] - 1
        if lo > hi:
            continue
        for x in lines:
            grid[x, rng.randint(lo, hi)] = 0          # door in horizontal wall
            grid[rng.randint(lo, hi), x] = 0          # door in vertical wall
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 1
    # close a few doors to make it less trivial
    doors = [(r, c) for r in range(1, g - 1) for c in range(1, g - 1)
             if grid[r, c] == 0 and (r in lines or c in lines) and not (r in lines and c in lines)]
    rng.shuffle(doors)
    for d in doors[: len(doors) // 4]:
        grid[d] = 1
    return grid


def _terrain(grid, rng, n_blobs):
    g = grid.shape[0]
    cost = np.ones(grid.shape, np.float32)
    yy, xx = np.mgrid[0:g, 0:g]
    for i in range(n_blobs):
        cy, cx = rng.uniform(2, g - 3), rng.uniform(2, g - 3)
        rad = rng.uniform(1.5, g / 6)
        val = MUD if i % 3 != 2 else SAND
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= rad * rad
        cost[mask] = np.maximum(cost[mask], val)
    cost[grid == 1] = 1.0
    return cost


def generate(kind="braided", size="medium", seed=None, hazards=False):
    if seed is None:
        seed = random.randrange(1, 10 ** 6)
    n = SIZES.get(size, size) if isinstance(size, str) else int(size)
    g = 2 * n + 1
    for attempt in range(50):
        rng = random.Random(seed * 1000 + attempt)
        start, goal = (1, 1), (g - 2, g - 2)
        cost = np.ones((g, g), np.float32)
        if kind == "perfect":
            grid = _carve_perfect(n, rng)
        elif kind == "braided":
            grid = _carve_perfect(n, rng)
            _braid(grid, 0.3, rng)
        elif kind == "open":
            grid = _open_field(g, rng, 0.2)
        elif kind == "weighted":
            grid = _carve_perfect(n, rng)
            _braid(grid, 0.55, rng)
            cost = _terrain(grid, rng, n_blobs=max(4, g // 3))
        elif kind == "trap":
            grid = _trap(g, rng)
            start, goal = (g // 2, 1), (g // 2, g - 2)
        elif kind == "rooms":
            grid = _rooms(g, rng)
        else:
            raise ValueError(f"unknown maze type {kind}")
        grid[start] = grid[goal] = 0
        cost[start] = cost[goal] = 1.0
        if _reachable(grid, start, goal):
            slick = _place_slick(grid, cost, start, goal, random.Random(seed * 7 + 3)) if hazards else frozenset()
            return Arena(grid, cost, start, goal, kind, seed, slick)
    raise RuntimeError("could not generate a solvable arena")


def _place_slick(grid, cost, start, goal, rng, patches=3):
    """Hidden low-grip patches (look like ordinary floor to the camera).

    They are put ON the cheapest route, but only where a detour exists, so a
    rover that learns about them can actually avoid them. (A perfect maze has
    no detours, so it gets none.)"""
    from ai import search
    base = search.run("ucs", grid, cost, start, goal)
    if not base.found or len(base.path) < 12:
        return frozenset()
    limit = base.path_cost * 1.7 + 6
    path = base.path
    slick = set()
    idx = list(range(5, len(path) - 4))      # not while the rover is still accelerating / braking
    rng.shuffle(idx)
    chosen = []
    for i in idx:
        cell = path[i]
        if any(abs(cell[0] - c[0]) + abs(cell[1] - c[1]) < 5 for c in chosen):
            continue
        patch = {cell} | {(cell[0] + dr, cell[1] + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                          if grid[cell[0] + dr, cell[1] + dc] == 0 and cost[cell[0] + dr, cell[1] + dc] == 1.0
                          and (cell[0] + dr, cell[1] + dc) not in (start, goal)}
        g2 = grid.copy()
        for q in patch:
            g2[q] = 1
        alt = search.run("ucs", g2, cost, start, goal)
        if alt.found and alt.path_cost <= limit:
            chosen.append(cell)
            slick |= patch
            if len(chosen) >= patches:
                break
    return frozenset(slick)
