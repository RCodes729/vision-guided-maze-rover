"""Correctness tests for ARIA* (ai/aria.py).

Core claim: the path is OPTIMAL (same cost as Uniform-Cost Search) for the
current grid + cost, from scratch and after every incremental change.

Run with pytest, or as a plain script:   python tests/test_aria.py
"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai import search                        # noqa: E402
from ai.aria import AriaPlanner, AriaDStar, analyze   # noqa: E402
from ai.dstar_lite import DStarLite          # noqa: E402
from ai.mazes import generate, TYPES         # noqa: E402
from ai.risk import RiskModel, static_risk   # noqa: E402

TOL = 1e-3     # costs are float32 sums from ai.risk


def check_path(res, grid, start, goal):
    p = res.path
    assert p[0] == start and p[-1] == goal, "path must run start -> goal"
    for a, b in zip(p, p[1:]):
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1, f"non-adjacent step {a}->{b}"
    for cell in p:
        assert grid[cell] == 0, f"path crosses a wall at {cell}"
    assert len(set(p)) == len(p), "path repeats a cell"


def check_optimal(res, grid, cost, start, goal, label=""):
    """ARIA* result vs a fresh Uniform-Cost search."""
    ref = search.ucs(grid, cost, start, goal)
    if not ref.found:
        assert not res.found, f"{label}: ARIA* found a path but UCS did not"
        return
    assert res.found, f"{label}: ARIA* found no path but UCS cost is {ref.path_cost}"
    check_path(res, grid, start, goal)
    assert abs(res.path_cost - ref.path_cost) <= TOL * max(1.0, ref.path_cost), \
        f"{label}: ARIA* cost {res.path_cost} != optimal {ref.path_cost}"


def risky_cost(a, rng, learned=True):
    """terrain cost + static risk weight + random learned risk (as brain.py does)."""
    G = a.grid.shape[0]
    rm = RiskModel(G)
    rm.weight = rng.choice([0.0, 1.0, 2.5])
    if learned:
        for _ in range(rng.randint(0, 8)):
            r, c = rng.randrange(G), rng.randrange(G)
            if a.grid[r, c] == 0:
                rm.learned[r, c] = rng.random()
    return rm.effective_cost(a.grid, a.cost)


# ------------------------------------------------------------------ one shot
def test_one_shot_optimal():
    rng = random.Random(1)
    n = 0
    for kind in TYPES:
        for size in ("small", "medium"):
            for hazards in (False, True):
                for seed in range(4):
                    a = generate(kind, size, seed=seed + 50, hazards=hazards)
                    for cost in (a.cost, risky_cost(a, rng)):
                        res = search.run("aria", a.grid, cost, a.start, a.goal)
                        check_optimal(res, a.grid, cost, a.start, a.goal, f"{kind}/{size}/{seed}")
                        assert res.found
                        n += 1
    print(f"  one-shot: {n} arenas optimal")


def test_registered():
    key = "aria"
    assert key in search.ALGORITHMS
    fn, group, name, desc = search.ALGORITHMS[key]
    assert group == "Hybrid" and name == "ARIA* (hybrid)" and desc
    assert len(search.ALGORITHMS) == 13


def test_analysis_and_note():
    g = np.ones((5, 5), np.uint8)
    g[1:4, 1:4] = 0                                  # 3x3 room
    dead, openness = analyze(g)
    assert dead == 0.0
    assert abs(openness - 5 / 9) < 1e-9              # centre (4 nbrs) + 4 edge cells (3 nbrs); corners have 2
    corridor = np.ones((3, 7), np.uint8)
    corridor[1, 1:6] = 0                             # 1x5 corridor: 2 dead ends of 5 free cells
    d, o = analyze(corridor)
    assert abs(d - 2 / 5) < 1e-9 and o == 0.0
    a = generate("perfect", "small", seed=2)
    p = AriaPlanner(a.goal)
    res = p.plan(a.grid, a.cost, a.start)
    assert res.note.startswith("ARIA*") and "dead ends" in res.note
    assert 0 <= p.dead_end_ratio <= 1 and 0 <= p.openness <= 1


def test_switch_choice():
    """AC-3 prunes most of a perfect maze -> A* mode; braided / open maps -> incremental D* Lite."""
    for seed in range(5):
        for kind, mode in (("perfect", "astar"), ("braided", "dstar"), ("open", "dstar")):
            a = generate(kind, "medium", seed=seed)
            p = AriaPlanner(a.goal)
            res = p.plan(a.grid, a.cost, a.start)
            assert p.mode == mode, f"{kind}/{seed}: chose {p.mode}, pruned {p.pruned_ratio:.2f}"
            assert ("D* Lite" in res.note) == (mode == "dstar")


def test_no_path_agrees():
    g = np.zeros((7, 7), np.uint8)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = 1
    g[:, 3] = 1                                      # wall splits the arena
    cost = np.ones((7, 7))
    for mode in (None, "astar", "dstar"):
        res = AriaPlanner((5, 5), mode=mode).plan(g, cost, (1, 1))
        assert not res.found and res.path == []


# ------------------------------------------------------------------ incremental
def random_changes(rng, grid, cost, path, start, goal, base_min, cut=None):
    """Apply 1-4 random changes in place. Returns the (possibly moved) start.
    `cut` (a list) remembers cells walled off around the start so they can be reopened."""
    H, W = grid.shape
    cut = [] if cut is None else cut
    for _ in range(rng.randint(1, 4)):
        op = rng.choice(["block", "block_path", "unblock", "raise", "raise_path", "lower", "move", "move", "jump",
                         "to_goal", "cut_off", "reconnect", "reconnect"])
        if op == "to_goal":                        # the rover stands on the goal
            start = goal
        elif op == "cut_off":                      # wall the start in -> unreachable
            for r, c in ((start[0] - 1, start[1]), (start[0] + 1, start[1]), (start[0], start[1] - 1), (start[0], start[1] + 1)):
                if 0 < r < H - 1 and 0 < c < W - 1 and grid[r, c] == 0 and (r, c) != goal:
                    grid[r, c] = 1
                    cut.append((r, c))
        elif op == "reconnect":
            while cut:
                grid[cut.pop()] = 0
        elif op == "block":
            r, c = rng.randrange(1, H - 1), rng.randrange(1, W - 1)
            if (r, c) not in (start, goal):
                grid[r, c] = 1
        elif op == "block_path" and len(path) > 3:
            cell = rng.choice(path[1:-1])
            grid[cell] = 1
        elif op == "unblock":
            walls = list(zip(*np.nonzero(grid[1:-1, 1:-1])))
            if walls:
                r, c = rng.choice(walls)
                grid[r + 1, c + 1] = 0
        elif op == "raise":
            r, c = rng.randrange(H), rng.randrange(W)
            cost[r, c] += rng.choice([0.5, 3.0, 12.0])
        elif op == "raise_path" and len(path) > 2:
            cell = rng.choice(path[1:])
            cost[cell] += rng.choice([2.0, 6.0, 15.0])
        elif op == "lower":
            r, c = rng.randrange(H), rng.randrange(W)
            # sometimes below the global minimum -> the heuristic must be rebuilt
            cost[r, c] = max(0.25, cost[r, c] - rng.choice([0.5, 1.0, 5.0])) if rng.random() < 0.8 else 0.5 * base_min
        elif op == "move" and len(path) > 1:
            start = path[min(len(path) - 1, rng.randint(1, 3))]
        elif op == "jump":                         # rover pushed off its route
            free = list(zip(*np.nonzero(grid == 0)))
            start = tuple(int(x) for x in rng.choice(free))
    grid[start] = 0
    grid[goal] = 0
    return start


def run_sequence(mode, kind, size, seed, steps=40, learned=True):
    rng = random.Random(seed * 31 + 7)
    a = generate(kind, size, seed=seed)
    grid = a.grid.copy()
    cost = risky_cost(a, rng, learned).astype(np.float64)
    start, goal = a.start, a.goal
    planner = AriaPlanner(goal, mode=mode)
    res = planner.plan(grid, cost, start)
    check_optimal(res, grid, cost, start, goal, f"{mode}/{kind}/{seed}/initial")
    n_found = 0
    cut = []
    for i in range(steps):
        start = random_changes(rng, grid, cost, res.path if res.found else [start], start, goal, float(cost.min()), cut)
        res = planner.plan(grid, cost, start)
        check_optimal(res, grid, cost, start, goal, f"{mode}/{kind}/{size}/seed{seed}/step{i}")
        n_found += res.found
    return n_found


def test_incremental_all_modes():
    total = found = 0
    for mode in (None, "astar", "dstar"):
        for kind in TYPES:
            for seed in range(3):
                found += run_sequence(mode, kind, "small", seed)
                total += 40
    for mode in ("dstar", None):
        for kind in ("perfect", "braided", "rooms"):
            found += run_sequence(mode, kind, "medium", 9, steps=25)
            total += 25
    print(f"  incremental: {total} replans checked against UCS ({found} with a path, {total - found} without)")
    assert found > total // 4, "sequences are too destructive to be a useful test"


def fresh_dead(grid, start, goal):
    useful, _ = search.ac3_prune(grid, start, goal)
    mask = np.zeros(grid.shape, bool)
    for r_, c_ in useful:
        mask[r_, c_] = True
    return (grid == 0) & ~mask


def test_pruning_matches_fresh_ac3():
    """After walls are added and the start moves (also into a formerly pruned
    cell), the incrementally maintained pruning EQUALS a full AC-3 run."""
    rng = random.Random(5)
    entered_pruned = 0
    for kind in ("perfect", "braided", "rooms"):
        a = generate(kind, "medium", seed=4)
        grid = a.grid.copy()
        start = a.start
        p = AriaPlanner(a.goal, mode="dstar")
        p.plan(grid, a.cost, start)
        for _ in range(40):
            r, c = rng.randrange(1, grid.shape[0] - 1), rng.randrange(1, grid.shape[1] - 1)
            if (r, c) not in (start, a.goal):
                grid[r, c] = 1
            roll = rng.random()
            if roll < 0.3 and p.dead.any():                     # start inside a formerly pruned cell
                cells = [(int(x), int(y)) for x, y in zip(*np.nonzero(p.dead))]
                start = rng.choice(cells)
                entered_pruned += 1
            elif roll < 0.6:                                    # start anywhere free
                free = [(int(x), int(y)) for x, y in zip(*np.nonzero(grid == 0))]
                start = rng.choice(free)
            grid[start] = 0
            p.plan(grid, a.cost, start)
            assert (p.dead == fresh_dead(grid, start, a.goal)).all(), "incremental AC-3 differs from a full run"
    assert entered_pruned > 0


# ------------------------------------------------------------------ work saved
def test_cost_repair_cheaper_than_rebuild():
    """Raising costs on the route: repairing must expand less than rebuilding."""
    rng = random.Random(3)
    repair = rebuild = 0
    for kind in ("braided", "perfect", "rooms", "open"):
        for seed in range(3):
            a = generate(kind, "medium", seed=seed + 20)
            cost = a.cost.astype(np.float64)
            planner = AriaPlanner(a.goal, mode="dstar")
            res = planner.plan(a.grid, cost, a.start)
            for _ in range(6):
                for cell in rng.sample(res.path[1:-1], min(3, len(res.path) - 2)):
                    cost[cell] += 8.0
                res = planner.plan(a.grid, cost, a.start)
                check_optimal(res, a.grid, cost, a.start, a.goal, f"repair/{kind}/{seed}")
                repair += res.expanded
                d = DStarLite(a.grid, cost, a.start, a.goal)       # what brain.py did before
                d.compute()
                rebuild += d.expanded
    print(f"  cost repair expanded {repair} vs rebuild {rebuild} ({repair / rebuild:.2f}x)")
    assert repair < rebuild


def test_h_min_rebuild():
    """A cost below the heuristic's minimum must not be repaired in place."""
    a = generate("braided", "small", seed=1)
    d = AriaDStar(a.grid, a.cost.astype(float), a.start, a.goal)
    d.compute()
    assert d.update_costs([((3, 3), 0.1)]) is False
    p = AriaPlanner(a.goal, mode="dstar")
    cost = a.cost.astype(float)
    res = p.plan(a.grid, cost, a.start)
    cell = res.path[len(res.path) // 2]                         # a free cell on the route
    assert a.grid[cell] == 0
    cost[cell] = 0.1
    res = p.plan(a.grid, cost, a.start)
    check_optimal(res, a.grid, cost, a.start, a.goal, "h_min")
    assert cell in res.path, "the cheap cell on the route must be used"
    assert p.stats["rebuilds"] == 1


def test_blocked_start_goal_and_start_is_goal():
    a = generate("braided", "small", seed=2)
    for mode in (None, "astar", "dstar"):
        p = AriaPlanner(a.goal, mode=mode)
        res = p.plan(a.grid, a.cost, a.start)
        assert res.found
        g = a.grid.copy()
        g[a.start] = 1                                          # blocked start
        res = p.plan(g, a.cost, a.start)
        assert not res.found and res.path == []
        g = a.grid.copy()
        g[a.goal] = 1                                           # blocked goal
        res = p.plan(g, a.cost, a.start)
        assert not res.found and res.path == []
        res = p.plan(a.grid, a.cost, a.goal)                    # start == goal
        assert res.found and res.path == [a.goal]
        res = p.plan(a.grid, a.cost, a.start)                   # and back to normal
        check_optimal(res, a.grid, a.cost, a.start, a.goal, f"recover/{mode}")


def test_grid_size_change():
    small = generate("braided", "small", seed=1)
    medium = generate("braided", "medium", seed=1)
    for mode in (None, "astar", "dstar"):
        p = AriaPlanner(small.goal, mode=mode)
        check_optimal(p.plan(small.grid, small.cost, small.start), small.grid, small.cost, small.start, small.goal)
        p.goal = medium.goal
        check_optimal(p.plan(medium.grid, medium.cost, medium.start), medium.grid, medium.cost, medium.start, medium.goal)


def test_stale_route_after_early_return():
    """Regression: an early return (start == goal) must not leave a stale cached
    route that is reused after a wall appeared on it."""
    a = generate("braided", "small", seed=3)
    g = a.grid.copy()
    cost = a.cost.astype(float)
    p = AriaPlanner(a.goal, mode="astar")
    r1 = p.plan(g, cost, a.start)
    assert r1.found
    x = r1.path[len(r1.path) // 2]
    g2 = g.copy()
    g2[x] = 1
    r2 = p.plan(g2, cost, a.goal)                               # rover at the goal, wall on the old route
    assert r2.path == [a.goal]
    s3 = r1.path[1]
    r3 = p.plan(g2, cost, s3)
    check_optimal(r3, g2, cost, s3, a.goal, "stale route")
    assert not any(g2[c] for c in r3.path)
    # same through the "unreachable" early return
    p = AriaPlanner(a.goal, mode="astar")
    r1 = p.plan(g, cost, a.start)
    g3 = g.copy()
    g3[r1.path[len(r1.path) // 2]] = 1
    walled = g3.copy()
    for nb in ((a.start[0] + 1, a.start[1]), (a.start[0] - 1, a.start[1]), (a.start[0], a.start[1] + 1), (a.start[0], a.start[1] - 1)):
        if nb != a.goal and nb != r1.path[1]:
            walled[nb] = 1
    walled[r1.path[1]] = 1
    r2 = p.plan(walled, cost, a.start)
    assert not r2.found
    r3 = p.plan(g3, cost, r1.path[1])
    check_optimal(r3, g3, cost, r1.path[1], a.goal, "stale after unreachable")


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        print(t.__name__)
        t()
    print(f"\nALL {len(tests)} TESTS PASSED")


if __name__ == "__main__":
    main()
