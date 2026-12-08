"""Benchmark E for the report: ARIA* (hybrid planner).   python benchmark_aria.py   (about 1-2 minutes)

E1. Known map, one-shot: ARIA* vs A*, A* + AC-3, D* Lite on all 6 maze types
    (medium + large, 20 seeds): nodes expanded, time, and the optimality rate
    (path cost == Uniform-Cost cost, must be 100 %).
E2. Dynamic: obstacles appear and disappear along the route and learned risk
    raises the cost of route cells; the planner replans after every event.
    Total work of A* from scratch, D* Lite (rebuilt when costs change, as
    brain.py did before ARIA*), and ARIA*. All methods see the same states.
E3. Which mode the adaptive switch chose per maze type, with the measured
    dead-end ratio / openness and the work of each forced mode (this is the
    data the switch thresholds in ai/aria.py were picked from).

Outputs go to results/: E_*.csv and E1_known_map.png, E2_dynamic.png.
Use --quick for a small run.
"""
import argparse
import csv
import os
import random
import statistics as st
import time

import numpy as np

from ai import search
from ai.aria import AriaPlanner, analyze
from ai.dstar_lite import DStarLite
from ai.mazes import generate, TYPES

OUT = "results"
TOL = 1e-3
KINDS = list(TYPES)
SHORT = {k: TYPES[k]["name"].split(" (")[0] for k in KINDS}


def write_csv(name, rows):
    if rows:
        with open(os.path.join(OUT, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def same_cost(a, b):
    return abs(a - b) <= TOL * max(1.0, b)


# ------------------------------------------------------------------ E1
E1_ALGOS = [("astar", "A*"), ("astar_ac3", "A* + AC-3"), ("dstar", "D* Lite"), ("aria", "ARIA*")]


def bench_known(n, sizes):
    rows = []
    for kind in KINDS:
        for size in sizes:
            for i in range(n):
                a = generate(kind, size, seed=5000 + i)
                opt = search.ucs(a.grid, a.cost, a.start, a.goal)
                for key, name in E1_ALGOS:
                    best_t = 1e18
                    for _ in range(3):                    # best of 3 for timing
                        r = search.run(key, a.grid, a.cost, a.start, a.goal)
                        best_t = min(best_t, r.time_ms)
                    rows.append({"maze": kind, "size": size, "seed": a.seed, "algo": key, "found": int(r.found),
                                 "expanded": r.expanded, "time_ms": round(best_t, 4), "path_cost": round(r.path_cost, 4),
                                 "optimal_cost": round(opt.path_cost, 4),
                                 "optimal": int(r.found and same_cost(r.path_cost, opt.path_cost)),
                                 "note": r.note if key == "aria" else ""})
        print(f"  E1 {kind:9s} done")
    return rows


# ------------------------------------------------------------------ E2
def make_scenario(a, rng, n_events):
    """Scripted run along the optimal route. Returns a list of states
    (grid, cost, start) the planner is asked to solve, one per event."""
    grid = a.grid.copy()
    cost = a.cost.astype(np.float64)
    start, goal = a.start, a.goal
    states = [(grid.copy(), cost.copy(), start)]
    obstacles = []
    for _ in range(n_events):
        ref = search.ucs(grid, cost, start, goal)
        if not ref.found or len(ref.path) < 6:
            break
        path = ref.path
        start = path[min(len(path) - 3, rng.randint(1, 3))]            # the rover drives a few cells
        path = path[path.index(start):]
        r = rng.random()
        if r < 0.40:                                                   # obstacle on the route
            cell = path[min(len(path) - 2, rng.randint(2, 8))]
            if cell not in (start, goal):
                grid[cell] = 1
                if search.ucs(grid, cost, start, goal).found:
                    obstacles.append(cell)
                else:
                    grid[cell] = 0
        elif r < 0.80:                                                 # learned risk on route cells ahead
            for cell in rng.sample(path[1:], min(len(path) - 1, rng.randint(1, 3))):
                cost[cell] += 12.0 * rng.uniform(0.3, 1.0)
        elif obstacles:                                                # an obstacle is removed again
            grid[obstacles.pop(rng.randrange(len(obstacles)))] = 0
        states.append((grid.copy(), cost.copy(), start))
    return states


def replay(method, states, goal):
    """Total (expanded, time_ms, replan-only expanded, optimal %) of one method over the states."""
    exp = t_ms = exp_replans = 0
    ok = 0
    d = None
    planner = AriaPlanner(goal, mode={"aria_astar": "astar", "aria_dstar": "dstar"}.get(method)) \
        if method.startswith("aria") else None
    for i, (grid, cost, start) in enumerate(states):
        ref = search.ucs(grid, cost, start, goal)
        t0 = time.perf_counter()
        if method == "astar":
            r = search.astar(grid, cost, start, goal)
            e, path = r.expanded, r.path
        elif method == "dstar_rebuild":
            if d is None or not np.array_equal(d.cost, cost):          # brain.py: costs changed -> rebuild
                d = DStarLite(grid, cost, start, goal)
                before = 0
            else:
                before = d.expanded
                d.move_start(start)
                ch = [((int(r_), int(c_)), int(grid[r_, c_])) for r_, c_ in zip(*np.nonzero(grid != d.grid))]
                d.update_cells(ch)
            d.compute()
            path = d.path()
            e = d.expanded - before
        else:
            r = planner.plan(grid, cost, start)
            e, path = r.expanded, r.path
        t_ms += (time.perf_counter() - t0) * 1e3
        exp += e
        if i:
            exp_replans += e
        pc = search.path_cost(cost, path) if path else None
        ok += int((pc is None and not ref.found) or (pc is not None and ref.found and same_cost(pc, ref.path_cost)))
    return exp, t_ms, exp_replans, ok, len(states)


E2_METHODS = [("astar", "A* from scratch"), ("dstar_rebuild", "D* Lite (rebuild on cost change)"), ("aria", "ARIA*"),
              ("aria_astar", "ARIA* forced A* mode"), ("aria_dstar", "ARIA* forced D* mode")]


def bench_dynamic(n, sizes, n_events):
    rows, feats = [], []
    for kind in KINDS:
        for size in sizes:
            for i in range(n):
                a = generate(kind, size, seed=7000 + i)
                rng = random.Random(a.seed * 13 + 5)
                states = make_scenario(a, rng, n_events)
                for key, name in E2_METHODS:
                    exp, t_ms, exp_r, ok, total = replay(key, states, a.goal)
                    rows.append({"maze": kind, "size": size, "seed": a.seed, "method": key, "states": total,
                                 "expanded": exp, "expanded_replans": exp_r, "time_ms": round(t_ms, 2),
                                 "optimal_states": ok})
                p = AriaPlanner(a.goal)
                p.plan(a.grid, a.cost, a.start)
                feats.append({"maze": kind, "size": size, "seed": a.seed, "dead_end_ratio": round(p.dead_end_ratio, 4),
                              "openness": round(p.openness, 4), "pruned_ratio": round(p.pruned_ratio, 4), "mode": p.mode})
        print(f"  E2 {kind:9s} done")
    return rows, feats


# ------------------------------------------------------------------ charts
def charts(e1, e2):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing - skipping charts")
        return
    # E1
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    w = 0.2
    for j, (key, name) in enumerate(E1_ALGOS):
        for ax, col in ((axes[0], "expanded"), (axes[1], "time_ms")):
            vals = [st.mean(r[col] for r in e1 if r["maze"] == k and r["algo"] == key) for k in KINDS]
            ax.bar(np.arange(len(KINDS)) + j * w, vals, w, label=name)
    for ax, t in ((axes[0], "Mean nodes expanded (known map)"), (axes[1], "Mean time per search (ms)")):
        ax.set_xticks(np.arange(len(KINDS)) + 1.5 * w, [SHORT[k] for k in KINDS], rotation=20, ha="right")
        ax.set_title(t)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    opt = 100.0 * sum(r["optimal"] for r in e1 if r["algo"] == "aria") / max(1, sum(1 for r in e1 if r["algo"] == "aria"))
    fig.suptitle(f"E1: one-shot search on a known map (ARIA* optimal in {opt:.0f} % of runs)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "E1_known_map.png"), dpi=150)
    plt.close(fig)
    # E2
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    methods = E2_METHODS[:3]
    for j, (key, name) in enumerate(methods):
        for ax, col in ((axes[0], "expanded"), (axes[1], "time_ms")):
            vals = [st.mean(r[col] for r in e2 if r["maze"] == k and r["method"] == key) for k in KINDS]
            ax.bar(np.arange(len(KINDS)) + j * 0.27, vals, 0.27, label=name)
    for ax, t in ((axes[0], "Total nodes expanded over a dynamic run"), (axes[1], "Total planning time (ms)")):
        ax.set_xticks(np.arange(len(KINDS)) + 0.27, [SHORT[k] for k in KINDS], rotation=20, ha="right")
        ax.set_title(t)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("E2: obstacles appear/disappear and learned risk raises costs along the route")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "E2_dynamic.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20, help="mazes per type and size for E1")
    ap.add_argument("--dyn-seeds", type=int, default=8, help="mazes per type and size for E2/E3")
    ap.add_argument("--events", type=int, default=30, help="obstacle / risk events per dynamic run")
    ap.add_argument("--sizes", nargs="+", default=["medium", "large"])
    ap.add_argument("--quick", action="store_true", help="small run for testing")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.dyn_seeds, args.events, args.sizes = 3, 2, 12, ["small"]
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    print("E1. known map, one-shot")
    e1 = bench_known(args.seeds, args.sizes)
    print("E2. dynamic replanning")
    e2, feats = bench_dynamic(args.dyn_seeds, args.sizes, args.events)
    write_csv("E1_known_raw.csv", e1)
    write_csv("E2_dynamic_raw.csv", e2)

    # ---- E3 summary
    e3 = []
    for kind in KINDS:
        f = [x for x in feats if x["maze"] == kind]
        modes = [x["mode"] for x in f]
        row = {"maze": kind, "pruned_ratio": round(st.mean(x["pruned_ratio"] for x in f), 4), "dead_end_ratio": round(st.mean(x["dead_end_ratio"] for x in f), 4),
               "openness": round(st.mean(x["openness"] for x in f), 4),
               "astar_mode_share": round(modes.count("astar") / len(modes), 2),
               "chosen": "A* mode" if modes.count("astar") * 2 > len(modes) else "D* Lite mode"}
        for key in ("aria_astar", "aria_dstar", "aria", "astar", "dstar_rebuild"):
            row["dyn_" + key] = round(st.mean(r["expanded"] for r in e2 if r["maze"] == kind and r["method"] == key), 1)
            row["dyn_ms_" + key] = round(st.mean(r["time_ms"] for r in e2 if r["maze"] == kind and r["method"] == key), 1)
        e3.append(row)
    write_csv("E3_mode_choice.csv", e3)
    charts(e1, e2)

    # ---- summaries
    e1s = []
    for kind in KINDS:
        for key, name in E1_ALGOS:
            sel = [r for r in e1 if r["maze"] == kind and r["algo"] == key]
            e1s.append({"maze": kind, "algo": key, "expanded_mean": round(st.mean(r["expanded"] for r in sel), 1),
                        "time_ms_mean": round(st.mean(r["time_ms"] for r in sel), 3),
                        "optimal_rate": round(100.0 * sum(r["optimal"] for r in sel) / len(sel), 1)})
    write_csv("E1_known_summary.csv", e1s)
    e2s = []
    for kind in KINDS:
        for key, name in E2_METHODS:
            sel = [r for r in e2 if r["maze"] == kind and r["method"] == key]
            e2s.append({"maze": kind, "method": key, "expanded_mean": round(st.mean(r["expanded"] for r in sel), 1),
                        "expanded_replans_mean": round(st.mean(r["expanded_replans"] for r in sel), 1),
                        "time_ms_mean": round(st.mean(r["time_ms"] for r in sel), 2),
                        "optimal_state_rate": round(100.0 * sum(r["optimal_states"] for r in sel) / sum(r["states"] for r in sel), 1)})
    write_csv("E2_dynamic_summary.csv", e2s)

    print("\n=== E1. Known map: mean nodes expanded | mean time ms | optimal % (medium+large) ===")
    print(f"{'maze':10s}" + "".join(f"{n:>26s}" for _, n in E1_ALGOS))
    for kind in KINDS:
        line = f"{kind:10s}"
        for key, _ in E1_ALGOS:
            s = next(x for x in e1s if x["maze"] == kind and x["algo"] == key)
            line += f"{s['expanded_mean']:11.1f} {s['time_ms_mean']:7.2f}ms {s['optimal_rate']:4.0f}%"
        print(line)
    tot = {key: [r for r in e1 if r["algo"] == key] for key, _ in E1_ALGOS}
    print("optimal over all E1 runs: " + ", ".join(
        f"{n} {sum(r['optimal'] for r in tot[k])}/{len(tot[k])}" for k, n in E1_ALGOS))

    print("\n=== E2. Dynamic: mean total nodes expanded | total time ms | paths optimal % ===")
    print(f"{'maze':10s}" + "".join(f"{n[:24]:>28s}" for _, n in E2_METHODS[:3]))
    for kind in KINDS:
        line = f"{kind:10s}"
        for key, _ in E2_METHODS[:3]:
            s = next(x for x in e2s if x["maze"] == kind and x["method"] == key)
            line += f"{s['expanded_mean']:11.1f} {s['time_ms_mean']:8.1f}ms {s['optimal_state_rate']:5.1f}%"
        print(line)
    for key, name in E2_METHODS:
        sel = [r for r in e2 if r["method"] == key]
        print(f"  all runs: {name:34s} expanded {sum(r['expanded'] for r in sel):9d}  time {sum(r['time_ms'] for r in sel) / 1e3:7.2f} s  "
              f"optimal states {sum(r['optimal_states'] for r in sel)}/{sum(r['states'] for r in sel)}")

    print("\n=== E3. Switch decision per maze type (initial map) ===")
    print(f"{'maze':10s}{'pruned':>8s}{'dead ends':>10s}{'openness':>10s}{'A* share':>10s}  {'chosen':14s}  dynamic work (nodes | ms): forced A* | forced D* | adaptive")
    for r in e3:
        print(f"{r['maze']:10s}{r['pruned_ratio'] * 100:7.1f}%{r['dead_end_ratio'] * 100:9.1f}%{r['openness'] * 100:9.1f}%{r['astar_mode_share']:10.2f}  {r['chosen']:14s}  "
              f"{r['dyn_aria_astar']:8.1f} {r['dyn_ms_aria_astar']:6.1f} | {r['dyn_aria_dstar']:8.1f} {r['dyn_ms_aria_dstar']:6.1f} | {r['dyn_aria']:8.1f} {r['dyn_ms_aria']:6.1f}")
    print(f"\nFiles written to {OUT}/ (E_*.csv via E1_/E2_/E3_ prefixes, E1_known_map.png, E2_dynamic.png); {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
