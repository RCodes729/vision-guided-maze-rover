"""Benchmarks for the report.   python benchmark.py   (about 2-4 minutes)

A. Known map, one-shot search: all 13 algorithms on every maze type
   -> which algorithm wins on which kind of maze
B. Unknown map (explore mode, grid level): the agent senses walls up to 2
   cells away and replans whenever its route is blocked.
   A* from scratch vs D* Lite (incremental) vs BFS vs ARIA* (hybrid)
C. Q-learning: episodes needed until the learned policy is optimal

Outputs go to results/: CSV files + PNG charts.
"""
import argparse
import csv
import os
import statistics as st
import time

import numpy as np

from ai import search
from ai.aria import AriaPlanner
from ai.dstar_lite import DStarLite
from ai.mazes import generate, TYPES
from ai.qlearning import QLearner

OUT = "results"
KEYS = list(search.ALGORITHMS)
NAMES = {k: v[2] for k, v in search.ALGORITHMS.items()}


# ---------------------------------------------------------------- A
def bench_known(n_mazes, sizes):
    rows = []
    for kind in TYPES:
        for size in sizes:
            for i in range(n_mazes):
                a = generate(kind, size, seed=1000 + i)
                res, opt = search.compare_all(a.grid, a.cost, a.start, a.goal)
                for k, r in res.items():
                    rows.append({"maze": kind, "size": size, "seed": a.seed, "algo": k, "status": r.status,
                                 "expanded": r.expanded, "max_frontier": r.max_frontier, "time_ms": round(r.time_ms, 4),
                                 "path_len": r.length, "path_cost": r.path_cost,
                                 "cost_ratio": round(r.path_cost / opt, 4) if r.found and opt else ""})
            print(f"  A  {kind:9s} {size:6s} done")
    return rows


def summarize_known(rows):
    out = []
    for kind in TYPES:
        for k in KEYS:
            sel = [r for r in rows if r["maze"] == kind and r["algo"] == k]
            ok = [r for r in sel if r["status"] == "found"]
            out.append({"maze": kind, "algo": k, "name": NAMES[k],
                        "success_rate": round(len(ok) / len(sel), 3),
                        "expanded_mean": round(st.mean(r["expanded"] for r in sel), 1),
                        "frontier_mean": round(st.mean(r["max_frontier"] for r in sel), 1),
                        "time_ms_mean": round(st.mean(r["time_ms"] for r in sel), 3),
                        "cost_ratio_mean": round(st.mean(r["cost_ratio"] for r in ok), 3) if ok else ""})
    return out


# ---------------------------------------------------------------- B
def sense(truth, belief, cell, rng=2):
    """Reveal walls within `rng` cells in the 4 directions (like the sonars)."""
    changes = []
    r, c = cell
    for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
        for k in range(1, rng + 1):
            rr, cc = r + dr * k, c + dc * k
            if not (0 <= rr < truth.shape[0] and 0 <= cc < truth.shape[1]):
                break
            if truth[rr, cc]:
                if not belief[rr, cc]:
                    belief[rr, cc] = 1
                    changes.append(((rr, cc), 1))
                break
    return changes


def explore_run(truth, cost, start, goal, method):
    belief = np.zeros_like(truth)
    belief[0, :] = belief[-1, :] = belief[:, 0] = belief[:, -1] = 1
    unit = np.ones_like(cost)
    pos = start
    sense(truth, belief, pos)
    expanded, replans, moves = 0, 0, 0
    t0 = time.perf_counter()
    d = None
    if method == "dstar":
        d = DStarLite(belief, unit, pos, goal)
        d.compute()
        expanded, replans = d.expanded, 1
        path = d.path()
    elif method == "aria":
        d = AriaPlanner(goal)
        r = d.plan(belief, unit, pos)
        expanded, replans = r.expanded, 1
        path = r.path
    else:
        fn = search.astar if method == "astar" else search.bfs
        r = fn(belief, unit, pos, goal)
        expanded += r.expanded
        replans += 1
        path = r.path
    while pos != goal and moves < 20 * truth.size:
        if not path:
            return None
        nxt = path[1]
        pos = nxt
        moves += 1
        changes = sense(truth, belief, pos)
        blocked = any(belief[p] for p in path[path.index(pos):])
        if method == "dstar":
            d.move_start(pos)
            if changes:
                before = d.expanded
                d.update_cells(changes)
                d.compute()
                expanded += d.expanded - before
                if blocked:
                    replans += 1
                path = d.path()
            else:
                path = path[path.index(pos):]
        elif method == "aria":
            if changes:
                r = d.plan(belief, unit, pos)
                expanded += r.expanded
                if blocked:
                    replans += 1
                path = r.path
            else:
                path = path[path.index(pos):]
        else:
            if blocked:
                fn = search.astar if method == "astar" else search.bfs
                r = fn(belief, unit, pos, goal)
                expanded += r.expanded
                replans += 1
                path = r.path
            else:
                path = path[path.index(pos):]
    return {"expanded": expanded, "replans": replans, "moves": moves, "time_ms": (time.perf_counter() - t0) * 1e3}


def bench_explore(n_mazes, sizes):
    rows = []
    for kind in ("perfect", "braided", "open", "rooms"):
        for size in sizes:
            for i in range(n_mazes):
                a = generate(kind, size, seed=2000 + i)
                for m in ("bfs", "astar", "dstar", "aria"):
                    r = explore_run(a.grid, a.cost, a.start, a.goal, m)
                    if r:
                        rows.append({"maze": kind, "size": size, "seed": a.seed, "method": m, **r})
            print(f"  B  {kind:9s} {size:6s} done")
    return rows


# ---------------------------------------------------------------- C
def bench_q(n_mazes, size, max_episodes=4000):
    rows, curves = [], {}
    for kind in ("perfect", "braided", "weighted", "rooms", "open"):
        for i in range(n_mazes):
            a = generate(kind, size, seed=3000 + i)
            opt = search.ucs(a.grid, a.cost, a.start, a.goal).path_cost
            q = QLearner(a.grid, a.cost, a.start, a.goal, seed=i)
            conv = None
            t0 = time.perf_counter()
            for done in range(0, max_episodes, 50):
                q.train(50, phase_total=max_episodes // 2, phase_done=done)
                p, ok = q.greedy_path()
                if ok and abs(search.path_cost(a.cost, p) - opt) < 1e-6 and conv is None:
                    conv = q.episode
                    break
            rows.append({"maze": kind, "seed": a.seed, "episodes_to_optimal": conv or "", "train_s": round(time.perf_counter() - t0, 2),
                         "free_cells": int((a.grid == 0).sum())})
            if i == 0:
                curves[kind] = [h[0] for h in q.history]
        print(f"  C  {kind:9s} done")
    return rows, curves


def write_csv(name, rows):
    if not rows:
        return
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def charts(summary, explore_rows, q_rows, curves):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing - skipping charts")
        return
    kinds = list(TYPES)
    # A1: heat map of nodes expanded relative to BFS
    M = np.zeros((len(KEYS), len(kinds)))
    for j, kind in enumerate(kinds):
        bfs = next(s for s in summary if s["maze"] == kind and s["algo"] == "bfs")["expanded_mean"]
        for i, k in enumerate(KEYS):
            M[i, j] = next(s for s in summary if s["maze"] == kind and s["algo"] == k)["expanded_mean"] / bfs
    fig, ax = plt.subplots(figsize=(8.5, 6))
    im = ax.imshow(np.log10(M), cmap="RdYlGn_r", vmin=-1, vmax=1.5)
    ax.set_xticks(range(len(kinds)), [TYPES[k]["name"].split(" (")[0] for k in kinds], rotation=25, ha="right")
    ax.set_yticks(range(len(KEYS)), [NAMES[k] for k in KEYS])
    for i in range(len(KEYS)):
        for j in range(len(kinds)):
            srate = next(s for s in summary if s["maze"] == kinds[j] and s["algo"] == KEYS[i])["success_rate"]
            ax.text(j, i, f"{M[i, j]:.2f}" + (" ✗" if srate < 0.5 else ""), ha="center", va="center", fontsize=8)
    ax.set_title("Nodes expanded relative to BFS (lower = less work)\n✗ = reaches the goal in < 50 % of mazes", fontsize=10)
    fig.colorbar(im, ax=ax, label="log10(ratio)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "A_expanded_vs_bfs.png"), dpi=150)
    plt.close(fig)
    # A2: path quality + success
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    w = 0.8 / len(kinds)
    for j, kind in enumerate(kinds):
        cr = [next(s for s in summary if s["maze"] == kind and s["algo"] == k)["cost_ratio_mean"] or 0 for k in KEYS]
        sr = [next(s for s in summary if s["maze"] == kind and s["algo"] == k)["success_rate"] * 100 for k in KEYS]
        x = np.arange(len(KEYS)) + j * w
        axes[0].bar(x, cr, w, label=TYPES[kind]["name"].split(" (")[0])
        axes[1].bar(x, sr, w)
    for ax, t in ((axes[0], "Path cost / optimal (1.0 = optimal)"), (axes[1], "Success rate %")):
        ax.set_xticks(np.arange(len(KEYS)) + 0.4, [NAMES[k].replace(" (Dijkstra)", "") for k in KEYS], rotation=60, ha="right", fontsize=8)
        ax.set_title(t)
        ax.grid(axis="y", alpha=0.3)
    axes[0].axhline(1, color="k", lw=0.8)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "A_quality_success.png"), dpi=150)
    plt.close(fig)
    # B: explore
    if explore_rows:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        kinds_b = sorted({r["maze"] for r in explore_rows}, key=list(TYPES).index)
        methods = [("bfs", "BFS (replan from scratch)"), ("astar", "A* (replan from scratch)"), ("dstar", "D* Lite (incremental)"), ("aria", "ARIA* (hybrid)")]
        for j, (m, label) in enumerate(methods):
            vals = [st.mean(r["expanded"] for r in explore_rows if r["maze"] == k and r["method"] == m) for k in kinds_b]
            ax.bar(np.arange(len(kinds_b)) + j * 0.2, vals, 0.2, label=label)
        ax.set_xticks(np.arange(len(kinds_b)) + 0.3, [TYPES[k]["name"].split(" (")[0] for k in kinds_b])
        ax.set_ylabel("total nodes expanded over the whole run")
        ax.set_yscale("log")
        ax.set_title("Exploring an unknown maze: total planning work")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "B_explore_replanning.png"), dpi=150)
        plt.close(fig)
    # C: Q-learning curves
    if curves:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        for kind, steps in curves.items():
            k = 25
            sm = np.convolve(steps, np.ones(k) / k, mode="valid")
            ax.plot(sm, label=TYPES[kind]["name"].split(" (")[0])
        ax.set_yscale("log")
        ax.set_xlabel("episode")
        ax.set_ylabel("steps to reach goal (moving avg)")
        ax.set_title("Q-learning: learning curves")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "C_qlearning_curves.png"), dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mazes", type=int, default=20, help="mazes per type and size")
    ap.add_argument("--sizes", nargs="+", default=["medium", "large"])
    ap.add_argument("--quick", action="store_true", help="small run for testing")
    args = ap.parse_args()
    if args.quick:
        args.mazes, args.sizes = 4, ["small"]
    os.makedirs(OUT, exist_ok=True)

    print("A. known map - all algorithms on all maze types")
    rows = bench_known(args.mazes, args.sizes)
    summary = summarize_known(rows)
    write_csv("A_known_raw.csv", rows)
    write_csv("A_known_summary.csv", summary)

    print("B. unknown map - replanning while exploring")
    ex = bench_explore(max(3, args.mazes // 2), args.sizes)
    write_csv("B_explore_raw.csv", ex)

    print("C. Q-learning")
    qrows, curves = bench_q(max(2, args.mazes // 4), args.sizes[0])
    write_csv("C_qlearning.csv", qrows)

    charts(summary, ex, qrows, curves)

    print("\n=== A. Mean nodes expanded (known map) ===")
    print(f"{'algorithm':24s}" + "".join(f"{k[:9]:>10s}" for k in TYPES))
    for k in KEYS:
        print(f"{NAMES[k]:24s}" + "".join(f"{next(s for s in summary if s['maze'] == kind and s['algo'] == k)['expanded_mean']:10.0f}" for kind in TYPES))
    print("\n=== A. Path cost / optimal  (success %) ===")
    for k in KEYS:
        cells = []
        for kind in TYPES:
            s = next(s for s in summary if s["maze"] == kind and s["algo"] == k)
            cells.append(f"{(s['cost_ratio_mean'] or 0):5.2f}({s['success_rate'] * 100:3.0f})")
        print(f"{NAMES[k]:24s}" + "".join(f"{c:>10s}" for c in cells))
    print("\n=== B. Unknown map: mean total nodes expanded / replans ===")
    for kind in sorted({r["maze"] for r in ex}, key=list(TYPES).index):
        line = f"{kind:9s}"
        for m in ("bfs", "astar", "dstar", "aria"):
            sel = [r for r in ex if r["maze"] == kind and r["method"] == m]
            line += f"   {m}: {st.mean(r['expanded'] for r in sel):8.0f} exp, {st.mean(r['replans'] for r in sel):5.1f} replans"
        print(line)
    print("\n=== C. Q-learning episodes until the policy is optimal ===")
    for kind in sorted({r["maze"] for r in qrows}, key=list(TYPES).index):
        sel = [r for r in qrows if r["maze"] == kind]
        conv = [r["episodes_to_optimal"] for r in sel if r["episodes_to_optimal"] != ""]
        print(f"{kind:9s} {st.mean(conv) if conv else float('nan'):7.0f} episodes  ({len(conv)}/{len(sel)} converged), "
              f"{st.mean(r['train_s'] for r in sel):.1f} s")
    print(f"\nCSV files and charts written to {OUT}/")


if __name__ == "__main__":
    main()
