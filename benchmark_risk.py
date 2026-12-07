"""Benchmarks for the risk-aware planner and the experience-learned risk map.

   python benchmark_risk.py            (about 5-8 minutes, runs the real simulator)
   python benchmark_risk.py --quick    (offline part only, a few seconds)

A. Safety weight sweep (offline, grid level)
   For every maze type: what does a safer route cost in extra length?
   -> trade-off table + chart (path length overhead vs. safety score)

B. Learning from experience (full simulator: physics, camera, UDP link)
   Arenas contain HIDDEN slick patches (they look like normal floor). Three runs per arena:
     baseline : learning off
     lap 1    : learning on, empty memory  (rover meets the patches, learns, replans)
     lap 2    : same arena again, memory kept (rover avoids what hurt it)
   Metrics: seconds spent on slick, wall scrapes, run time.

Outputs go to results/: CSV files + PNG charts.
"""
import argparse
import csv
import json
import os
import statistics as st
import subprocess
import sys
import time
import urllib.request

import numpy as np

from ai import search
from ai.mazes import generate, TYPES
from ai.risk import RiskModel

OUT = "results"
PORT = 8791
BASE = f"http://127.0.0.1:{PORT}"


# ------------------------------------------------------------------ A: safety weight sweep
def part_a():
    rows = []
    weights = [0, 0.5, 1, 2, 3]
    for kind in ("perfect", "braided", "open", "weighted", "rooms", "trap"):
        for seed in range(1, 9):
            a = generate(kind, "medium", seed)
            rm = RiskModel(a.grid.shape[0])
            base = {}
            for w in weights:
                rm.weight = float(w)
                cost = rm.effective_cost(a.grid, a.cost)
                r = search.run("astar", a.grid, cost, a.start, a.goal)
                if not r.found:
                    continue
                rm.weight = 0
                n_tight = sum(1 for p in r.path[1:] if _tight(a.grid, p))
                row = {"maze": kind, "seed": seed, "weight": w, "length": r.length,
                       "terrain_cost": round(search.path_cost(a.cost, r.path), 1),
                       "safety": rm.path_safety(a.grid, a.cost, r.path), "tight_cells": n_tight}
                base.setdefault(w, row)
                rows.append(row)
    write_csv("D_safety_sweep_raw.csv", rows)
    # summary: mean over seeds, relative to w = 0
    summ = []
    for kind in ("perfect", "braided", "open", "weighted", "rooms", "trap"):
        r0 = [r for r in rows if r["maze"] == kind and r["weight"] == 0]
        for w in weights:
            rw = [r for r in rows if r["maze"] == kind and r["weight"] == w]
            if not rw or not r0:
                continue
            m0 = st.mean(r["length"] for r in r0)
            summ.append({"maze": kind, "weight": w,
                         "length": round(st.mean(r["length"] for r in rw), 1),
                         "length_overhead_pct": round(100 * (st.mean(r["length"] for r in rw) / m0 - 1), 1),
                         "safety": round(st.mean(r["safety"] for r in rw), 1),
                         "tight_cells": round(st.mean(r["tight_cells"] for r in rw), 1)})
    write_csv("D_safety_sweep_summary.csv", summ)
    print("\nA. Safety weight sweep (mean over 8 medium arenas)")
    print(f"  {'maze':9s} {'w':>4s} {'path':>6s} {'overhead':>9s} {'safety':>7s} {'tight cells':>12s}")
    for s in summ:
        print(f"  {s['maze']:9s} {s['weight']:4.1f} {s['length']:6.1f} {s['length_overhead_pct']:8.1f}% {s['safety']:6.1f}% {s['tight_cells']:12.1f}")
    plot_a(summ)
    return summ


def _tight(grid, p):
    r, c = p
    return sum(grid[r + dr, c + dc] for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))) >= 2


def plot_a(summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for kind in ("perfect", "braided", "open", "weighted", "rooms", "trap"):
        pts = [s for s in summ if s["maze"] == kind]
        ax.plot([p["length_overhead_pct"] for p in pts], [p["safety"] for p in pts], "o-", label=TYPES[kind]["name"])
        for p in pts:
            ax.annotate(f"w={p['weight']:g}", (p["length_overhead_pct"], p["safety"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("extra path length vs. shortest route (%)")
    ax.set_ylabel("route safety score (%)")
    ax.set_title("Safer routes cost extra distance - the weight slider moves along each curve")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "D_safety_tradeoff.png"), dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ B: learning in the simulator
def get(path):
    with urllib.request.urlopen(BASE + path, timeout=15) as r:
        return json.loads(r.read())


def post(**body):
    req = urllib.request.Request(BASE + "/api/action", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def run_once(timeout=150):
    n0 = len(get("/api/history"))
    post(action="reset")
    time.sleep(0.4)
    post(action="start")
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = get("/api/history")
        if len(h) > n0:
            return h[-1]
        time.sleep(0.25)
    post(action="pause")
    return None


def part_b(seeds_per_kind=3):
    proc = subprocess.Popen([sys.executable, "server.py", "--no-browser", "--port", str(PORT)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rows = []
    try:
        for _ in range(80):
            try:
                get("/api/catalog")
                break
            except Exception:
                time.sleep(0.25)
        post(action="speed", value=4)
        print("\nB. Learning from experience (hidden slick patches, A*, small arenas)")
        print(f"  {'arena':14s} {'run':9s} {'result':14s} {'slick s':>8s} {'scrapes':>8s} {'time s':>7s}")
        for kind in ("braided", "open", "rooms", "weighted"):
            for seed in range(1, seeds_per_kind + 1):
                post(action="new_maze", kind=kind, size="small", seed=seed * 3 + 1, hazards=True)
                hid = len(get("/api/maze")["hidden_hazards"])
                if not hid:
                    continue
                post(action="set_algo", algo="astar")
                for label, learn, forget in (("baseline", False, True), ("lap 1", True, True), ("lap 2", True, False)):
                    if forget:
                        post(action="forget_risk")
                    post(action="set_risk", weight=0, learn=learn)
                    h = run_once()
                    if h is None:
                        continue
                    row = {"maze": kind, "seed": seed * 3 + 1, "hidden_cells": hid, "run": label,
                           "result": h["result"], "slick_s": h["slick_s"], "scrapes": h["scrapes"],
                           "time_s": h["time_s"], "distance_m": h["distance_m"], "replans": h["replans"]}
                    rows.append(row)
                    print(f"  {kind + ' #' + str(seed * 3 + 1):14s} {label:9s} {h['result'][:14]:14s} {h['slick_s']:8.2f} {h['scrapes']:8d} {h['time_s']:7.1f}")
                write_csv("D_learning_raw.csv", rows)
    finally:
        proc.terminate()
    if rows:
        summarize_b(rows)


def summarize_b(rows):
    summ = []
    for run in ("baseline", "lap 1", "lap 2"):
        rr = [r for r in rows if r["run"] == run]
        ok = [r for r in rr if r["result"].startswith("goal")]
        summ.append({"run": run, "arenas": len(rr), "reached_goal": len(ok),
                     "slick_s_mean": round(st.mean(r["slick_s"] for r in rr), 2),
                     "scrapes_mean": round(st.mean(r["scrapes"] for r in rr), 1),
                     "time_s_mean": round(st.mean(r["time_s"] for r in rr), 1)})
    write_csv("D_learning_summary.csv", summ)
    print("\n  Summary (mean over arenas)")
    for s in summ:
        print(f"  {s['run']:9s} arenas={s['arenas']:2d} goal={s['reached_goal']:2d} slick={s['slick_s_mean']:6.2f}s scrapes={s['scrapes_mean']:7.1f} time={s['time_s_mean']:6.1f}s")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
    cols = ["#9aa7b4", "#f5a524", "#42d07c"]
    for ax, key, title in zip(axs, ("slick_s_mean", "scrapes_mean", "time_s_mean"),
                              ("seconds on hidden slick", "wall scrapes", "run time (s)")):
        ax.bar([s["run"] for s in summ], [s[key] for s in summ], color=cols)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Experience-learned risk: the second lap avoids what hurt the first", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "D_learning.png"), dpi=130)
    plt.close(fig)


def write_csv(name, rows):
    if not rows:
        return
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="offline part only")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    part_a()
    if not args.quick:
        part_b(args.seeds)
