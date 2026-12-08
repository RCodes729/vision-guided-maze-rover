"""End-to-end test without a browser: starts the server, drives the rover in
every mode through the same HTTP API the 3D interface uses, and prints the
run history.   Usage:  python tests/smoke_test.py
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return json.loads(r.read())


def post(**body):
    req = urllib.request.Request(BASE + "/api/action", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def run_until_done(timeout, obstacle_every=None, label=""):
    post(action="start")
    t0 = time.time()
    t_obs = time.time()
    while time.time() - t0 < timeout:
        live = get("/api/live")
        b = live["brain"]
        if not b["running"] and b["status"] not in ("starting",) and time.time() - t0 > 1:
            break
        if obstacle_every and time.time() - t_obs > obstacle_every:
            t_obs = time.time()
            post(action="random_obstacle")
        time.sleep(0.25)
    live = get("/api/live")
    b = live["brain"]
    m = b["metrics"]
    print(f"  {label:38s} status={b['status'][:40]:40s} replans={m['replans']:3d} "
          f"expanded={m['expanded_total']:6d} replan_lat={m['replan_latency_ms'][-3:]} bumps={live['rover']['bumps']}")
    return b


def main():
    env = dict(os.environ)
    proc = subprocess.Popen([sys.executable, "server.py", "--no-browser", "--port", str(PORT), "--seed", "7",
                             "--cmd-port", "5205", "--telem-port", "5206"],   # own UDP ports: runs next to a demo on 5105/5106
                            cwd=ROOT, env=env)
    try:
        for _ in range(50):
            try:
                get("/api/catalog")
                break
            except Exception:
                time.sleep(0.2)
        cat = get("/api/catalog")
        print("algorithms:", [a["key"] for a in cat["algorithms"]])
        assert "aria" in [a["key"] for a in cat["algorithms"]] and len(cat["algorithms"]) == 13
        assert any(a["group"] == "Hybrid" for a in cat["algorithms"])
        post(action="speed", value=4)

        print("PLAN mode (camera sees the maze)")
        for kind, algo, obs in (("braided", "astar", 3.0), ("braided", "dstar", 3.0),
                                ("braided", "aria", 3.0), ("perfect", "aria", None),
                                ("weighted", "ucs", None), ("trap", "hill", None), ("open", "greedy", None)):
            post(action="new_maze", kind=kind, size="small", seed=11)
            post(action="set_mode", mode="plan")
            post(action="set_algo", algo=algo)
            time.sleep(0.6)
            b = run_until_done(60, obs, f"{kind}/{algo}{' +obstacles' if obs else ''}")
            if algo == "aria":
                assert b["status"].startswith("goal"), f"ARIA* plan run did not reach the goal: {b['status']}"

        print("COMPARE all algorithms on the current map")
        post(action="new_maze", kind="rooms", size="medium", seed=5)
        time.sleep(0.6)
        post(action="compare")
        comp = get("/api/compare")["compare"]
        for row in comp["table"]:
            print(f"  {row['name']:24s} {row['status']:7s} expanded={row['expanded']:6d} cost={row['path_cost']}")
        viz = get("/api/compare_viz?algo=bibfs")
        assert viz and viz["order"], "compare viz missing"

        print("RISK-AWARE planning + learned risk")
        post(action="new_maze", kind="braided", size="small", seed=3, hazards=True)
        hid = get("/api/maze")["hidden_hazards"]
        assert hid, "expected hidden slick patches on a braided arena"
        post(action="set_mode", mode="plan")
        post(action="set_algo", algo="astar")
        post(action="set_risk", weight=1.5, learn=True)
        post(action="forget_risk")
        time.sleep(0.6)
        run_until_done(90, None, "risk lap 1 (learning)")
        r1 = get("/api/risk")
        assert r1["rows"] and any(v > 0.25 for row in r1["learned"] for v in row), "nothing was learned"
        post(action="reset")
        b = run_until_done(90, None, "risk lap 2 (memory kept)")
        assert b["status"].startswith("goal"), b["status"]
        live = get("/api/live")
        print(f"     hidden cells={len(hid)}  learned tiles={live['brain']['risk']['learned_cells']}  "
              f"safety={live['brain']['risk']['path_safety']}%  slick_s(lap 2)={live['rover']['slick_s']}")
        post(action="compare")
        row = get("/api/compare")["compare"]["table"][0]
        assert "safety" in row

        print("EXPLORE mode (unknown maze)")
        for algo in ("astar", "dstar", "aria", "bfs"):
            post(action="new_maze", kind="braided", size="small", seed=3)
            post(action="set_mode", mode="explore")
            post(action="set_algo", algo=algo)
            time.sleep(0.6)
            b = run_until_done(120, None, f"explore braided/{algo}")
            if algo == "aria":
                assert b["status"].startswith("goal"), f"ARIA* explore run did not reach the goal: {b['status']}"
            bel = get("/api/belief")
            print(f"     belief: {len(bel['walls'])} walls mapped, {len(bel['seen'])} cells seen")

        print("Q-LEARNING mode")
        post(action="new_maze", kind="braided", size="small", seed=9)
        post(action="set_mode", mode="qlearn")
        time.sleep(0.6)
        run_until_done(120, None, "qlearn braided")
        q = get("/api/q")
        print(f"     episodes={q['progress'].get('episode')} converged={q['progress'].get('converged')} "
              f"policy cells={len(q['policy'])}")

        # camera stream + static files
        with urllib.request.urlopen(BASE + "/camera.mjpg", timeout=5) as r:
            chunk = r.read(2000)
            assert b"--frame" in chunk, "mjpeg stream broken"
        for f in ("/", "/app", "/index.html", "/static/app.js", "/static/style.css", "/static/theme.css",
                  "/static/landing.css", "/static/landing.js", "/static/hero3d.js", "/results/E2_dynamic.png"):
            try:
                urllib.request.urlopen(BASE + f, timeout=5).read()
            except Exception as e:
                print("  static file problem:", f, e)
        # landing page at "/", simulator at "/app" and "/index.html"
        landing = urllib.request.urlopen(BASE + "/", timeout=5).read().decode()
        assert "Vision-Guided" in landing and 'id="world"' in landing, "landing page missing at /"
        for f in ("/app", "/index.html"):
            page = urllib.request.urlopen(BASE + f, timeout=5).read().decode()
            assert 'id="btn-start"' in page, f"simulator page missing at {f}"

        print("\nRUN HISTORY")
        for h in get("/api/history"):
            print(f"  {h['mode']:8s} {h['maze']:9s} {h['algo']:22s} {h['result']:28s} t={h['time_s']:6.1f}s "
                  f"dist={h['distance_m']:5.2f}m replans={h['replans']:3d} expanded={h['expanded_total']}")
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
