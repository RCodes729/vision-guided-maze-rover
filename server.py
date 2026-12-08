"""Vision-Guided Maze Rover - 3D edition. Start with:   python server.py

Starts everything locally:
  * the simulated world + rover firmware (sim thread)
  * the AI brain (vision + search / exploration / Q-learning)
  * a small web server (Python standard library only) that serves the landing
    page at http://localhost:8000 and the 3D simulator at /app, and streams
    live state to it.
"""
import argparse
import json
import mimetypes
import os
import random
import re
import socket
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from ai import search
from ai.brain import Brain
from ai.mazes import generate, TYPES, SIZES, _reachable
from sim import config as C
from sim.rover import Firmware, SimLoop
from sim.world import World, cell_of

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RESULT_NAME = re.compile(r"^[A-Za-z0-9_\-]+\.png$")      # no slashes, dots or encodings: no path traversal


class App:
    def __init__(self, kind="braided", size="medium", seed=None, hazards=True):
        self.hazards = hazards
        self.arena = generate(kind, size, seed, hazards)
        self.world = World(self.arena, seed=1)
        self.fw = Firmware()
        self.sim = SimLoop(self.world, self.fw)
        self.brain = Brain(self.world)
        self.sim.start()
        self.brain.start()
        self.lock = threading.Lock()

    # ------------------------------------------------------------ actions
    def action(self, a):
        act = a.get("action")
        b, w = self.brain, self.world
        with self.lock:
            if act == "new_maze":
                b.pause()
                self.hazards = bool(a.get("hazards", self.hazards))
                self.arena = generate(a.get("kind", "braided"), a.get("size", "medium"), a.get("seed"), self.hazards)
                with w.lock:
                    w.load(self.arena)
                    self.fw.reset()
                b.vision.last_px = None
                b.new_arena()
            elif act == "set_mode":
                b.set_mode(a["mode"])
                self._reset_rover()
            elif act == "set_algo":
                if a["algo"] in search.ALGORITHMS:
                    b.set_algo(a["algo"])
            elif act == "start":
                b.start_run()
            elif act == "pause":
                b.pause()
            elif act == "reset":
                b.reset_run()
                self._reset_rover()
            elif act == "obstacle":
                cell = (int(a["r"]), int(a["c"]))
                on = cell not in w.obstacles
                if w.set_obstacle(cell, on) and on:
                    self.fw.obstacle_placed(cell)
            elif act == "random_obstacle":
                return self._random_obstacle()
            elif act == "clear_obstacles":
                w.clear_obstacles()
            elif act == "speed":
                w.time_scale = max(0.25, min(4.0, float(a["value"])))
            elif act == "set_risk":
                b.set_risk(a.get("weight"), a.get("learn"))
            elif act == "forget_risk":
                b.forget_risk()
            elif act == "compare":
                b.run_compare()
            elif act == "train_q":
                b.train_q(int(a.get("episodes", 1500)))
            else:
                return {"ok": False, "error": f"unknown action {act}"}
        return {"ok": True}

    def _reset_rover(self):
        with self.world.lock:
            self.world.reset_rover()
            self.fw.reset()
        self.brain.vision.last_px = None

    def _random_obstacle(self):
        """Drop a box on the planned route 2-5 cells ahead, keeping the goal reachable."""
        w, b = self.world, self.brain
        path = list(b.path)
        if b.pose is None:
            return {"ok": False, "error": "rover not visible"}
        rc = cell_of(b.pose[0], b.pose[1])
        i = path.index(rc) if rc in path else 0
        cands = path[i + 2:i + 6]
        random.shuffle(cands)
        cands += path[i + 6:-1]
        if not cands:   # no route yet: anywhere free near the straight line to the goal
            truth = w.truth()
            cands = [(r, c) for r in range(1, w.G - 1) for c in range(1, w.G - 1) if not truth[r, c]]
            random.shuffle(cands)
        for cell in cands:
            if cell == self.arena.goal:
                continue
            if w.set_obstacle(cell, True):
                if _reachable(w.truth(), rc, self.arena.goal):
                    self.fw.obstacle_placed(cell)
                    return {"ok": True, "cell": list(cell)}
                w.set_obstacle(cell, False)
        return {"ok": False, "error": "no place for an obstacle that keeps the goal reachable"}

    # ------------------------------------------------------------ data for the UI
    def maze_payload(self):
        w = self.world
        d = self.arena.to_json()
        d["map_version"] = w.map_version
        d["obstacles"] = [list(o) for o in sorted(w.obstacles)]
        return d

    def live(self):
        w = self.world
        snap = w.snapshot()
        return {"t": time.time(), "rover": snap, "time_scale": w.time_scale, "sim_t": round(w.sim_t, 2),
                "map_version": w.map_version, "obstacles": [list(o) for o in sorted(w.obstacles)],
                "brain": self.brain.state()}

    @staticmethod
    def catalog():
        algos = [{"key": k, "group": v[1], "name": v[2], "desc": v[3]} for k, v in search.ALGORITHMS.items()]
        return {"algorithms": algos, "mazes": TYPES, "sizes": list(SIZES)}


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _json(self, obj, code=200):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _file(self, path):
            full = os.path.normpath(os.path.join(WEB, path))
            if not full.startswith(WEB) or not os.path.isfile(full):
                self.send_error(404)
                return
            with open(full, "rb") as f:
                data = f.read()
            ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
            if full.endswith(".js"):
                ctype = "text/javascript"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _result_png(self, name):
            """Benchmark charts for the landing page: plain file names ending in .png only."""
            if not RESULT_NAME.fullmatch(name):
                self.send_error(404)
                return
            full = os.path.join(RESULTS, name)
            if not os.path.isfile(full):
                self.send_error(404)
                return
            with open(full, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            u = urlparse(self.path)
            p = u.path
            b = app.brain
            if p == "/":
                return self._file("landing.html")
            if p in ("/app", "/app/", "/index.html"):
                return self._file("index.html")
            if p.startswith("/static/"):
                return self._file(p[len("/static/"):])
            if p.startswith("/results/"):
                return self._result_png(p[len("/results/"):])
            if p == "/api/catalog":
                return self._json(app.catalog())
            if p == "/api/maze":
                return self._json(app.maze_payload())
            if p == "/api/live":
                return self._json(app.live())
            if p == "/api/plan":
                return self._json(b.plan_payload())
            if p == "/api/belief":
                return self._json(b.belief_payload())
            if p == "/api/risk":
                return self._json(b.risk_payload())
            if p == "/api/q":
                return self._json(b.q_payload())
            if p == "/api/compare":
                return self._json({"version": b.compare_version, "compare": b.compare})
            if p == "/api/compare_viz":
                key = parse_qs(u.query).get("algo", [""])[0]
                return self._json(b.compare_results.get(key) or {})
            if p == "/api/history":
                return self._json(b.history)
            if p == "/events":
                return self._events()
            if p == "/camera.mjpg":
                return self._mjpeg()
            self.send_error(404)

        def do_POST(self):
            if urlparse(self.path).path != "/api/action":
                return self.send_error(404)
            n = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                return self._json(app.action(body))
            except Exception as e:                 # report errors to the UI instead of crashing
                return self._json({"ok": False, "error": str(e)}, 400)

        def _events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while True:
                    msg = "data: " + json.dumps(app.live()) + "\n\n"
                    self.wfile.write(msg.encode())
                    self.wfile.flush()
                    time.sleep(1.0 / C.STATE_HZ)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

        def _mjpeg(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while True:
                    jpg = app.brain.debug_jpeg
                    if jpg:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                         str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                        self.wfile.flush()
                    time.sleep(0.12)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

    return Handler


class ExclusiveHTTPServer(ThreadingHTTPServer):
    """On Windows SO_REUSEADDR lets a second server bind a port that is already
    listening, so use SO_EXCLUSIVEADDRUSE there and refuse to share the port."""
    allow_reuse_address = not hasattr(socket, "SO_EXCLUSIVEADDRUSE")

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=C.HTTP_PORT)
    ap.add_argument("--maze", default="braided", choices=list(TYPES))
    ap.add_argument("--size", default="medium", choices=list(SIZES))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-hazards", action="store_true", help="no hidden slick patches in generated arenas")
    ap.add_argument("--cmd-port", type=int, default=C.PORT_CMD, help="UDP port brain -> rover (default %(default)s)")
    ap.add_argument("--telem-port", type=int, default=C.PORT_TELEM, help="UDP port rover -> brain (default %(default)s)")
    args = ap.parse_args()
    C.PORT_CMD, C.PORT_TELEM = args.cmd_port, args.telem_port     # read by Firmware and Brain

    try:
        app = App(args.maze, args.size, args.seed, hazards=not args.no_hazards)
    except C.PortInUse as e:
        sys.exit(f"ERROR: {e}")
    try:
        server = ExclusiveHTTPServer(("127.0.0.1", args.port), make_handler(app))
    except OSError as e:
        sys.exit(f"ERROR: HTTP port {args.port} is already in use - is another Maze Rover window open? "
                 f"Close it or start with --port <other> ({e})")
    server.daemon_threads = True
    url = f"http://localhost:{args.port}"
    print(f"Maze Rover running at {url}   (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.brain.close()
        app.sim.running = False
        server.server_close()


if __name__ == "__main__":
    main()
