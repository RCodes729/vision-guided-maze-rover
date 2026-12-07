"""Rover side: ESP32 firmware + the physics loop that drives the World.

The firmware only knows what a real ESP32 would know:
  * commands arriving over Wi-Fi (UDP, with delay and packet loss),
  * its wheel encoders (odometry), and
  * its three ultrasonic sensors (front / left / right).
It corrects its odometry with the camera pose that the laptop sends in every
command, follows the commanded waypoint with the fuzzy controller, stops when
something unexpected is right in front of it, and reports "scans" (sonar
readings taken at cell centres) so the laptop can map an unknown maze.
"""
import collections
import json
import math
import random
import socket
import threading
import time

import numpy as np

from sim import config as C
from sim.fuzzy import controller
from sim.world import wrap, cell_of, cell_center

PX = 64.0                     # fuzzy controller works in "64 px per cell" units
AXIS_THETA = {0: -math.pi / 2, 1: 0.0, 2: math.pi / 2, 3: math.pi}   # N E S W


def theta_axis(theta):
    """Nearest grid axis (0=N,1=E,2=S,3=W) and the angular error to it."""
    k = int(round(theta / (math.pi / 2))) % 4      # 0:E 1:S 2:W 3:N
    axis = (k + 1) % 4
    return axis, abs(wrap(theta - AXIS_THETA[axis]))


class Firmware:
    def __init__(self):
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.rx.bind((C.HOST, C.PORT_CMD))
        self.rx.setblocking(False)
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addr = (C.HOST, C.PORT_TELEM)
        self.reset()

    def reset(self):
        self.pending = []
        self.cmd = None
        self.cmd_rx_real = 0.0
        self.est = None                 # onboard pose estimate (x, y, theta)
        self.path = []
        self.path_ver = -1
        self.latencies = []
        self.replan_lat = []
        self.obs_events = []            # (t_real, cell, path_ver_at_placement)
        self.last_alert = 0.0
        self.scanned = {}
        self.sonar = (C.SONAR_MAX, C.SONAR_MAX, C.SONAR_MAX)
        self.alert = False
        self.fuzzy = None
        self.hist = collections.deque(maxlen=3000)   # (sim_t, x, y, theta) odometry history
        self.stall_t = 0.0
        self.recover_until = -1.0
        self.progress_ref = None

    def send(self, obj):
        try:
            self.tx.sendto(json.dumps(obj).encode(), self.addr)
        except OSError:
            pass

    # ---------------------------------------------------------- Wi-Fi in
    def receive(self):
        now = time.time()
        while True:
            try:
                data, _ = self.rx.recvfrom(65535)
            except (BlockingIOError, InterruptedError):
                break
            except (ConnectionResetError, OSError):
                break
            if random.random() < C.NET_DROP:
                continue
            try:
                self.pending.append((now + C.NET_DELAY_MS / 1000.0, json.loads(data.decode())))
            except ValueError:
                pass
        ready = [m for t, m in self.pending if t <= now]
        self.pending = [(t, m) for t, m in self.pending if t > now]
        for m in ready:
            if m.get("type") != "cmd":
                continue
            if self.cmd is not None and m["seq"] <= self.cmd["seq"] and m.get("epoch") == self.cmd.get("epoch"):
                continue
            self.cmd = m
            self.cmd_rx_real = now
            self.latencies.append((now - m["t_sent"]) * 1000.0)
            self.latencies = self.latencies[-60:]
            if m.get("pose"):
                self._fuse(m["pose"], m.get("pose_t"))
            if m.get("path_ver") != self.path_ver:
                self.path_ver = m.get("path_ver")
                self.path = [tuple(p) for p in m.get("path", [])]
                for ev in list(self.obs_events):
                    t_obs, cell, ver0 = ev
                    if self.path_ver != ver0 and cell not in self.path:
                        self.replan_lat.append(round((now - t_obs) * 1000.0, 1))
                        self.replan_lat = self.replan_lat[-50:]
                        self.obs_events.remove(ev)

    def _fuse(self, cam, cam_t):
        """Camera correction with latency compensation: the camera pose is
        from time cam_t; compare it with our odometry estimate at that same
        moment and shift the current estimate by the difference."""
        if self.est is None or cam_t is None or not self.hist:
            self.est = tuple(cam)
            return
        old = min(self.hist, key=lambda h: abs(h[0] - cam_t))
        if abs(old[0] - cam_t) > 0.3:
            self.est = tuple(cam)
            return
        # complementary filter: trust the camera for position, blend the
        # (noisier, +-4 deg) camera heading with the smoother wheel odometry
        dx, dy = 0.6 * (cam[0] - old[1]), 0.6 * (cam[1] - old[2])
        dth = 0.35 * wrap(cam[2] - old[3])
        x, y, th = self.est
        self.est = (x + dx, y + dy, wrap(th + dth))
        self.hist = collections.deque(((t, hx + dx, hy + dy, wrap(hth + dth)) for t, hx, hy, hth in self.hist),
                                      maxlen=self.hist.maxlen)

    def obstacle_placed(self, cell):
        if self.path and tuple(cell) in self.path:
            self.obs_events.append((time.time(), tuple(cell), self.path_ver))

    # ---------------------------------------------------------- control
    def control(self, world, dt):
        # odometry from wheel encoders (wheel rotation, NOT ground truth:
        # slip and mud make it drift; the camera pose in each command fixes it)
        if self.est is not None:
            x, y, th = self.est
            v = (world.wl + world.wr) / 2
            om = (world.wl - world.wr) / C.WHEEL_BASE
            th = wrap(th + om * dt)
            self.est = (x + v * math.cos(th) * dt, y + v * math.sin(th) * dt, th)
            self.hist.append((world.sim_t + dt, *self.est))

        front = world.sonar(0.0)
        left = world.sonar(-math.pi / 2)
        right = world.sonar(math.pi / 2)
        self.sonar = (front, left, right)
        self.alert = False
        cmd = self.cmd
        if cmd is None or self.est is None or time.time() - self.cmd_rx_real > 0.6 or cmd.get("stop"):
            return 0.0, 0.0
        self._scan(world)
        x, y, th = self.est
        tx, ty = cmd["target"]
        wp_dist = math.hypot(tx - x, ty - y)
        herr = math.degrees(wrap(math.atan2(ty - y, tx - x) - th))
        centering = (right - left) if (left < 1.0 and right < 1.0) else 0.0
        omega, v, self.fuzzy = controller(herr, centering * PX, (front - C.ROVER_RADIUS) * PX,
                                          cmd["dist_end"] * PX, C.MAX_WHEEL_SPEED)
        if wp_dist < 0.08 and cmd.get("final"):
            v, omega = 0.0, 0.0
        clearance = front - C.ROVER_RADIUS
        if clearance < C.FRONT_STOP and front < wp_dist + 0.25 and abs(herr) < 30:
            v = 0.0
            self.alert = True
            now = time.time()
            if now - self.last_alert > 0.3:
                self.last_alert = now
                axis, _ = theta_axis(th)
                r, c = cell_of(x, y)
                dr, dc = ((-1, 0), (0, 1), (1, 0), (0, -1))[axis]
                self.send({"type": "alert", "t": now, "cell": [r, c], "ahead": [r + dr, c + dc]})
        v, omega = self._stall_guard(world, v, omega)
        vl = v + omega * C.WHEEL_BASE / 2
        vr = v - omega * C.WHEEL_BASE / 2
        k = C.MAX_WHEEL_SPEED / max(abs(vl), abs(vr), C.MAX_WHEEL_SPEED)
        return vl * k, vr * k

    def _stall_guard(self, world, v, omega):
        """Bumper logic: if we push forward but do not move for 0.5 s, the
        rover is rubbing a wall corner -> back up briefly, then continue."""
        t = world.sim_t
        if t < self.recover_until:
            return -0.5, 0.0
        x, y, _ = self.est
        if v > 0.3:
            if self.progress_ref is None:
                self.progress_ref = (t, x, y)
            elif t - self.progress_ref[0] > 0.5:
                if math.hypot(x - self.progress_ref[1], y - self.progress_ref[2]) < 0.04:
                    self.recover_until = t + 0.35
                    self.progress_ref = None
                    return -0.5, 0.0
                self.progress_ref = (t, x, y)
        else:
            self.progress_ref = None
        return v, omega

    def _scan(self, world):
        """At a cell centre and aligned with the grid: report the 3 sonars."""
        x, y, th = self.est
        r, c = cell_of(x, y)
        cx, cy = cell_center((r, c))
        axis, aerr = theta_axis(th)
        if math.hypot(x - cx, y - cy) > 0.15 or aerr > math.radians(8):
            return
        key = (r, c, axis)
        now = world.sim_t
        if now - self.scanned.get(key, -1e9) < 1.0:
            return
        self.scanned[key] = now
        f, l, rr = self.sonar
        self.send({"type": "scan", "cell": [r, c], "axis": axis, "f": round(f, 3), "l": round(l, 3), "r": round(rr, 3)})

    def telemetry(self, world):
        cpx = C.CELL_CM
        self.send({
            "type": "telem", "t": time.time(),
            "sonar_cm": [round(s * cpx, 1) for s in self.sonar],
            "speed_cms": round((world.wl + world.wr) / 2 * cpx, 1),
            "cmd_latency_ms": round(float(np.mean(self.latencies[-30:])), 2) if self.latencies else None,
            "replan_latency_ms": self.replan_lat[-30:],
            "est": [round(v, 3) for v in self.est] if self.est else None,
            "alert": self.alert,
            "enc_v": round((world.wl + world.wr) / 2, 4),            # wheel-encoder speed, cells/s
            "enc_odo": round(world.enc_odo, 4),                       # cells driven according to the wheel encoders
            "sim_t": round(world.sim_t, 4),
            "contacts": world.scrapes + world.bumps,                  # IMU shock counter (wall contact)
        })


class SimLoop(threading.Thread):
    """Steps physics + firmware at a fixed rate, scaled by world.time_scale."""

    def __init__(self, world, firmware):
        super().__init__(daemon=True)
        self.world, self.fw = world, firmware
        self.running = True
        world.sim_t = 0.0

    def run(self):
        last = time.time()
        t_tel = 0.0
        sub = 1.0 / 120
        while self.running:
            now = time.time()
            real_dt = min(0.1, now - last)
            last = now
            self.fw.receive()
            sim_dt = real_dt * self.world.time_scale
            n = max(1, int(math.ceil(sim_dt / sub)))
            for _ in range(n):
                dt = sim_dt / n
                with self.world.lock:
                    cl, cr = self.fw.control(self.world, dt)
                    self.world.step(dt, cl, cr)
                    self.world.sim_t += dt
            if now - t_tel > 0.05:
                t_tel = now
                self.fw.telemetry(self.world)
            time.sleep(0.004)
