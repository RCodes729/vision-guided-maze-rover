"""The simulated physical world: arena, obstacles, rover physics, ultrasonic
sensors and the overhead camera image. This replaces the real hardware.

World coordinates are in cells: the centre of cell (r, c) is (x, y) = (c + .5, r + .5).
Heading theta: 0 = east (+x), pi/2 = south (+y, screen-down), i.e. clockwise
on screen is positive.
"""
import math
import random
import threading

import cv2
import numpy as np

from sim import config as C

# camera colours (BGR)
COL_FLOOR = (232, 232, 232)
COL_WALL = (55, 55, 55)
COL_OBST = (40, 40, 170)
COL_MUD = (45, 75, 115)
COL_SAND = (120, 200, 225)
COL_START = (225, 215, 190)
COL_GOAL = (170, 225, 170)
COL_ROVER = (240, 210, 170)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def cell_center(cell):
    return cell[1] + 0.5, cell[0] + 0.5


def cell_of(x, y):
    return int(math.floor(y)), int(math.floor(x))


class World:
    def __init__(self, arena, seed=0):
        self.lock = threading.RLock()
        self.rng = random.Random(seed)
        self.nprng = np.random.default_rng(seed)
        from ai.vision import marker_image
        self.marker = marker_image(C.ARUCO_ID, 240)
        self.time_scale = 1.0
        self.load(arena)

    # ------------------------------------------------------------ arena
    def load(self, arena):
        with self.lock:
            self.arena = arena
            self.G = arena.grid.shape[0]
            self.obstacles = set()
            self.map_version = getattr(self, "map_version", 0) + 1
            self._truth = None
            self.cam_cell = int(max(36, min(64, C.CAM_TARGET_PX // self.G)))
            self._bg = None
            self._noise = None
            self.reset_rover()

    def reset_rover(self):
        with self.lock:
            self.x, self.y = cell_center(self.arena.start)
            r, c = self.arena.start
            g = self.truth()
            # face an open direction (prefer east, then south, north, west)
            for th, (dr, dc) in ((0.0, (0, 1)), (math.pi / 2, (1, 0)), (-math.pi / 2, (-1, 0)), (math.pi, (0, -1))):
                if not g[r + dr, c + dc]:
                    self.theta = th
                    break
            self.wl = self.wr = 0.0
            self.bumps = 0
            self.scrapes = 0
            self.odom = 0.0
            self.slick_time = 0.0
            self.enc_odo = 0.0                      # integral of the wheel-encoder speed (cells, signed)
            self.slick_entries = 0
            self._on_slick = False

    def truth(self):
        if self._truth is None:
            g = self.arena.grid.copy()
            for cell in self.obstacles:
                g[cell] = 1
            self._truth = g
        return self._truth

    def set_obstacle(self, cell, on):
        with self.lock:
            r, c = cell
            if not (0 < r < self.G - 1 and 0 < c < self.G - 1) or self.arena.grid[r, c]:
                return False
            if on:
                if cell in (self.arena.goal, cell_of(self.x, self.y)):
                    return False
                # do not drop a box on top of the rover body
                cx, cy = cell_center(cell)
                if abs(cx - self.x) < 0.5 + C.ROVER_RADIUS and abs(cy - self.y) < 0.5 + C.ROVER_RADIUS:
                    return False
                self.obstacles.add(cell)
            else:
                self.obstacles.discard(cell)
            self._truth = None
            self._bg = None
            self.map_version += 1
            return True

    def clear_obstacles(self):
        with self.lock:
            self.obstacles.clear()
            self._truth = None
            self._bg = None
            self.map_version += 1

    # ------------------------------------------------------------ physics
    def collides(self, x, y):
        g = self.truth()
        R = C.ROVER_RADIUS
        for r in range(int(math.floor(y - R)), int(math.floor(y + R)) + 1):
            for c in range(int(math.floor(x - R)), int(math.floor(x + R)) + 1):
                if r < 0 or c < 0 or r >= self.G or c >= self.G or g[r, c]:
                    nx = min(max(x, c), c + 1)
                    ny = min(max(y, r), r + 1)
                    if (x - nx) ** 2 + (y - ny) ** 2 < R * R:
                        return True
        return False

    def terrain_cost(self):
        r, c = cell_of(self.x, self.y)
        return float(self.arena.cost[r, c])

    def step(self, dt, cmd_l, cmd_r):
        with self.lock:
            a = min(1.0, dt / C.MOTOR_TAU)
            self.wl += a * (cmd_l - self.wl)
            self.wr += a * (cmd_r - self.wr)
            grip = C.TERRAIN_GRIP.get(self.terrain_cost(), 0.5)
            on_slick = cell_of(self.x, self.y) in self.arena.slick      # hidden hazard: ground truth only the physics knows
            if on_slick:
                grip = min(grip, C.SLICK_GRIP)
                self.slick_time += dt
                if not self._on_slick:
                    self.slick_entries += 1
            self._on_slick = on_slick
            vl = self.wl * grip * (1 + self.nprng.normal(0, C.WHEEL_SLIP_STD))
            vr = self.wr * grip * (1 + self.nprng.normal(0, C.WHEEL_SLIP_STD))
            v = (vl + vr) / 2
            omega = (vl - vr) / C.WHEEL_BASE
            if on_slick:
                omega += self.nprng.normal(0, C.SLICK_YAW_STD)
            nth = wrap(self.theta + omega * dt)
            nx = self.x + v * math.cos(nth) * dt
            ny = self.y + v * math.sin(nth) * dt
            if self.collides(nx, ny):
                # slide along the wall if only one direction is blocked
                if abs(v) > 0.05:
                    self.scrapes += 1
                if not self.collides(nx, self.y):
                    ny = self.y
                elif not self.collides(self.x, ny):
                    nx = self.x
                else:
                    nx, ny = self.x, self.y
                    if abs(v) > 0.05:
                        self.bumps += 1
                        # forward drive stalls against the wall, turning still works
                        d = (self.wl - self.wr) / 2
                        self.wl, self.wr = d, -d
            self.enc_odo += (self.wl + self.wr) / 2 * dt
            self.odom += math.hypot(nx - self.x, ny - self.y)
            self.x, self.y = nx, ny
            self.theta = nth

    def sonar(self, rel_angle, noisy=True):
        """Exact ray cast (DDA grid traversal). Returns distance in cells
        from the rover centre to the first blocked cell, capped at SONAR_MAX."""
        g = self.truth()
        ang = self.theta + rel_angle
        dx, dy = math.cos(ang), math.sin(ang)
        x, y = self.x, self.y
        r, c = cell_of(x, y)
        step_c = 1 if dx > 0 else -1
        step_r = 1 if dy > 0 else -1
        t_dx = abs(1.0 / dx) if abs(dx) > 1e-9 else float("inf")
        t_dy = abs(1.0 / dy) if abs(dy) > 1e-9 else float("inf")
        t_x = ((c + 1 - x) if dx > 0 else (x - c)) * t_dx if abs(dx) > 1e-9 else float("inf")
        t_y = ((r + 1 - y) if dy > 0 else (y - r)) * t_dy if abs(dy) > 1e-9 else float("inf")
        d = 0.0
        while d < C.SONAR_MAX:
            if t_x < t_y:
                d, t_x, c = t_x, t_x + t_dx, c + step_c
            else:
                d, t_y, r = t_y, t_y + t_dy, r + step_r
            if r < 0 or c < 0 or r >= self.G or c >= self.G or g[r, c]:
                break
        d = min(d, C.SONAR_MAX)
        if noisy:
            if self.rng.random() < C.SONAR_DROPOUT:
                return C.SONAR_MAX
            d = max(0.0, d + self.nprng.normal(0, C.SONAR_NOISE_STD))
        return d

    # ------------------------------------------------------------ camera
    def _background(self):
        if self._bg is None:
            k, G = self.cam_cell, self.G
            img = np.empty((G * k, G * k, 3), np.uint8)
            img[:] = COL_FLOOR
            cost, grid = self.arena.cost, self.arena.grid
            for r in range(G):
                for c in range(G):
                    col = None
                    if grid[r, c]:
                        col = COL_WALL
                    elif (r, c) in self.obstacles:
                        col = COL_OBST
                    elif (r, c) == self.arena.goal:
                        col = COL_GOAL
                    elif (r, c) == self.arena.start:
                        col = COL_START
                    elif cost[r, c] >= 5:
                        col = COL_MUD
                    elif cost[r, c] >= 2:
                        col = COL_SAND
                    if col:
                        img[r * k:(r + 1) * k, c * k:(c + 1) * k] = col
            self._bg = img
            n = img.shape
            self._noise = [self.nprng.integers(0, C.CAM_NOISE + 1, n, dtype=np.uint8) for _ in range(4)]
        return self._bg

    def camera_frame(self):
        """What the overhead camera sees right now (with sensor noise)."""
        with self.lock:
            img = self._background().copy()
            k = self.cam_cell
            cx, cy = self.x * k, self.y * k
            cv2.circle(img, (int(round(cx)), int(round(cy))), int(C.ROVER_RADIUS * k), COL_ROVER, -1, cv2.LINE_AA)
            s = C.MARKER_SIZE * k / 2
            ct, st = math.cos(self.theta), math.sin(self.theta)
            local = [(-s, -s), (s, -s), (s, s), (-s, s)]
            dst = np.float32([[cx + lx * ct - ly * st, cy + lx * st + ly * ct] for lx, ly in local])
            m = self.marker.shape[0]
            H = cv2.getPerspectiveTransform(np.float32([[0, 0], [m, 0], [m, m], [0, m]]), dst)
            R = int(C.ROVER_RADIUS * k) + 3
            x0, y0 = int(cx) - R, int(cy) - R
            size = 2 * R
            T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
            patch = cv2.warpPerspective(self.marker, T @ H, (size, size))
            mask = cv2.warpPerspective(np.full_like(self.marker, 255), T @ H, (size, size))
            roi = img[y0:y0 + size, x0:x0 + size]
            p = patch[:roi.shape[0], :roi.shape[1]]
            a = (mask[:roi.shape[0], :roi.shape[1]].astype(np.float32) / 255.0)[..., None]
            roi[:] = (roi * (1 - a) + p[..., None] * a).astype(np.uint8)
            na, nb = self.rng.sample(self._noise, 2)
            t_capture = getattr(self, "sim_t", 0.0)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        return cv2.subtract(cv2.add(img, na), nb), t_capture

    def snapshot(self):
        with self.lock:
            return {"x": round(self.x, 4), "y": round(self.y, 4), "theta": round(self.theta, 4),
                    "wl": round(self.wl, 3), "wr": round(self.wr, 3), "bumps": self.bumps, "scrapes": self.scrapes,
                    "slick_s": round(self.slick_time, 2), "slick_entries": self.slick_entries,
                    "odom_m": round(self.odom * C.CELL_CM / 100, 2),
                    "terrain": self.terrain_cost()}
