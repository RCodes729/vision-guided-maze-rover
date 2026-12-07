"""Perception layer: overhead camera image -> rover pose + map.

1. ArUco marker on the rover -> position (x, y) and heading.
   Searched first in a small window around the last known pose (fast),
   then in the whole frame if it was lost.
2. Map: every grid cell is classified by its average colour (rover body masked
   out) with a nearest-prototype classifier: floor / wall / obstacle / mud /
   sand / start / goal  ->  occupancy grid + terrain cost grid.
"""
import math

import cv2
import numpy as np

PROTOTYPES = {                     # BGR mean colour as the camera sees it
    "floor": (232, 232, 232), "wall": (55, 55, 55), "obstacle": (40, 40, 170),
    "mud": (45, 75, 115), "sand": (120, 200, 225), "start": (225, 215, 190), "goal": (170, 225, 170),
}
NAMES = list(PROTOTYPES)
PROTO = np.array([PROTOTYPES[n] for n in NAMES], np.float32)
BLOCKED = np.array([n in ("wall", "obstacle") for n in NAMES])
COST = np.array([5.0 if n == "mud" else 2.0 if n == "sand" else 1.0 for n in NAMES], np.float32)


def _dict():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def marker_image(marker_id, size):
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(_dict(), marker_id, size)
    return cv2.aruco.drawMarker(_dict(), marker_id, size)


class Vision:
    def __init__(self, marker_id, rover_radius_cells):
        self.marker_id = marker_id
        self.rover_r = rover_radius_cells
        if hasattr(cv2.aruco, "ArucoDetector"):
            self._det = cv2.aruco.ArucoDetector(_dict(), cv2.aruco.DetectorParameters())
            self._detect = self._det.detectMarkers
        else:
            params = cv2.aruco.DetectorParameters_create()
            self._detect = lambda g: cv2.aruco.detectMarkers(g, _dict(), parameters=params)
        self.last_px = None          # last pose in pixels
        self.corners = None
        self.lost_frames = 0

    def _find(self, gray, x0=0, y0=0):
        corners, ids, _ = self._detect(gray)
        if ids is None:
            return None
        for cr, i in zip(corners, ids.flatten()):
            if int(i) == self.marker_id:
                pts = cr.reshape(4, 2) + np.float32([x0, y0])
                return pts
        return None

    def locate(self, frame, cell_px):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        pts = None
        if self.last_px is not None:
            w = int(cell_px * 2.2)
            x0 = max(0, int(self.last_px[0]) - w)
            y0 = max(0, int(self.last_px[1]) - w)
            roi = gray[y0:y0 + 2 * w, x0:x0 + 2 * w]
            pts = self._find(roi, x0, y0)
        if pts is None:
            pts = self._find(gray)
        if pts is None:
            self.lost_frames += 1
            if self.lost_frames > 10:
                self.last_px = None
            return None
        self.lost_frames = 0
        c = pts.mean(axis=0)
        front = (pts[1] + pts[2]) / 2.0          # marker +x axis = rover forward
        theta = math.atan2(front[1] - c[1], front[0] - c[0])
        self.last_px = (float(c[0]), float(c[1]))
        self.corners = pts
        return float(c[0]) / cell_px, float(c[1]) / cell_px, theta

    def classify(self, frame, G, cell_px, pose):
        """Returns (grid uint8, cost float32, label index array)."""
        img = frame.astype(np.float32)
        mask = np.ones(frame.shape[:2], np.float32)
        if pose is not None:
            cv2.circle(mask, (int(pose[0] * cell_px), int(pose[1] * cell_px)),
                       int((self.rover_r + 0.08) * cell_px), 0.0, -1)
        num = cv2.resize(img * mask[..., None], (G, G), interpolation=cv2.INTER_AREA)
        den = cv2.resize(mask, (G, G), interpolation=cv2.INTER_AREA)[..., None]
        mean = num / np.maximum(den, 1e-3)
        d = ((mean[:, :, None, :] - PROTO[None, None]) ** 2).sum(-1)
        lab = d.argmin(-1)
        grid = BLOCKED[lab].astype(np.uint8)
        cost = COST[lab]
        return grid, cost, lab

    def debug_view(self, frame, pose, cell_px, path=None, width=480):
        view = frame.copy()
        if path:
            pts = np.int32([[(c + 0.5) * cell_px, (r + 0.5) * cell_px] for r, c in path])
            cv2.polylines(view, [pts], False, (200, 140, 0), max(2, cell_px // 12), cv2.LINE_AA)
        if pose is not None and self.corners is not None:
            cv2.polylines(view, [np.int32(self.corners)], True, (0, 200, 0), 3)
            x, y = pose[0] * cell_px, pose[1] * cell_px
            L = cell_px * 0.9
            cv2.arrowedLine(view, (int(x), int(y)), (int(x + L * math.cos(pose[2])), int(y + L * math.sin(pose[2]))),
                            (0, 0, 255), 3, tipLength=0.3)
        s = width / view.shape[1]
        view = cv2.resize(view, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        label = "ArUco id 7: TRACKED" if pose is not None else "ArUco: searching..."
        cv2.putText(view, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(view, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 120, 0) if pose else (0, 0, 200), 1, cv2.LINE_AA)
        return view
