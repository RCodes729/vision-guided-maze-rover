"""All tunable parameters. World units: 1.0 = one grid cell (think 20 cm)."""

import os
import socket

CELL_CM = 20.0

# ---------------- Rover (2WD differential drive) ----------------
ROVER_RADIUS = 0.33
WHEEL_BASE = 0.55
MAX_WHEEL_SPEED = 2.2      # cells / s
MOTOR_TAU = 0.12           # s, first-order motor lag
WHEEL_SLIP_STD = 0.04      # 4 % per-wheel noise
TERRAIN_GRIP = {1.0: 1.0, 2.0: 0.65, 5.0: 0.35}   # speed factor on floor / sand / mud
SLICK_GRIP = 0.40         # hidden low-grip patches (oil / loose gravel): look like normal floor
SLICK_YAW_STD = 0.9        # rad/s random yaw kicks while on a slick patch
MARKER_SIZE = 0.50         # ArUco marker side, in cells
ARUCO_ID = 7

# ---------------- Ultrasonic sensors ----------------
SONAR_MAX = 2.5            # cells (~50 cm)
SONAR_NOISE_STD = 0.03
SONAR_DROPOUT = 0.02
FRONT_STOP = 0.40          # clearance (cells) in front of the body -> emergency stop

# ---------------- Overhead camera ----------------
CAM_FPS = 30
CAM_TARGET_PX = 1100       # frame size is about this many pixels
CAM_NOISE = 6              # +/- gray levels of sensor noise

# ---------------- Wi-Fi link (UDP) ----------------
HOST = "127.0.0.1"
# Ports can be changed per run (server.py --cmd-port/--telem-port) or by the
# environment variables MAZE_CMD_PORT / MAZE_TELEM_PORT, so two instances can run side by side.
PORT_CMD = int(os.environ.get("MAZE_CMD_PORT", 5105))      # brain  -> rover firmware
PORT_TELEM = int(os.environ.get("MAZE_TELEM_PORT", 5106))  # rover  -> brain
NET_DELAY_MS = 8
NET_DROP = 0.01



class PortInUse(OSError):
    pass


def bind_udp(sock, port, host=None):
    """Bind a UDP socket EXCLUSIVELY. On Windows SO_REUSEADDR would let a second
    process bind the same port and steal datagrams, so SO_EXCLUSIVEADDRUSE is used
    there; elsewhere a plain bind already refuses a port that is in use."""
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        sock.bind((host or HOST, port))
    except OSError as e:
        raise PortInUse(f"UDP port {port} is already in use - is another Maze Rover window open? "
                        f"Close it or start with --cmd-port/--telem-port ({e})") from e


# ---------------- Web UI ----------------
HTTP_PORT = 8000
STATE_HZ = 20
