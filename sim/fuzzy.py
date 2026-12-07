"""Fuzzy-logic motion controller (runs "on the rover", i.e. the ESP32 firmware).

Distances are expressed in "px" where 64 px = 1 grid cell (the firmware
converts from cells before calling controller()).

Syllabus mapping: Week 13 - Fuzzy logic.

Inputs
  heading_err : angle between rover heading and the target vector sent by the
                laptop, in degrees (-180..180). Positive = target is clockwise.
  centering   : right_sonar - left_sonar (px). Positive = rover is closer to
                the LEFT wall -> should drift right. Only trusted when both
                side walls are within range (otherwise it is set to 0).
  front       : front sonar clearance (px).
  dist        : distance to the current waypoint (px).

Outputs
  omega : turn rate command (rad/s)
  v     : forward speed (px/s)

Inference: zero-order Takagi-Sugeno (rule consequents are constants,
defuzzification = weighted average). AND = min.
"""
import math


def tri(x, a, b, c):
    """Triangular membership function with feet a, c and peak b.
    a == b or b == c give left/right shoulders."""
    if x <= a:
        return 1.0 if a == b else 0.0
    if x >= c:
        return 1.0 if b == c else 0.0
    if x < b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


# ---- membership functions -------------------------------------------------
HEADING = {             # degrees
    "NB": (-180, -180, -45),
    "NS": (-60, -20, 0),
    "Z":  (-12, 0, 12),
    "PS": (0, 20, 60),
    "PB": (45, 180, 180),
}
CENTER = {              # px, right - left
    "RIGHT_CLOSE": (-40, -40, 0),   # negative -> right wall is closer
    "CENTERED":    (-10, 0, 10),
    "LEFT_CLOSE":  (0, 40, 40),     # positive -> left wall is closer
}
FRONT = {"NEAR": (0, 0, 60), "FAR": (30, 120, 120)}
DIST = {"CLOSE": (0, 0, 40), "AWAY": (20, 80, 80)}

# ---- rule base: steering --------------------------------------------------
# (heading term, centering term) -> omega (rad/s)
# Large heading errors dominate (turn on the spot); when roughly aligned, the
# centering term nudges the rover away from the closer wall.
STEER_RULES = {
    ("NB", "LEFT_CLOSE"): -3.0, ("NB", "CENTERED"): -3.0, ("NB", "RIGHT_CLOSE"): -3.0,
    ("NS", "LEFT_CLOSE"): -0.8, ("NS", "CENTERED"): -1.2, ("NS", "RIGHT_CLOSE"): -1.6,
    ("Z",  "LEFT_CLOSE"):  0.6, ("Z",  "CENTERED"):  0.0, ("Z",  "RIGHT_CLOSE"): -0.6,
    ("PS", "LEFT_CLOSE"):  1.6, ("PS", "CENTERED"):  1.2, ("PS", "RIGHT_CLOSE"):  0.8,
    ("PB", "LEFT_CLOSE"):  3.0, ("PB", "CENTERED"):  3.0, ("PB", "RIGHT_CLOSE"):  3.0,
}
# Positive omega = turn clockwise on screen (towards the rover's right side).
# Left wall close -> turn right (+), right wall close -> turn left (-).

# ---- rule base: speed -----------------------------------------------------
# (|heading| term, front term, dist term) -> v (fraction of max)
SPEED_RULES = [
    (("Z",), "FAR", "AWAY", 1.0),
    (("Z",), "FAR", "CLOSE", 0.55),
    (("Z",), "NEAR", None, 0.25),
    (("PS", "NS"), "FAR", None, 0.45),
    (("PS", "NS"), "NEAR", None, 0.15),
    (("PB", "NB"), None, None, 0.0),     # big error -> rotate in place
]


def controller(heading_err_deg, centering_px, front_px, dist_px, v_max):
    h = {k: tri(heading_err_deg, *p) for k, p in HEADING.items()}
    cz = {k: tri(max(-40, min(40, centering_px)), *p) for k, p in CENTER.items()}
    fr = {k: tri(min(front_px, 120), *p) for k, p in FRONT.items()}
    di = {k: tri(min(dist_px, 80), *p) for k, p in DIST.items()}

    # steering (Sugeno weighted average)
    num = den = 0.0
    for (hk, ck), out in STEER_RULES.items():
        w = min(h[hk], cz[ck])
        num += w * out
        den += w
    omega = num / den if den > 1e-9 else 0.0

    # speed
    num = den = 0.0
    for hks, fk, dk, out in SPEED_RULES:
        w = max(h[k] for k in hks)
        if fk:
            w = min(w, fr[fk])
        if dk:
            w = min(w, di[dk])
        num += w * out
        den += w
    v = (num / den if den > 1e-9 else 0.0) * v_max
    return omega, v, {"heading": h, "center": cz, "front": fr}


if __name__ == "__main__":
    for he in (-90, -20, 0, 20, 90):
        for ce in (-20, 0, 20):
            om, v, _ = controller(he, ce, 100, 80, 140)
            print(f"heading={he:4d}  center={ce:4d}  ->  omega={om:+.2f} rad/s  v={v:5.1f}")
