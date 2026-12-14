"""Metric model of a football pitch (owner: Anuar, shared).

Coordinates are in metres, origin at the centre spot, x along the pitch length
(left goal at x = -52.5, right goal at x = +52.5), y along the width with
"Side line top" (far touchline in a broadcast view) at y = -34.0 and
"Side line bottom" at y = +34.0.

This matches the 2D ground plane (z = 0) convention in soccerpitch.py from
the official SoccerNet sn-calibration devkit.
"""

import math

import numpy as np

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

PENALTY_AREA_DEPTH = 16.5
PENALTY_AREA_WIDTH = 40.32
GOAL_AREA_DEPTH = 5.5
GOAL_AREA_WIDTH = 18.32
CENTRE_CIRCLE_RADIUS = 9.15
PENALTY_SPOT_DISTANCE = 11.0
GOAL_WIDTH = 7.32
GOAL_HEIGHT = 2.44


def _build_pitch_elements() -> dict[str, dict]:
    """Map every ground marking class to its metric 2D geometry on z = 0."""
    half_l = PITCH_LENGTH / 2.0
    half_w = PITCH_WIDTH / 2.0
    big_y = PENALTY_AREA_WIDTH / 2.0
    small_y = GOAL_AREA_WIDTH / 2.0
    left_big_x = -half_l + PENALTY_AREA_DEPTH
    right_big_x = half_l - PENALTY_AREA_DEPTH
    left_small_x = -half_l + GOAL_AREA_DEPTH
    right_small_x = half_l - GOAL_AREA_DEPTH

    dx_arc = PENALTY_AREA_DEPTH - PENALTY_SPOT_DISTANCE
    arc_y = math.sqrt(CENTRE_CIRCLE_RADIUS**2 - dx_arc**2)
    arc_half_angle = math.acos(dx_arc / CENTRE_CIRCLE_RADIUS)

    return {
        # Outer boundary and halfway line
        "Side line top": {"type": "line", "orientation": "horizontal", "p1": (-half_l, -half_w), "p2": (half_l, -half_w)},
        "Side line bottom": {"type": "line", "orientation": "horizontal", "p1": (-half_l, half_w), "p2": (half_l, half_w)},
        "Side line left": {"type": "line", "orientation": "vertical", "p1": (-half_l, -half_w), "p2": (-half_l, half_w)},
        "Side line right": {"type": "line", "orientation": "vertical", "p1": (half_l, -half_w), "p2": (half_l, half_w)},
        "Middle line": {"type": "line", "orientation": "vertical", "p1": (0.0, -half_w), "p2": (0.0, half_w)},
        # Left penalty area (big rect)
        "Big rect. left top": {"type": "line", "orientation": "horizontal", "p1": (-half_l, -big_y), "p2": (left_big_x, -big_y)},
        "Big rect. left bottom": {"type": "line", "orientation": "horizontal", "p1": (-half_l, big_y), "p2": (left_big_x, big_y)},
        "Big rect. left main": {"type": "line", "orientation": "vertical", "p1": (left_big_x, -big_y), "p2": (left_big_x, big_y)},
        # Right penalty area (big rect)
        "Big rect. right top": {"type": "line", "orientation": "horizontal", "p1": (right_big_x, -big_y), "p2": (half_l, -big_y)},
        "Big rect. right bottom": {"type": "line", "orientation": "horizontal", "p1": (right_big_x, big_y), "p2": (half_l, big_y)},
        "Big rect. right main": {"type": "line", "orientation": "vertical", "p1": (right_big_x, -big_y), "p2": (right_big_x, big_y)},
        # Left goal area (small rect)
        "Small rect. left top": {"type": "line", "orientation": "horizontal", "p1": (-half_l, -small_y), "p2": (left_small_x, -small_y)},
        "Small rect. left bottom": {"type": "line", "orientation": "horizontal", "p1": (-half_l, small_y), "p2": (left_small_x, small_y)},
        "Small rect. left main": {"type": "line", "orientation": "vertical", "p1": (left_small_x, -small_y), "p2": (left_small_x, small_y)},
        # Right goal area (small rect)
        "Small rect. right top": {"type": "line", "orientation": "horizontal", "p1": (right_small_x, -small_y), "p2": (half_l, -small_y)},
        "Small rect. right bottom": {"type": "line", "orientation": "horizontal", "p1": (right_small_x, small_y), "p2": (half_l, small_y)},
        "Small rect. right main": {"type": "line", "orientation": "vertical", "p1": (right_small_x, -small_y), "p2": (right_small_x, small_y)},
        # Circles and penalty arcs
        "Circle central": {
            "type": "circle",
            "center": (0.0, 0.0),
            "radius": CENTRE_CIRCLE_RADIUS,
            "angle_range": (0.0, 2.0 * math.pi),
        },
        "Circle left": {
            "type": "circle",
            "center": (-half_l + PENALTY_SPOT_DISTANCE, 0.0),
            "radius": CENTRE_CIRCLE_RADIUS,
            "angle_range": (-arc_half_angle, arc_half_angle),
            "arc_endpoints": ((left_big_x, -arc_y), (left_big_x, arc_y)),
        },
        "Circle right": {
            "type": "circle",
            "center": (half_l - PENALTY_SPOT_DISTANCE, 0.0),
            "radius": CENTRE_CIRCLE_RADIUS,
            "angle_range": (math.pi - arc_half_angle, math.pi + arc_half_angle),
            "arc_endpoints": ((right_big_x, -arc_y), (right_big_x, arc_y)),
        },
    }


PITCH_ELEMENTS: dict[str, dict] = _build_pitch_elements()

STRAIGHT_GROUND_CLASSES = [name for name, spec in PITCH_ELEMENTS.items() if spec["type"] == "line"]
CIRCLE_GROUND_CLASSES = [name for name, spec in PITCH_ELEMENTS.items() if spec["type"] == "circle"]
HORIZONTAL_LINE_CLASSES = [name for name in STRAIGHT_GROUND_CLASSES if PITCH_ELEMENTS[name]["orientation"] == "horizontal"]
VERTICAL_LINE_CLASSES = [name for name in STRAIGHT_GROUND_CLASSES if PITCH_ELEMENTS[name]["orientation"] == "vertical"]


def line_coefficients(class_name: str) -> np.ndarray:
    """Return normalized homogeneous line (a, b, c) with a*x + b*y + c = 0 on the pitch."""
    spec = PITCH_ELEMENTS[class_name]
    if spec["type"] != "line":
        raise ValueError(f"{class_name!r} is not a straight line class")
    p1 = np.array([spec["p1"][0], spec["p1"][1], 1.0], dtype=np.float64)
    p2 = np.array([spec["p2"][0], spec["p2"][1], 1.0], dtype=np.float64)
    line = np.cross(p1, p2)
    norm = math.hypot(line[0], line[1])
    line /= norm
    if line[1] < 0 or (abs(line[1]) < 1e-12 and line[0] < 0):
        line = -line
    return line


def sample_ground_elements(step: float = 0.5) -> dict[str, np.ndarray]:
    """Sample every ground pitch element as an N x 2 array of pitch coordinates (metres)."""
    sampled: dict[str, np.ndarray] = {}
    for name, spec in PITCH_ELEMENTS.items():
        if spec["type"] == "line":
            p1 = np.asarray(spec["p1"], dtype=np.float64)
            p2 = np.asarray(spec["p2"], dtype=np.float64)
            length = float(np.linalg.norm(p2 - p1))
            count = max(2, int(math.ceil(length / step)) + 1)
            sampled[name] = np.linspace(p1, p2, count)
        else:
            cx, cy = spec["center"]
            radius = spec["radius"]
            a0, a1 = spec["angle_range"]
            arc_len = radius * abs(a1 - a0)
            count = max(8, int(math.ceil(arc_len / step)) + 1)
            endpoint = abs((a1 - a0) - 2.0 * math.pi) > 1e-6
            angles = np.linspace(a0, a1, count, endpoint=endpoint)
            sampled[name] = np.column_stack([cx + radius * np.cos(angles), cy + radius * np.sin(angles)])
    return sampled
