"""Tactical mini-map rendering (owner: Meiirim).

Pitch coordinates follow pitch_model.py: metres, origin at the centre spot,
x along the length, y along the width. On the mini-map x grows to the right
and y grows downwards.
"""

import math

import cv2
import numpy as np

from pitchbev import pitch_model as pm

MARGIN_M = 3.0  # grass around the pitch, metres

GRASS_COLOR = (60, 140, 60)  # BGR
LINE_COLOR = (255, 255, 255)
PLAYER_COLOR = (0, 0, 255)


def template_size(pixels_per_metre: float = 5.0) -> tuple[int, int]:
    """(height, width) of the mini-map image in pixels."""
    width = round((pm.PITCH_LENGTH + 2 * MARGIN_M) * pixels_per_metre)
    height = round((pm.PITCH_WIDTH + 2 * MARGIN_M) * pixels_per_metre)
    return height, width


def pitch_to_pixels(points: np.ndarray, pixels_per_metre: float = 5.0) -> np.ndarray:
    """Map N x 2 pitch points (metres) to N x 2 mini-map pixel coordinates (x, y)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    offset = np.array([pm.PITCH_LENGTH / 2 + MARGIN_M, pm.PITCH_WIDTH / 2 + MARGIN_M])
    return (points + offset) * pixels_per_metre


def _px(x: float, y: float, ppm: float) -> tuple[int, int]:
    u, v = pitch_to_pixels(np.array([[x, y]]), ppm)[0]
    return round(u), round(v)


def draw_pitch_template(pixels_per_metre: float = 5.0) -> np.ndarray:
    """Draw an empty 2D pitch using the dimensions from pitch_model.py."""
    ppm = pixels_per_metre
    height, width = template_size(ppm)
    image = np.full((height, width, 3), GRASS_COLOR, dtype=np.uint8)
    thickness = max(1, round(ppm * 0.3))

    half_l, half_w = pm.PITCH_LENGTH / 2, pm.PITCH_WIDTH / 2

    def rect(x0, y0, x1, y1):
        cv2.rectangle(image, _px(x0, y0, ppm), _px(x1, y1, ppm), LINE_COLOR, thickness)

    # outline and middle line
    rect(-half_l, -half_w, half_l, half_w)
    cv2.line(image, _px(0, -half_w, ppm), _px(0, half_w, ppm), LINE_COLOR, thickness)

    # centre circle and spot
    centre = _px(0, 0, ppm)
    cv2.circle(image, centre, round(pm.CENTRE_CIRCLE_RADIUS * ppm), LINE_COLOR, thickness)
    cv2.circle(image, centre, max(1, round(0.3 * ppm)), LINE_COLOR, -1)

    # penalty arc: part of the circle around the penalty spot outside the penalty area
    arc_angle = math.degrees(math.acos((pm.PENALTY_AREA_DEPTH - pm.PENALTY_SPOT_DISTANCE) / pm.CENTRE_CIRCLE_RADIUS))
    radius_px = round(pm.CENTRE_CIRCLE_RADIUS * ppm)

    for side in (-1, 1):  # -1 = left goal, +1 = right goal
        goal_line = side * half_l
        inward = -side  # direction towards the centre

        rect(goal_line, -pm.PENALTY_AREA_WIDTH / 2, goal_line + inward * pm.PENALTY_AREA_DEPTH, pm.PENALTY_AREA_WIDTH / 2)
        rect(goal_line, -pm.GOAL_AREA_WIDTH / 2, goal_line + inward * pm.GOAL_AREA_DEPTH, pm.GOAL_AREA_WIDTH / 2)
        rect(goal_line, -pm.GOAL_WIDTH / 2, goal_line - inward * 2.0, pm.GOAL_WIDTH / 2)  # goal behind the line

        spot = _px(goal_line + inward * pm.PENALTY_SPOT_DISTANCE, 0, ppm)
        cv2.circle(image, spot, max(1, round(0.3 * ppm)), LINE_COLOR, -1)
        arc_centre = 0 if inward > 0 else 180  # angle pointing towards the centre of the pitch
        cv2.ellipse(image, spot, (radius_px, radius_px), 0, arc_centre - arc_angle, arc_centre + arc_angle,
                    LINE_COLOR, thickness)

    return image


def draw_minimap(players_pitch: np.ndarray, pixels_per_metre: float = 5.0, colors=None,
                 template: np.ndarray | None = None) -> np.ndarray:
    """Draw player points (N x 2, metres) on the pitch template.

    Args:
        colors: optional list of BGR colours, one per player (e.g. by team).
        template: pre-drawn pitch from draw_pitch_template, reused between frames.
    """
    image = (template if template is not None else draw_pitch_template(pixels_per_metre)).copy()
    radius = max(2, round(0.8 * pixels_per_metre))
    for i, (u, v) in enumerate(pitch_to_pixels(players_pitch, pixels_per_metre)):
        color = colors[i] if colors is not None else PLAYER_COLOR
        cv2.circle(image, (round(u), round(v)), radius, color, -1)
        cv2.circle(image, (round(u), round(v)), radius, (0, 0, 0), 1)
    return image


def compose_frame(frame: np.ndarray, minimap: np.ndarray) -> np.ndarray:
    """Place the video frame and the mini-map side by side (mini-map scaled to the frame height)."""
    height = frame.shape[0]
    scale = height / minimap.shape[0]
    resized = cv2.resize(minimap, (round(minimap.shape[1] * scale), height), interpolation=cv2.INTER_AREA)
    return np.hstack([frame, resized])
