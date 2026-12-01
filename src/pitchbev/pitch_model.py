"""Metric model of a football pitch (owner: Anuar, shared).

Coordinates are in metres, origin at the centre spot, x along the pitch length,
y along the width.
"""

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

# TODO(Anuar): map every ground class from classes.GROUND_CLASSES to its segment
# (two 2D points) or circle (centre, radius) in pitch coordinates. Take the exact
# left/right/top/bottom convention from soccerpitch.py in the SoccerNet
# sn-calibration devkit, so that our model matches the official evaluation.
PITCH_ELEMENTS: dict = {}
