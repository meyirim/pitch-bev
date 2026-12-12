import math

import numpy as np
import pytest

from pitchbev import pitch_model as pm
from pitchbev.classes import GROUND_CLASSES
from pitchbev.demo import pipeline as dp


def test_pitch_elements_cover_all_ground_classes():
    assert set(pm.PITCH_ELEMENTS) == set(GROUND_CLASSES)
    assert len(pm.STRAIGHT_GROUND_CLASSES) == 17
    assert len(pm.CIRCLE_GROUND_CLASSES) == 3
    assert set(pm.HORIZONTAL_LINE_CLASSES) | set(pm.VERTICAL_LINE_CLASSES) == set(pm.STRAIGHT_GROUND_CLASSES)


def test_pitch_elements_match_demo_landmarks():
    assert pm.PITCH_ELEMENTS["Side line top"]["p1"] == dp.LANDMARKS["corner_top_left"]
    assert pm.PITCH_ELEMENTS["Side line bottom"]["p2"] == dp.LANDMARKS["corner_bottom_right"]
    assert pm.PITCH_ELEMENTS["Big rect. left top"]["p2"] == pytest.approx(dp.LANDMARKS["big_rect_left_top_main"])
    assert pm.PITCH_ELEMENTS["Small rect. right bottom"]["p2"] == pytest.approx(
        dp.LANDMARKS["small_rect_right_bottom_goal_line"]
    )


def test_penalty_arc_endpoints_lie_on_circle_and_penalty_line():
    for name, expected_x in (("Circle left", -36.0), ("Circle right", 36.0)):
        spec = pm.PITCH_ELEMENTS[name]
        cx, cy = spec["center"]
        for px, py in spec["arc_endpoints"]:
            assert px == pytest.approx(expected_x)
            assert math.hypot(px - cx, py - cy) == pytest.approx(pm.CENTRE_CIRCLE_RADIUS)


def test_line_coefficients_satisfy_endpoints():
    for name in pm.STRAIGHT_GROUND_CLASSES:
        a, b, c = pm.line_coefficients(name)
        assert math.hypot(a, b) == pytest.approx(1.0)
        for x, y in (pm.PITCH_ELEMENTS[name]["p1"], pm.PITCH_ELEMENTS[name]["p2"]):
            assert a * x + b * y + c == pytest.approx(0.0, abs=1e-9)

    with pytest.raises(ValueError):
        pm.line_coefficients("Circle central")


def test_sample_ground_elements_shapes_and_bounds():
    sampled = pm.sample_ground_elements(step=1.0)
    assert set(sampled) == set(GROUND_CLASSES)
    for name, pts in sampled.items():
        assert pts.ndim == 2 and pts.shape[1] == 2 and len(pts) >= 2
        assert np.all(np.abs(pts[:, 0]) <= pm.PITCH_LENGTH / 2.0 + 1e-6), name
        assert np.all(np.abs(pts[:, 1]) <= pm.PITCH_WIDTH / 2.0 + 1e-6), name
