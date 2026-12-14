import math

import numpy as np
import pytest

from pitchbev import pitch_model as pm
from pitchbev.geometry.correspondences import find_correspondences, intersect_line_conic, intersect_lines
from pitchbev.geometry.line_fitting import ellipse_to_conic

# Realistic broadcast-like homography (pitch metres -> image pixels)
PITCH_TO_IMAGE = np.array(
    [
        [12.0, 1.5, 960.0],
        [0.0, 5.5, 580.0],
        [0.0, 0.0045, 1.0],
    ],
    dtype=np.float64,
)


def _project_points(pts: np.ndarray) -> np.ndarray:
    hom = np.hstack([pts, np.ones((len(pts), 1))]) @ PITCH_TO_IMAGE.T
    return hom[:, :2] / hom[:, 2:3]


def _project_line(name: str) -> tuple[float, float, float]:
    l_pitch = pm.line_coefficients(name)
    # Line transforms covariantly: l_img = H^{-T} @ l_pitch
    l_img = np.linalg.inv(PITCH_TO_IMAGE).T @ l_pitch
    norm = math.hypot(l_img[0], l_img[1])
    return (float(l_img[0] / norm), float(l_img[1] / norm), float(l_img[2] / norm))


def _project_circle_conic(name: str) -> dict:
    spec = pm.PITCH_ELEMENTS[name]
    cx, cy = spec["center"]
    r = spec["radius"]
    c_pitch = ellipse_to_conic((cx, cy), (2 * r, 2 * r), 0.0)
    h_inv = np.linalg.inv(PITCH_TO_IMAGE)
    c_img = h_inv.T @ c_pitch @ h_inv
    return {"conic": 0.5 * (c_img + c_img.T)}


def test_intersect_lines_basic_and_parallel():
    pt = intersect_lines((1, 0, -5), (0, 1, -10))
    assert pt == pytest.approx([5.0, 10.0])
    assert intersect_lines((1, 0, -5), (1, 0, -8)) is None


def test_find_correspondences_from_projected_lines_and_circle():
    line_names = [
        "Side line top",
        "Side line bottom",
        "Middle line",
        "Big rect. left top",
        "Big rect. left main",
    ]
    lines = {name: _project_line(name) for name in line_names}
    ellipses = {"Circle central": _project_circle_conic("Circle central")}

    img_pts, pitch_pts = find_correspondences(lines, ellipses, image_shape=(1080, 1920))
    # 3 horizontal * 2 vertical = 6 line intersections + 2 Middle/Circle + 2 polar Circle + 1 centre spot
    # + 4 vertical-tangent/touchline intersections = 15
    assert len(img_pts) == 15
    expected_img = _project_points(pitch_pts)
    assert np.allclose(img_pts, expected_img, atol=1e-6)


def test_find_correspondences_midfield_cross_ratio_is_projectively_exact():
    lines = {
        "Middle line": _project_line("Middle line"),
        "Side line top": _project_line("Side line top"),
    }
    ellipses = {"Circle central": _project_circle_conic("Circle central")}
    img_pts, pitch_pts = find_correspondences(lines, ellipses, image_shape=(1080, 1920))
    # (0,-34), (0,-R), (0,+R), (-R,0), (+R,0), (0,0), (-R,-34), (+R,-34)
    assert len(img_pts) == 8
    assert np.allclose(img_pts, _project_points(pitch_pts), atol=1e-5)


def test_find_correspondences_middle_and_circle_without_horizontal_stays_underconstrained():
    lines = {"Middle line": _project_line("Middle line")}
    ellipses = {"Circle central": _project_circle_conic("Circle central")}
    img_pts, _ = find_correspondences(lines, ellipses, image_shape=(1080, 1920))
    assert len(img_pts) == 2  # only (0, -R) and (0, +R); not enough for a homography


def test_find_correspondences_penalty_arc_intersections():
    lines = {"Big rect. right main": _project_line("Big rect. right main")}
    ellipses = {"Circle right": _project_circle_conic("Circle right")}
    img_pts, pitch_pts = find_correspondences(lines, ellipses)
    assert len(img_pts) == 2
    assert np.allclose(img_pts, _project_points(pitch_pts), atol=1e-6)


def test_find_correspondences_empty():
    img_pts, pitch_pts = find_correspondences({}, {})
    assert img_pts.shape == (0, 2)
    assert pitch_pts.shape == (0, 2)
