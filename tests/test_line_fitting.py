import math

import cv2
import numpy as np
import pytest

from pitchbev.classes import CLASS_TO_ID
from pitchbev.geometry.line_fitting import ellipse_to_conic, fit_ellipses, fit_lines


def test_fit_lines_recovers_clean_and_noisy_lines():
    mask = np.zeros((288, 512), dtype=np.uint8)
    # Draw Middle line from (250, 20) to (270, 260)
    cv2.line(mask, (250, 20), (270, 260), CLASS_TO_ID["Middle line"], thickness=3)
    # Draw Side line top from (30, 50) to (480, 70)
    cv2.line(mask, (30, 50), (480, 70), CLASS_TO_ID["Side line top"], thickness=3)
    # Add a stray false-positive blob for Side line top far away
    cv2.circle(mask, (100, 230), 4, CLASS_TO_ID["Side line top"], -1)
    # Goal classes must be ignored
    cv2.line(mask, (10, 10), (10, 120), CLASS_TO_ID["Goal left post left"], thickness=3)

    lines = fit_lines(mask)
    assert set(lines) == {"Middle line", "Side line top"}

    a, b, c = lines["Side line top"]
    assert math.hypot(a, b) == pytest.approx(1.0)
    assert abs(a * 30 + b * 50 + c) < 1.5
    assert abs(a * 480 + b * 70 + c) < 1.5

    a2, b2, c2 = lines["Middle line"]
    assert abs(a2 * 250 + b2 * 20 + c2) < 1.5
    assert abs(a2 * 270 + b2 * 260 + c2) < 1.5


def test_fit_lines_ignores_tiny_noise():
    mask = np.zeros((288, 512), dtype=np.uint8)
    mask[100:103, 100:103] = CLASS_TO_ID["Big rect. left main"]  # 9 pixels
    assert fit_lines(mask) == {}


def test_fit_lines_rejects_round_blobs_at_high_resolution():
    mask = np.zeros((1080, 1920), dtype=np.uint8)
    cv2.circle(mask, (400, 300), 8, CLASS_TO_ID["Big rect. left main"], -1)
    cv2.circle(mask, (900, 500), 16, CLASS_TO_ID["Side line right"], -1)
    assert fit_lines(mask) == {}


def test_fit_ellipses_handles_partial_arc_and_large_outlier_fragment():
    for a0, a1, frag_len in ((20, 240, 300), (0, 180, 200), (0, 180, 60)):
        mask = np.zeros((540, 960), dtype=np.uint8)
        center = (480, 270)
        axes = (140, 55)
        cv2.ellipse(mask, center, axes, 6.0, a0, a1, CLASS_TO_ID["Circle central"], thickness=3)
        cv2.line(mask, (50, 100), (50 + frag_len, 140), CLASS_TO_ID["Circle central"], thickness=3)

        ellipses = fit_ellipses(mask)
        assert "Circle central" in ellipses
        e = ellipses["Circle central"]
        assert e["center"] == pytest.approx(center, abs=3.0)
        assert sorted(e["axes"]) == pytest.approx([110.0, 280.0], abs=6.0)


def test_fit_lines_accepts_thick_near_camera_touchline():
    mask = np.zeros((540, 960), dtype=np.uint8)
    cv2.line(mask, (40, 180), (920, 195), CLASS_TO_ID["Side line top"], thickness=14)
    lines = fit_lines(mask)
    assert "Side line top" in lines


def test_fit_lines_and_ellipses_sanitize_dtype():
    mask = np.zeros((288, 512), dtype=np.uint8)
    cv2.line(mask, (30, 50), (480, 70), CLASS_TO_ID["Side line top"], thickness=3)
    cv2.ellipse(mask, (256, 150), (70, 30), 10.0, 0, 360, CLASS_TO_ID["Circle central"], thickness=2)

    assert fit_lines(mask > 0) == {}
    assert fit_ellipses(mask > 0) == {}
    assert "Side line top" in fit_lines(mask.astype(np.float32) + 0.1)
    assert "Circle central" in fit_ellipses(mask.astype(np.float32) + 0.1)


def test_fit_ellipses_and_conic_matrix():
    mask = np.zeros((288, 512), dtype=np.uint8)
    center = (256, 150)
    axes = (70, 30)  # semi-axes for cv2.ellipse
    angle = 12.0
    cv2.ellipse(mask, center, axes, angle, 0, 360, CLASS_TO_ID["Circle central"], thickness=2)
    # Add a small noisy dot elsewhere
    mask[10:14, 10:14] = CLASS_TO_ID["Circle central"]

    ellipses = fit_ellipses(mask)
    assert "Circle central" in ellipses
    e = ellipses["Circle central"]
    assert e["center"] == pytest.approx(center, abs=2.0)
    assert sorted(e["axes"]) == pytest.approx([60.0, 140.0], abs=3.0)

    # Check that actual drawn ellipse pixels lie on the conic C
    C = ellipse_to_conic(e["center"], e["axes"], e["angle"])
    ys, xs = np.nonzero(mask == CLASS_TO_ID["Circle central"])
    near_ellipse = xs > 50  # ignore the stray dot at (10, 10)
    drawn = np.column_stack([xs[near_ellipse], ys[near_ellipse], np.ones(int(near_ellipse.sum()))])
    alg = np.abs(np.einsum("ij,jk,ik->i", drawn, C, drawn))
    grad = np.linalg.norm((drawn @ C)[:, :2], axis=1)
    sampson_px = alg / (2.0 * np.maximum(grad, 1e-9))
    assert float(np.median(sampson_px)) < 1.5
