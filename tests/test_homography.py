import math

import cv2
import numpy as np
import pytest

from pitchbev import pitch_model as pm
from pitchbev.classes import CLASS_TO_ID, FLIP_PAIRS
from pitchbev.demo import pipeline as dp
from pitchbev.geometry.homography import estimate_homography, to_camera


def _camera_homography(
    pos: tuple[float, float, float],
    look_at: tuple[float, float, float],
    focal: float = 900.0,
    width: int = 960,
    height: int = 540,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build an exact pinhole broadcast camera looking at the z=0 pitch plane.

    Returns (K, R, H_pitch_to_image, H_image_to_pitch).
    """
    cam_pos = np.asarray(pos, dtype=np.float64)
    target = np.asarray(look_at, dtype=np.float64)
    z_axis = target - cam_pos
    z_axis /= np.linalg.norm(z_axis)
    # World "down" is +z (ground z=0, camera z < 0)
    world_down = np.array([0.0, 0.0, 1.0])
    x_axis = np.cross(world_down, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rot = np.vstack([x_axis, y_axis, z_axis])  # world -> camera
    t_vec = -rot @ cam_pos
    k_mat = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])
    h_p2i = k_mat @ np.column_stack([rot[:, 0], rot[:, 1], t_vec])
    h_i2p = np.linalg.inv(h_p2i)
    return k_mat, rot, h_p2i, h_i2p


def _render_synthetic_mask(
    h_p2i: np.ndarray,
    width: int = 960,
    height: int = 540,
    thickness: int = 3,
    label_map: dict[str, str] | None = None,
    only_classes: set[str] | None = None,
) -> np.ndarray:
    """Rasterize ground pitch elements projected by h_p2i into a class-ID mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    sampled = pm.sample_ground_elements(step=0.25)
    for name, pts in sampled.items():
        if only_classes is not None and name not in only_classes:
            continue
        out_name = label_map[name] if (label_map and name in label_map) else name
        cls_id = CLASS_TO_ID[out_name]
        hom = np.hstack([pts, np.ones((len(pts), 1))]) @ h_p2i.T
        w = hom[:, 2]
        valid = w > 1e-3
        xy = np.full((len(pts), 2), np.nan)
        xy[valid] = hom[valid, :2] / w[valid, None]
        inside = (
            valid
            & (xy[:, 0] >= -50)
            & (xy[:, 0] <= width + 50)
            & (xy[:, 1] >= -50)
            & (xy[:, 1] <= height + 50)
        )
        breaks = np.flatnonzero(np.diff(inside.astype(np.int8)) != 0) + 1
        for run, ok in zip(np.split(xy, breaks), np.split(inside, breaks)):
            if ok[0] and len(run) >= 2:
                poly = np.round(run).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(mask, [poly], False, int(cls_id), thickness=thickness)
    return mask


def test_estimate_homography_empty_mask_returns_none():
    assert estimate_homography(np.zeros((288, 512), dtype=np.uint8)) is None


def test_estimate_homography_wide_broadcast_view():
    _, _, h_p2i, h_i2p = _camera_homography(pos=(0.0, 72.0, -24.0), look_at=(0.0, 0.0, 0.0), focal=650.0)
    mask = _render_synthetic_mask(h_p2i)

    est = estimate_homography(mask)
    assert est is not None

    probes = np.array([[-36.0, -20.16], [0.0, 0.0], [36.0, 20.16], [-20.0, 10.0], [25.0, -15.0]])
    img_probes = dp.apply_homography(probes, h_p2i)
    rec = dp.apply_homography(img_probes, est)
    assert np.isfinite(rec).all()
    assert float(np.max(np.linalg.norm(rec - probes, axis=1))) < 0.6


def test_estimate_homography_recovers_from_full_left_right_swap():
    """When the segmentation model mirrors left <-> right on a right penalty-box view,
    estimate_homography must reject the flipped orientation and recover the true side."""
    _, _, h_p2i, _ = _camera_homography(pos=(15.0, 62.0, -22.0), look_at=(38.0, 0.0, 0.0), focal=900.0)
    # Render the right penalty area with ALL labels mirrored to left!
    mask = _render_synthetic_mask(h_p2i, label_map=FLIP_PAIRS)

    est = estimate_homography(mask)
    assert est is not None

    probes = np.array([[36.0, -20.16], [36.0, 20.16], [52.5, -9.16], [47.0, 0.0], [41.5, 0.0]])
    img_probes = dp.apply_homography(probes, h_p2i)
    rec = dp.apply_homography(img_probes, est)
    assert np.isfinite(rec).all()
    assert float(np.max(np.linalg.norm(rec - probes, axis=1))) < 1.0


def test_estimate_homography_recovers_from_mixed_side_penalty_box():
    """Even if a single penalty box mixes left and right class predictions, unify-side recovers."""
    _, _, h_p2i, _ = _camera_homography(pos=(-18.0, 62.0, -22.0), look_at=(-38.0, 0.0, 0.0), focal=950.0)
    # Mislabel two lines of the left penalty area as right
    mixed_map = {
        "Big rect. left bottom": "Big rect. right bottom",
        "Small rect. left main": "Small rect. right main",
    }
    mask = _render_synthetic_mask(h_p2i, label_map=mixed_map)

    est = estimate_homography(mask)
    assert est is not None

    probes = np.array([[-36.0, -20.16], [-36.0, 20.16], [-52.5, -9.16], [-47.0, 9.16]])
    img_probes = dp.apply_homography(probes, h_p2i)
    rec = dp.apply_homography(img_probes, est)
    assert np.isfinite(rec).all()
    assert float(np.max(np.linalg.norm(rec - probes, axis=1))) < 1.2


def test_estimate_homography_midfield_circle_only():
    """Midfield frame showing only Middle line, Side line top, and Circle central."""
    _, _, h_p2i, _ = _camera_homography(pos=(0.0, 60.0, -22.0), look_at=(0.0, -6.0, 0.0), focal=950.0)
    mask = _render_synthetic_mask(
        h_p2i,
        only_classes={"Middle line", "Side line top", "Circle central"},
    )

    est = estimate_homography(mask)
    assert est is not None

    probes = np.array([[0.0, 0.0], [0.0, -9.15], [0.0, 9.15], [-9.15, 0.0], [9.15, 0.0]])
    img_probes = dp.apply_homography(probes, h_p2i)
    rec = dp.apply_homography(img_probes, est)
    assert np.isfinite(rec).all()
    assert float(np.max(np.linalg.norm(rec - probes, axis=1))) < 1.5


def test_to_camera_recovers_pinhole_parameters():
    true_pos = (5.0, 68.0, -23.0)
    true_focal = 850.0
    width, height = 960, 540
    _, _, _, h_i2p = _camera_homography(
        pos=true_pos, look_at=(5.0, -2.0, 0.0), focal=true_focal, width=width, height=height
    )

    cam = to_camera(h_i2p, width, height)
    assert cam is not None
    assert cam["x_focal_length"] == pytest.approx(true_focal, rel=0.02)
    assert cam["y_focal_length"] == pytest.approx(true_focal, rel=0.02)
    assert cam["principal_point"] == [width / 2.0, height / 2.0]
    assert cam["position_meters"] == pytest.approx(list(true_pos), abs=0.5)
    assert abs(cam["roll_degrees"]) < 1.0


def test_auto_homography_integrates_with_demo_pipeline_1080p():
    """Verify DemoPipeline + AutoHomography(estimate_homography) end-to-end on thick 1080p mask."""
    _, _, h_p2i, _ = _camera_homography(
        pos=(0.0, 72.0, -24.0), look_at=(0.0, 0.0, 0.0), focal=1300.0, width=1920, height=1080
    )
    mask = _render_synthetic_mask(h_p2i, width=1920, height=1080, thickness=12)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    demo = dp.DemoPipeline(
        segment=lambda f: mask,
        homography=dp.AutoHomography(estimate_homography),
        detector=None,
    )
    result = demo.process(frame)
    assert result.status == "estimated"
