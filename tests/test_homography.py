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
    """Off-axis midfield frame showing only Middle line, Side line top, and Circle central."""
    _, _, h_p2i, _ = _camera_homography(pos=(12.0, 65.0, -23.0), look_at=(5.0, -4.0, 0.0), focal=950.0)
    mask = _render_synthetic_mask(
        h_p2i,
        only_classes={"Middle line", "Side line top", "Circle central"},
    )

    est = estimate_homography(mask)
    assert est is not None

    probes = np.array(
        [[0.0, 0.0], [0.0, -9.15], [0.0, 9.15], [-9.15, 0.0], [9.15, 0.0], [-25.0, -15.0], [25.0, 10.0]]
    )
    img_probes = dp.apply_homography(probes, h_p2i)
    rec = dp.apply_homography(img_probes, est)
    assert np.isfinite(rec).all()
    assert float(np.max(np.linalg.norm(rec - probes, axis=1))) < 0.6


def test_estimate_homography_middle_and_circle_without_horizontal_returns_none():
    """Without any horizontal line, Middle line + Circle central has a free projective parameter,
    even if a stray false-positive vertical streak is present."""
    _, _, h_p2i, _ = _camera_homography(pos=(0.0, 72.0, -24.0), look_at=(0.0, 0.0, 0.0), focal=950.0)
    mask = _render_synthetic_mask(h_p2i, only_classes={"Middle line", "Circle central"})
    assert estimate_homography(mask) is None

    mask_fp_vert = mask.copy()
    cv2.line(mask_fp_vert, (700, 220), (760, 300), CLASS_TO_ID["Big rect. left main"], thickness=3)
    assert estimate_homography(mask_fp_vert) is None

    # Even two FP vertical streaks with zero horizontal lines must still return None
    cv2.line(mask_fp_vert, (200, 180), (250, 290), CLASS_TO_ID["Side line right"], thickness=3)
    assert estimate_homography(mask_fp_vert) is None


def test_estimate_homography_midfield_ignores_stray_speck_and_fp_streaks():
    """Stray specks or FP streaks (vertical or horizontal) must not corrupt midfield homography."""
    _, _, h_p2i, _ = _camera_homography(pos=(10.0, 72.0, -24.0), look_at=(4.0, 0.0, 0.0), focal=950.0)
    base = _render_synthetic_mask(h_p2i, only_classes={"Middle line", "Side line top", "Circle central"})
    probes = np.array([[0.0, 0.0], [-9.15, 0.0], [9.15, 0.0], [-25.0, -15.0], [25.0, 10.0]])
    img_probes = dp.apply_homography(probes, h_p2i)

    mask_speck = base.copy()
    cv2.circle(mask_speck, (760, 310), 8, CLASS_TO_ID["Big rect. left main"], -1)
    est_speck = estimate_homography(mask_speck)
    assert est_speck is not None
    assert float(np.max(np.linalg.norm(dp.apply_homography(img_probes, est_speck) - probes, axis=1))) < 0.6

    for cls_name, p1, p2 in (
        ("Big rect. left main", (700, 280), (740, 320)),
        ("Side line bottom", (366, 277), (265, 363)),
        ("Side line bottom", (141, 326), (128, 448)),
    ):
        m = base.copy()
        cv2.line(m, p1, p2, CLASS_TO_ID[cls_name], thickness=3)
        est = estimate_homography(m)
        assert est is not None
        assert float(np.max(np.linalg.norm(dp.apply_homography(img_probes, est) - probes, axis=1))) < 0.6


def test_estimate_homography_1080p_low_camera_image_centre_above_horizon():
    """On a low 1080p camera where image centre is above the horizon, visible pitch pixels stay finite."""
    from pitchbev.geometry.warp import image_to_pitch

    _, _, h_p2i, _ = _camera_homography(
        pos=(20.0, 50.0, -5.0),
        look_at=(30.0, -34.0, -8.0),
        focal=1400.0,
        width=1920,
        height=1080,
    )
    mask = _render_synthetic_mask(h_p2i, width=1920, height=1080, thickness=8)
    est = estimate_homography(mask)
    assert est is not None

    ys, xs = np.nonzero(mask > 0)
    sample_pts = np.column_stack([xs[::25], ys[::25]]).astype(np.float64)
    mapped = image_to_pitch(sample_pts, est)
    assert np.isfinite(mapped).all()


def test_estimate_homography_handles_float_and_bool_masks():
    _, _, h_p2i, _ = _camera_homography(pos=(0.0, 72.0, -24.0), look_at=(0.0, 0.0, 0.0), focal=650.0)
    mask = _render_synthetic_mask(h_p2i)
    assert estimate_homography(mask.astype(np.float32)) is not None
    assert estimate_homography(mask > 0) is None


def test_estimate_homography_scale_invariance_512_and_1080p():
    """Same camera view rendered at 512x288 and 1920x1080 should recover accurate pitch coords."""
    probes = np.array([[-36.0, -20.16], [0.0, 0.0], [36.0, 20.16], [20.0, -15.0]])
    for width, height, focal, thickness in ((512, 288, 347.0, 2), (1920, 1080, 1300.0, 8)):
        _, _, h_p2i, _ = _camera_homography(
            pos=(5.0, 72.0, -24.0), look_at=(0.0, 0.0, 0.0), focal=focal, width=width, height=height
        )
        mask = _render_synthetic_mask(h_p2i, width=width, height=height, thickness=thickness)
        est = estimate_homography(mask)
        assert est is not None
        img_probes = dp.apply_homography(probes, h_p2i)
        rec = dp.apply_homography(img_probes, est)
        assert float(np.max(np.linalg.norm(rec - probes, axis=1))) < 0.8


def test_estimate_homography_degraded_mask_dropout_and_flips():
    """Robustness under 40% pixel dropout and partial left/right block flips."""
    _, _, h_p2i, _ = _camera_homography(
        pos=(28.0, 68.0, -22.0), look_at=(38.0, 0.0, 0.0), focal=480.0, width=512, height=288
    )
    mask = _render_synthetic_mask(h_p2i, width=512, height=288, thickness=2)
    rng = np.random.default_rng(7)
    mask[rng.random(mask.shape) < 0.40] = 0
    # Flip a patch of pixels left <-> right
    patch = mask[80:160, 120:220]
    flipped = patch.copy()
    for name, swapped in FLIP_PAIRS.items():
        flipped[patch == CLASS_TO_ID[name]] = CLASS_TO_ID[swapped]
    mask[80:160, 120:220] = flipped

    est = estimate_homography(mask)
    assert est is not None
    probes = np.array([[36.0, -20.16], [36.0, 20.16], [52.5, -20.16], [47.0, 9.16]])
    img_probes = dp.apply_homography(probes, h_p2i)
    rec = dp.apply_homography(img_probes, est)
    assert float(np.max(np.linalg.norm(rec - probes, axis=1))) < 1.0


def test_to_camera_recovers_pinhole_parameters():
    true_pos = (5.0, 68.0, -23.0)
    true_focal = 850.0
    width, height = 960, 540
    _, _, h_p2i, h_i2p = _camera_homography(
        pos=true_pos, look_at=(5.0, -2.0, 0.0), focal=true_focal, width=width, height=height
    )

    cam = to_camera(h_i2p, width, height)
    assert cam is not None
    assert cam["x_focal_length"] == pytest.approx(true_focal, rel=0.02)
    assert cam["y_focal_length"] == pytest.approx(true_focal, rel=0.02)
    assert cam["principal_point"] == pytest.approx([width / 2.0, height / 2.0], abs=1.0)
    assert cam["position_meters"] == pytest.approx(list(true_pos), abs=0.5)
    assert abs(cam["roll_degrees"]) < 1.0

    # Also verify on a noisy estimated homography from a rendered mask
    est = estimate_homography(_render_synthetic_mask(h_p2i, width=width, height=height))
    assert est is not None
    cam_est = to_camera(est, width, height)
    assert cam_est is not None
    assert cam_est["position_meters"] == pytest.approx(list(true_pos), abs=2.5)
    assert cam_est["principal_point"] == pytest.approx([width / 2.0, height / 2.0], abs=40.0)
    assert cam_est["position_meters"][2] < -1.0

    # Mirrored homography must be rejected (would place camera underground)
    h_mirrored = np.diag([-1.0, 1.0, 1.0]) @ h_i2p
    assert to_camera(h_mirrored, width, height) is None


def test_auto_homography_integrates_with_demo_pipeline_1080p():
    """Verify DemoPipeline + AutoHomography(estimate_homography) estimated -> held -> failed."""
    _, _, h_p2i, _ = _camera_homography(
        pos=(0.0, 72.0, -24.0), look_at=(0.0, 0.0, 0.0), focal=1300.0, width=1920, height=1080
    )
    good_mask = _render_synthetic_mask(h_p2i, width=1920, height=1080, thickness=12)
    empty_mask = np.zeros((1080, 1920), dtype=np.uint8)
    masks = iter([good_mask, empty_mask, empty_mask])
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    demo = dp.DemoPipeline(
        segment=lambda f: next(masks),
        homography=dp.AutoHomography(estimate_homography, max_hold=1),
        detector=None,
    )
    assert demo.process(frame).status == "estimated"
    assert demo.process(frame).status == "held"
    assert demo.process(frame).status == "failed"
