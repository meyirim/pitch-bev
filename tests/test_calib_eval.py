import json
import math

import numpy as np
import pytest

from pitchbev.evaluation import calib_eval as ce

# A broadcast-like camera: above the near touchline (world z points down), looking at the pitch.
CAMERA = {
    "pan_degrees": 0.0,
    "tilt_degrees": 70.0,
    "roll_degrees": 0.0,
    "position_meters": [0.0, 60.0, -18.0],
    "x_focal_length": 900.0,
    "y_focal_length": 900.0,
    "principal_point": [480.0, 270.0],
}


def homography_of(camera):
    """Exact image-to-pitch homography of a distortion-free camera."""
    rotation = ce.pan_tilt_roll_to_orientation(
        *(math.radians(camera[k]) for k in ("pan_degrees", "tilt_degrees", "roll_degrees"))
    ).T
    k = np.array([[camera["x_focal_length"], 0, camera["principal_point"][0]],
                  [0, camera["y_focal_length"], camera["principal_point"][1]], [0, 0, 1]])
    t = -rotation @ np.asarray(camera["position_meters"], float)
    p2i = k @ np.column_stack([rotation[:, 0], rotation[:, 1], t])
    return np.linalg.inv(p2i)


def annotation_from(camera):
    """Every visible element annotated with points on its projected polyline."""
    projected = ce.projected_polylines(camera=camera)
    return {name: pts[:: max(1, len(pts) // 3)] for name, pts in projected.items()}


def test_camera_sees_the_centre_and_matches_its_homography():
    projected = ce.projected_polylines(camera=CAMERA)
    assert {"Middle line", "Circle central", "Side line top"} <= set(projected)
    centre = ce.project(CAMERA, np.zeros((1, 3)))[0]
    assert 0 <= centre[0] < 960 and 0 <= centre[1] < 540
    ground = ce.PITCH_3D["Big rect. left main"]
    np.testing.assert_allclose(ce.project_homography(homography_of(CAMERA), ground),
                               ce.project(CAMERA, ground), atol=1e-6)


def test_goal_crossbar_projects_above_its_goal_line():
    camera = dict(CAMERA, pan_degrees=-35.0)  # turned towards the left goal
    bar = ce.project(camera, ce.PITCH_3D["Goal left crossbar"])
    foot = ce.project(camera, ce.PITCH_3D["Goal left crossbar"] * [1, 1, 0])
    assert (bar[:, 1] < foot[:, 1]).all()


def test_perfect_camera_scores_one_and_shifted_camera_less():
    annotation = annotation_from(CAMERA)
    assert ce.score_camera(CAMERA, annotation, 5)["accuracy"] == 1.0
    assert ce.score_homography(homography_of(CAMERA), annotation, 5)["accuracy"] == 1.0
    partial = {name: pts for name, pts in annotation.items() if name != "Middle line"}
    result = ce.score_camera(CAMERA, partial, 5)  # a visible but unannotated element is a false positive
    assert (result["tp"], result["fp"]) == (len(partial), 1)
    moved = dict(CAMERA, pan_degrees=4.0)
    assert ce.score_camera(moved, annotation, 5)["accuracy"] < 1.0
    assert ce.score_camera(None, annotation, 5) is None


def test_mirrored_annotation_is_accepted():
    camera = dict(CAMERA, pan_degrees=-35.0)
    annotation = annotation_from(camera)
    assert "Big rect. left main" in annotation
    mirrored = ce.mirror_labels(annotation)
    assert "Big rect. right main" in mirrored
    result = ce.score_camera(camera, mirrored, 5)
    assert result["accuracy"] == 1.0 and result["mirrored"]


def test_counts_unannotated_and_missing_classes():
    projected = {"Middle line": np.array([[0.0, 0.0], [0.0, 100.0]]), "Side line top": np.array([[0.0, 0.0], [9.0, 0.0]])}
    annotation = {"Middle line": np.array([[2.0, 50.0], [4.9, 10.0]]), "Circle central": np.array([[1.0, 1.0]])}
    result = ce.evaluate_frame(projected, annotation, 5)
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 1)
    annotation["Middle line"] = np.array([[2.0, 50.0], [5.0, 10.0]])  # 5 px is not < 5
    assert ce.evaluate_frame(projected, annotation, 5)["tp"] == 0


def test_distance_to_polyline():
    line = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    assert ce.distance_to_polyline(np.array([5.0, 3.0]), line) == pytest.approx(3.0)
    assert ce.distance_to_polyline(np.array([13.0, 5.0]), line) == pytest.approx(3.0)
    assert ce.distance_to_polyline(np.array([-3.0, -4.0]), line) == pytest.approx(5.0)
    assert ce.distance_to_polyline(np.array([1.0, 1.0]), line[:1]) == pytest.approx(math.sqrt(2))


def test_load_annotation_scales_strips_and_drops_unknown(tmp_path):
    path = tmp_path / "00001.json"
    path.write_text(json.dumps({
        "Goal left post left ": [{"x": 0.5, "y": 0.5}],
        "Line unknown": [{"x": 0.1, "y": 0.1}],
        "Middle line": [{"x": 1.0, "y": 0.0}],
    }))
    annotation = ce.load_annotation(path)
    assert set(annotation) == {"Goal left post left", "Middle line"}
    np.testing.assert_allclose(annotation["Middle line"], [[959.0, 0.0]])


def test_summary_and_devkit_files(tmp_path):
    annotations, predictions = tmp_path / "ann", tmp_path / "pred"
    annotations.mkdir(), predictions.mkdir()
    annotation = annotation_from(CAMERA)
    for frame in ("00000", "00001"):
        (annotations / f"{frame}.json").write_text(json.dumps(
            {name: [{"x": x / 959, "y": y / 539} for x, y in pts] for name, pts in annotation.items()}))
    (predictions / "camera_00000.json").write_text(json.dumps(CAMERA))
    result = ce.evaluate_calibration(predictions, annotations, 5)
    assert result["completeness"] == 0.5
    assert result["accuracy"] == pytest.approx(1.0)
    assert result["score"] == pytest.approx(0.5)


@pytest.mark.parametrize("pan", [-35.0, 0.0, 30.0])
def test_to_camera_round_trip_uses_the_same_convention(pan):
    from pitchbev.geometry import to_camera

    camera = dict(CAMERA, pan_degrees=pan, roll_degrees=1.5)
    recovered = to_camera(homography_of(camera), 960, 540)
    assert recovered is not None
    for key in ("pan_degrees", "tilt_degrees", "roll_degrees", "x_focal_length"):
        assert recovered[key] == pytest.approx(camera[key], abs=1e-3)
    assert ce.score_camera(recovered, annotation_from(camera), 5)["accuracy"] == 1.0


def _noisy_homography(camera, rng, sigma_px, n_points):
    """Fit H from a few noisy projections of visible ground points, like a real estimate."""
    p2i = np.linalg.inv(homography_of(camera))
    pts = np.vstack([p3[:, :2] for name, p3 in ce.PITCH_3D.items() if not name.startswith("Goal")])
    hom = np.column_stack([pts, np.ones(len(pts))]) @ p2i.T
    front = hom[:, 2] > 1e-6
    uv, pts = hom[front, :2] / hom[front, 2:3], pts[front]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < 960) & (uv[:, 1] >= 0) & (uv[:, 1] < 540)
    uv, pts = uv[inside], pts[inside]
    idx = rng.choice(len(uv), size=n_points, replace=False)
    import cv2

    homography, _ = cv2.findHomography(uv[idx] + rng.normal(0, sigma_px, (n_points, 2)), pts[idx], 0)
    return homography


def test_refined_camera_follows_noisy_homography():
    """On noisy H the closed-form camera can disagree with H; the refined one must not."""
    from pitchbev.geometry import to_camera

    rng = np.random.default_rng(3)
    h_accs, refined_accs, closed_accs = [], [], []
    for pan in (-30.0, -10.0, 15.0, 35.0):
        camera = dict(CAMERA, pan_degrees=pan, x_focal_length=1500.0, y_focal_length=1500.0)
        annotation = annotation_from(camera)
        for _ in range(5):
            homography = _noisy_homography(camera, rng, sigma_px=2.0, n_points=10)
            ground = ce.score_homography(homography, annotation, 5)["accuracy"]
            refined = to_camera(homography, 960, 540)
            closed = to_camera(homography, 960, 540, refine=False)
            assert refined is not None
            refined_acc = ce.score_projection(
                ce.ground_only(ce.projected_polylines(camera=refined)), ce.ground_only(annotation), 5
            )["accuracy"]
            closed_acc = 0.0 if closed is None else ce.score_projection(
                ce.ground_only(ce.projected_polylines(camera=closed)), ce.ground_only(annotation), 5
            )["accuracy"]
            assert refined["position_meters"][2] < 0  # above the pitch
            h_accs.append(ground)
            refined_accs.append(refined_acc)
            closed_accs.append(closed_acc)
    # The refined camera keeps (almost) everything H gets right and beats the closed form
    assert np.mean(refined_accs) >= np.mean(h_accs) - 0.08
    assert np.mean(refined_accs) > np.mean(closed_accs)
