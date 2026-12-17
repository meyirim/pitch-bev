import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import render_showcase as rs  # noqa: E402
from pitchbev import pitch_model as pm  # noqa: E402
from pitchbev.demo.pipeline import apply_homography  # noqa: E402

SHAPE = (1080, 1920)
# image pixels -> pitch metres: 10 px per metre, image centre at the centre spot
H_TRUE = np.array([[0.1, 0.0, -96.0], [0.0, 0.1, -54.0], [0.0, 0.0, 1.0]])


def _to_image(xy):
    return apply_homography(np.asarray(xy, float).reshape(-1, 2), np.linalg.inv(H_TRUE))


def test_smoothing_removes_noise_and_outliers_on_a_static_camera():
    rng = np.random.default_rng(0)
    n = 30
    measured = []
    for t in range(n):
        noisy = H_TRUE.copy()
        noisy[:2, 2] += rng.normal(0, 0.4, 2)  # ~0.4 m jitter per frame
        measured.append(noisy)
    measured[10] = H_TRUE @ np.array([[1.0, 0.2, 80.0], [0.0, 1.0, -40.0], [0.0, 0.0, 1.0]])  # gross outlier
    measured[20] = None  # failed frame
    motion = [np.eye(3)] * n

    fused = rs.smooth_homographies(measured, motion, SHAPE, window=6)

    probes = np.array([[0.0, 0.0], [-20.0, 10.0], [25.0, -15.0]])
    pixels = _to_image(probes)
    for t in range(n):
        err = np.linalg.norm(apply_homography(pixels, fused[t]) - probes, axis=1).max()
        assert err < 0.5, (t, err)


def _ball_dets(points_and_conf):
    """One frame of detections: list of (pitch xy, confidence) for the ball class."""
    if not points_and_conf:
        return {"xyxy": np.zeros((0, 4)), "cls": np.zeros(0, int), "conf": np.zeros(0), "id": np.zeros(0, int)}
    boxes, confs = [], []
    for xy, conf in points_and_conf:
        u, v = _to_image(xy)[0]
        boxes.append([u - 4, v - 8, u + 4, v])  # bottom-centre of the box is the ball's ground point
        confs.append(conf)
    k = len(boxes)
    return {"xyxy": np.array(boxes), "cls": np.full(k, rs.BALL), "conf": np.array(confs), "id": np.full(k, -1)}


def test_ball_track_ignores_ad_boards_behind_the_touchline():
    n = 60
    board = (10.0, -pm.PITCH_WIDTH / 2 - 2.0)  # round logo on the far-side boards
    dets = []
    for t in range(n):
        ball = (-20.0 + 0.5 * t, 5.0)
        items = [(board, 0.3)]
        if not 20 <= t < 35:  # ball hidden behind players for 15 frames
            items.append((ball, 0.5 if t % 7 == 0 else 0.1))
        dets.append(_ball_dets(items))

    track = rs.ball_track({"dets": dets}, [H_TRUE] * n)

    found = [p for p in track if p is not None]
    assert len(found) >= 40
    assert all(abs(p[1]) < pm.PITCH_WIDTH / 2 for p in found)
    for t, p in enumerate(track):
        if p is not None:
            assert np.linalg.norm(p - np.array([-20.0 + 0.5 * t, 5.0])) < 1.0
