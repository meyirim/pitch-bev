import cv2
import numpy as np
import pytest

from pitchbev.geometry.warp import bev_canvas_size, image_to_pitch, pitch_to_bev_matrix, warp_to_birds_eye

PITCH_TO_IMAGE = np.array(
    [
        [12.0, 2.0, 960.0],
        [0.0, 6.0, 600.0],
        [0.0, 0.004, 1.0],
    ],
    dtype=np.float64,
)
IMAGE_TO_PITCH = np.linalg.inv(PITCH_TO_IMAGE)


def test_image_to_pitch_roundtrip_and_horizon():
    pitch = np.array([[0.0, 0.0], [-36.0, -20.16], [52.5, 34.0]])
    hom = np.hstack([pitch, np.ones((len(pitch), 1))]) @ PITCH_TO_IMAGE.T
    img = hom[:, :2] / hom[:, 2:3]

    rec = image_to_pitch(img, IMAGE_TO_PITCH)
    assert np.allclose(rec, pitch, atol=1e-6)
    assert image_to_pitch(np.zeros((0, 2)), IMAGE_TO_PITCH).shape == (0, 2)

    horizon_h = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -0.01, 1.0]])
    mapped = image_to_pitch([[0.0, 50.0], [0.0, 100.0], [0.0, 150.0]], horizon_h)
    assert np.isfinite(mapped[0]).all()
    assert np.isnan(mapped[1:]).all()


def test_warp_to_birds_eye_places_pitch_points_at_expected_pixels():
    ppm = 5.0
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Paint a bright disc at the image location of the centre spot (0, 0) and (-36, -20.16)
    targets = np.array([[0.0, 0.0], [-36.0, -20.16]])
    hom = np.hstack([targets, np.ones((len(targets), 1))]) @ PITCH_TO_IMAGE.T
    img_pts = hom[:, :2] / hom[:, 2:3]
    for u, v in img_pts:
        cv2.circle(frame, (round(u), round(v)), 10, (0, 255, 0), -1)

    warped = warp_to_birds_eye(frame, IMAGE_TO_PITCH, pixels_per_metre=ppm)
    assert warped.shape == (*bev_canvas_size(ppm), 3)

    s_mat = pitch_to_bev_matrix(ppm)
    for x, y in targets:
        bx, by, _ = s_mat @ np.array([x, y, 1.0])
        patch = warped[round(by) - 2 : round(by) + 3, round(bx) - 2 : round(bx) + 3, 1]
        assert int(patch.max()) > 200

