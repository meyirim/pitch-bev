"""Homography estimation (owner: Anuar)."""

import numpy as np

MIN_CORRESPONDENCES = 4


def estimate_homography(mask: np.ndarray):
    """Estimate the image-to-pitch homography from a class mask.

    Pipeline: line_fitting -> correspondences -> cv2.findHomography(..., cv2.RANSAC).

    Returns:
        3x3 array mapping image pixels to pitch metres, or None when there are
        fewer than MIN_CORRESPONDENCES usable points.
    """
    raise NotImplementedError


def to_camera(homography: np.ndarray, image_width: int, image_height: int):
    """Convert the homography to camera parameters for the official SoccerNet
    evaluation (Camera.from_homography in the sn-calibration devkit)."""
    raise NotImplementedError
