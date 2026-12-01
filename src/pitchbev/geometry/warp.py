"""Bird's-eye view rendering (owner: Anuar)."""

import numpy as np


def warp_to_birds_eye(image: np.ndarray, homography: np.ndarray, pixels_per_metre: float = 10.0) -> np.ndarray:
    """Warp a frame onto a top-down pitch image (cv2.warpPerspective)."""
    raise NotImplementedError


def image_to_pitch(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Map N x 2 image points to N x 2 pitch coordinates in metres."""
    raise NotImplementedError
