"""Bird's-eye view rendering (owner: Anuar)."""

import cv2
import numpy as np

from pitchbev import pitch_model as pm

DEFAULT_MARGIN_M = 3.0


def bev_canvas_size(pixels_per_metre: float = 10.0, margin_m: float = DEFAULT_MARGIN_M) -> tuple[int, int]:
    """Return (height, width) in pixels for a bird's-eye view pitch canvas."""
    if pixels_per_metre <= 0:
        raise ValueError("pixels_per_metre must be positive")
    width = round((pm.PITCH_LENGTH + 2.0 * margin_m) * pixels_per_metre)
    height = round((pm.PITCH_WIDTH + 2.0 * margin_m) * pixels_per_metre)
    return height, width


def pitch_to_bev_matrix(pixels_per_metre: float = 10.0, margin_m: float = DEFAULT_MARGIN_M) -> np.ndarray:
    """3x3 affine matrix mapping pitch metres (x, y) to BEV canvas pixels (u, v)."""
    if pixels_per_metre <= 0:
        raise ValueError("pixels_per_metre must be positive")
    offset_x = (pm.PITCH_LENGTH / 2.0 + margin_m) * pixels_per_metre
    offset_y = (pm.PITCH_WIDTH / 2.0 + margin_m) * pixels_per_metre
    return np.array(
        [
            [pixels_per_metre, 0.0, offset_x],
            [0.0, pixels_per_metre, offset_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def warp_to_birds_eye(
    image: np.ndarray,
    homography: np.ndarray,
    pixels_per_metre: float = 10.0,
    margin_m: float = DEFAULT_MARGIN_M,
) -> np.ndarray:
    """Warp a frame onto a top-down pitch image (cv2.warpPerspective)."""
    h_mat = np.asarray(homography, dtype=np.float64)
    if h_mat.shape != (3, 3):
        raise ValueError(f"Expected 3x3 homography, got shape {h_mat.shape}")
    height, width = bev_canvas_size(pixels_per_metre, margin_m)
    transform = pitch_to_bev_matrix(pixels_per_metre, margin_m) @ h_mat
    return cv2.warpPerspective(image, transform, (width, height))


def image_to_pitch(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Map N x 2 image points to N x 2 pitch coordinates in metres.

    Points at or behind the horizon (homogeneous depth w <= 1e-12) become NaN.
    """
    h_mat = np.asarray(homography, dtype=np.float64)
    if h_mat.shape != (3, 3):
        raise ValueError(f"Expected 3x3 homography, got shape {h_mat.shape}")
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    hom = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)]) @ h_mat.T
    w = hom[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        mapped = hom[:, :2] / w
    mapped[w[:, 0] <= 1e-12] = np.nan
    return mapped
