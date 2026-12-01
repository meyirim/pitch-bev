"""Image-to-pitch point correspondences (owner: Anuar)."""

import numpy as np


def find_correspondences(lines: dict, ellipses: dict) -> tuple[np.ndarray, np.ndarray]:
    """Intersect pairs of known lines (and use circle points) to get matching points.

    Returns:
        (image_points N x 2 in pixels, pitch_points N x 2 in metres), see pitch_model.py.
    """
    raise NotImplementedError
