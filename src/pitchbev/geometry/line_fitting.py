"""Fit lines and ellipses to per-class mask pixels (owner: Anuar)."""

import numpy as np


def fit_lines(mask: np.ndarray) -> dict:
    """Fit a 2D line to every straight ground class present in the mask.

    Returns:
        {class name: (a, b, c)} for lines a*x + b*y + c = 0 in image pixels.
    """
    raise NotImplementedError


def fit_ellipses(mask: np.ndarray) -> dict:
    """Fit an ellipse to every circle class present in the mask (cv2.fitEllipse).

    Returns:
        {class name: ellipse parameters}.
    """
    raise NotImplementedError
