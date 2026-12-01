"""Player positions from a pre-trained YOLO detector (owner: Meiirim)."""

import numpy as np


def detect_players(image: np.ndarray) -> np.ndarray:
    """Detect people with a pre-trained Ultralytics YOLO model.

    Returns:
        N x 2 array of foot points (bottom-centre of each box) in image pixels.
    """
    raise NotImplementedError
