"""Inference (owner: Kenzhe)."""

import numpy as np


def load_model(checkpoint_path: str):
    """Load a trained model from a checkpoint."""
    raise NotImplementedError


def predict(model, image: np.ndarray) -> np.ndarray:
    """Segment one BGR frame.

    Returns:
        uint8 mask (H, W) of class ids, same format as data.rasterize.rasterize_annotation.
    """
    raise NotImplementedError
