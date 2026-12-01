"""Tactical mini-map rendering (owner: Meiirim)."""

import numpy as np


def draw_pitch_template(pixels_per_metre: float = 5.0) -> np.ndarray:
    """Draw an empty 2D pitch using the dimensions from pitch_model.py."""
    raise NotImplementedError


def draw_minimap(players_pitch: np.ndarray, pixels_per_metre: float = 5.0) -> np.ndarray:
    """Draw player points (N x 2, metres) on the pitch template."""
    raise NotImplementedError


def compose_frame(frame: np.ndarray, minimap: np.ndarray) -> np.ndarray:
    """Place the video frame and the mini-map side by side."""
    raise NotImplementedError
