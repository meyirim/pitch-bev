"""Segmentation metrics (owner: Meiirim)."""

import numpy as np


def confusion_matrix(pred: np.ndarray, target: np.ndarray, num_classes: int) -> np.ndarray:
    """Accumulate a num_classes x num_classes confusion matrix for one mask pair."""
    raise NotImplementedError


def iou_per_class(conf: np.ndarray) -> np.ndarray:
    """IoU of every class from a confusion matrix."""
    raise NotImplementedError


def mean_iou(conf: np.ndarray, ignore_background: bool = True) -> float:
    """mIoU over pitch classes (background excluded by default)."""
    raise NotImplementedError
