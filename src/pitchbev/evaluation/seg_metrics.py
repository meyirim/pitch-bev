"""Segmentation metrics (owner: Meiirim)."""

import numpy as np

from pitchbev.classes import BACKGROUND_ID


def confusion_matrix(pred: np.ndarray, target: np.ndarray, num_classes: int) -> np.ndarray:
    """Accumulate a num_classes x num_classes confusion matrix for one mask pair.

    Rows are ground-truth classes, columns are predicted classes. Pixels whose
    target is outside [0, num_classes) are ignored.
    """
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape}, target {target.shape}")
    pred = pred.astype(np.int64).ravel()
    target = target.astype(np.int64).ravel()
    valid = (target >= 0) & (target < num_classes)
    index = target[valid] * num_classes + pred[valid]
    return np.bincount(index, minlength=num_classes**2).reshape(num_classes, num_classes)


def iou_per_class(conf: np.ndarray) -> np.ndarray:
    """IoU of every class from a confusion matrix.

    Classes that appear neither in the ground truth nor in the prediction get NaN,
    so they can be skipped when averaging.
    """
    conf = conf.astype(np.float64)
    intersection = np.diag(conf)
    union = conf.sum(axis=0) + conf.sum(axis=1) - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, intersection / union, np.nan)


def mean_iou(conf: np.ndarray, ignore_background: bool = True, target_classes_only: bool = False) -> float:
    """mIoU over pitch classes (background excluded by default).

    By default every class present in the target or the prediction is averaged
    (false positives of absent classes count as IoU 0). With target_classes_only,
    only classes present in the ground truth are averaged; this matches the
    "foreground mIoU" reported for the segmentation baseline.
    """
    iou = iou_per_class(conf)
    if target_classes_only:
        iou = np.where(conf.sum(axis=1) > 0, iou, np.nan)
    if ignore_background:
        iou = np.delete(iou, BACKGROUND_ID)
    if np.all(np.isnan(iou)):
        return float("nan")
    return float(np.nanmean(iou))
