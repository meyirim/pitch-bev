"""Segmentation metrics (owner: Meiirim)."""

import cv2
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


def line_iou(conf: np.ndarray) -> float:
    """Class-agnostic IoU of "any marking" vs background.

    Measures whether the model finds the lines at all, regardless of which
    marking class it assigns to them.
    """
    fg = np.arange(conf.shape[0]) != BACKGROUND_ID
    intersection = conf[np.ix_(fg, fg)].sum()
    union = conf[fg, :].sum() + conf[:, fg].sum() - intersection
    return float(intersection / union) if union else float("nan")


def tolerance_counts(pred: np.ndarray, target: np.ndarray, num_classes: int, tolerance: int) -> np.ndarray:
    """Per-class pixel counts for IoU with a distance tolerance, for one mask pair.

    Returns a num_classes x 4 array of
    [prediction pixels within `tolerance` px of the same-class target,
     prediction pixels, target pixels within `tolerance` px of the same-class prediction,
     target pixels].
    Pixels whose target is outside [0, num_classes) (e.g. 255 = ignored) are skipped.
    Sum the arrays over images and pass the total to tolerant_iou.
    """
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape}, target {target.shape}")
    valid = (target >= 0) & (target < num_classes)
    size = 2 * tolerance + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    counts = np.zeros((num_classes, 4), dtype=np.int64)
    for c in np.union1d(np.unique(pred[valid]), np.unique(target[valid])):
        p = ((pred == c) & valid).astype(np.uint8)
        t = (target == c).astype(np.uint8)
        p_near_t = cv2.dilate(t, kernel) if tolerance else t
        t_near_p = cv2.dilate(p, kernel) if tolerance else p
        counts[c] = [(p & p_near_t).sum(), p.sum(), (t & t_near_p).sum(), t.sum()]
    return counts


def tolerant_iou(counts: np.ndarray) -> np.ndarray:
    """IoU per class with a distance tolerance, from summed tolerance_counts.

    Uses tolerant precision p and recall r in IoU = p*r / (p + r - p*r), which is
    exactly the ordinary IoU when the tolerance is 0. Classes absent from both
    prediction and target get NaN.
    """
    counts = counts.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(counts[:, 1] > 0, counts[:, 0] / counts[:, 1], 0.0)
        r = np.where(counts[:, 3] > 0, counts[:, 2] / counts[:, 3], 0.0)
        iou = np.where(p + r - p * r > 0, p * r / (p + r - p * r), 0.0)
    present = (counts[:, 1] > 0) | (counts[:, 3] > 0)
    return np.where(present, iou, np.nan)
