import numpy as np
import pytest

from pitchbev.evaluation.seg_metrics import (
    confusion_matrix,
    iou_per_class,
    line_iou,
    mean_iou,
    tolerance_counts,
    tolerant_iou,
)


def test_perfect_prediction():
    target = np.array([[0, 1, 1], [0, 2, 2], [0, 0, 3]])
    conf = confusion_matrix(target, target, num_classes=4)
    assert conf.sum() == target.size
    assert mean_iou(conf) == pytest.approx(1.0)


def test_completely_wrong_prediction():
    target = np.array([[1, 1], [2, 2]])
    pred = np.array([[2, 2], [1, 1]])
    conf = confusion_matrix(pred, target, num_classes=3)
    assert mean_iou(conf) == pytest.approx(0.0)


def test_partial_overlap():
    # class 1: target 4 px, prediction 2 of them + 2 extra px -> IoU = 2 / 6
    target = np.array([[1, 1, 1, 1], [0, 0, 0, 0]])
    pred = np.array([[1, 1, 0, 0], [1, 1, 0, 0]])
    iou = iou_per_class(confusion_matrix(pred, target, num_classes=2))
    assert iou[1] == pytest.approx(2 / 6)


def test_absent_classes_are_skipped():
    target = np.array([[0, 1], [0, 1]])
    conf = confusion_matrix(target, target, num_classes=5)
    iou = iou_per_class(conf)
    assert np.isnan(iou[2]) and np.isnan(iou[3]) and np.isnan(iou[4])
    assert mean_iou(conf) == pytest.approx(1.0)


def test_background_can_be_included():
    target = np.array([[0, 0], [1, 1]])
    pred = np.array([[0, 1], [1, 1]])
    conf = confusion_matrix(pred, target, num_classes=2)
    # background IoU = 1/2, class 1 IoU = 2/3
    assert mean_iou(conf, ignore_background=False) == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert mean_iou(conf) == pytest.approx(2 / 3)


def test_matrices_can_be_summed_over_frames():
    a = np.array([[1, 0]])
    b = np.array([[0, 1]])
    conf = confusion_matrix(a, a, 2) + confusion_matrix(b, a, 2)
    assert conf.sum() == 4


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        confusion_matrix(np.zeros((2, 2)), np.zeros((3, 3)), num_classes=2)


def test_line_iou_ignores_class_identity():
    target = np.array([[1, 1, 0, 0]])
    pred = np.array([[2, 2, 0, 0]])
    conf = confusion_matrix(pred, target, num_classes=3)
    assert mean_iou(conf) == pytest.approx(0.0)
    assert line_iou(conf) == pytest.approx(1.0)


def test_tolerant_iou_equals_iou_without_tolerance():
    rng = np.random.default_rng(1)
    target = rng.integers(0, 4, size=(20, 30))
    pred = rng.integers(0, 4, size=(20, 30))
    target[0, :5] = 255  # ignored pixels
    counts = tolerance_counts(pred, target, 4, tolerance=0)
    assert np.allclose(tolerant_iou(counts), iou_per_class(confusion_matrix(pred, target, 4)), equal_nan=True)


def test_tolerance_forgives_one_pixel_shift():
    target = np.zeros((10, 10), dtype=np.uint8)
    pred = np.zeros((10, 10), dtype=np.uint8)
    target[:, 4] = 1
    pred[:, 5] = 1  # same line, shifted by one pixel
    assert tolerant_iou(tolerance_counts(pred, target, 2, tolerance=0))[1] == pytest.approx(0.0)
    assert tolerant_iou(tolerance_counts(pred, target, 2, tolerance=1))[1] == pytest.approx(1.0)
