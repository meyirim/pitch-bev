"""Segmentation evaluation without a trained checkpoint or the real dataset."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from pitchbev.classes import CLASS_TO_ID, NUM_CLASSES
from pitchbev.evaluation.seg_eval import EVAL_SIZE, class_confusion, evaluate_folder, load_sample, summarize, write_report
from pitchbev.evaluation.seg_metrics import confusion_matrix, mean_iou

MIDDLE = CLASS_TO_ID["Middle line"]


class ConstantModel(torch.nn.Module):
    """Predicts one class everywhere."""

    def __init__(self, class_id):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.class_id = class_id

    def forward(self, image):
        logits = torch.zeros(image.shape[0], NUM_CLASSES, *image.shape[-2:])
        logits[:, self.class_id] = 1
        return logits


def _write_frame(folder, stem, annotation):
    Image.new("RGB", (960, 540), (40, 120, 40)).save(folder / f"{stem}.jpg")
    if annotation is not None:
        (folder / f"{stem}.json").write_text(json.dumps(annotation))


@pytest.fixture
def split(tmp_path):
    middle = {"Middle line": [{"x": 0.5, "y": 0.0}, {"x": 0.5, "y": 1.0}]}
    _write_frame(tmp_path, "00000", middle)
    _write_frame(tmp_path, "00001", middle)
    _write_frame(tmp_path, "00002", None)  # no annotation -> skipped
    return tmp_path


def test_load_sample_matches_eval_size(split):
    rgb, target = load_sample(split / "00000.jpg")
    assert rgb.shape == (EVAL_SIZE[1], EVAL_SIZE[0], 3)
    assert target.shape == (EVAL_SIZE[1], EVAL_SIZE[0])
    assert set(np.unique(target)) == {0, MIDDLE}


def test_target_only_miou_ignores_false_positive_classes():
    target = np.array([[1, 1], [0, 0]])
    pred = np.array([[1, 1], [2, 0]])
    conf = confusion_matrix(pred, target, 3)
    assert mean_iou(conf, target_classes_only=True) == pytest.approx(1.0)
    assert mean_iou(conf) == pytest.approx(0.5)  # class 2 is a false positive with IoU 0


def test_evaluate_and_report(split, tmp_path_factory):
    conf, tol, rows, skipped, samples = evaluate_folder(ConstantModel(MIDDLE), split, n_overlays=1, progress=False)
    assert [r["image"] for r in rows] == ["00000.jpg", "00001.jpg"]
    assert skipped == [{"image": "00002.jpg", "reason": "missing_annotation"}]
    assert len(samples["first"]) == 1 and len(samples["worst"]) == 1

    summary = summarize(conf, tol)
    # Middle line is predicted everywhere: IoU = line pixels / all pixels, small but > 0.
    assert 0 < summary["foreground_miou"] < 0.1
    assert summary["foreground_classes_supported"] == 1

    out = tmp_path_factory.mktemp("eval") / "report"
    write_report(out, conf, rows, skipped, samples, {"checkpoint": "fake"}, tol)
    for name in ("metrics.json", "per_class.csv", "per_image.csv", "skipped.csv", "confusion_matrix.csv",
                 "confusion_heatmap.png", "overlays_first.jpg", "overlays_worst.jpg"):
        assert (out / name).exists()
    assert json.loads((out / "metrics.json").read_text())["evaluated_images"] == 2
    with pytest.raises(FileExistsError):
        write_report(out, conf, rows, skipped, samples, {})


def test_cli_help():
    result = subprocess.run([sys.executable, "scripts/eval.py", "seg", "--help"], capture_output=True, text=True)
    assert result.returncode == 0 and "--checkpoint" in result.stdout


def test_class_confusion_counts_left_right_swaps():
    left, right = CLASS_TO_ID["Circle left"], CLASS_TO_ID["Circle right"]
    target = np.array([[left, left, MIDDLE, 0]])
    pred = np.array([[right, left, left, 0]])
    result = class_confusion(confusion_matrix(pred, target, NUM_CLASSES))
    assert result["wrong_class_rate_on_found_lines"] == pytest.approx(2 / 3)
    assert result["left_right_swap_share_of_wrong_class"] == pytest.approx(1 / 2)
