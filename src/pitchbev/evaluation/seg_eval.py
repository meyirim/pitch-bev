"""Segmentation evaluation on a SoccerNet calibration split folder (owner: Meiirim).

Targets are prepared exactly like the baseline validation subset: V2 rasterization
(rasterize_reviewed, 4 px lines at source resolution, rounded circle screening),
then nearest-neighbour resize to the 512x288 evaluation size. Images are resized
with PIL bilinear, as in training, so the scores are comparable with the
baseline's validation foreground mIoU.
"""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pitchbev.classes import BACKGROUND_ID, CLASS_NAMES, CLASS_TO_ID, FLIP_PAIRS, NUM_CLASSES
from pitchbev.data.experiment_subsets import rounded_circle_exclusions
from pitchbev.data.rasterize_reviewed import IGNORE_ID, rasterize_reviewed
from pitchbev.data.utils import target_palette
from pitchbev.evaluation.seg_metrics import (
    confusion_matrix,
    iou_per_class,
    line_iou,
    mean_iou,
    tolerance_counts,
    tolerant_iou,
)
from pitchbev.segmentation.predict import predict

EVAL_SIZE = (512, 288)  # width, height
LINE_WIDTH = 4
TOLERANCE_PX = 2


def load_sample(image_path: Path, size=EVAL_SIZE):
    """Return (rgb, target) at the evaluation size, or raise ValueError if unusable.

    rgb: H x W x 3 uint8; target: H x W uint8 with ids 0-26 and 255 = ignored.
    """
    annotation_path = image_path.with_suffix(".json")
    if not annotation_path.exists():
        raise ValueError("missing_annotation")
    annotation = json.loads(annotation_path.read_text())
    with Image.open(image_path) as image:
        photo = image.convert("RGB")
    excluded = rounded_circle_exclusions(annotation, photo.width, photo.height)
    mask, _ = rasterize_reviewed(annotation, photo.height, photo.width, excluded, LINE_WIDTH)
    target = np.array(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST))
    if not ((target > 0) & (target < NUM_CLASSES)).any():
        raise ValueError("no_supported_target_after_resize")
    rgb = np.array(photo.resize(size, Image.Resampling.BILINEAR))
    return rgb, target


def per_image_score(pred: np.ndarray, target: np.ndarray) -> float:
    """Foreground mIoU of one image over classes present in its target."""
    return mean_iou(confusion_matrix(pred, target, NUM_CLASSES), target_classes_only=True)


def evaluate_folder(model, data_dir, limit=None, n_overlays=8, tolerance=TOLERANCE_PX, progress=True):
    """Predict every annotated image of a split folder and accumulate metrics.

    Images are processed in sorted file-name order; limit takes the first N.
    Only the samples needed for overlays are kept in memory: the first n_overlays
    images (fixed before looking at scores) and the n_overlays worst-scoring ones.

    Returns (confusion matrix, tolerance counts, per-image rows, skipped rows,
    {"first": [...], "worst": [...]}) where the overlay lists hold (name, rgb, target, pred).
    """
    images = sorted(Path(data_dir).glob("*.jpg"))
    if limit:
        images = images[:limit]
    if not images:
        raise ValueError(f"No .jpg images in {data_dir}")
    if progress:
        from tqdm import tqdm

        images = tqdm(images, desc="evaluating")

    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    tol = np.zeros((NUM_CLASSES, 4), dtype=np.int64)
    rows, skipped, first, worst = [], [], [], []
    for path in images:
        try:
            rgb, target = load_sample(path)
        except (ValueError, KeyError, TypeError, OSError) as error:
            skipped.append({"image": path.name, "reason": str(error)})
            continue
        pred = predict(model, rgb[:, :, ::-1].copy())  # predict expects BGR
        conf += confusion_matrix(pred, target, NUM_CLASSES)
        tol += tolerance_counts(pred, target, NUM_CLASSES, tolerance)
        score = per_image_score(pred, target)
        rows.append({
            "image": path.name,
            "foreground_miou": score,
            "partial_supervision": bool((target == IGNORE_ID).any()),
        })
        sample = (path.name, rgb, target, pred)
        if len(first) < n_overlays:
            first.append(sample)
        if n_overlays and not np.isnan(score):
            worst.append((score, sample))
            worst.sort(key=lambda item: item[0])
            del worst[n_overlays:]
    return conf, tol, rows, skipped, {"first": first, "worst": [sample for _, sample in worst]}


def class_confusion(conf: np.ndarray) -> dict:
    """How often found line pixels get the wrong class, and how many of those are left/right swaps.

    Only pixels where both target and prediction are a marking are considered.
    """
    fg = np.arange(NUM_CLASSES) != BACKGROUND_ID
    found = conf[np.ix_(fg, fg)]
    total = found.sum()
    wrong = total - np.trace(found)
    swap = sum(
        conf[i, CLASS_TO_ID[FLIP_PAIRS[name]]]
        for i, name in enumerate(CLASS_NAMES)
        if i != BACKGROUND_ID and FLIP_PAIRS[name] != name
    )
    return {
        "wrong_class_rate_on_found_lines": float(wrong / total) if total else None,
        "left_right_swap_share_of_wrong_class": float(swap / wrong) if wrong else None,
    }


def summarize(conf: np.ndarray, tol: np.ndarray | None = None, tolerance: int = TOLERANCE_PX) -> dict:
    """Metrics in the same terms as the baseline report, plus error-analysis metrics."""
    iou = iou_per_class(conf)
    target_pixels = conf.sum(axis=1)
    supported = (target_pixels > 0) & (np.arange(NUM_CLASSES) != BACKGROUND_ID)
    iou_tol = tolerant_iou(tol) if tol is not None else np.full(NUM_CLASSES, np.nan)
    tol_scores = iou_tol[supported & ~np.isnan(iou_tol)]
    return {
        "foreground_miou": mean_iou(conf, target_classes_only=True),
        "foreground_miou_union_present": mean_iou(conf),
        f"foreground_miou_tol{tolerance}px": float(tol_scores.mean()) if tol_scores.size else None,
        "line_iou_class_agnostic": line_iou(conf),
        **class_confusion(conf),
        "foreground_classes_supported": int(supported.sum()),
        "per_class": [
            {
                "id": i,
                "name": name,
                "iou": None if np.isnan(iou[i]) else float(iou[i]),
                f"iou_tol{tolerance}px": None if np.isnan(iou_tol[i]) else float(iou_tol[i]),
                "target_pixels": int(target_pixels[i]),
                "predicted_pixels": int(conf[:, i].sum()),
            }
            for i, name in enumerate(CLASS_NAMES)
        ],
    }


def overlay(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.8) -> np.ndarray:
    """Colour class ids over the photo; background stays as the photo, ignored pixels gray."""
    colors = np.array(target_palette(), dtype=np.uint8)
    out = rgb.copy()
    painted = mask > 0
    out[painted] = (alpha * colors[mask[painted]] + (1 - alpha) * rgb[painted]).astype(np.uint8)
    return out


def contact_sheet(samples: list) -> Image.Image:
    """Rows of photo | target | prediction for (name, rgb, target, pred) samples."""
    rows = [np.hstack([rgb, overlay(rgb, target), overlay(rgb, pred)]) for _, rgb, target, pred in samples]
    return Image.fromarray(np.vstack(rows))


def short_name(name: str) -> str:
    """Compact class label for plots, e.g. "Big rect. left main" -> "BR L main"."""
    for old, new in (("Big rect.", "BR"), ("Small rect.", "SR"), ("Side line", "Side"), ("Circle", "Circ"),
                     ("left", "L"), ("right", "R"), ("Background", "bg")):
        name = name.replace(old, new)
    return name


def save_confusion_heatmap(conf: np.ndarray, path) -> None:
    """Row-normalised confusion matrix: for each target marking, where its pixels went."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = conf[1:].astype(np.float64)  # target markings only
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(rows.sum(axis=1, keepdims=True) > 0, rows / rows.sum(axis=1, keepdims=True), 0.0)
    labels = [short_name(n) for n in CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(share, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_CLASSES), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(NUM_CLASSES - 1), labels[1:], fontsize=8)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("target class")
    ax.set_title("Share of each target class's pixels by predicted class")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(out_dir, conf, rows, skipped, samples: dict, meta: dict,
                 tol: np.ndarray | None = None, tolerance: int = TOLERANCE_PX) -> dict:
    """Write metrics, CSV tables, the confusion heatmap and overlay sheets."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    summary = {**meta, "evaluated_images": len(rows), "skipped_images": len(skipped),
               "tolerance_px": tolerance, **summarize(conf, tol, tolerance)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")

    with open(out / "per_class.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary["per_class"][0]))
        writer.writeheader()
        writer.writerows(summary["per_class"])
    with open(out / "confusion_matrix.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target \\ predicted", *CLASS_NAMES])
        for name, row in zip(CLASS_NAMES, conf):
            writer.writerow([name, *row.tolist()])
    save_confusion_heatmap(conf, out / "confusion_heatmap.png")
    with open(out / "per_image.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "foreground_miou", "partial_supervision"])
        writer.writeheader()
        writer.writerows(rows)
    with open(out / "skipped.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "reason"])
        writer.writeheader()
        writer.writerows(skipped)

    # Rows: photo | target | prediction. "first" is fixed file order, "worst" are failure cases.
    for kind in ("first", "worst"):
        if samples.get(kind):
            contact_sheet(samples[kind]).save(out / f"overlays_{kind}.jpg", quality=92)
            (out / f"overlays_{kind}.txt").write_text("\n".join(s[0] for s in samples[kind]) + "\n")
    return summary
