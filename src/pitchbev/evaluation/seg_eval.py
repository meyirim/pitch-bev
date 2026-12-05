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

from pitchbev.classes import CLASS_NAMES, NUM_CLASSES
from pitchbev.data.experiment_subsets import rounded_circle_exclusions
from pitchbev.data.rasterize_reviewed import IGNORE_ID, rasterize_reviewed
from pitchbev.data.utils import target_palette
from pitchbev.evaluation.seg_metrics import confusion_matrix, iou_per_class, mean_iou
from pitchbev.segmentation.predict import predict

EVAL_SIZE = (512, 288)  # width, height
LINE_WIDTH = 4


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


def evaluate_folder(model, data_dir, limit=None, n_overlays=8, progress=True):
    """Predict every annotated image of a split folder and accumulate metrics.

    Images are processed in sorted file-name order; limit takes the first N.
    Only the samples needed for overlays are kept in memory: the first n_overlays
    images (fixed before looking at scores) and the n_overlays worst-scoring ones.

    Returns (confusion matrix, per-image rows, skipped rows, {"first": [...], "worst": [...]})
    where the overlay lists hold (name, rgb, target, pred).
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
    rows, skipped, first, worst = [], [], [], []
    for path in images:
        try:
            rgb, target = load_sample(path)
        except (ValueError, KeyError, TypeError, OSError) as error:
            skipped.append({"image": path.name, "reason": str(error)})
            continue
        pred = predict(model, rgb[:, :, ::-1].copy())  # predict expects BGR
        conf += confusion_matrix(pred, target, NUM_CLASSES)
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
    return conf, rows, skipped, {"first": first, "worst": [sample for _, sample in worst]}


def summarize(conf: np.ndarray) -> dict:
    """Metrics in the same terms as the baseline report."""
    iou = iou_per_class(conf)
    target_pixels = conf.sum(axis=1)
    return {
        "foreground_miou": mean_iou(conf, target_classes_only=True),
        "foreground_miou_union_present": mean_iou(conf),
        "foreground_classes_supported": int((target_pixels[1:] > 0).sum()),
        "per_class": [
            {
                "id": i,
                "name": name,
                "iou": None if np.isnan(iou[i]) else float(iou[i]),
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


def write_report(out_dir, conf, rows, skipped, samples: dict, meta: dict) -> dict:
    """Write metrics.json, per_class.csv, per_image.csv, skipped.csv and overlay sheets."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    summary = {**meta, "evaluated_images": len(rows), "skipped_images": len(skipped), **summarize(conf)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")

    with open(out / "per_class.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "name", "iou", "target_pixels", "predicted_pixels"])
        writer.writeheader()
        writer.writerows(summary["per_class"])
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
