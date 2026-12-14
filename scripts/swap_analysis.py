"""How left/right swaps happen per frame, and whether a one-side-per-frame vote fixes them.

For each checkpoint, every image of a split is predicted once. Line pixels whose target
has a mirror class (left/right) and whose prediction is either that class or its mirror
are counted as "sided". Per frame we report which share of them got the mirrored class:
    clean   < 10 % swapped
    mixed   10-90 % swapped (some lines right, some mirrored)
    flipped >= 90 % swapped (the whole frame read as the other half of the pitch)

The vote post-processing keeps, in each frame, the side (left or right) with more
predicted pixels and relabels the other side's pixels to their mirror class. It cannot
fix flipped frames and hurts frames that really show both halves; the summary reports the
mIoU and swap rate before and after so the trade-off is measured, not assumed.

    PYTHONPATH=src python scripts/swap_analysis.py --data ../data/test \
        --checkpoint E1=checkpoints/e1_best.pt --checkpoint E2=checkpoints/e2_best.pt \
        --out outputs/eval/swap_test
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pitchbev.classes import BACKGROUND_ID, CLASS_NAMES, CLASS_TO_ID, FLIP_PAIRS, NUM_CLASSES  # noqa: E402
from pitchbev.evaluation.seg_eval import load_sample, summarize  # noqa: E402
from pitchbev.evaluation.seg_metrics import confusion_matrix  # noqa: E402

MIRROR = np.array([CLASS_TO_ID[FLIP_PAIRS[name]] for name in CLASS_NAMES])
MIXED, FLIPPED = 0.10, 0.90


def side_of(name: str) -> int:
    """+1 for an element on the left half, -1 on the right half, 0 for centre elements."""
    left, right = name.find("left"), name.find("right")
    if left < 0 and right < 0:
        return 0
    if right < 0 or (0 <= left < right):
        return 1
    return -1


SIDE = np.array([side_of(name) for name in CLASS_NAMES])
SIDE[BACKGROUND_ID] = 0


def vote_one_side(pred: np.ndarray) -> np.ndarray:
    """Relabel the minority side's pixels to their mirror class."""
    sides = SIDE[pred]
    left, right = int((sides == 1).sum()), int((sides == -1).sum())
    if not left or not right:
        return pred
    minority = -1 if left >= right else 1
    out = pred.copy()
    hit = sides == minority
    out[hit] = MIRROR[pred[hit]]
    return out


def sided_counts(pred: np.ndarray, target: np.ndarray) -> tuple[int, int]:
    """(sided pixels, swapped pixels) among line pixels with a mirror class."""
    t = target.astype(np.int64)
    valid = (t > 0) & (t < NUM_CLASSES)
    t = np.where(valid, t, 0)
    has_mirror = valid & (MIRROR[t] != t)
    same = has_mirror & (pred == t)
    swapped = has_mirror & (pred == MIRROR[t])
    return int(same.sum() + swapped.sum()), int(swapped.sum())


def frame_kind(sided: int, swapped: int, min_pixels: int) -> str:
    if sided < min_pixels:
        return "no_sided_lines"
    share = swapped / sided
    return "flipped" if share >= FLIPPED else "mixed" if share >= MIXED else "clean"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--checkpoint", action="append", required=True, help="NAME=path; repeat")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--min-pixels", type=int, default=50, help="sided pixels a frame needs to be classified")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    from tqdm import tqdm

    from pitchbev.segmentation.predict import load_model, predict

    if args.out.exists():
        parser.error(f"--out {args.out} already exists")
    models = {}
    for item in args.checkpoint:
        name, _, path = item.partition("=")
        models[name] = load_model(path, args.device)

    images = sorted(args.data.glob("*.jpg"))[: args.limit]
    conf = {n: {"raw": np.zeros((NUM_CLASSES,) * 2, np.int64), "vote": np.zeros((NUM_CLASSES,) * 2, np.int64)}
            for n in models}
    rows, both_sides_targets, evaluated = [], 0, 0
    for path in tqdm(images, desc="frames"):
        try:
            rgb, target = load_sample(path)
        except (ValueError, KeyError, TypeError, OSError):
            continue
        evaluated += 1
        t_sides = SIDE[np.where(target < NUM_CLASSES, target, 0)]
        both_sides_targets += bool((t_sides == 1).any() and (t_sides == -1).any())
        row = {"image": path.name}
        for name, model in models.items():
            pred = predict(model, rgb[:, :, ::-1].copy())
            voted = vote_one_side(pred)
            conf[name]["raw"] += confusion_matrix(pred, target, NUM_CLASSES)
            conf[name]["vote"] += confusion_matrix(voted, target, NUM_CLASSES)
            sided, swapped = sided_counts(pred, target)
            row[f"{name}_sided"] = sided
            row[f"{name}_swapped"] = swapped
            row[f"{name}_kind"] = frame_kind(sided, swapped, args.min_pixels)
            row[f"{name}_swapped_after_vote"] = sided_counts(voted, target)[1]
        rows.append(row)

    args.out.mkdir(parents=True)
    with open(args.out / "per_image.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {"data": str(args.data), "evaluated_images": evaluated,
               "targets_with_both_sides": both_sides_targets, "models": {}}
    for name in models:
        sided = sum(r[f"{name}_sided"] for r in rows)
        swapped = sum(r[f"{name}_swapped"] for r in rows)
        kinds = [r[f"{name}_kind"] for r in rows]
        swapped_by_kind = {k: sum(r[f"{name}_swapped"] for r in rows if r[f"{name}_kind"] == k)
                           for k in ("clean", "mixed", "flipped", "no_sided_lines")}
        raw, vote = summarize(conf[name]["raw"]), summarize(conf[name]["vote"])
        summary["models"][name] = {
            "sided_pixels": sided,
            "swapped_share_of_sided": swapped / sided if sided else None,
            "frames": {k: kinds.count(k) for k in ("clean", "mixed", "flipped", "no_sided_lines")},
            "share_of_swapped_pixels_by_frame_kind": {k: v / swapped if swapped else None
                                                      for k, v in swapped_by_kind.items()},
            "swapped_share_after_vote": sum(r[f"{name}_swapped_after_vote"] for r in rows) / sided if sided else None,
            "foreground_miou": raw["foreground_miou"],
            "foreground_miou_after_vote": vote["foreground_miou"],
            "swap_rate_on_found_lines": raw["wrong_class_rate_on_found_lines"]
            * raw["left_right_swap_share_of_wrong_class"],
            "swap_rate_on_found_lines_after_vote": vote["wrong_class_rate_on_found_lines"]
            * vote["left_right_swap_share_of_wrong_class"],
        }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
