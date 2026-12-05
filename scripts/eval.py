"""Evaluate segmentation (mIoU) and, later, calibration (accuracy@5, completeness).

Segmentation, on a SoccerNet calibration split folder (images + same-name .json):
    PYTHONPATH=src python scripts/eval.py seg --checkpoint checkpoints/best.pt \
        --data ../data/valid --out outputs/eval/valid_best --device cpu

Quick check on the first 50 images:
    PYTHONPATH=src python scripts/eval.py seg --checkpoint checkpoints/best.pt \
        --data ../data/valid --out outputs/eval/valid_quick --limit 50

Writes metrics.json, per_class.csv, per_image.csv, skipped.csv, confusion_matrix.csv,
confusion_heatmap.png and overlay sheets (photo | target | prediction) for the first
and the worst images. Besides the baseline's foreground mIoU it reports a class-agnostic
line IoU, mIoU with a pixel tolerance (--tolerance, default 2) and how often found line
pixels get the wrong class (and how many of those are left/right swaps).
"""

import argparse
import sys
from pathlib import Path


def run_segmentation(args) -> None:
    from pitchbev.evaluation.seg_eval import EVAL_SIZE, evaluate_folder, write_report
    from pitchbev.segmentation.predict import load_model

    if args.out.exists():
        sys.exit(f"--out {args.out} already exists; choose a fresh directory")
    model = load_model(args.checkpoint, args.device)
    conf, tol, rows, skipped, samples = evaluate_folder(model, args.data, args.limit, args.overlays, args.tolerance)
    meta = {
        "checkpoint": str(args.checkpoint),
        "data": str(args.data),
        "limit": args.limit,
        "eval_size": list(EVAL_SIZE),
    }
    summary = write_report(args.out, conf, rows, skipped, samples, meta, tol, args.tolerance)
    print(f"images evaluated: {summary['evaluated_images']}, skipped: {summary['skipped_images']}")
    print(f"foreground mIoU: {summary['foreground_miou']:.4f}")
    print(f"foreground mIoU (union-present): {summary['foreground_miou_union_present']:.4f}")
    print(f"foreground mIoU, {args.tolerance} px tolerance: {summary[f'foreground_miou_tol{args.tolerance}px']:.4f}")
    print(f"line IoU, class-agnostic: {summary['line_iou_class_agnostic']:.4f}")
    print(f"wrong class on found line pixels: {summary['wrong_class_rate_on_found_lines']:.1%}"
          f" (left/right swaps: {summary['left_right_swap_share_of_wrong_class']:.1%} of them)")
    print(f"report: {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="task", required=True)

    seg = sub.add_parser("seg", help="segmentation mIoU on a split folder")
    seg.add_argument("--checkpoint", required=True, type=Path)
    seg.add_argument("--data", required=True, type=Path, help="split folder with .jpg images and .json annotations")
    seg.add_argument("--out", required=True, type=Path, help="fresh output directory")
    seg.add_argument("--limit", type=int, help="evaluate only the first N images (sorted by name)")
    seg.add_argument("--overlays", type=int, default=8, help="rows in the overlay sheets")
    seg.add_argument("--tolerance", type=int, default=2, help="pixel tolerance for the tolerant mIoU")
    seg.add_argument("--device", help="torch device; default: MPS if available, else CPU")
    seg.set_defaults(func=run_segmentation)

    # TODO(Meiirim): "calib" task once geometry.estimate_homography is ready
    # (accuracy@5, completeness via evaluation.calib_eval).

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
