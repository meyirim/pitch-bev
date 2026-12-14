"""Evaluate segmentation (mIoU) and calibration (accuracy@5, completeness).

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

Calibration, SoccerNet protocol (see evaluation/calib_eval.py), for several mask sources
in one pass; "gt" uses the rasterised annotation, an upper bound for the geometry:
    PYTHONPATH=src python scripts/eval.py calib --data ../data/test --out outputs/eval/calib_test \
        --source gt --source E1=checkpoints/e1_best.pt --source E2=checkpoints/e2_best.pt

Per source it writes devkit-style camera_<frame>.json (and homography_<frame>.json),
per_image.csv and summary.json with two scores: "camera" (official: the camera from
geometry.to_camera, goals included) and "homography" (ground lines projected with the
homography itself, goal classes dropped from the annotation).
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


def run_calibration(args) -> None:
    import csv
    import json

    import numpy as np
    from PIL import Image
    from tqdm import tqdm

    from pitchbev.data.experiment_subsets import rounded_circle_exclusions
    from pitchbev.data.rasterize_reviewed import IGNORE_ID, rasterize_reviewed
    from pitchbev.evaluation import calib_eval as ce
    from pitchbev.evaluation.seg_eval import LINE_WIDTH
    from pitchbev.geometry import estimate_homography, to_camera

    if args.out.exists():
        sys.exit(f"--out {args.out} already exists; choose a fresh directory")
    sources = {}
    for item in args.source:
        name, _, path = item.partition("=")
        if name == "gt" and not path:
            sources["gt"] = None
        else:
            from pitchbev.segmentation.predict import load_model, predict

            sources[name] = load_model(path or name, args.device)

    frames = sorted(p for p in args.data.glob("*.jpg") if p.stem.isdigit())[: args.limit]
    W, H = ce.EVAL_WIDTH, ce.EVAL_HEIGHT
    for name in sources:
        (args.out / name).mkdir(parents=True)
    rows, scores = [], {n: {"camera": [], "homography": []} for n in sources}
    for path in tqdm(frames, desc="calibrating"):
        raw = json.loads(path.with_suffix(".json").read_text())
        annotation = ce.load_annotation(path.with_suffix(".json"))
        with Image.open(path) as image:
            rgb = np.array(image.convert("RGB").resize((W, H), Image.Resampling.BILINEAR))
        row = {"image": path.name}
        for name, model in sources.items():
            if model is None:
                mask, _ = rasterize_reviewed(raw, H, W, rounded_circle_exclusions(raw, W, H), LINE_WIDTH)
                mask = np.where(mask == IGNORE_ID, 0, mask)
            else:
                mask = predict(model, rgb[:, :, ::-1].copy())
            homography = estimate_homography(mask)
            camera = to_camera(homography, W, H) if homography is not None else None
            if homography is not None:
                (args.out / name / f"homography_{path.stem}.json").write_text(json.dumps(homography.tolist()))
            if camera is not None:
                (args.out / name / f"camera_{path.stem}.json").write_text(json.dumps(camera))
            for kind, score in (("camera", ce.score_camera(camera, annotation, args.threshold)),
                                ("homography", ce.score_homography(homography, annotation, args.threshold))):
                scores[name][kind].append(score)
                row[f"{name}_{kind}_accuracy"] = "" if score is None else round(score["accuracy"], 4)
                row[f"{name}_{kind}_mirrored"] = "" if score is None else int(score["mirrored"])
        rows.append(row)

    with open(args.out / "per_image.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"data": str(args.data), "threshold_px": args.threshold, "resolution": [W, H],
               "sources": {n: {kind: ce.summarize(s) for kind, s in kinds.items()} for n, kinds in scores.items()}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"accuracy@{args.threshold:g} x completeness = score")
    for name, kinds in summary["sources"].items():
        for kind, m in kinds.items():
            print(f"{name:>4} {kind:<10} {m['accuracy']:.3f} x {m['completeness']:.3f} = {m['score']:.3f}")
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

    calib = sub.add_parser("calib", help="SoccerNet calibration accuracy@t and completeness")
    calib.add_argument("--data", required=True, type=Path, help="split folder with .jpg images and .json annotations")
    calib.add_argument("--out", required=True, type=Path, help="fresh output directory")
    calib.add_argument("--source", action="append", required=True,
                       help="'gt' (annotation masks) or NAME=checkpoint.pt; repeat")
    calib.add_argument("--threshold", type=float, default=5.0, help="pixel threshold at 960x540")
    calib.add_argument("--limit", type=int, help="evaluate only the first N images (sorted by name)")
    calib.add_argument("--device", help="torch device; default: MPS if available, else CPU")
    calib.set_defaults(func=run_calibration)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
