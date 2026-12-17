"""Build the poster figures from the evaluation outputs and the trained models.

    PYTHONPATH=src python docs/poster/make_figures.py

Needs the local SoccerNet `test` split (../data/test), the checkpoints in checkpoints/
(e2_best.pt, yolo11n.pt) and the evaluation reports in outputs/eval/ (see
docs/evaluation.md). Writes into docs/poster/build/, which stays out of Git because it
contains SoccerNet frames.

Example frames are chosen by rule, not by hand:
- segmentation: the E2 test frames at the 90th and 50th percentile of per-image mIoU,
  and the frame with the most sided line pixels among those whose left/right labels
  are mostly swapped (scripts/swap_analysis.py);
- bird's-eye view: among frames whose E2 camera scores 1.0 and camera >= 0.9 (first
  60 by name), the one with the most detected people.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pitchbev.demo import minimap, teams  # noqa: E402
from pitchbev.demo.pipeline import (  # noqa: E402
    AutoHomography, DemoPipeline, class_palette, draw_pitch_reprojection, draw_players_on_frame, overlay_mask,
)
from pitchbev.geometry import estimate_homography, fit_ellipses, fit_lines, warp_to_birds_eye  # noqa: E402

DATA = ROOT.parent / "data" / "test"
EVAL = ROOT / "outputs" / "eval"
OUT = Path(__file__).resolve().parent / "build"
SEG_FRAMES = {"good": "01903", "median": "02245", "swap": "00520"}
BEV_FRAME = "00515"


def save(name: str, image: np.ndarray, quality: int = 90) -> None:
    cv2.imwrite(str(OUT / name), image, [cv2.IMWRITE_JPEG_QUALITY, quality])


def dim(image: np.ndarray, factor: float = 0.55) -> np.ndarray:
    return (image.astype(np.float32) * factor).astype(np.uint8)


def annotation_mask(stem: str, height: int, width: int) -> np.ndarray:
    from pitchbev.data.experiment_subsets import rounded_circle_exclusions
    from pitchbev.data.rasterize_reviewed import IGNORE_ID, rasterize_reviewed
    from pitchbev.evaluation.seg_eval import LINE_WIDTH

    raw = json.loads((DATA / f"{stem}.json").read_text())
    mask, _ = rasterize_reviewed(raw, height, width, rounded_circle_exclusions(raw, width, height), LINE_WIDTH)
    return np.where(mask == IGNORE_ID, 0, mask).astype(np.uint8)


def thick(mask: np.ndarray, size: int = 3) -> np.ndarray:
    """Dilate class ids so thin lines stay visible when the tile is printed small."""
    return cv2.dilate(mask, np.ones((size, size), np.uint8))


def segmentation_tiles(model, predict) -> None:
    for key, stem in SEG_FRAMES.items():
        frame = cv2.imread(str(DATA / f"{stem}.jpg"))
        h, w = frame.shape[:2]
        save(f"seg_{key}_photo.jpg", frame)
        save(f"seg_{key}_gt.jpg", overlay_mask(dim(frame), thick(annotation_mask(stem, h, w)), alpha=1.0))
        save(f"seg_{key}_pred.jpg", overlay_mask(dim(frame), thick(predict(model, frame)), alpha=1.0))


def draw_fitted(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Lines and ellipses fitted to the mask, in each class colour."""
    from pitchbev.classes import CLASS_TO_ID

    palette = class_palette()
    out = dim(frame, 0.45)
    h, w = mask.shape
    for name, (a, b, c) in fit_lines(mask).items():
        colour = tuple(int(v) for v in palette[CLASS_TO_ID[name]])
        if abs(b) > abs(a):
            p1, p2 = (-10 * w, (-c + 10 * w * a) / b), (11 * w, (-c - 11 * w * a) / b)
        else:
            p1, p2 = ((-c + 10 * h * b) / a, -10 * h), ((-c - 11 * h * b) / a, 11 * h)
        ok, q1, q2 = cv2.clipLine((0, 0, w, h), tuple(int(round(v)) for v in p1), tuple(int(round(v)) for v in p2))
        if ok:
            cv2.line(out, q1, q2, colour, 4, cv2.LINE_AA)
    for name, ellipse in fit_ellipses(mask).items():
        colour = tuple(int(v) for v in palette[CLASS_TO_ID[name]])
        (cx, cy), (ew, eh) = ellipse["center"], ellipse["axes"]
        cv2.ellipse(out, (int(cx), int(cy)), (int(ew / 2), int(eh / 2)), ellipse["angle"], 0, 360, colour, 4,
                    cv2.LINE_AA)
    return out


def bev_tiles(model, predict, detector) -> None:
    frame = cv2.imread(str(DATA / f"{BEV_FRAME}.jpg"))
    mask = predict(model, frame)
    homography = estimate_homography(mask)
    if homography is None:
        raise SystemExit(f"no homography for {BEV_FRAME}")

    pipeline = DemoPipeline(segment=lambda f: mask, homography=AutoHomography(estimate_homography),
                            detector=detector, imgsz=960, show_mask=False, show_pitch=True)
    located = pipeline.locate(frame)
    classifier = teams.TeamClassifier().fit(teams.jersey_features(frame, located.boxes[located.on_pitch]))
    labels = classifier.predict(teams.jersey_features(frame, located.boxes[located.on_pitch]))
    team_colours = classifier.colors()
    colours = [team_colours[label] if label >= 0 else (teams.display_color(f) if label == teams.OTHER
                                                        else (128, 128, 128))
               for label, f in zip(labels, teams.jersey_features(frame, located.boxes[located.on_pitch]))]

    save("pipe_1_frame.jpg", frame)
    save("pipe_2_mask.jpg", overlay_mask(dim(frame), thick(mask, 5), alpha=1.0))
    save("pipe_3_lines.jpg", draw_fitted(frame, mask))
    projected = draw_pitch_reprojection(frame, homography, color=(255, 255, 0), thickness=3)
    save("pipe_4_reprojection.jpg", projected)
    save("bev_frame.jpg", draw_players_on_frame(projected, located.boxes, located.on_pitch, colours))
    warp = warp_to_birds_eye(frame, homography, pixels_per_metre=10)
    ys, xs = np.nonzero(warp.max(axis=2) > 0)
    pad = 15
    save("bev_warp.jpg", warp[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad])
    save("bev_minimap.jpg", minimap.draw_minimap(located.players_pitch, pixels_per_metre=10, colors=colours))
    print(f"{BEV_FRAME}: {int(located.on_pitch.sum())} players on the pitch, teams {team_colours}")


def calibration_chart() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    refined = json.loads((EVAL / "calib_test" / "summary_refined_camera.json").read_text())
    e0 = json.loads((EVAL / "calib_test_e0" / "summary.json").read_text())["sources"]["E0"]
    seg = {name: json.loads((EVAL / folder / "metrics.json").read_text())["foreground_miou"]
           for name, folder in (("E0", "test_full_analysis"), ("E1", "e1_test"), ("E2", "e2_test"))}
    rows = [("E0", e0), ("E1", refined["E1"]), ("E2", refined["E2"]), ("Annotation\nmasks", refined["gt"])]
    labels = [name if name not in seg else f"{name}\nmIoU {seg[name]:.2f}" for name, _ in rows]
    homography = [r["homography"]["score"] for _, r in rows]
    camera = [r["camera"]["score"] for _, r in rows]

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 15, "svg.fonttype": "none"})
    text, secondary, grid = "#191919", "#666666", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(9.6, 4.5))
    x = np.arange(len(rows))
    width = 0.37
    gap = 0.03  # surface gap between the two bars of a group
    series = ((-1, homography, "#257de0", "#ffffff", "Homography (ground lines)"),
              (1, camera, "#f47230", "#191919", "Camera, official protocol"))
    for offset, values, colour, label_ink, name in series:
        xs = x + offset * (width / 2 + gap / 2)
        ax.bar(xs, values, width, color=colour, label=name, zorder=3)
        for xi, v in zip(xs, values):  # values inside the bar top, ink chosen for contrast
            ax.text(xi, v - 0.015, f"{v:.2f}", ha="center", va="top", color=label_ink, fontsize=13.5,
                    fontweight="semibold", zorder=5)
    for value, name in ((0.55, "2023 winner\n0.55"), (0.08, "SoccerNet\nbaseline 0.08")):
        ax.axhline(value, color=secondary, lw=1.5, ls=(0, (6, 4)), zorder=4)
        ax.text(1.01, value, name, transform=ax.get_yaxis_transform(), ha="left", va="center",
                color=secondary, fontsize=12.5, clip_on=False)
    ax.set_xticks(x, labels, color=text)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(0, 0.6)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_ylabel("score", color=text)
    ax.yaxis.grid(True, color=grid, lw=1, zorder=0)
    ax.tick_params(axis="y", colors=secondary)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.legend(loc="lower left", frameon=False, ncol=2, bbox_to_anchor=(0, 1.0), handlelength=1.2,
              labelcolor=text, borderaxespad=0.2)
    fig.tight_layout()
    fig.subplots_adjust(right=0.83)
    fig.savefig(OUT / "calibration_chart.svg", transparent=True)
    plt.close(fig)


def main() -> None:
    from ultralytics import YOLO

    from pitchbev.segmentation.predict import load_model, predict

    OUT.mkdir(exist_ok=True)
    model = load_model(ROOT / "checkpoints" / "e2_best.pt", "cpu")
    segmentation_tiles(model, predict)
    bev_tiles(model, predict, YOLO(str(ROOT / "checkpoints" / "yolo11n.pt")))
    calibration_chart()
    print(f"figures in {OUT}")


if __name__ == "__main__":
    main()
