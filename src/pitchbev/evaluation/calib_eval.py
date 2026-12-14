"""SoccerNet camera-calibration metric: accuracy@t, completeness and their product (owner: Meiirim).

Re-implements the protocol of `src/evaluate_camera.py` in
https://github.com/SoccerNet/sn-calibration so that it runs on our predictions without
the devkit:

- Every pitch element (ground lines, circles and the 3D goal posts / crossbars) is
  sampled (lines every 0.9 m, circles every 0.2 m), projected with the predicted camera at
  960x540, and kept where it falls inside the image; when a polyline crosses the image
  border the crossing point is added.
- For each annotated class, every annotated point must lie within `threshold` px of the
  projected polyline of that class for the class to count as a true positive; otherwise
  it is a false positive. Projected classes that are not annotated are false positives,
  annotated classes that are not projected are false negatives.
- Per frame: accuracy = TP / (TP + FP + FN). The frame is scored against the annotation
  and against its left/right mirror, and the better one is kept.
- accuracy is the mean over frames that have a camera; completeness is the share of
  frames that have one; score = accuracy x completeness.

Differences from the devkit: lens distortion is ignored (our cameras have none) and
annotation classes outside the pitch model ("Line unknown", "Goal unknown") are dropped
instead of always counting as misses. Annotation names are stripped, which fixes the
devkit's trailing space in "Goal left post left ".

Cameras use the SoccerNet JSON fields (pan/tilt/roll in degrees, position_meters,
x/y_focal_length, principal_point), as produced by geometry.to_camera. World axes:
x along the pitch length (left goal at -52.5 m), y across it (far touchline at -34 m),
z pointing down (goal crossbars at z = -2.44 m).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from pitchbev import pitch_model as pm
from pitchbev.classes import FLIP_PAIRS

EVAL_WIDTH, EVAL_HEIGHT = 960, 540
LINE_STEP_M = 0.9
CIRCLE_STEP_M = 0.2


def _goal_elements() -> dict[str, list[tuple[float, float, float]]]:
    """3D goal frame. Posts named as seen by the main camera on the near (y > 0) side."""
    elements = {}
    z_top = -pm.GOAL_HEIGHT
    half_goal = pm.GOAL_WIDTH / 2.0
    for side, x in (("left", -pm.PITCH_LENGTH / 2.0), ("right", pm.PITCH_LENGTH / 2.0)):
        # From the main camera, the near post (y > 0) of the left goal is on the image left,
        # the near post of the right goal on the image right.
        near, far = (half_goal, -half_goal)
        left_y, right_y = (near, far) if side == "left" else (far, near)
        elements[f"Goal {side} crossbar"] = [(x, left_y, z_top), (x, right_y, z_top)]
        elements[f"Goal {side} post left"] = [(x, left_y, 0.0), (x, left_y, z_top)]
        elements[f"Goal {side} post right"] = [(x, right_y, 0.0), (x, right_y, z_top)]
    return elements


def sample_pitch_3d() -> dict[str, np.ndarray]:
    """Every pitch element sampled as an N x 3 array of world points (metres)."""
    samples = {}
    for name, spec in pm.PITCH_ELEMENTS.items():
        if spec["type"] == "line":
            p1, p2 = np.array(spec["p1"], float), np.array(spec["p2"], float)
            count = max(2, int(math.ceil(np.linalg.norm(p2 - p1) / LINE_STEP_M)) + 1)
            xy = np.linspace(p1, p2, count)
        else:
            a0, a1 = spec["angle_range"]
            count = max(8, int(math.ceil(spec["radius"] * abs(a1 - a0) / CIRCLE_STEP_M)) + 1)
            angles = np.linspace(a0, a1, count)
            cx, cy = spec["center"]
            xy = np.column_stack([cx + spec["radius"] * np.cos(angles), cy + spec["radius"] * np.sin(angles)])
        samples[name] = np.column_stack([xy, np.zeros(len(xy))])
    for name, (p1, p2) in _goal_elements().items():
        p1, p2 = np.array(p1), np.array(p2)
        count = max(2, int(math.ceil(np.linalg.norm(p2 - p1) / LINE_STEP_M)) + 1)
        samples[name] = np.linspace(p1, p2, count)
    return samples


PITCH_3D = sample_pitch_3d()


def pan_tilt_roll_to_orientation(pan: float, tilt: float, roll: float) -> np.ndarray:
    """SoccerNet convention (camera.py); angles in radians."""
    r_pan = np.array([[math.cos(pan), -math.sin(pan), 0], [math.sin(pan), math.cos(pan), 0], [0, 0, 1]])
    r_roll = np.array([[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]])
    r_tilt = np.array([[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)], [0, math.sin(tilt), math.cos(tilt)]])
    return r_pan @ r_tilt @ r_roll


def project(camera: dict, points: np.ndarray) -> np.ndarray:
    """Project N x 3 world points; rows behind the camera (depth <= 1e-3) become NaN."""
    rotation = pan_tilt_roll_to_orientation(
        math.radians(camera["pan_degrees"]), math.radians(camera["tilt_degrees"]), math.radians(camera["roll_degrees"])
    ).T
    cam = (np.asarray(points, float) - np.asarray(camera["position_meters"], float)) @ rotation.T
    out = np.full((len(cam), 2), np.nan)
    front = cam[:, 2] > 1e-3
    cx, cy = camera["principal_point"]
    out[front, 0] = cam[front, 0] / cam[front, 2] * camera["x_focal_length"] + cx
    out[front, 1] = cam[front, 1] / cam[front, 2] * camera["y_focal_length"] + cy
    return out


def _inside(p, width, height) -> bool:
    return 0 <= p[0] < width and 0 <= p[1] < height


def _border_crossing(a, b, width, height):
    """Point where segment a-b crosses the image border nearest to the inside end."""
    best, best_t = None, None
    for axis, value in ((0, 0.0), (0, width - 1.0), (1, 0.0), (1, height - 1.0)):
        if a[axis] == b[axis]:
            continue
        t = (value - a[axis]) / (b[axis] - a[axis])
        if not 0.0 <= t <= 1.0:
            continue
        p = a + t * (b - a)
        if -1e-6 <= p[0] <= width - 1 + 1e-6 and -1e-6 <= p[1] <= height - 1 + 1e-6:
            if best is None or t < best_t:
                best, best_t = p, t
    return best


def project_homography(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Project N x 3 ground points (z = 0) with an image-to-pitch homography; others NaN.

    A homography is defined up to sign, so the pitch-to-image sign is chosen to put more
    in-image projections in front of the camera (w > 0) than behind it.
    """
    h_p2i = np.linalg.inv(np.asarray(homography, float))
    pts = np.asarray(points, float)
    hom = np.column_stack([pts[:, :2], np.ones(len(pts))]) @ h_p2i.T
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = hom[:, :2] / hom[:, 2:]
    inside = np.isfinite(xy).all(axis=1) & (xy[:, 0] >= 0) & (xy[:, 0] < EVAL_WIDTH) \
        & (xy[:, 1] >= 0) & (xy[:, 1] < EVAL_HEIGHT)
    if (hom[inside, 2] < 0).sum() > (hom[inside, 2] > 0).sum():
        hom = -hom
    out = np.full((len(pts), 2), np.nan)
    ok = (hom[:, 2] > 1e-9) & (np.abs(pts[:, 2]) < 1e-9)
    out[ok] = hom[ok, :2] / hom[ok, 2:]
    return out


def projected_polylines(camera: dict | None = None, homography: np.ndarray | None = None,
                        width: int = EVAL_WIDTH, height: int = EVAL_HEIGHT) -> dict[str, np.ndarray]:
    """{class: M x 2 image points} of the elements visible in the frame.

    Pass a SoccerNet camera dict (all elements, goals included) or an image-to-pitch
    homography (ground elements only).
    """
    if camera is not None:
        images = {name: project(camera, world) for name, world in PITCH_3D.items()}
    else:  # one call, so the homography's sign is chosen once for the whole pitch
        ground = {name: world for name, world in PITCH_3D.items() if not np.abs(world[:, 2]).any()}
        stacked = project_homography(homography, np.vstack(list(ground.values())))
        splits = np.cumsum([len(w) for w in ground.values()])[:-1]
        images = dict(zip(ground, np.split(stacked, splits)))
    result = {}
    for name, img in images.items():
        kept, prev = [], None
        for p in img:
            if not np.isfinite(p).all():
                continue  # behind the camera: skipped, prev kept (as the devkit does)
            if prev is not None and _inside(p, width, height) != _inside(prev, width, height):
                a, b = (prev, p) if _inside(p, width, height) else (p, prev)
                cross = _border_crossing(a, b, width, height)  # from the inside point outwards
                if cross is not None:
                    kept.append(cross)
            if _inside(p, width, height):
                kept.append(p)
            prev = p
        if kept:
            result[name] = np.array(kept)
    return result


def distance_to_polyline(point: np.ndarray, polyline: np.ndarray) -> float:
    if len(polyline) == 1:
        return float(np.linalg.norm(point - polyline[0]))
    a, b = polyline[:-1], polyline[1:]
    ab = b - a
    length2 = (ab**2).sum(axis=1)
    t = np.where(length2 > 0, ((point - a) * ab).sum(axis=1) / np.where(length2 > 0, length2, 1), 0.0)
    t = np.clip(t, 0.0, 1.0)
    return float(np.linalg.norm(a + t[:, None] * ab - point, axis=1).min())


def load_annotation(path, width: int = EVAL_WIDTH, height: int = EVAL_HEIGHT) -> dict[str, np.ndarray]:
    """Annotated points scaled like the devkit (x * (W - 1)), unknown classes dropped."""
    raw = json.loads(Path(path).read_text())
    out = {}
    for name, points in raw.items():
        name = name.strip()
        if name not in PITCH_3D or not points:
            continue
        out[name] = np.array([[p["x"] * (width - 1), p["y"] * (height - 1)] for p in points])
    return out


def mirror_labels(annotation: dict) -> dict:
    return {FLIP_PAIRS[name]: points for name, points in annotation.items()}


def evaluate_frame(projected: dict, annotation: dict, threshold: float) -> dict:
    """Class-level TP / FP / FN of one frame against one labelling."""
    tp = fp = fn = 0
    errors = []
    for name in projected:
        if name not in annotation:
            fp += 1
    for name, points in annotation.items():
        if name not in projected:
            fn += 1
            continue
        dists = [distance_to_polyline(p, projected[name]) for p in points]
        errors.extend(dists)
        if all(d < threshold for d in dists):
            tp += 1
        else:
            fp += 1
    total = tp + fp + fn
    return {"tp": tp, "fp": fp, "fn": fn, "accuracy": tp / total if total else 0.0, "errors": errors}


GOAL_CLASSES = {name for name, pts in PITCH_3D.items() if np.abs(pts[:, 2]).max() > 0}


def ground_only(annotation: dict) -> dict:
    return {name: pts for name, pts in annotation.items() if name not in GOAL_CLASSES}


def score_camera(camera: dict | None, annotation: dict, threshold: float) -> dict | None:
    """Best of annotation / mirrored annotation, as in the devkit (ties go to the mirror)."""
    if camera is None:
        return None
    return score_projection(projected_polylines(camera=camera), annotation, threshold)


def score_homography(homography: np.ndarray | None, annotation: dict, threshold: float) -> dict | None:
    """Same protocol on ground elements only, projecting with the homography itself."""
    if homography is None:
        return None
    return score_projection(projected_polylines(homography=homography), ground_only(annotation), threshold)


def score_projection(projected: dict, annotation: dict, threshold: float) -> dict:
    direct = evaluate_frame(projected, annotation, threshold)
    mirrored = evaluate_frame(projected, mirror_labels(annotation), threshold)
    best = direct if direct["accuracy"] > mirrored["accuracy"] else mirrored
    return {**best, "mirrored": best is mirrored}


def summarize(frame_scores: list[dict | None]) -> dict:
    """Aggregate per-frame results; None marks a frame without a camera."""
    have = [s for s in frame_scores if s is not None]
    total = len(frame_scores)
    completeness = len(have) / total if total else 0.0
    accuracy = float(np.mean([s["accuracy"] for s in have])) if have else 0.0
    precisions = [s["tp"] / (s["tp"] + s["fp"]) for s in have if s["tp"] + s["fp"]]
    recalls = [s["tp"] / (s["tp"] + s["fn"]) for s in have if s["tp"] + s["fn"]]
    return {
        "frames": total,
        "frames_with_camera": len(have),
        "completeness": completeness,
        "accuracy": accuracy,
        "score": accuracy * completeness,
        "precision": float(np.mean(precisions)) if precisions else 0.0,
        "recall": float(np.mean(recalls)) if recalls else 0.0,
        "mirrored_best_share": float(np.mean([s["mirrored"] for s in have])) if have else 0.0,
    }


def evaluate_calibration(predictions_dir: str, annotations_dir: str, threshold_px: float = 5) -> dict:
    """Score devkit-style `camera_<frame>.json` files against `<frame>.json` annotations.

    Returns {"accuracy", "completeness", "score", "precision", "recall", ...}.
    """
    predictions_dir, annotations_dir = Path(predictions_dir), Path(annotations_dir)
    scores = []
    for annotation_path in sorted(annotations_dir.glob("*.json")):
        if not annotation_path.stem.isdigit():
            continue
        camera_path = predictions_dir / f"camera_{annotation_path.stem}.json"
        camera = json.loads(camera_path.read_text()) if camera_path.exists() else None
        scores.append(score_camera(camera, load_annotation(annotation_path), threshold_px))
    return {**summarize(scores), "threshold_px": threshold_px}
