"""Demo pipeline: frame -> line mask -> homography -> players -> mini-map (owner: Meiirim).

The homography is pluggable, so the demo works before geometry is finished:

* FixedHomography: one matrix for the whole clip, e.g. from 4+ hand-picked
  correspondences (see scripts/pick_points.py). Good for a single image or a
  clip from a static camera.
* AutoHomography: calls geometry.homography.estimate_homography(mask) on every
  frame and keeps the last good matrix for a few frames when estimation fails.

Pitch coordinates follow pitch_model.py: metres, origin at the centre spot,
x along the length (left goal at x = -52.5), y along the width with the
"Side line top" (far touchline in a broadcast view) at y = -34.
"""

import colorsys
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from pitchbev import pitch_model as pm
from pitchbev.classes import NUM_CLASSES
from pitchbev.demo import minimap, players

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

ON_PITCH_COLOR = (0, 0, 255)  # BGR, same as the mini-map
OFF_PITCH_COLOR = (160, 160, 160)


# --------------------------------------------------------------------------- landmarks

def _landmarks() -> dict[str, tuple[float, float]]:
    """Named pitch points that are easy to click in a broadcast frame."""
    half_l, half_w = pm.PITCH_LENGTH / 2, pm.PITCH_WIDTH / 2
    points = {
        "centre_spot": (0.0, 0.0),
        "middle_line_top": (0.0, -half_w),
        "middle_line_bottom": (0.0, half_w),
        "centre_circle_top": (0.0, -pm.CENTRE_CIRCLE_RADIUS),
        "centre_circle_bottom": (0.0, pm.CENTRE_CIRCLE_RADIUS),
    }
    for side, sign in (("left", -1), ("right", 1)):
        goal_x = sign * half_l
        points[f"corner_top_{side}"] = (goal_x, -half_w)
        points[f"corner_bottom_{side}"] = (goal_x, half_w)
        points[f"penalty_spot_{side}"] = (goal_x - sign * pm.PENALTY_SPOT_DISTANCE, 0.0)
        for rect, depth, width in (("big_rect", pm.PENALTY_AREA_DEPTH, pm.PENALTY_AREA_WIDTH),
                                   ("small_rect", pm.GOAL_AREA_DEPTH, pm.GOAL_AREA_WIDTH)):
            for edge, y in (("top", -width / 2), ("bottom", width / 2)):
                # corner on the goal line and corner on the inner ("main") line
                points[f"{rect}_{side}_{edge}_goal_line"] = (goal_x, y)
                points[f"{rect}_{side}_{edge}_main"] = (goal_x - sign * depth, y)
    return points


LANDMARKS = _landmarks()


# --------------------------------------------------------------------------- homography

def homography_from_correspondences(image_points, pitch_points) -> np.ndarray:
    """Image -> pitch homography from >= 4 point pairs (least squares, no RANSAC)."""
    image_points = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    pitch_points = np.asarray(pitch_points, dtype=np.float64).reshape(-1, 2)
    if len(image_points) != len(pitch_points):
        raise ValueError("image_points and pitch_points must have the same length")
    if len(image_points) < 4:
        raise ValueError("at least 4 correspondences are needed")
    homography, _ = cv2.findHomography(image_points, pitch_points, 0)
    if homography is None:
        raise ValueError("degenerate correspondences (are 3 of the points on one line?)")
    return homography


def load_correspondences(path) -> tuple[np.ndarray, np.ndarray]:
    """Read a correspondence file.

    Format: {"points": [{"image": [u, v], "pitch": "corner_top_left"}, ...]}
    where "pitch" is a landmark name from LANDMARKS or explicit [x, y] metres.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    image_points, pitch_points = [], []
    for item in data["points"]:
        pitch = item["pitch"]
        if isinstance(pitch, str):
            if pitch not in LANDMARKS:
                raise ValueError(f"unknown landmark {pitch!r}; see pitchbev.demo.pipeline.LANDMARKS")
            pitch = LANDMARKS[pitch]
        image_points.append(item["image"])
        pitch_points.append(pitch)
    return np.asarray(image_points, dtype=np.float64), np.asarray(pitch_points, dtype=np.float64)


def load_homography(path) -> np.ndarray:
    """3x3 image -> pitch matrix from .npy, a JSON matrix or a JSON correspondence file."""
    path = Path(path)
    if path.suffix == ".npy":
        matrix = np.load(path)
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "points" in data:
            return homography_from_correspondences(*load_correspondences(path))
        matrix = np.asarray(data["homography"] if isinstance(data, dict) else data, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"homography must be 3x3, got {matrix.shape}")
    return matrix


def apply_homography(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Map N x 2 points with a 3x3 homography. Points at/behind the horizon become NaN."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return points
    mapped = np.hstack([points, np.ones((len(points), 1))]) @ np.asarray(homography, dtype=np.float64).T
    w = mapped[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        result = mapped[:, :2] / w
    result[w[:, 0] <= 1e-12] = np.nan
    return result


class FixedHomography:
    """The same matrix for every frame."""

    def __init__(self, homography: np.ndarray):
        self.homography = np.asarray(homography, dtype=np.float64)

    def __call__(self, mask):
        return self.homography, "fixed"


class AutoHomography:
    """Per-frame estimation from the predicted mask, holding the last good matrix.

    estimate: function mask -> 3x3 matrix or None (geometry.homography.estimate_homography).
    max_hold: how many consecutive failed frames may reuse the previous matrix.
    """

    def __init__(self, estimate, max_hold: int = 10):
        self.estimate = estimate
        self.max_hold = max_hold
        self.last = None
        self.failed = 0

    def __call__(self, mask):
        homography = self.estimate(mask)
        if homography is not None:
            self.last, self.failed = np.asarray(homography, dtype=np.float64), 0
            return self.last, "estimated"
        self.failed += 1
        if self.last is not None and self.failed <= self.max_hold:
            return self.last, "held"
        return None, "failed"


# --------------------------------------------------------------------------- drawing

def class_palette() -> np.ndarray:
    """NUM_CLASSES x 3 BGR colours; background (0) is black."""
    palette = np.zeros((NUM_CLASSES, 3), dtype=np.uint8)
    for i in range(1, NUM_CLASSES):
        r, g, b = colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.85, 1.0)
        palette[i] = (round(b * 255), round(g * 255), round(r * 255))
    return palette


PALETTE = class_palette()


def overlay_mask(frame: np.ndarray, mask: np.ndarray, alpha: float = 0.7) -> np.ndarray:
    """Blend the coloured line classes over the frame (background untouched)."""
    if mask.shape != frame.shape[:2]:
        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    out = frame.copy()
    lines = (mask > 0) & (mask < NUM_CLASSES)
    out[lines] = (alpha * PALETTE[mask[lines]] + (1 - alpha) * frame[lines]).astype(np.uint8)
    return out


def draw_players_on_frame(frame: np.ndarray, boxes: np.ndarray, on_pitch: np.ndarray) -> np.ndarray:
    out = frame.copy()
    for (x1, y1, x2, y2), inside in zip(np.asarray(boxes).reshape(-1, 4), on_pitch):
        color = ON_PITCH_COLOR if inside else OFF_PITCH_COLOR
        cv2.rectangle(out, (round(x1), round(y1)), (round(x2), round(y2)), color, 2)
        cv2.circle(out, (round((x1 + x2) / 2), round(y2)), 4, color, -1)
    return out


def draw_label(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- per-frame step

@dataclass
class FrameResult:
    image: np.ndarray                     # composed output frame
    status: str                           # fixed / estimated / held / failed
    players_pitch: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # on-pitch players, metres


@dataclass
class DemoPipeline:
    """Everything needed to process one frame.

    segment: function BGR frame -> H x W class mask, or None to skip segmentation.
    homography: FixedHomography / AutoHomography (anything with __call__(mask)).
    detector: Ultralytics YOLO model, or None to skip players.
    """

    segment: object
    homography: object
    detector: object = None
    pixels_per_metre: float = 5.0
    conf: float = 0.4
    pitch_margin: float = 1.0
    show_mask: bool = True
    template: np.ndarray = None

    def __post_init__(self):
        if self.template is None:
            self.template = minimap.draw_pitch_template(self.pixels_per_metre)

    def process(self, frame: np.ndarray) -> FrameResult:
        mask = self.segment(frame) if self.segment is not None else None
        homography, status = self.homography(mask)

        boxes = np.zeros((0, 4))
        if self.detector is not None:
            boxes = players.detect_people(frame, self.detector, self.conf)
        feet = players.boxes_to_foot_points(boxes)

        on_pitch = np.zeros(len(feet), dtype=bool)
        players_pitch = np.zeros((0, 2))
        if homography is not None and len(feet):
            mapped = apply_homography(feet, homography)
            on_pitch = ~np.isnan(mapped).any(axis=1)
            on_pitch[on_pitch] = players.on_pitch_mask(mapped[on_pitch], self.pitch_margin)
            players_pitch = mapped[on_pitch]

        shown = overlay_mask(frame, mask) if (self.show_mask and mask is not None) else frame
        shown = draw_players_on_frame(shown, boxes, on_pitch)
        mini = minimap.draw_minimap(players_pitch, self.pixels_per_metre, template=self.template)
        if homography is None:
            mini = draw_label(mini, "no homography")
        label = f"players on pitch: {len(players_pitch)}  homography: {status}"
        return FrameResult(minimap.compose_frame(draw_label(shown, label), mini), status, players_pitch)


# --------------------------------------------------------------------------- input / output

def iter_frames(source, stride: int = 1, max_frames: int | None = None):
    """Yield BGR frames from a video file, a folder of images or a single image."""
    source = Path(source)
    count = 0
    if source.is_dir():
        paths = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        for path in paths[::stride]:
            if max_frames is not None and count >= max_frames:
                return
            frame = cv2.imread(str(path))
            if frame is not None:
                count += 1
                yield frame
    elif source.suffix.lower() in IMAGE_SUFFIXES:
        frame = cv2.imread(str(source))
        if frame is None:
            raise FileNotFoundError(source)
        yield frame
    else:
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise FileNotFoundError(f"cannot open video {source}")
        index = 0
        try:
            while max_frames is None or count < max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                if index % stride == 0:
                    count += 1
                    yield frame
                index += 1
        finally:
            capture.release()


def source_fps(source, default: float = 25.0) -> float:
    source = Path(source)
    if source.is_dir() or source.suffix.lower() in IMAGE_SUFFIXES:
        return default
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS) if capture.isOpened() else 0
    capture.release()
    return fps if fps and fps > 0 else default


class FrameWriter:
    """Write frames to a video (.mp4/.avi), a single image (.jpg/.png) or a folder."""

    def __init__(self, out, fps: float = 25.0):
        self.out = Path(out)
        self.fps = fps
        self.video = None
        self.count = 0
        suffix = self.out.suffix.lower()
        self.mode = "video" if suffix in VIDEO_SUFFIXES else "image" if suffix in IMAGE_SUFFIXES else "folder"
        (self.out if self.mode == "folder" else self.out.parent).mkdir(parents=True, exist_ok=True)

    def write(self, image: np.ndarray):
        if self.mode == "video":
            if self.video is None:
                fourcc = cv2.VideoWriter_fourcc(*("mp4v" if self.out.suffix.lower() != ".avi" else "MJPG"))
                height, width = image.shape[:2]
                self.video = cv2.VideoWriter(str(self.out), fourcc, self.fps, (width, height))
                if not self.video.isOpened():
                    raise OSError(f"cannot write video {self.out}")
            self.video.write(image)
        elif self.mode == "image":
            if self.count:
                raise ValueError("several frames but --out is a single image; use a folder or a video")
            cv2.imwrite(str(self.out), image)
        else:
            cv2.imwrite(str(self.out / f"frame_{self.count:05d}.jpg"), image)
        self.count += 1

    def close(self):
        if self.video is not None:
            self.video.release()


def resize_to_width(frame: np.ndarray, width: int | None) -> np.ndarray:
    """Shrink the frame to at most `width` pixels wide (never enlarges)."""
    if not width or frame.shape[1] <= width:
        return frame
    height = round(frame.shape[0] * width / frame.shape[1])
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

