"""Demo pipeline: frame -> line mask -> homography -> players -> mini-map (owner: Meiirim).

The homography is pluggable, so the demo works before geometry is finished:

* FixedHomography: one matrix for the whole clip, e.g. from 4+ hand-picked
  correspondences (see scripts/pick_points.py). Good for a single image or a
  clip from a static camera.
* TrackedHomography: the hand-picked matrix for the first frame, carried through
  a panning/zooming shot by frame-to-frame image registration (SIFT + RANSAC).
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
from pitchbev.demo import minimap, players, teams

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

ON_PITCH_COLOR = (0, 0, 255)  # BGR, same as the mini-map
OFF_PITCH_COLOR = (160, 160, 160)
UNKNOWN_TEAM_COLOR = (128, 128, 128)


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

    def __call__(self, mask, frame=None):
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

    def __call__(self, mask, frame=None):
        homography = self.estimate(mask)
        if homography is not None:
            self.last, self.failed = np.asarray(homography, dtype=np.float64), 0
            return self.last, "estimated"
        self.failed += 1
        if self.last is not None and self.failed <= self.max_hold:
            return self.last, "held"
        return None, "failed"


class TrackedHomography:
    """A homography known for the first frame, carried to later frames by image registration.

    Broadcast cameras pan, tilt and zoom around a fixed point, so two frames of one
    shot are related by a single image-to-image homography (stands and adverts
    included). Each frame is matched with SIFT to a keyframe whose pitch homography
    is known: H_t = H_key @ A_t, where A_t maps frame t to the keyframe. When the
    overlap with the keyframe gets small, the current frame becomes the new keyframe.
    Static overlays (scoreboard, watermark) are screen-fixed and are rejected by RANSAC.
    It cannot follow a cut to another camera.
    """

    def __init__(self, homography: np.ndarray, work_width: int = 960, min_inliers: int = 60,
                 rekey_inliers: int = 300, max_hold: int = 10):
        self.first = np.asarray(homography, dtype=np.float64)
        self.work_width = work_width
        self.min_inliers = min_inliers
        self.rekey_inliers = rekey_inliers
        self.max_hold = max_hold
        self.sift = cv2.SIFT_create(nfeatures=2000)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.key = None   # (keypoints xy, descriptors, image->pitch homography) at work scale
        self.prev = None
        self.last = None
        self.failed = 0
        self.inliers = 0

    def _features(self, frame):
        scale = min(1.0, self.work_width / frame.shape[1])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)
        xy = np.array([k.pt for k in keypoints], dtype=np.float32).reshape(-1, 2)
        return xy, descriptors, scale

    def _register(self, xy, descriptors, key):
        """Homography frame -> keyframe (work scale) and its RANSAC inlier count."""
        if descriptors is None or key[1] is None or len(xy) < 8 or len(key[0]) < 8:
            return None, 0
        pairs = self.matcher.knnMatch(descriptors, key[1], k=2)
        good = [m for m, *rest in pairs if rest and m.distance < 0.75 * rest[0].distance]
        if len(good) < self.min_inliers:
            return None, len(good)
        src = xy[[m.queryIdx for m in good]]
        dst = key[0][[m.trainIdx for m in good]]
        matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
        count = int(inliers.sum()) if inliers is not None else 0
        return (matrix, count) if matrix is not None and count >= self.min_inliers else (None, count)

    def __call__(self, mask, frame=None):
        if frame is None:
            return self.first, "fixed"
        xy, descriptors, scale = self._features(frame)
        to_full = np.diag([1 / scale, 1 / scale, 1.0])
        to_work = np.diag([scale, scale, 1.0])
        if self.key is None:  # first frame: the given homography, expressed at work scale
            work_h = self.first @ to_full
            self.key = self.prev = (xy, descriptors, work_h)
            self.last, self.inliers = self.first, len(xy)
            return self.first, "tracked"

        matrix, self.inliers = self._register(xy, descriptors, self.key)
        if matrix is None and self.prev is not None and self.prev is not self.key:
            self.key = self.prev  # overlap with the old keyframe is gone; restart from the last good frame
            matrix, self.inliers = self._register(xy, descriptors, self.key)
        if matrix is None:
            self.failed += 1
            if self.last is not None and self.failed <= self.max_hold:
                return self.last, "held"
            return None, "failed"

        work_h = self.key[2] @ matrix
        self.failed = 0
        self.prev = (xy, descriptors, work_h)
        if self.inliers < self.rekey_inliers:
            self.key = self.prev
        self.last = work_h @ to_work
        return self.last, "tracked"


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


def pitch_polylines(step: float = 0.5) -> list[np.ndarray]:
    """Pitch markings as densely sampled N x 2 polylines in metres (for drawing in perspective)."""
    half_l, half_w = pm.PITCH_LENGTH / 2, pm.PITCH_WIDTH / 2

    def segment(a, b):
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step) + 1)
        return np.linspace(a, b, n)

    def rect(x0, y0, x1, y1):
        return np.vstack([segment((x0, y0), (x1, y0)), segment((x1, y0), (x1, y1)),
                          segment((x1, y1), (x0, y1)), segment((x0, y1), (x0, y0))])

    angles = np.linspace(0, 2 * np.pi, 181)
    lines = [rect(-half_l, -half_w, half_l, half_w), segment((0, -half_w), (0, half_w)),
             pm.CENTRE_CIRCLE_RADIUS * np.stack([np.cos(angles), np.sin(angles)], 1)]
    for sign in (-1, 1):
        goal_x = sign * half_l
        lines.append(rect(goal_x, -pm.PENALTY_AREA_WIDTH / 2, goal_x - sign * pm.PENALTY_AREA_DEPTH, pm.PENALTY_AREA_WIDTH / 2))
        lines.append(rect(goal_x, -pm.GOAL_AREA_WIDTH / 2, goal_x - sign * pm.GOAL_AREA_DEPTH, pm.GOAL_AREA_WIDTH / 2))
    return lines


PITCH_POLYLINES = pitch_polylines()


def draw_pitch_reprojection(frame: np.ndarray, homography: np.ndarray, color=(255, 255, 0),
                            thickness: int = 2) -> np.ndarray:
    """Draw the pitch model into the frame with the inverse homography: a visual check of the calibration."""
    out = frame.copy()
    height, width = frame.shape[:2]
    inverse = np.linalg.inv(homography)
    limit = 4 * max(height, width)  # clip points near the horizon
    for line in PITCH_POLYLINES:
        image = apply_homography(line, inverse)
        valid = np.isfinite(image).all(axis=1) & (np.abs(image) < limit).all(axis=1)
        # draw every run of consecutive valid points as one polyline
        breaks = np.flatnonzero(np.diff(valid.astype(np.int8)) != 0) + 1
        for run, ok in zip(np.split(image, breaks), np.split(valid, breaks)):
            if ok[0] and len(run) > 1:
                cv2.polylines(out, [np.round(run).astype(np.int32)], False, color, thickness, cv2.LINE_AA)
    return out


def draw_players_on_frame(frame: np.ndarray, boxes: np.ndarray, on_pitch: np.ndarray,
                          colors=None) -> np.ndarray:
    """Boxes and foot points; colors: one BGR colour per on-pitch player (default red)."""
    out = frame.copy()
    on_pitch_colors = iter(colors) if colors is not None else None
    for (x1, y1, x2, y2), inside in zip(np.asarray(boxes).reshape(-1, 4), on_pitch):
        color = OFF_PITCH_COLOR
        if inside:
            color = next(on_pitch_colors) if on_pitch_colors is not None else ON_PITCH_COLOR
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
    status: str                           # fixed / tracked / estimated / held / failed
    players_pitch: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # on-pitch players, metres
    teams: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))  # team id per on-pitch player


@dataclass
class Located:
    """Detections of one frame in image and pitch coordinates."""
    mask: np.ndarray | None
    homography: np.ndarray | None
    status: str
    boxes: np.ndarray                     # all people, N x 4
    on_pitch: np.ndarray                  # N bools
    players_pitch: np.ndarray             # on-pitch players, M x 2 metres


@dataclass
class DemoPipeline:
    """Everything needed to process one frame.

    segment: function BGR frame -> H x W class mask, or None to skip segmentation.
    homography: Fixed/Tracked/AutoHomography (anything with __call__(mask, frame)).
    detector: Ultralytics YOLO model, or None to skip players.
    teams: fitted teams.TeamClassifier to colour players by team, or None.
    """

    segment: object
    homography: object
    detector: object = None
    pixels_per_metre: float = 5.0
    conf: float = 0.4
    imgsz: int = 640
    pitch_margin: float = 1.0
    show_mask: bool = True
    show_pitch: bool = False
    teams: object = None
    template: np.ndarray = None

    def __post_init__(self):
        if self.template is None:
            self.template = minimap.draw_pitch_template(self.pixels_per_metre)

    def locate(self, frame: np.ndarray) -> Located:
        mask = self.segment(frame) if self.segment is not None else None
        homography, status = self.homography(mask, frame)

        boxes = np.zeros((0, 4))
        if self.detector is not None:
            boxes = players.detect_people(frame, self.detector, self.conf, self.imgsz)
        feet = players.boxes_to_foot_points(boxes)

        on_pitch = np.zeros(len(feet), dtype=bool)
        players_pitch = np.zeros((0, 2))
        if homography is not None and len(feet):
            mapped = apply_homography(feet, homography)
            on_pitch = ~np.isnan(mapped).any(axis=1)
            on_pitch[on_pitch] = players.on_pitch_mask(mapped[on_pitch], self.pitch_margin)
            players_pitch = mapped[on_pitch]
        return Located(mask, homography, status, boxes, on_pitch, players_pitch)

    def team_features(self, frame: np.ndarray) -> np.ndarray:
        """Jersey colours of the on-pitch players of one frame (for fitting the team classifier)."""
        located = self.locate(frame)
        return teams.jersey_features(frame, located.boxes[located.on_pitch])

    def process(self, frame: np.ndarray) -> FrameResult:
        located = self.locate(frame)
        n_players = len(located.players_pitch)

        labels = np.full(n_players, teams.UNKNOWN, dtype=int)
        colors = None
        if self.teams is not None and n_players:
            features = teams.jersey_features(frame, located.boxes[located.on_pitch])
            labels = self.teams.predict(features)
            team_colors = self.teams.colors()
            # OTHER (referee, goalkeeper): their own shirt colour, so a referee shows up in yellow
            colors = [team_colors[k] if k >= 0 else
                      teams.display_color(f) if k == teams.OTHER else UNKNOWN_TEAM_COLOR
                      for k, f in zip(labels, features)]

        shown = overlay_mask(frame, located.mask) if (self.show_mask and located.mask is not None) else frame
        if self.show_pitch and located.homography is not None:
            shown = draw_pitch_reprojection(shown, located.homography)
        shown = draw_players_on_frame(shown, located.boxes, located.on_pitch, colors)
        mini = minimap.draw_minimap(located.players_pitch, self.pixels_per_metre, colors, template=self.template)
        if located.homography is None:
            mini = draw_label(mini, "no homography")

        if self.teams is not None:
            counts = "  ".join(f"{name}: {int((labels == k).sum())}"
                               for name, k in (("team A", 0), ("team B", 1), ("other", teams.OTHER)))
            label = f"{counts}  homography: {located.status}"
        else:
            label = f"players on pitch: {n_players}  homography: {located.status}"
        return FrameResult(minimap.compose_frame(draw_label(shown, label), mini), located.status,
                           located.players_pitch, labels)


def fit_teams(pipeline: DemoPipeline, frames, classifier=None):
    """Fit a TeamClassifier on the on-pitch players of a few frames (processed in order)."""
    features = [pipeline.team_features(frame) for frame in frames]
    features = np.vstack(features) if features else np.zeros((0, 3))
    return (classifier or teams.TeamClassifier()).fit(features)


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

