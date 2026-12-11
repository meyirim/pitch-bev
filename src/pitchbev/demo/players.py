"""Player positions from a pre-trained YOLO detector (owner: Meiirim)."""

import numpy as np

from pitchbev import pitch_model as pm

PERSON_CLASS_ID = 0  # COCO "person"
DEFAULT_WEIGHTS = "yolo11n.pt"  # downloaded by Ultralytics on first use

_detectors: dict = {}


def load_detector(weights: str = DEFAULT_WEIGHTS):
    """Load (and cache) an Ultralytics YOLO model."""
    if weights not in _detectors:
        from ultralytics import YOLO

        _detectors[weights] = YOLO(weights)
    return _detectors[weights]


def boxes_to_foot_points(boxes_xyxy: np.ndarray) -> np.ndarray:
    """Bottom-centre of every box (x1, y1, x2, y2): the point where the player touches the ground."""
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)


def detect_people(image: np.ndarray, model=None, conf: float = 0.4, imgsz: int = 640) -> np.ndarray:
    """Detect people in a BGR frame.

    imgsz: inference size; raise it (e.g. 1280) for wide shots where players are small.

    Returns:
        N x 4 array of boxes (x1, y1, x2, y2) in image pixels.
    """
    model = model if model is not None else load_detector()
    result = model(image, classes=[PERSON_CLASS_ID], conf=conf, imgsz=imgsz, verbose=False)[0]
    return result.boxes.xyxy.cpu().numpy().reshape(-1, 4)


def detect_players(image: np.ndarray, model=None, conf: float = 0.4) -> np.ndarray:
    """Detect people with a pre-trained Ultralytics YOLO model.

    Returns:
        N x 2 array of foot points (bottom-centre of each box) in image pixels.
    """
    return boxes_to_foot_points(detect_people(image, model, conf))


def on_pitch_mask(points_pitch: np.ndarray, margin: float = 1.0) -> np.ndarray:
    """Boolean mask of pitch points (metres) lying inside the pitch plus a margin.

    Used after the homography to drop spectators, coaches and other people off the pitch.
    """
    points = np.asarray(points_pitch, dtype=np.float64).reshape(-1, 2)
    return (np.abs(points[:, 0]) <= pm.PITCH_LENGTH / 2 + margin) & (
        np.abs(points[:, 1]) <= pm.PITCH_WIDTH / 2 + margin
    )
