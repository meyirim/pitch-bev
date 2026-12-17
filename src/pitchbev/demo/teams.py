"""Split detected players into two teams by jersey colour (owner: Meiirim).

For every player box we take the torso (upper part of the box, central columns),
drop grass-coloured pixels and keep the median colour in CIE Lab, where distances
roughly follow perceived colour differences. Two clusters (k-means) are the two
teams; a player far from both centres (referee, goalkeeper) is labelled OTHER.

The classifier is fitted once on players from the first frames of a clip, so team
colours and labels stay the same for the whole video.
"""

import cv2
import numpy as np

OTHER = -1  # referee, goalkeepers, anyone whose shirt matches neither team
UNKNOWN = -2  # no usable torso pixels (box too small or only grass)

# torso: fraction of the box height / width (people boxes include the legs)
TORSO_TOP, TORSO_BOTTOM = 0.15, 0.50
TORSO_SIDE = 0.25
MIN_PIXELS = 12

# OpenCV HSV: hue 0-180; grass is green and fairly saturated
GRASS_HUE = (30, 90)
GRASS_MIN_SATURATION = 50


def torso_pixels(frame: np.ndarray, box) -> np.ndarray:
    """BGR pixels (N x 3) of the torso region of one box, grass removed."""
    x1, y1, x2, y2 = np.asarray(box, dtype=np.float64)
    width, height = x2 - x1, y2 - y1
    top, bottom = round(y1 + TORSO_TOP * height), round(y1 + TORSO_BOTTOM * height)
    left, right = round(x1 + TORSO_SIDE * width), round(x2 - TORSO_SIDE * width)
    top, left = max(top, 0), max(left, 0)
    bottom, right = min(bottom, frame.shape[0]), min(right, frame.shape[1])
    if bottom <= top or right <= left:
        return np.zeros((0, 3), dtype=np.uint8)
    crop = frame[top:bottom, left:right]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass = (hsv[..., 0] >= GRASS_HUE[0]) & (hsv[..., 0] <= GRASS_HUE[1]) & (hsv[..., 1] >= GRASS_MIN_SATURATION)
    return crop[~grass]


def jersey_features(frame: np.ndarray, boxes) -> np.ndarray:
    """N x 3 median Lab colour of each torso (NaN rows where no pixels are usable)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    features = np.full((len(boxes), 3), np.nan)
    for i, box in enumerate(boxes):
        pixels = torso_pixels(frame, box)
        if len(pixels) >= MIN_PIXELS:
            lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
            features[i] = np.median(lab, axis=0)
    return features


def lab_to_bgr(lab) -> tuple[int, int, int]:
    pixel = np.clip(np.round(np.asarray(lab, dtype=np.float64)), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    b, g, r = cv2.cvtColor(pixel, cv2.COLOR_LAB2BGR)[0, 0]
    return int(b), int(g), int(r)


def display_color(lab) -> tuple[int, int, int]:
    """Vivid BGR version of a shirt colour for drawing.

    Shirt pixels of small, blurred players are dull (red looks brown); saturated
    colours are pushed to full saturation, grey shirts to white or black.
    """
    pixel = np.array(lab_to_bgr(lab), dtype=np.uint8).reshape(1, 1, 3)
    h, s, v = (int(c) for c in cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0])
    if s >= 80:
        s, v = max(s, 210), max(v, 220)
    else:
        s, v = 0, (245 if v >= 110 else 30)
    b, g, r = cv2.cvtColor(np.array([[[h, s, v]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


class TeamClassifier:
    """Two-team k-means on jersey colours with an outlier class.

    outlier_factor: a player is OTHER when its distance to the nearest centre is
    larger than outlier_factor x the typical (median) distance in that cluster,
    and larger than min_outlier_distance (Lab units).
    """

    def __init__(self, outlier_factor: float = 4.0, min_outlier_distance: float = 18.0, seed: int = 0):
        self.outlier_factor = outlier_factor
        self.min_outlier_distance = min_outlier_distance
        self.seed = seed
        self.centres = None
        self.radius = None

    @property
    def fitted(self) -> bool:
        return self.centres is not None

    def fit(self, features: np.ndarray) -> "TeamClassifier":
        features = np.asarray(features, dtype=np.float64).reshape(-1, 3)
        features = features[np.isfinite(features).all(axis=1)]
        if len(features) < 4:
            raise ValueError(f"need at least 4 players with visible shirts to find two teams, got {len(features)}")
        cv2.setRNGSeed(self.seed)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
        centres = None
        # refit once without far outliers (referees, goalkeepers) so they do not pull the centres
        for _ in range(2):
            _, labels, centres = cv2.kmeans(features.astype(np.float32), 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
            labels = labels.ravel()
            distance = np.linalg.norm(features - centres[labels], axis=1)
            keep = distance <= max(self.outlier_factor * np.median(distance), self.min_outlier_distance)
            if keep.all() or keep.sum() < 4:
                break
            features = features[keep]
        labels = np.argmin(np.linalg.norm(features[:, None] - centres[None].astype(np.float64), axis=2), axis=1)
        # order teams by brightness so labels do not depend on the k-means start
        order = np.argsort(centres[:, 0])[::-1]
        self.centres = centres[order].astype(np.float64)
        labels = np.argsort(order)[labels]
        self.radius = np.array([
            np.median(np.linalg.norm(features[labels == k] - self.centres[k], axis=1)) if (labels == k).any() else 0.0
            for k in range(2)
        ])
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Team id 0/1 for every row, OTHER for outliers, UNKNOWN for NaN rows."""
        if not self.fitted:
            raise RuntimeError("TeamClassifier.fit must be called first")
        features = np.asarray(features, dtype=np.float64).reshape(-1, 3)
        labels = np.full(len(features), UNKNOWN, dtype=int)
        valid = np.isfinite(features).all(axis=1)
        if valid.any():
            distance = np.linalg.norm(features[valid, None] - self.centres[None], axis=2)
            nearest = np.argmin(distance, axis=1)
            limit = np.maximum(self.outlier_factor * self.radius[nearest], self.min_outlier_distance)
            labels[valid] = np.where(distance[np.arange(len(nearest)), nearest] <= limit, nearest, OTHER)
        return labels

    def colors(self) -> list[tuple[int, int, int]]:
        """BGR display colour of each team: its shirt colour, made vivid."""
        return [display_color(centre) for centre in self.centres]
