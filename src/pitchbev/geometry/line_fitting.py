"""Fit lines and ellipses to per-class mask pixels (owner: Anuar)."""

import math

import cv2
import numpy as np

from pitchbev.classes import CLASS_TO_ID
from pitchbev.pitch_model import CIRCLE_GROUND_CLASSES, STRAIGHT_GROUND_CLASSES


def _normalize_line(a: float, b: float, c: float) -> tuple[float, float, float] | None:
    norm = math.hypot(a, b)
    if not math.isfinite(norm) or norm < 1e-12:
        return None
    a, b, c = a / norm, b / norm, c / norm
    if b < 0.0 or (abs(b) < 1e-12 and a < 0.0):
        a, b, c = -a, -b, -c
    return (float(a), float(b), float(c))


def _fit_line_svd(pts: np.ndarray) -> tuple[float, float, float] | None:
    """Total least-squares line a*x + b*y + c = 0 through N x 2 points."""
    mean = pts.mean(axis=0)
    centered = pts - mean
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    c = -float(normal[0] * mean[0] + normal[1] * mean[1])
    return _normalize_line(float(normal[0]), float(normal[1]), c)


def _ransac_line(
    pts: np.ndarray,
    inlier_threshold: float = 3.0,
    iterations: int = 80,
) -> tuple[tuple[float, float, float] | None, np.ndarray]:
    """Find the dominant 2D line via deterministic 2-point RANSAC + TLS refit."""
    n = len(pts)
    if n < 2:
        return None, np.zeros(n, dtype=bool)

    sample = pts
    if n > 2000:
        idx = np.linspace(0, n - 1, 2000, dtype=int)
        sample = pts[idx]
    m = len(sample)

    best_inliers_count = -1
    best_line = _fit_line_svd(sample)
    if best_line is not None:
        a, b, c = best_line
        best_inliers_count = int((np.abs(a * sample[:, 0] + b * sample[:, 1] + c) <= inlier_threshold).sum())

    rng = np.random.default_rng(0)
    i1 = rng.integers(0, m, size=iterations)
    i2 = rng.integers(0, m, size=iterations)
    for idx1, idx2 in zip(i1, i2):
        if idx1 == idx2:
            continue
        p1, p2 = sample[idx1], sample[idx2]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        if dx * dx + dy * dy < 16.0:
            continue
        cand = _normalize_line(dy, -dx, dx * p1[1] - dy * p1[0])
        if cand is None:
            continue
        a, b, c = cand
        count = int((np.abs(a * sample[:, 0] + b * sample[:, 1] + c) <= inlier_threshold).sum())
        if count > best_inliers_count:
            best_inliers_count = count
            best_line = cand

    if best_line is None:
        return None, np.zeros(n, dtype=bool)

    a, b, c = best_line
    inliers = np.abs(a * pts[:, 0] + b * pts[:, 1] + c) <= inlier_threshold
    if inliers.sum() < 2:
        return None, inliers

    refined = _fit_line_svd(pts[inliers])
    if refined is None:
        return None, inliers
    a, b, c = refined
    inliers = np.abs(a * pts[:, 0] + b * pts[:, 1] + c) <= inlier_threshold
    return refined, inliers


def fit_lines(
    mask: np.ndarray,
    min_pixels: int = 20,
    min_length: float = 12.0,
    inlier_threshold: float | None = None,
) -> dict[str, tuple[float, float, float]]:
    """Fit a 2D line to every straight ground class present in the mask.

    Uses deterministic RANSAC followed by total least-squares refinement so
    stray false-positive blobs in predicted masks do not pull the fitted line.

    Returns:
        {class name: (a, b, c)} for normalized lines a*x + b*y + c = 0 in image pixels.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D HxW mask, got shape {mask.shape}")

    if inlier_threshold is None:
        inlier_threshold = max(3.5, 0.005 * float(max(mask.shape)))

    fitted: dict[str, tuple[float, float, float]] = {}
    for name in STRAIGHT_GROUND_CLASSES:
        ys, xs = np.nonzero(mask == CLASS_TO_ID[name])
        if len(xs) < min_pixels:
            continue
        pts = np.column_stack([xs, ys]).astype(np.float64)
        line, inliers = _ransac_line(pts, inlier_threshold=inlier_threshold)
        if line is None or int(inliers.sum()) < min_pixels:
            continue

        inlier_pts = pts[inliers]
        a, b, _ = line
        # Direction vector along the line is (-b, a)
        proj = -b * inlier_pts[:, 0] + a * inlier_pts[:, 1]
        span = float(proj.max() - proj.min())
        if span < min_length:
            continue

        # Reject round blobs that are not line-like
        perp_std = float(np.std(a * inlier_pts[:, 0] + b * inlier_pts[:, 1]))
        if perp_std > max(inlier_threshold * 1.2, 0.2 * span):
            continue

        fitted[name] = line
    return fitted


def ellipse_to_conic(
    center: tuple[float, float],
    axes: tuple[float, float],
    angle_deg: float,
) -> np.ndarray:
    """Convert OpenCV fitEllipse ((cx, cy), (w, h), angle_deg) to a 3x3 conic matrix C.

    Points p = [x, y, 1]^T on the ellipse satisfy p^T C p = 0.
    """
    cx, cy = float(center[0]), float(center[1])
    rx, ry = float(axes[0]) / 2.0, float(axes[1]) / 2.0
    if rx <= 1e-9 or ry <= 1e-9:
        raise ValueError("Ellipse axes must be positive")
    theta = math.radians(float(angle_deg))
    c, s = math.cos(theta), math.sin(theta)

    # Transform image point [x, y, 1] into ellipse local frame [x', y', 1]
    t_mat = np.array(
        [
            [c, s, -(c * cx + s * cy)],
            [-s, c, s * cx - c * cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    diag = np.diag([1.0 / (rx * rx), 1.0 / (ry * ry), -1.0])
    conic = t_mat.T @ diag @ t_mat
    return 0.5 * (conic + conic.T)


def _ellipse_radial_residuals(
    pts: np.ndarray,
    center: tuple[float, float],
    axes: tuple[float, float],
    angle_deg: float,
) -> np.ndarray:
    """Approximate pixel distance of N x 2 points to the fitted ellipse contour."""
    cx, cy = center
    rx, ry = axes[0] / 2.0, axes[1] / 2.0
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    xp = c * dx + s * dy
    yp = -s * dx + c * dy
    radius = np.hypot(xp / rx, yp / ry)
    # First-order geometric distance approximation
    grad = np.hypot(xp / (rx * rx), yp / (ry * ry))
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = np.abs(radius * radius - 1.0) / np.maximum(2.0 * grad, 1e-9)
    return dist


def fit_ellipses(
    mask: np.ndarray,
    min_pixels: int = 25,
    min_span: float = 15.0,
) -> dict[str, dict]:
    """Fit an ellipse to every circle class present in the mask (cv2.fitEllipse).

    Returns:
        {class name: {"center": (cx, cy), "axes": (w, h), "angle": deg, "conic": 3x3 ndarray}}.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D HxW mask, got shape {mask.shape}")

    max_dim = float(max(mask.shape))
    fitted: dict[str, dict] = {}
    for name in CIRCLE_GROUND_CLASSES:
        binary = (mask == CLASS_TO_ID[name]).astype(np.uint8)
        if int(binary.sum()) < min_pixels:
            continue

        # Drop small stray blobs while keeping split circle arcs
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num_labels <= 1:
            continue
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = int(areas.max())
        keep_ids = np.flatnonzero(areas >= max(8, 0.1 * largest)) + 1
        kept = np.isin(labels, keep_ids)
        ys, xs = np.nonzero(kept)
        if len(xs) < min_pixels:
            continue

        pts = np.column_stack([xs, ys]).astype(np.float64)
        span = math.hypot(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])))
        if span < min_span:
            continue

        try:
            (cx, cy), (w, h), angle_deg = cv2.fitEllipse(pts.astype(np.float32))
        except cv2.error:
            continue

        if not all(math.isfinite(v) for v in (cx, cy, w, h, angle_deg)):
            continue
        min_axis, max_axis = min(w, h), max(w, h)
        if min_axis < 4.0 or max_axis > 5.0 * max_dim or (max_axis / min_axis) > 15.0:
            continue

        residuals = _ellipse_radial_residuals(pts, (cx, cy), (w, h), angle_deg)
        tol = max(6.0, 0.08 * min_axis)
        if float((residuals <= tol).mean()) < 0.6:
            continue

        conic = ellipse_to_conic((cx, cy), (w, h), angle_deg)
        fitted[name] = {
            "center": (float(cx), float(cy)),
            "axes": (float(w), float(h)),
            "angle": float(angle_deg),
            "conic": conic,
        }
    return fitted
