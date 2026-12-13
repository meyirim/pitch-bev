"""Image-to-pitch point correspondences (owner: Anuar)."""

import math

import numpy as np

from pitchbev import pitch_model as pm
from pitchbev.geometry.line_fitting import ellipse_to_conic

MIN_LINE_ANGLE_SIN = 0.08  # ~4.6 deg; avoids noisy near-parallel intersections


def intersect_lines(
    line1: tuple[float, float, float],
    line2: tuple[float, float, float],
    min_sin: float = MIN_LINE_ANGLE_SIN,
) -> np.ndarray | None:
    """Intersect two homogeneous 2D lines a*x + b*y + c = 0. Returns [x, y] or None."""
    l1 = np.asarray(line1, dtype=np.float64)
    l2 = np.asarray(line2, dtype=np.float64)
    n1 = math.hypot(l1[0], l1[1])
    n2 = math.hypot(l2[0], l2[1])
    if n1 < 1e-12 or n2 < 1e-12:
        return None
    sin_theta = abs(l1[0] * l2[1] - l1[1] * l2[0]) / (n1 * n2)
    if sin_theta < min_sin:
        return None
    p = np.cross(l1, l2)
    if abs(p[2]) < 1e-12:
        return None
    pt = p[:2] / p[2]
    if not np.isfinite(pt).all():
        return None
    return pt


def _conic_from_ellipse(ellipse: dict | tuple) -> np.ndarray:
    """Extract a 3x3 conic matrix from fit_ellipses() output or a cv2.fitEllipse tuple."""
    if isinstance(ellipse, dict):
        if "conic" in ellipse:
            return np.asarray(ellipse["conic"], dtype=np.float64)
        return ellipse_to_conic(ellipse["center"], ellipse["axes"], ellipse["angle"])
    center, axes, angle = ellipse
    return ellipse_to_conic(center, axes, angle)


def intersect_line_conic(
    line: tuple[float, float, float],
    conic: np.ndarray,
) -> list[np.ndarray]:
    """Analytically intersect line a*x + b*y + c = 0 with symmetric 3x3 conic C."""
    a, b, c = (float(line[0]), float(line[1]), float(line[2]))
    norm = math.hypot(a, b)
    if norm < 1e-12:
        return []
    a, b, c = a / norm, b / norm, c / norm

    p0 = np.array([-a * c, -b * c, 1.0], dtype=np.float64)
    d = np.array([-b, a, 0.0], dtype=np.float64)

    qa = float(d @ conic @ d)
    qb = float(p0 @ conic @ d)
    qc = float(p0 @ conic @ p0)

    if abs(qa) < 1e-12:
        return []
    disc = qb * qb - qa * qc
    if disc <= 1e-9:
        return []
    root = math.sqrt(disc)
    t1 = (-qb - root) / qa
    t2 = (-qb + root) / qa
    return [p0[:2] + t1 * d[:2], p0[:2] + t2 * d[:2]]


def _within_bounds(pt: np.ndarray, image_shape: tuple[int, int] | None) -> bool:
    if not np.isfinite(pt).all():
        return False
    if image_shape is None:
        return abs(pt[0]) < 1e5 and abs(pt[1]) < 1e5
    h, w = image_shape
    return (-2.0 * w <= pt[0] <= 3.0 * w) and (-2.0 * h <= pt[1] <= 3.0 * h)


def _vertical_vanishing_point(lines: dict) -> np.ndarray | None:
    """Estimate the image vanishing point of pitch-vertical lines (x = const)."""
    verticals = [np.asarray(lines[name], dtype=np.float64) for name in pm.VERTICAL_LINE_CLASSES if name in lines]
    if len(verticals) >= 2:
        mat = np.vstack(verticals)
        _, _, vh = np.linalg.svd(mat)
        vp = vh[-1]
        if np.isfinite(vp).all() and np.linalg.norm(vp) > 1e-12:
            return vp
    if "Middle line" in lines:
        a, b, _ = lines["Middle line"]
        return np.array([-b, a, 0.0], dtype=np.float64)
    return None


def find_correspondences(
    lines: dict,
    ellipses: dict,
    image_shape: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect pairs of known lines (and use circle points) to get matching points.

    Args:
        lines: {class name: (a, b, c)} from line_fitting.fit_lines.
        ellipses: {class name: ellipse dict or cv2.fitEllipse tuple} from fit_ellipses.
        image_shape: optional (height, width) used to discard far off-screen intersections.

    Returns:
        (image_points N x 2 in pixels, pitch_points N x 2 in metres), see pitch_model.py.
    """
    image_pts: list[np.ndarray] = []
    pitch_pts: list[tuple[float, float]] = []

    def add_pair(img_pt: np.ndarray, pitch_pt: tuple[float, float]):
        if _within_bounds(img_pt, image_shape):
            image_pts.append(np.asarray(img_pt, dtype=np.float64))
            pitch_pts.append((float(pitch_pt[0]), float(pitch_pt[1])))

    # 1. Intersections of every observed pitch-horizontal and pitch-vertical line pair
    for h_name in pm.HORIZONTAL_LINE_CLASSES:
        if h_name not in lines:
            continue
        pitch_y = pm.PITCH_ELEMENTS[h_name]["p1"][1]
        for v_name in pm.VERTICAL_LINE_CLASSES:
            if v_name not in lines:
                continue
            img_pt = intersect_lines(lines[h_name], lines[v_name])
            if img_pt is None:
                continue
            pitch_x = pm.PITCH_ELEMENTS[v_name]["p1"][0]
            add_pair(img_pt, (pitch_x, pitch_y))

    # 2. Exact line-circle intersections (middle line + central circle, penalty box + arc)
    line_circle_specs = [
        (
            "Middle line",
            "Circle central",
            (0.0, -pm.CENTRE_CIRCLE_RADIUS),
            (0.0, pm.CENTRE_CIRCLE_RADIUS),
        ),
        (
            "Big rect. left main",
            "Circle left",
            pm.PITCH_ELEMENTS["Circle left"]["arc_endpoints"][0],
            pm.PITCH_ELEMENTS["Circle left"]["arc_endpoints"][1],
        ),
        (
            "Big rect. right main",
            "Circle right",
            pm.PITCH_ELEMENTS["Circle right"]["arc_endpoints"][0],
            pm.PITCH_ELEMENTS["Circle right"]["arc_endpoints"][1],
        ),
    ]
    for line_name, circle_name, pitch_top, pitch_bottom in line_circle_specs:
        if line_name not in lines or circle_name not in ellipses:
            continue
        conic = _conic_from_ellipse(ellipses[circle_name])
        hits = intersect_line_conic(lines[line_name], conic)
        if len(hits) == 2:
            hits.sort(key=lambda p: p[1])  # smaller image v -> smaller pitch y (top)
            add_pair(hits[0], pitch_top)
            add_pair(hits[1], pitch_bottom)

    # 3. Projective polar of vertical vanishing point w.r.t. Circle central -> pitch y = 0
    if "Circle central" in ellipses and "Middle line" in lines:
        vp_y = _vertical_vanishing_point(lines)
        if vp_y is not None:
            conic = _conic_from_ellipse(ellipses["Circle central"])
            polar_line = conic @ vp_y
            hits = intersect_line_conic(tuple(polar_line), conic)
            if len(hits) == 2:
                hits.sort(key=lambda p: p[0])  # smaller image u -> left (-R, 0)
                add_pair(hits[0], (-pm.CENTRE_CIRCLE_RADIUS, 0.0))
                add_pair(hits[1], (pm.CENTRE_CIRCLE_RADIUS, 0.0))
            centre_pt = intersect_lines(tuple(polar_line), lines["Middle line"])
            if centre_pt is not None:
                add_pair(centre_pt, (0.0, 0.0))

    if not image_pts:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    return np.vstack(image_pts), np.asarray(pitch_pts, dtype=np.float64)
