"""Fit lines and ellipses to per-class mask pixels (owner: Anuar)."""

import math

import cv2
import numpy as np

from pitchbev.classes import CLASS_TO_ID
from pitchbev.pitch_model import CIRCLE_GROUND_CLASSES, STRAIGHT_GROUND_CLASSES

_STRAIGHT_ID_TO_NAME = {CLASS_TO_ID[name]: name for name in STRAIGHT_GROUND_CLASSES}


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
    inlier_threshold: float = 4.5,
    min_pair_dist: float = 4.0,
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

    min_pair_dist_sq = min_pair_dist * min_pair_dist
    rng = np.random.default_rng(0)
    i1 = rng.integers(0, m, size=iterations)
    i2 = rng.integers(0, m, size=iterations)
    for idx1, idx2 in zip(i1, i2):
        if idx1 == idx2:
            continue
        p1, p2 = sample[idx1], sample[idx2]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        if dx * dx + dy * dy < min_pair_dist_sq:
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
    if int(inliers.sum()) < 2:
        return None, inliers

    refined = _fit_line_svd(pts[inliers])
    if refined is None:
        return None, inliers
    a, b, c = refined
    inliers = np.abs(a * pts[:, 0] + b * pts[:, 1] + c) <= inlier_threshold
    return refined, inliers


def _sanitize_mask_uint8(mask: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D HxW mask, got shape {arr.shape}")
    if arr.dtype == np.bool_:
        return None
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.rint(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))
    return np.clip(arr, 0, 255).astype(np.uint8, copy=False)


def fit_lines(
    mask: np.ndarray,
    min_pixels: int | None = None,
    min_length: float | None = None,
    inlier_threshold: float | None = None,
) -> dict[str, tuple[float, float, float]]:
    """Fit a 2D line to every straight ground class present in the mask.

    Uses deterministic RANSAC followed by total least-squares refinement,
    resolution-scaled length/pixel thresholds, and elongation/local-purity
    checks so round false-positive blobs do not produce spurious lines while
    thick near-camera touchlines still fit cleanly.

    Returns:
        {class name: (a, b, c)} for normalized lines a*x + b*y + c = 0 in image pixels.
    """
    mask = _sanitize_mask_uint8(mask)
    if mask is None:
        return {}

    max_dim = float(max(mask.shape))
    if inlier_threshold is None:
        inlier_threshold = max(4.5, 0.008 * max_dim)
    if min_length is None:
        min_length = max(16.0, 0.032 * max_dim)
    if min_pixels is None:
        min_pixels = max(20, int(round(0.03 * max_dim)))

    # Single scan over non-zero pixels instead of 17 full-image scans
    fg_ys, fg_xs = np.nonzero(mask)
    if len(fg_xs) < min_pixels:
        return {}
    fg_cls = mask[fg_ys, fg_xs]

    fitted: dict[str, tuple[float, float, float]] = {}
    min_pair_dist = max(4.0, 0.25 * min_length)
    for cid in np.unique(fg_cls):
        name = _STRAIGHT_ID_TO_NAME.get(int(cid))
        if name is None:
            continue
        sel = fg_cls == cid
        if int(sel.sum()) < min_pixels:
            continue
        pts = np.column_stack([fg_xs[sel], fg_ys[sel]]).astype(np.float64)
        line, inliers = _ransac_line(
            pts,
            inlier_threshold=inlier_threshold,
            min_pair_dist=min_pair_dist,
        )
        n_inliers = int(inliers.sum())
        if line is None or n_inliers < min_pixels:
            continue

        inlier_pts = pts[inliers]
        a, b, c = line
        # Direction vector along the line is (-b, a)
        proj = -b * inlier_pts[:, 0] + a * inlier_pts[:, 1]
        proj_min = float(proj.min())
        proj_max = float(proj.max())
        span = proj_max - proj_min
        if span < min_length:
            continue

        # Measure elongation on the wider local band so filled blobs cannot hide
        # behind the narrow inlier slice while genuine thick lines stay elongated.
        all_proj = -b * pts[:, 0] + a * pts[:, 1]
        all_perp = np.abs(a * pts[:, 0] + b * pts[:, 1] + c)
        near_band = (all_proj >= proj_min) & (all_proj <= proj_max) & (all_perp <= 2.5 * inlier_threshold)
        band_pts = pts[near_band]
        if len(band_pts) < min_pixels:
            continue

        band_proj = -b * band_pts[:, 0] + a * band_pts[:, 1]
        band_perp = a * band_pts[:, 0] + b * band_pts[:, 1] + c
        along_std = float(np.std(band_proj))
        perp_std = float(np.std(band_perp))
        if along_std < 3.5 * max(perp_std, 0.5):
            continue

        # Reject filled discs / fat blobs whose width overflows the inlier band
        if (n_inliers / len(band_pts)) < 0.75:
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
    grad = np.hypot(xp / (rx * rx), yp / (ry * ry))
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = np.abs(radius * radius - 1.0) / np.maximum(2.0 * grad, 1e-9)
    return dist


def _valid_ellipse_params(
    center: tuple[float, float],
    axes: tuple[float, float],
    angle_deg: float,
    max_dim: float,
) -> bool:
    cx, cy = center
    w, h = axes
    if not all(math.isfinite(v) for v in (cx, cy, w, h, angle_deg)):
        return False
    min_axis, max_axis = min(w, h), max(w, h)
    min_allowed_axis = max(6.0, 0.015 * max_dim)
    # Broadcast pitch circles have aspect ratio <= ~6 even at shallow camera tilt
    if min_axis < min_allowed_axis or max_axis > 2.2 * max_dim or (max_axis / min_axis) > 7.5:
        return False
    # Centre should not drift absurdly far outside the frame
    if abs(cx) > 2.0 * max_dim or abs(cy) > 2.0 * max_dim:
        return False
    return True


def _is_curved_point_set(pts: np.ndarray, max_dim: float) -> bool:
    """Return True if points deviate enough from a single straight line to form an arc."""
    if len(pts) < 5:
        return False
    line = _fit_line_svd(pts)
    if line is None:
        return False
    a, b, c = line
    perp_std = float(np.std(a * pts[:, 0] + b * pts[:, 1] + c))
    return perp_std >= max(2.0, 0.004 * max_dim)


def _angular_coverage_deg(
    pts: np.ndarray,
    center: tuple[float, float],
    axes: tuple[float, float],
    angle_deg: float,
) -> float:
    """Estimate angular span (in degrees) of pts around the ellipse in normalized circle coordinates."""
    cx, cy = center
    rx, ry = axes[0] / 2.0, axes[1] / 2.0
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    xp = (c * dx + s * dy) / rx
    yp = (-s * dx + c * dy) / ry
    angles = np.sort(np.arctan2(yp, xp))
    if len(angles) < 2:
        return 0.0
    gaps = np.diff(angles)
    wrap_gap = (angles[0] + 2.0 * math.pi) - angles[-1]
    max_gap = float(max(gaps.max(), wrap_gap))
    return math.degrees(max(0.0, 2.0 * math.pi - max_gap))


def _ransac_ellipse(
    pts: np.ndarray,
    comp_pts_list: list[np.ndarray],
    max_dim: float,
    min_span: float,
    inlier_tol: float,
    iterations: int = 50,
) -> tuple[tuple[float, float], tuple[float, float], float] | None:
    """Robustly fit an ellipse via per-component proposals + RANSAC + iterative refit."""
    sample = pts
    if len(pts) > 600:
        idx = np.linspace(0, len(pts) - 1, 600, dtype=int)
        sample = pts[idx]

    candidates: list[tuple[tuple[float, float], tuple[float, float], float]] = []

    def try_fit(subset: np.ndarray):
        if len(subset) < 5:
            return
        try:
            center, axes, angle_deg = cv2.fitEllipse(subset.astype(np.float32))
        except cv2.error:
            return
        if _valid_ellipse_params(center, axes, angle_deg, max_dim):
            candidates.append((center, axes, angle_deg))

    # 1. Per-component fits (curved components first) so a large straight outlier
    #    cannot bias the initial ellipse hypothesis.
    curved_comps = [c for c in comp_pts_list if _is_curved_point_set(c, max_dim)]
    for comp in curved_comps:
        sub = comp if len(comp) <= 600 else comp[np.linspace(0, len(comp) - 1, 600, dtype=int)]
        try_fit(sub)
    if len(curved_comps) >= 2:
        merged_curved = np.vstack(curved_comps)
        sub = (
            merged_curved
            if len(merged_curved) <= 600
            else merged_curved[np.linspace(0, len(merged_curved) - 1, 600, dtype=int)]
        )
        try_fit(sub)
    try_fit(sample)

    # 2. RANSAC 6-point subsets from all points and from curved components
    rng = np.random.default_rng(0)
    pools = [sample]
    if curved_comps:
        c_all = np.vstack(curved_comps)
        if len(c_all) > 600:
            c_all = c_all[np.linspace(0, len(c_all) - 1, 600, dtype=int)]
        pools.append(c_all)

    for pool in pools:
        m = len(pool)
        if m < 6:
            continue
        for _ in range(iterations // len(pools)):
            choice = rng.choice(m, size=6, replace=False)
            sub = pool[choice]
            if math.hypot(float(np.ptp(sub[:, 0])), float(np.ptp(sub[:, 1]))) < 0.3 * min_span:
                continue
            try_fit(sub)

    # Score against curved pixels when available so a straight outlier fragment
    # cannot pull selection toward a huge degenerate ellipse.
    eval_pts = np.vstack(curved_comps) if curved_comps else sample
    if len(eval_pts) > 600:
        eval_pts = eval_pts[np.linspace(0, len(eval_pts) - 1, 600, dtype=int)]

    best_params = None
    best_score = -1.0
    for center, axes, angle_deg in candidates:
        min_axis = min(axes)
        tol = min(inlier_tol, 0.12 * min_axis)
        res = _ellipse_radial_residuals(eval_pts, center, axes, angle_deg)
        inlier_mask = res <= tol
        count = int(inlier_mask.sum())
        if count < 5:
            continue
        inlier_sub = eval_pts[inlier_mask]
        if not _is_curved_point_set(inlier_sub, max_dim):
            continue
        ang_cov = _angular_coverage_deg(inlier_sub, center, axes, angle_deg)
        if ang_cov < 50.0:
            continue
        med = float(np.median(res[inlier_mask]))
        # Favor high inlier count, strong angular coverage, and tight residuals
        score = count * (1.0 + 0.002 * ang_cov) / (1.0 + 0.25 * med)
        if score > best_score:
            best_score = score
            best_params = (center, axes, angle_deg)

    if best_params is None:
        return None

    # Iterative least-squares refit on curved-pool inliers first, then full-mask inliers
    refit_pool = np.vstack(curved_comps) if curved_comps else pts
    center, axes, angle_deg = best_params
    for _ in range(2):
        tol = min(inlier_tol, 0.12 * min(axes))
        res = _ellipse_radial_residuals(refit_pool, center, axes, angle_deg)
        inliers = res <= tol
        if int(inliers.sum()) < 5:
            break
        try:
            nc, na, nang = cv2.fitEllipse(refit_pool[inliers].astype(np.float32))
        except cv2.error:
            break
        if not _valid_ellipse_params(nc, na, nang, max_dim):
            break
        center, axes, angle_deg = nc, na, nang

    return center, axes, angle_deg


def fit_ellipses(
    mask: np.ndarray,
    min_pixels: int | None = None,
    min_span: float | None = None,
) -> dict[str, dict]:
    """Fit an ellipse to every circle class present in the mask (robust RANSAC + cv2.fitEllipse).

    Returns:
        {class name: {"center": (cx, cy), "axes": (w, h), "angle": deg, "conic": 3x3 ndarray}}.
    """
    mask = _sanitize_mask_uint8(mask)
    if mask is None:
        return {}

    max_dim = float(max(mask.shape))
    if min_pixels is None:
        min_pixels = max(25, int(round(0.05 * max_dim)))
    if min_span is None:
        min_span = max(18.0, 0.04 * max_dim)
    inlier_tol = max(3.5, 0.006 * max_dim)

    fitted: dict[str, dict] = {}
    for name in CIRCLE_GROUND_CLASSES:
        binary = (mask == CLASS_TO_ID[name]).astype(np.uint8)
        if int(binary.sum()) < min_pixels:
            continue

        # Keep significant connected components (handles arcs split by players)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num_labels <= 1:
            continue
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = int(areas.max())
        keep_ids = np.flatnonzero(areas >= max(6, 0.05 * largest)) + 1
        kept = np.isin(labels, keep_ids)
        ys, xs = np.nonzero(kept)
        if len(xs) < min_pixels:
            continue

        pts = np.column_stack([xs, ys]).astype(np.float64)
        span = math.hypot(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])))
        if span < min_span:
            continue

        # Collect top 4 components sorted by area
        order = np.argsort(areas)[::-1]
        comp_pts_list: list[np.ndarray] = []
        for idx in order[:4]:
            if int(areas[idx]) < max(8, int(0.05 * largest)):
                continue
            cys, cxs = np.nonzero(labels == (idx + 1))
            comp_pts_list.append(np.column_stack([cxs, cys]).astype(np.float64))

        params = _ransac_ellipse(
            pts,
            comp_pts_list,
            max_dim=max_dim,
            min_span=min_span,
            inlier_tol=inlier_tol,
        )
        if params is None:
            continue

        (cx, cy), (w, h), angle_deg = params
        min_axis = min(w, h)
        tol = min(inlier_tol, 0.12 * min_axis)
        residuals = _ellipse_radial_residuals(pts, (cx, cy), (w, h), angle_deg)
        inliers = residuals <= tol
        n_inliers = int(inliers.sum())
        if n_inliers < min_pixels:
            continue

        # Accept if a strong share of all pixels OR of the curved components agree
        curved_comps = [c for c in comp_pts_list if _is_curved_point_set(c, max_dim)]
        curved_ok = False
        if curved_comps:
            curved_all = np.vstack(curved_comps)
            c_res = _ellipse_radial_residuals(curved_all, (cx, cy), (w, h), angle_deg)
            curved_ok = float((c_res <= tol).mean()) >= 0.70
        if (n_inliers / len(pts)) < 0.45 and not curved_ok:
            continue

        inlier_pts = pts[inliers]
        inlier_span = math.hypot(float(np.ptp(inlier_pts[:, 0])), float(np.ptp(inlier_pts[:, 1])))
        if inlier_span < min_span:
            continue

        if not _is_curved_point_set(inlier_pts, max_dim):
            continue

        if _angular_coverage_deg(inlier_pts, (cx, cy), (w, h), angle_deg) < 55.0:
            continue

        conic = ellipse_to_conic((cx, cy), (w, h), angle_deg)
        fitted[name] = {
            "center": (float(cx), float(cy)),
            "axes": (float(w), float(h)),
            "angle": float(angle_deg),
            "conic": conic,
        }
    return fitted
