"""Homography estimation and camera decomposition (owner: Anuar)."""

import math

import cv2
import numpy as np

from pitchbev import pitch_model as pm
from pitchbev.classes import CLASS_TO_ID, FLIP_PAIRS, GROUND_CLASSES, NUM_CLASSES
from pitchbev.geometry.correspondences import find_correspondences
from pitchbev.geometry.line_fitting import fit_ellipses, fit_lines

MIN_CORRESPONDENCES = 4

_GROUND_CLASS_IDS = np.array([CLASS_TO_ID[name] for name in GROUND_CLASSES], dtype=np.uint8)
_GROUND_LUT = np.zeros(256, dtype=np.uint8)
_GROUND_LUT[_GROUND_CLASS_IDS] = _GROUND_CLASS_IDS
_SAMPLED_GROUND = pm.sample_ground_elements(step=0.5)
_MAX_WORK_DIM = 960


def _apply_h(points: np.ndarray, h_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project N x 2 points with a 3x3 homography, returning (xy, w)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.float64)
    hom = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)]) @ h_mat.T
    w = hom[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = hom[:, :2] / w[:, None]
    return xy, w


def _normalize_sign(h_img_to_pitch: np.ndarray, ref_image_pts: np.ndarray) -> np.ndarray:
    """Ensure visible reference image points have positive homogeneous depth w > 0.

    Normalizes by the Frobenius norm rather than |h[2, 2]| (which can vanish when
    the horizon passes near pixel (0, 0)). demo.pipeline.apply_homography treats
    w <= 1e-12 as behind the horizon (NaN), so keeping w > 0 on visible pixels is
    required for downstream consumers.
    """
    h = np.asarray(h_img_to_pitch, dtype=np.float64).copy()
    if len(ref_image_pts) > 0:
        _, w = _apply_h(ref_image_pts, h)
        if np.median(w) < 0.0:
            h = -h
    norm = float(np.linalg.norm(h))
    if math.isfinite(norm) and norm > 1e-12:
        h /= norm
    return h


def _is_valid_homography(
    h_img_to_pitch: np.ndarray,
    inlier_img_pts: np.ndarray,
    inlier_pitch_pts: np.ndarray,
    image_shape: tuple[int, int],
) -> bool:
    """Check conditioning, positive orientation (no left/right mirror), scale, and bounds."""
    if not np.isfinite(h_img_to_pitch).all():
        return False
    sv = np.linalg.svd(h_img_to_pitch, compute_uv=False)
    if sv[0] < 1e-12 or (sv[2] / sv[0]) < 1e-9:
        return False

    det_h = float(np.linalg.det(h_img_to_pitch))
    # With w > 0 on visible pixels, Jacobian det(J) = det(H) / w^3.
    # A mirrored (left/right swapped) homography reverses orientation -> det(H) < 0.
    if det_h <= 0.0:
        return False

    mapped, w = _apply_h(inlier_img_pts, h_img_to_pitch)
    if np.any(w <= 1e-6) or not np.isfinite(mapped).all():
        return False

    # Physical pixel-to-ground area check (m^2 / px^2) at inliers
    jac_det = det_h / (w**3)
    med_area = float(np.median(jac_det))
    if not (1e-7 <= med_area <= 25.0):
        return False

    # Check inlier pitch residual is reasonable (metres)
    err_m = np.linalg.norm(mapped - inlier_pitch_pts, axis=1)
    if float(np.median(err_m)) > 3.5:
        return False

    # Reject near-collinear minimal configurations
    if len(inlier_pitch_pts) == MIN_CORRESPONDENCES:
        hull = cv2.convexHull(inlier_pitch_pts.astype(np.float32))
        if float(cv2.contourArea(hull)) < 10.0:
            return False

    # Image centre should not map absurdly far away from the stadium
    h_px, w_px = image_shape
    centre_xy, centre_w = _apply_h(np.array([[w_px / 2.0, h_px / 2.0]]), h_img_to_pitch)
    if centre_w[0] > 1e-6:
        if abs(centre_xy[0, 0]) > 200.0 or abs(centre_xy[0, 1]) > 150.0:
            return False
    return True


def _fit_candidate(
    lines: dict,
    ellipses: dict,
    image_shape: tuple[int, int],
    reproj_threshold_px: float,
) -> np.ndarray | None:
    """Estimate image -> pitch homography from one label assignment via RANSAC."""
    image_pts, pitch_pts = find_correspondences(lines, ellipses, image_shape=image_shape)
    if len(image_pts) < MIN_CORRESPONDENCES:
        return None
    if float(np.ptp(pitch_pts[:, 0])) < 1.0 or float(np.ptp(pitch_pts[:, 1])) < 1.0:
        return None

    # Estimate pitch -> image so RANSAC threshold is in uniform image pixels
    h_p2i, inlier_mask = cv2.findHomography(
        pitch_pts,
        image_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=reproj_threshold_px,
        maxIters=2000,
        confidence=0.995,
    )
    if h_p2i is None or inlier_mask is None:
        return None

    inliers = inlier_mask.ravel().astype(bool)
    if int(inliers.sum()) < MIN_CORRESPONDENCES:
        return None

    # Refit least-squares homography on the consensus inlier set
    if float(np.ptp(pitch_pts[inliers, 0])) >= 1.0 and float(np.ptp(pitch_pts[inliers, 1])) >= 1.0:
        refined, _ = cv2.findHomography(pitch_pts[inliers], image_pts[inliers], method=0)
        if refined is not None and np.isfinite(refined).all():
            proj_ref, w_ref = _apply_h(pitch_pts[inliers], refined)
            if np.all(np.abs(w_ref) > 1e-9) and np.isfinite(proj_ref).all():
                err_px = np.linalg.norm(proj_ref - image_pts[inliers], axis=1)
                if float(np.max(err_px)) <= max(reproj_threshold_px * 1.5, 5.0):
                    h_p2i = refined

    # Re-verify pixel reprojection error on the consensus set so gross outliers never survive
    proj_final, w_final = _apply_h(pitch_pts[inliers], h_p2i)
    if np.any(np.abs(w_final) <= 1e-9) or not np.isfinite(proj_final).all():
        return None
    err_final = np.linalg.norm(proj_final - image_pts[inliers], axis=1)
    tight = err_final <= max(reproj_threshold_px * 1.5, 5.0)
    if int(tight.sum()) < MIN_CORRESPONDENCES:
        return None
    inlier_img = image_pts[inliers][tight]
    inlier_pitch = pitch_pts[inliers][tight]

    sv = np.linalg.svd(h_p2i, compute_uv=False)
    if sv[0] < 1e-12 or (sv[2] / sv[0]) < 1e-9:
        return None
    try:
        h_i2p = np.linalg.inv(h_p2i)
    except np.linalg.LinAlgError:
        return None

    h_i2p = _normalize_sign(h_i2p, inlier_img)
    if not _is_valid_homography(h_i2p, inlier_img, inlier_pitch, image_shape):
        return None
    return h_i2p


def _remap_dict(mapping: dict, remap_fn) -> dict:
    out = {}
    for k, v in mapping.items():
        new_k = remap_fn(k)
        if new_k not in out:
            out[new_k] = v
    return out


def _unify_side(mapping: dict, target_side: str, class_counts: dict[str, int]) -> dict:
    """Keep target_side labels and move opposite-side labels to target_side.

    When both sides exist for the same element, prefer target_side unless the
    opposite-side mask is overwhelmingly larger (> 3x pixels), which indicates a
    misclassified real line paired with a small false-positive fragment.
    """
    other = "right" if target_side == "left" else "left"
    out = {k: v for k, v in mapping.items() if other not in k}
    for k, v in mapping.items():
        if other in k:
            swapped = FLIP_PAIRS[k]
            if swapped not in out or class_counts.get(k, 0) > 3 * class_counts.get(swapped, 0):
                out[swapped] = v
    return out


def _build_candidates(
    lines: dict,
    ellipses: dict,
    class_counts: dict[str, int],
) -> list[tuple[str, dict, dict]]:
    """Build direct, left/right mirrored, and mixed-side unified hypotheses."""
    candidates: list[tuple[str, dict, dict]] = [("direct", lines, ellipses)]

    has_left = any("left" in k for k in lines) or any("left" in k for k in ellipses)
    has_right = any("right" in k for k in lines) or any("right" in k for k in ellipses)

    if has_left or has_right:
        mirrored_lines = _remap_dict(lines, lambda k: FLIP_PAIRS[k])
        mirrored_ellipses = _remap_dict(ellipses, lambda k: FLIP_PAIRS[k])
        candidates.append(("mirrored", mirrored_lines, mirrored_ellipses))

    if has_left and has_right:
        candidates.append(
            (
                "unify_left",
                _unify_side(lines, "left", class_counts),
                _unify_side(ellipses, "left", class_counts),
            )
        )
        candidates.append(
            (
                "unify_right",
                _unify_side(lines, "right", class_counts),
                _unify_side(ellipses, "right", class_counts),
            )
        )

    return candidates


def _score_homography(
    h_img_to_pitch: np.ndarray,
    mask: np.ndarray,
    fg_mask: np.ndarray,
    dist_map: np.ndarray,
    sigma_px: float,
    is_direct: bool,
) -> float:
    """Score how well reprojected pitch markings agree with the observed class mask.

    Combines class-agnostic line F1 (precision via distance transform + recall of
    detected ground pixels) with a smaller class-agreement bonus to break ties on
    symmetric midfield views.
    """
    h_px, w_px = mask.shape
    try:
        h_p2i = np.linalg.inv(h_img_to_pitch)
    except np.linalg.LinAlgError:
        return -1.0

    # Ensure pitch -> image has positive w for visible pitch points
    centre_pitch, cw = _apply_h(np.array([[w_px / 2.0, h_px / 2.0]]), h_img_to_pitch)
    ref_pitch = centre_pitch if (cw[0] > 1e-6 and np.isfinite(centre_pitch).all()) else np.array([[0.0, 0.0]])
    _, pw = _apply_h(ref_pitch, h_p2i)
    if pw[0] < 0.0:
        h_p2i = -h_p2i

    projected_canvas = np.zeros((h_px, w_px), dtype=np.uint8)
    tol_px = max(3, int(round(sigma_px * 1.8)))
    precision_sum = 0.0
    class_hits = 0
    total_visible = 0

    for name, pitch_pts in _SAMPLED_GROUND.items():
        img_pts, w = _apply_h(pitch_pts, h_p2i)
        valid = (
            (w > 1e-6)
            & np.isfinite(img_pts).all(axis=1)
            & (img_pts[:, 0] >= 0.0)
            & (img_pts[:, 0] <= w_px - 1.0)
            & (img_pts[:, 1] >= 0.0)
            & (img_pts[:, 1] <= h_px - 1.0)
        )
        if not valid.any():
            continue

        vis = img_pts[valid]
        us = np.round(vis[:, 0]).astype(int)
        vs = np.round(vis[:, 1]).astype(int)
        dists = dist_map[vs, us]
        precision_sum += float(np.exp(-0.5 * (dists / sigma_px) ** 2).sum())
        total_visible += len(vis)

        # Vectorized 3x3 neighbourhood class-match check
        cls_id = CLASS_TO_ID[name]
        hit = np.zeros(len(vs), dtype=bool)
        for dv in (-1, 0, 1):
            vv = np.clip(vs + dv, 0, h_px - 1)
            for du in (-1, 0, 1):
                uu = np.clip(us + du, 0, w_px - 1)
                hit |= mask[vv, uu] == cls_id
        class_hits += int(hit.sum())

        # Draw consecutive visible runs on canvas for class-agnostic recall
        breaks = np.flatnonzero(np.diff(valid.astype(np.int8)) != 0) + 1
        for run, ok in zip(np.split(img_pts, breaks), np.split(valid, breaks)):
            if ok[0] and len(run) >= 2:
                poly = np.round(run).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(projected_canvas, [poly], False, 1, thickness=2 * tol_px + 1)

    if total_visible < 10:
        return -1.0

    precision = precision_sum / total_visible
    fg_total = int(fg_mask.sum())
    recall = float((fg_mask & (projected_canvas > 0)).sum()) / fg_total if fg_total > 0 else 0.0
    if precision < 0.15 or recall < 0.15:
        return -1.0
    f1 = 2.0 * precision * recall / (precision + recall)
    class_acc = class_hits / total_visible

    # Small direct prior breaks exact ties on left/right-symmetric midfield shots
    return f1 + 0.15 * class_acc + (0.01 if is_direct else 0.0)


def _sanitize_mask(mask: np.ndarray) -> np.ndarray | None:
    """Convert any 2D numeric class mask into a uint8 ground-only class mask."""
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D HxW mask, got shape {arr.shape}")
    if arr.dtype == np.bool_:
        return None
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.rint(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))
    clamped = np.clip(arr, 0, 255).astype(np.uint8, copy=False)
    return _GROUND_LUT[clamped]


def _downsample_for_estimation(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Downsample high-resolution masks (> 960 px) while preserving thin line classes.

    Returns (work_mask, stride_k). Pixel (u', v') in work_mask corresponds to
    (u' * k + (k - 1) / 2, v' * k + (k - 1) / 2) in the original mask.
    """
    h_px, w_px = mask.shape
    max_dim = max(h_px, w_px)
    if max_dim <= _MAX_WORK_DIM:
        return mask, 1

    k = max(2, int(round(max_dim / 640.0)))
    h_new = h_px // k
    w_new = w_px // k
    work = mask[: h_new * k, : w_new * k].reshape(h_new, k, w_new, k).max(axis=(1, 3))
    return work, k


def estimate_homography(
    mask: np.ndarray,
    reproj_threshold_px: float | None = None,
    min_score: float = 0.25,
) -> np.ndarray | None:
    """Estimate the image-to-pitch homography from a class mask.

    Pipeline:
        1. Sanitize mask dtype and keep ground classes; downsample masks > 960 px for speed.
        2. Fit lines and ellipses to ground classes (line_fitting).
        3. Generate direct, left/right mirrored, and mixed-side unified hypotheses
           to recover from segmentation left/right class confusion.
        4. Compute correspondences and run RANSAC homography estimation.
        5. Reject degenerate or mirrored (negative-orientation) homographies.
        6. Score valid candidates by reprojection consistency against the mask.

    Returns:
        3x3 float64 array mapping image pixels to pitch metres (origin at centre spot),
        or None when fewer than MIN_CORRESPONDENCES usable points are found or no
        geometrically valid homography agrees with the mask.
    """
    clean_mask = _sanitize_mask(mask)
    if clean_mask is None:
        return None

    work_mask, stride = _downsample_for_estimation(clean_mask)
    h_px, w_px = work_mask.shape

    lines = fit_lines(work_mask)
    ellipses = fit_ellipses(work_mask)
    if not lines:
        return None

    if reproj_threshold_px is None:
        work_reproj = max(3.0, 0.005 * max(h_px, w_px))
    else:
        work_reproj = float(reproj_threshold_px) / float(stride)
    sigma_px = max(3.0, 0.008 * max(h_px, w_px))

    fg_mask = work_mask > 0
    if int(fg_mask.sum()) < 40:
        return None
    dist_map = cv2.distanceTransform((~fg_mask).astype(np.uint8), cv2.DIST_L2, 3)

    # Pixel counts per class for breaking conflicts in _unify_side
    counts_arr = np.bincount(work_mask[fg_mask].ravel(), minlength=NUM_CLASSES)
    class_counts = {name: int(counts_arr[CLASS_TO_ID[name]]) for name in GROUND_CLASSES}

    best_h: np.ndarray | None = None
    best_score = -1.0

    for label, cand_lines, cand_ellipses in _build_candidates(lines, ellipses, class_counts):
        h_cand = _fit_candidate(cand_lines, cand_ellipses, (h_px, w_px), work_reproj)
        if h_cand is None:
            continue
        score = _score_homography(
            h_cand,
            work_mask,
            fg_mask,
            dist_map,
            sigma_px=sigma_px,
            is_direct=(label == "direct"),
        )
        if score > best_score:
            best_score = score
            best_h = h_cand

    if best_h is None or best_score < min_score:
        return None

    if stride > 1:
        offset = -(stride - 1) / (2.0 * stride)
        scale_mat = np.array(
            [
                [1.0 / stride, 0.0, offset],
                [0.0, 1.0 / stride, offset],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        # scale_mat has positive homogeneous scale (1.0), so the inlier-based
        # positive-depth sign from _fit_candidate is preserved even when the
        # image centre sits above the horizon.
        best_h = best_h @ scale_mat
        norm = float(np.linalg.norm(best_h))
        if math.isfinite(norm) and norm > 1e-12:
            best_h = best_h / norm
    return best_h


def _rotation_matrix_to_pan_tilt_roll(rotation: np.ndarray) -> tuple[float, float, float]:
    """Decompose rotation matrix into (pan, tilt, roll) in radians (sn-calibration convention)."""
    orientation = rotation.T
    first_tilt = float(np.arccos(np.clip(orientation[2, 2], -1.0, 1.0)))
    second_tilt = -first_tilt

    sign1 = 1.0 if math.sin(first_tilt) > 0.0 else -1.0
    sign2 = 1.0 if math.sin(second_tilt) > 0.0 else -1.0

    first_pan = math.atan2(sign1 * orientation[0, 2], sign1 * -orientation[1, 2])
    second_pan = math.atan2(sign2 * orientation[0, 2], sign2 * -orientation[1, 2])
    first_roll = math.atan2(sign1 * orientation[2, 0], sign1 * orientation[2, 1])
    second_roll = math.atan2(sign2 * orientation[2, 0], sign2 * orientation[2, 1])

    if abs(first_roll) < abs(second_roll):
        return first_pan, first_tilt, first_roll
    return second_pan, second_tilt, second_roll


def _recover_k_alg82(h_p2i: np.ndarray, image_width: int, image_height: int) -> np.ndarray | None:
    """Hartley & Zisserman Algorithm 8.2 matching sn-calibration Camera.from_homography."""
    cx, cy = image_width / 2.0, image_height / 2.0
    max_dim = float(max(image_width, image_height))
    h_flat = h_p2i.reshape(9)

    a_mat = np.zeros((5, 6), dtype=np.float64)
    a_mat[0, 1] = 1.0
    a_mat[1, 0] = 1.0
    a_mat[1, 2] = -1.0
    a_mat[2, 3] = cy / cx
    a_mat[2, 4] = -1.0
    a_mat[3, 0] = h_flat[0] * h_flat[1]
    a_mat[3, 1] = h_flat[0] * h_flat[4] + h_flat[1] * h_flat[3]
    a_mat[3, 2] = h_flat[3] * h_flat[4]
    a_mat[3, 3] = h_flat[0] * h_flat[7] + h_flat[1] * h_flat[6]
    a_mat[3, 4] = h_flat[3] * h_flat[7] + h_flat[4] * h_flat[6]
    a_mat[3, 5] = h_flat[6] * h_flat[7]
    a_mat[4, 0] = h_flat[0] ** 2 - h_flat[1] ** 2
    a_mat[4, 1] = 2.0 * h_flat[0] * h_flat[3] - 2.0 * h_flat[1] * h_flat[4]
    a_mat[4, 2] = h_flat[3] ** 2 - h_flat[4] ** 2
    a_mat[4, 3] = 2.0 * h_flat[0] * h_flat[6] - 2.0 * h_flat[1] * h_flat[7]
    a_mat[4, 4] = 2.0 * h_flat[3] * h_flat[6] - 2.0 * h_flat[4] * h_flat[7]
    a_mat[4, 5] = h_flat[6] ** 2 - h_flat[7] ** 2

    _, _, vh = np.linalg.svd(a_mat)
    w_vec = vh[-1]
    if abs(w_vec[5]) < 1e-12:
        return None

    w_mat = np.array(
        [
            [w_vec[0], w_vec[1], w_vec[3]],
            [w_vec[1], w_vec[2], w_vec[4]],
            [w_vec[3], w_vec[4], w_vec[5]],
        ],
        dtype=np.float64,
    ) / w_vec[5]

    try:
        k_t_inv = np.linalg.cholesky(w_mat)
    except np.linalg.LinAlgError:
        return None

    k_raw = np.linalg.inv(k_t_inv.T)
    if abs(k_raw[2, 2]) < 1e-12:
        return None
    k_raw /= k_raw[2, 2]

    fx, fy = float(k_raw[0, 0]), float(k_raw[1, 1])
    px, py = float(k_raw[0, 2]), float(k_raw[1, 2])
    if not all(math.isfinite(v) for v in (fx, fy, px, py)):
        return None
    if not (0.1 * max_dim <= fx <= 20.0 * max_dim and 0.1 * max_dim <= fy <= 20.0 * max_dim):
        return None
    if not (0.90 <= (fx / fy) <= 1.11):
        return None
    if abs(px - cx) > 0.12 * image_width or abs(py - cy) > 0.12 * image_height:
        return None

    return np.array([[fx, 0.0, px], [0.0, fy, py], [0.0, 0.0, 1.0]], dtype=np.float64)


def _recover_k_fixed_center(h_p2i: np.ndarray, image_width: int, image_height: int) -> np.ndarray | None:
    """Closed-form 1-parameter focal length fallback with principal point at image centre."""
    cx, cy = image_width / 2.0, image_height / 2.0
    max_dim = float(max(image_width, image_height))
    t_c = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    hc = t_c @ h_p2i

    a1 = float(hc[0, 0] * hc[0, 1] + hc[1, 0] * hc[1, 1])
    b1 = float(hc[2, 0] * hc[2, 1])
    a2 = float((hc[0, 0] ** 2 + hc[1, 0] ** 2) - (hc[0, 1] ** 2 + hc[1, 1] ** 2))
    b2 = float(hc[2, 0] ** 2 - hc[2, 1] ** 2)

    denom = a1 * a1 + a2 * a2
    if denom < 1e-18:
        return None
    inv_f2 = -(a1 * b1 + a2 * b2) / denom
    if not math.isfinite(inv_f2) or inv_f2 <= 0.0:
        return None
    f = 1.0 / math.sqrt(inv_f2)
    if not (0.1 * max_dim <= f <= 20.0 * max_dim):
        return None
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def to_camera(homography: np.ndarray, image_width: int, image_height: int) -> dict | None:
    """Convert an image-to-pitch homography to SoccerNet camera parameters.

    Matches Camera.from_homography() and Camera.to_json_parameters() from the
    official SoccerNet sn-calibration devkit (Hartley & Zisserman Alg 8.2 + Ex 8.1),
    with a fixed-centre focal fallback when Alg 8.2 is ill-conditioned under noise.
    Rejects mirrored homographies and below-ground camera solutions.

    Args:
        homography: 3x3 image-to-pitch matrix in the pixel units of (image_width, image_height).
        image_width: image width in pixels matching homography coordinates (e.g. 960 for SoccerNet).
        image_height: image height in pixels matching homography coordinates (e.g. 540 for SoccerNet).

    Returns:
        SoccerNet calibration parameter dict, or None if decomposition fails.
    """
    h_i2p = np.asarray(homography, dtype=np.float64)
    if h_i2p.shape != (3, 3) or not np.isfinite(h_i2p).all():
        return None
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image_width and image_height must be positive")

    sv = np.linalg.svd(h_i2p, compute_uv=False)
    if sv[0] < 1e-12 or (sv[2] / sv[0]) < 1e-9:
        return None

    try:
        h_p2i = np.linalg.inv(h_i2p)
    except np.linalg.LinAlgError:
        return None

    # Fix global sign of H_pitch_to_image so visible pitch points have positive depth
    cx, cy = image_width / 2.0, image_height / 2.0
    centre_pitch, cw = _apply_h(np.array([[cx, cy]]), h_i2p)
    ref_pitch = centre_pitch if (cw[0] > 1e-6 and np.isfinite(centre_pitch).all()) else np.array([[0.0, 0.0]])
    _, pw = _apply_h(ref_pitch, h_p2i)
    if pw[0] < 0.0:
        h_p2i = -h_p2i

    # A mirrored (left/right swapped) homography flips det(H_p2i) < 0 and puts camera underground
    h_p2i_norm = float(np.linalg.norm(h_p2i))
    if h_p2i_norm < 1e-12 or (float(np.linalg.det(h_p2i)) / (h_p2i_norm**3)) <= 1e-12:
        return None

    k_mat = _recover_k_alg82(h_p2i, image_width, image_height)
    if k_mat is None:
        k_mat = _recover_k_fixed_center(h_p2i, image_width, image_height)
    if k_mat is None:
        return None

    h_prim = np.linalg.inv(k_mat) @ h_p2i
    n0 = float(np.linalg.norm(h_prim[:, 0]))
    n1 = float(np.linalg.norm(h_prim[:, 1]))
    if n0 < 1e-12 or n1 < 1e-12:
        return None
    lam1, lam2 = 1.0 / n0, 1.0 / n1
    lam3 = math.sqrt(lam1 * lam2)

    r0 = h_prim[:, 0] * lam1
    r1 = h_prim[:, 1] * lam2
    r2 = np.cross(r0, r1)
    rot = np.column_stack([r0, r1, r2])
    u_svd, _, vh_svd = np.linalg.svd(rot)
    rot = u_svd @ vh_svd
    if np.linalg.det(rot) < 0.0:
        u_svd[:, 2] *= -1.0
        rot = u_svd @ vh_svd

    t_vec = h_prim[:, 2] * lam3
    position = -rot.T @ t_vec
    # SoccerNet world z points downwards (ground z=0), so a valid broadcast camera has z < 0
    if not np.isfinite(position).all() or position[2] >= -0.5:
        return None

    pan, tilt, roll = _rotation_matrix_to_pan_tilt_roll(rot)

    return {
        "pan_degrees": math.degrees(pan),
        "tilt_degrees": math.degrees(tilt),
        "roll_degrees": math.degrees(roll),
        "position_meters": position.tolist(),
        "x_focal_length": float(k_mat[0, 0]),
        "y_focal_length": float(k_mat[1, 1]),
        "principal_point": [float(k_mat[0, 2]), float(k_mat[1, 2])],
        "radial_distortion": [0.0] * 6,
        "tangential_distortion": [0.0] * 2,
        "thin_prism_distortion": [0.0] * 4,
    }
