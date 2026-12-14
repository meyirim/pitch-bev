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

    c_mat = np.asarray(conic, dtype=np.float64)
    c_norm = float(np.linalg.norm(c_mat))
    if not math.isfinite(c_norm) or c_norm < 1e-15:
        return []
    c_mat = c_mat / c_norm

    p0 = np.array([-a * c, -b * c, 1.0], dtype=np.float64)
    d = np.array([-b, a, 0.0], dtype=np.float64)

    qa = float(d @ c_mat @ d)
    qb = float(p0 @ c_mat @ d)
    qc = float(p0 @ c_mat @ p0)

    scale = max(abs(qa), abs(qb), abs(qc), 1e-12)
    if abs(qa) < 1e-10 * scale:
        return []
    disc = qb * qb - qa * qc
    if disc <= 1e-9 * scale * scale:
        return []
    root = math.sqrt(disc)
    t1 = (-qb - root) / qa
    t2 = (-qb + root) / qa
    return [p0[:2] + t1 * d[:2], p0[:2] + t2 * d[:2]]


def _within_bounds(
    pt: np.ndarray,
    image_shape: tuple[int, int] | None,
    margin: float = 1.2,
) -> bool:
    if not np.isfinite(pt).all():
        return False
    if image_shape is None:
        return abs(pt[0]) < 1e5 and abs(pt[1]) < 1e5
    h, w = image_shape
    return (-margin * w <= pt[0] <= (1.0 + margin) * w) and (-margin * h <= pt[1] <= (1.0 + margin) * h)


def _vp_from_vertical_lines(
    lines: dict,
    image_shape: tuple[int, int] | None,
) -> tuple[np.ndarray | None, int]:
    """Estimate vertical vanishing point from >= 2 pitch-vertical lines in normalized coordinates."""
    verticals = [np.asarray(lines[name], dtype=np.float64) for name in pm.VERTICAL_LINE_CLASSES if name in lines]
    if len(verticals) < 2:
        return None, 0

    if image_shape is not None:
        h, w = image_shape
        cx, cy = w / 2.0, h / 2.0
        scale = max(w, h) / 2.0
    else:
        cx, cy, scale = 0.0, 0.0, 1000.0

    # Transform lines into normalized frame x' = (x - cx) / scale, y' = (y - cy) / scale
    norm_lines = []
    for line in verticals:
        ln = np.array(
            [line[0] * scale, line[1] * scale, line[0] * cx + line[1] * cy + line[2]],
            dtype=np.float64,
        )
        n = float(np.linalg.norm(ln))
        if n > 1e-12:
            norm_lines.append(ln / n)

    if len(norm_lines) < 2:
        return None, 0

    l_mat = np.vstack(norm_lines)
    if len(norm_lines) == 2:
        vp_n = np.cross(l_mat[0], l_mat[1])
        support = 2
    else:
        # Robust pairwise consensus so a single misclassified vertical line cannot corrupt SVD
        best_inliers = np.ones(len(norm_lines), dtype=bool)
        best_count = -1
        best_err = float("inf")
        n_v = len(norm_lines)
        for i in range(n_v):
            for j in range(i + 1, n_v):
                cand = np.cross(l_mat[i], l_mat[j])
                cn = float(np.linalg.norm(cand))
                if cn < 1e-12:
                    continue
                cand /= cn
                res = np.abs(l_mat @ cand)
                inl = res <= 0.025
                cnt = int(inl.sum())
                err = float(res[inl].sum()) if cnt > 0 else float("inf")
                if cnt > best_count or (cnt == best_count and err < best_err):
                    best_count = cnt
                    best_err = err
                    best_inliers = inl
        support = int(best_inliers.sum())
        if support < 2:
            return None, 0
        _, _, vh = np.linalg.svd(l_mat[best_inliers])
        vp_n = vh[-1]

    if not np.isfinite(vp_n).all() or float(np.linalg.norm(vp_n)) < 1e-12:
        return None, 0

    # Map normalized homogeneous VP back to image pixels
    vp = np.array(
        [scale * vp_n[0] + cx * vp_n[2], scale * vp_n[1] + cy * vp_n[2], vp_n[2]],
        dtype=np.float64,
    )
    vp_norm = float(np.linalg.norm(vp))
    if not math.isfinite(vp_norm) or vp_norm < 1e-12:
        return None, 0
    return vp / vp_norm, support


def _single_ref_vp_1d(y_c: float, t_c: float, r: float, t_b: float) -> tuple[float, float] | None:
    """Compute homogeneous 1D VP (u_v, w_v) along Middle line from (0,-R)->0, (0,+R)->t_b, (0,y_c)->t_c."""
    if abs(t_c) < 1e-9 or abs(r - y_c) < 1e-9:
        return None
    rho = (-r - y_c) / (r - y_c)
    lam = rho * (t_b - t_c) / (-t_c)
    w_v = 1.0 - lam
    u_v = t_b
    return u_v, w_v


def _predict_t_on_middle(y_val: float, r: float, t_b: float, u_v: float, w_v: float) -> float | None:
    """Predict 1D coordinate t(y_val) along Middle line given (-R)->0, (+R)->t_b, (inf)->(u_v, w_v)."""
    num = t_b * u_v * (y_val + r)
    den = (w_v * t_b - u_v) * (y_val - r) + u_v * (y_val + r)
    if abs(den) < 1e-12:
        return None
    return num / den


def _vp_from_middle_cross_ratio(
    lines: dict,
    middle_hits: list[np.ndarray],
    image_shape: tuple[int, int] | None,
) -> np.ndarray | None:
    """Compute exact projective vertical vanishing point from Middle line cross-ratio.

    Uses the known pitch coordinates (0, -R) and (0, +R) where Middle line crosses
    Circle central together with intersections of Middle line with horizontal markings
    (Side line top/bottom, or penalty-area horizontals if touchlines are absent).
    Checks agreement when multiple horizontal references exist so a false-positive
    streak cannot corrupt the 1D projective fit.
    """
    pt_top, pt_bot = middle_hits[0], middle_hits[1]
    d_vec = pt_bot - pt_top
    dist_ab = float(np.linalg.norm(d_vec))
    if dist_ab < 2.0:
        return None
    p0 = pt_top
    d = d_vec / dist_ab
    r = pm.CENTRE_CIRCLE_RADIUS
    t_a, t_b = 0.0, dist_ab

    def collect_horizontal_refs(names: tuple[str, ...]) -> list[tuple[str, float, float, float, float]]:
        refs: list[tuple[str, float, float, float, float]] = []
        for h_name in names:
            if h_name not in lines:
                continue
            y_c = float(pm.PITCH_ELEMENTS[h_name]["p1"][1])
            if min(abs(y_c - r), abs(y_c + r)) < 5.0:
                continue
            pt_c = intersect_lines(lines["Middle line"], lines[h_name])
            if pt_c is None or not _within_bounds(pt_c, image_shape, margin=1.5):
                continue
            t_c = float(np.dot(pt_c - p0, d))
            if y_c < -r and t_c >= t_a - 1.0:
                continue
            if y_c > r and t_c <= t_b + 1.0:
                continue
            vp_1d = _single_ref_vp_1d(y_c, t_c, r, t_b)
            if vp_1d is None:
                continue
            u_v, w_v = vp_1d
            t_lo = min(t_a, t_b, t_c)
            t_hi = max(t_a, t_b, t_c)
            if abs(w_v) > 1e-9:
                t_v = u_v / w_v
                # Vanishing point cannot lie between visible pitch points
                if t_lo <= t_v <= t_hi:
                    continue
                # In broadcast views (camera on +y side), horizon cannot lie just below the circle
                if t_b < t_v < t_b + 4.0 * dist_ab:
                    continue
            refs.append((h_name, y_c, t_c, u_v, w_v))
        return refs

    refs = collect_horizontal_refs(("Side line top", "Side line bottom"))
    if not refs:
        refs = collect_horizontal_refs(
            (
                "Big rect. left top",
                "Big rect. left bottom",
                "Big rect. right top",
                "Big rect. right bottom",
            )
        )
    if not refs:
        return None

    # Check if multiple references mutually agree on both 1D cross-ratio and orientation
    use_refs = refs
    if len(refs) >= 2:
        tol_t = max(10.0, 0.10 * dist_ab)
        best_group: list[int] = []
        for i, (name_i, _, _, uv_i, wv_i) in enumerate(refs):
            li = np.asarray(lines[name_i], dtype=np.float64)
            ni = math.hypot(li[0], li[1])
            grp = [i]
            for j, (name_j, y_j, t_j, _, _) in enumerate(refs):
                if j == i:
                    continue
                lj = np.asarray(lines[name_j], dtype=np.float64)
                nj = math.hypot(lj[0], lj[1])
                if ni < 1e-12 or nj < 1e-12:
                    continue
                sin_ij = abs(li[0] * lj[1] - li[1] * lj[0]) / (ni * nj)
                if sin_ij > 0.30:
                    continue
                t_pred_j = _predict_t_on_middle(y_j, r, t_b, uv_i, wv_i)
                if t_pred_j is not None and abs(t_j - t_pred_j) <= tol_t:
                    grp.append(j)
            if len(grp) > len(best_group):
                best_group = grp
        use_refs = [refs[i] for i in best_group]

    t_min = min([t_a, t_b] + [t for _, _, t, _, _ in use_refs])
    t_max = max([t_a, t_b] + [t for _, _, t, _, _ in use_refs])

    if len(use_refs) == 1:
        _, _, _, u_v, w_v = use_refs[0]
    else:
        ys = np.array([-r, r] + [y for _, y, _, _, _ in use_refs], dtype=np.float64)
        ts = np.array([t_a, t_b] + [t for _, _, t, _, _ in use_refs], dtype=np.float64)
        y_scale = 34.0
        t_mean = float(ts.mean())
        t_scale = max(float(ts.std()), 1.0)
        yn = ys / y_scale
        tn = (ts - t_mean) / t_scale
        m_mat = np.column_stack([-yn, -np.ones_like(yn), tn * yn, tn])
        _, _, vh = np.linalg.svd(m_mat)
        h = vh[-1]
        u_n, w_n = float(h[0]), float(h[2])
        u_v = t_scale * u_n + t_mean * w_n
        w_v = w_n

    if abs(w_v) > 1e-9:
        t_v = u_v / w_v
        if t_min <= t_v <= t_max:
            return None

    vp = np.array(
        [w_v * p0[0] + u_v * d[0], w_v * p0[1] + u_v * d[1], w_v],
        dtype=np.float64,
    )
    vp_norm = float(np.linalg.norm(vp))
    if not math.isfinite(vp_norm) or vp_norm < 1e-12:
        return None
    return vp / vp_norm


def _evaluate_middle_polar(
    vp: np.ndarray,
    conic: np.ndarray,
    middle_line: tuple[float, float, float],
    middle_hits: list[np.ndarray],
) -> tuple[list[np.ndarray], np.ndarray] | None:
    """Validate VP against Circle central and return (polar_hits, centre_pt) or None."""
    pt_top, pt_bot = middle_hits[0], middle_hits[1]
    d_vec = pt_bot - pt_top
    dist_ab = float(np.linalg.norm(d_vec))
    if dist_ab < 2.0:
        return None
    d = d_vec / dist_ab

    # Reject a finite VP lying between the two circle intersections on Middle line
    if abs(vp[2]) > 1e-9:
        vp_xy = vp[:2] / vp[2]
        t_vp = float(np.dot(vp_xy - pt_top, d))
        if -0.05 * dist_ab <= t_vp <= 1.05 * dist_ab:
            return None

    polar_line = conic @ vp
    hits = intersect_line_conic(tuple(polar_line), conic)
    if len(hits) != 2:
        return None
    centre_pt = intersect_lines(tuple(polar_line), middle_line)
    if centre_pt is None:
        return None

    # The projected centre spot (0, 0) must lie strictly between (0, -R) and (0, +R)
    t_centre = float(np.dot(centre_pt - pt_top, d))
    if not (0.05 * dist_ab <= t_centre <= 0.95 * dist_ab):
        return None

    hits.sort(key=lambda p: p[0])  # smaller image u -> left (-R, 0)
    return hits, centre_pt


def _horizontal_consistent_with_vp(
    h_line: tuple[float, float, float],
    pitch_y: float,
    middle_line: tuple[float, float, float],
    middle_hits: list[np.ndarray],
    chosen_vp: np.ndarray,
    polar_line: tuple[float, float, float],
) -> bool:
    """Verify a touchline agrees with chosen_vp's 1D cross-ratio and horizontal direction."""
    l_h = np.asarray(h_line, dtype=np.float64)
    l_p = np.asarray(polar_line, dtype=np.float64)
    nh = math.hypot(l_h[0], l_h[1])
    np_ = math.hypot(l_p[0], l_p[1])
    if nh < 1e-12 or np_ < 1e-12:
        return False
    # Pitch horizontals (Side line top/bottom) are parallel to the polar line y = 0;
    # perspective tilt between them in broadcast views is well below ~17 deg.
    sin_angle = abs(l_h[0] * l_p[1] - l_h[1] * l_p[0]) / (nh * np_)
    if sin_angle > 0.30:
        return False

    pt_c = intersect_lines(middle_line, h_line)
    if pt_c is None:
        return False
    pt_top, pt_bot = middle_hits[0], middle_hits[1]
    d_vec = pt_bot - pt_top
    dist_ab = float(np.linalg.norm(d_vec))
    if dist_ab < 2.0:
        return False
    d = d_vec / dist_ab
    t_c = float(np.dot(pt_c - pt_top, d))

    # Project chosen_vp onto the Middle line 1D coordinate (u_v, w_v)
    if abs(chosen_vp[2]) > 1e-9:
        vp_xy = chosen_vp[:2] / chosen_vp[2]
        u_v = float(np.dot(vp_xy - pt_top, d))
        w_v = 1.0
    else:
        u_v = float(np.dot(chosen_vp[:2], d))
        w_v = 0.0

    t_pred = _predict_t_on_middle(pitch_y, pm.CENTRE_CIRCLE_RADIUS, dist_ab, u_v, w_v)
    if t_pred is None or not math.isfinite(t_pred):
        return False
    return abs(t_c - t_pred) <= max(8.0, 0.08 * dist_ab)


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

    n_line_line = len(image_pts)

    # 2. Exact line-circle intersections (middle line + central circle, penalty box + arc)
    middle_circle_hits: list[np.ndarray] | None = None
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
            if line_name == "Middle line" and circle_name == "Circle central":
                middle_circle_hits = hits

    # 3. Projective polar of vertical vanishing point w.r.t. Circle central -> pitch y = 0
    #    plus vertical tangents at (-R, 0) and (+R, 0) intersected with consistent touchlines.
    if middle_circle_hits is not None and "Circle central" in ellipses and "Middle line" in lines:
        conic = _conic_from_ellipse(ellipses["Circle central"])
        middle_line = lines["Middle line"]

        vp_lines, n_support = _vp_from_vertical_lines(lines, image_shape)
        res_lines = _evaluate_middle_polar(vp_lines, conic, middle_line, middle_circle_hits) if vp_lines is not None else None

        vp_cr = _vp_from_middle_cross_ratio(lines, middle_circle_hits, image_shape)
        res_cr = _evaluate_middle_polar(vp_cr, conic, middle_line, middle_circle_hits) if vp_cr is not None else None

        chosen_vp: np.ndarray | None = None
        chosen_res: tuple[list[np.ndarray], np.ndarray] | None = None

        if res_lines is not None and n_support >= 3 and n_line_line >= 2:
            chosen_vp, chosen_res = vp_lines, res_lines
        elif res_cr is not None:
            chosen_vp, chosen_res = vp_cr, res_cr
        elif res_lines is not None and n_line_line >= 2:
            # Require at least 2 line-line intersections before trusting a vertical-only VP
            # so floating FP vertical streaks with no horizontals cannot bypass
            # the free-parameter guard.
            chosen_vp, chosen_res = vp_lines, res_lines

        if chosen_vp is not None and chosen_res is not None:
            polar_hits, centre_pt = chosen_res
            p_left, p_right = polar_hits[0], polar_hits[1]
            r = pm.CENTRE_CIRCLE_RADIUS
            add_pair(p_left, (-r, 0.0))
            add_pair(p_right, (r, 0.0))
            add_pair(centre_pt, (0.0, 0.0))

            # Vertical tangents x = -R and x = +R pass through p_left/p_right and chosen_vp;
            # only intersect with touchlines that agree with chosen_vp's cross-ratio and orientation.
            polar_line = tuple(conic @ chosen_vp)
            tan_left = tuple(np.cross(np.array([p_left[0], p_left[1], 1.0]), chosen_vp))
            tan_right = tuple(np.cross(np.array([p_right[0], p_right[1], 1.0]), chosen_vp))
            for h_name in ("Side line top", "Side line bottom"):
                if h_name not in lines:
                    continue
                pitch_y = float(pm.PITCH_ELEMENTS[h_name]["p1"][1])
                if not _horizontal_consistent_with_vp(
                    lines[h_name], pitch_y, middle_line, middle_circle_hits, chosen_vp, polar_line
                ):
                    continue
                pt_l = intersect_lines(tan_left, lines[h_name])
                if pt_l is not None:
                    add_pair(pt_l, (-r, pitch_y))
                pt_r = intersect_lines(tan_right, lines[h_name])
                if pt_r is not None:
                    add_pair(pt_r, (r, pitch_y))

    if not image_pts:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    return np.vstack(image_pts), np.asarray(pitch_pts, dtype=np.float64)
