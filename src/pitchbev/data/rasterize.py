"""Rasterize SoccerNet normalized point annotations using the shared class IDs."""

import math
import warnings

import numpy as np
from PIL import Image, ImageDraw

from pitchbev.classes import CLASS_TO_ID


def order_circle(points):
    """Use a Euclidean minimum spanning tree only when it is a simple path.

    This heuristic is not proof of correct projected-arc topology. Every circle
    remains review-required. A branched tree falls back to supplied order.
    Never close a curve: image clipping can leave only part of a circle visible.
    """
    if len(points) < 3:
        return points, "insufficient_points_supplied_order"
    n = len(points)
    edges = [[] for _ in points]
    visited = {0}
    while len(visited) < n:
        _, a, b = min(
            (math.dist(points[a], points[b]), a, b)
            for a in sorted(visited) for b in range(n) if b not in visited
        )
        edges[a].append(b)
        edges[b].append(a)
        visited.add(b)
    if any(len(neighbors) > 2 for neighbors in edges):
        return points, "branched_mst_supplied_order"
    current = min(i for i, neighbors in enumerate(edges) if len(neighbors) == 1)
    order, previous = [], None
    while True:
        order.append(current)
        following = [i for i in edges[current] if i != previous]
        if not following:
            break
        previous, current = current, following[0]
    return [points[i] for i in order], "mst_open_path"


def rasterize_with_report(annotation, height, width, line_width=4):
    """Return uint8 HxW mask and review details; higher class ID wins overlaps."""
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 1
           for v in (height, width, line_width)):
        raise ValueError("height, width and line_width must be positive integers")
    if not isinstance(annotation, dict):
        raise ValueError("Annotation must be a mapping of class names to points")
    normalized = {}
    renamed = {}
    for name, points in annotation.items():
        if not isinstance(name, str):
            raise ValueError("Class names must be strings")
        clean = name.strip()
        if clean in normalized:
            raise ValueError(f"Duplicate class after whitespace normalization: {clean}")
        normalized[clean] = points
        if clean != name:
            renamed[name] = clean
    annotation = normalized
    unknown = set(annotation) - (set(CLASS_TO_ID) - {"Background"})
    if unknown:
        raise ValueError(f"Unknown annotation classes: {sorted(unknown)}")
    mask = Image.new("L", (width, height), 0)
    report = {"circles": [], "review_required": False, "overlap_pixels": 0,
              "normalized_class_names": renamed, "clipped_annotation_points": []}
    coverage = np.zeros((height, width), dtype=np.uint16)
    for name in sorted(annotation, key=CLASS_TO_ID.__getitem__):
        raw = annotation[name]
        if not isinstance(raw, list) or len(raw) < 2:
            raise ValueError(f"{name}: expected at least two points")
        points = []
        for point_index, p in enumerate(raw):
            if not isinstance(p, dict):
                raise ValueError(f"{name}: point must contain numeric x/y")
            x, y = p.get("x"), p.get("y")
            if any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) for v in (x, y)):
                raise ValueError(f"{name}: x/y must be finite numeric values")
            for value, dimension in ((x, width), (y, height)):
                tolerance = min(.005, 2 / dimension)
                if not -tolerance <= value <= 1 + tolerance:
                    raise ValueError(f"{name}: x/y outside allowed boundary tolerance (2 pixels, capped at 0.005 normalized)")
            if not (0 <= x <= 1 and 0 <= y <= 1):
                report["clipped_annotation_points"].append({
                    "class": name, "point_index": point_index, "raw": {"x": x, "y": y},
                    "clamped": {"x": max(0, min(1, x)), "y": max(0, min(1, y))}})
                report["review_required"] = True
            # SoccerNet image coordinates: scale by dimension, clip right/bottom.
            points.append((max(0, min(width - 1, round(x * width))),
                           max(0, min(height - 1, round(y * height)))))
        points = list(dict.fromkeys(points))
        if len(points) < 2:
            raise ValueError(f"{name}: fewer than two distinct pixel points")
        if name.startswith("Circle"):
            points, method = order_circle(points)
            breaks = [i for i, (a, b) in enumerate(zip(points, points[1:]))
                      if ((a[0] == b[0] and a[0] in (0, width - 1))
                          or (a[1] == b[1] and a[1] in (0, height - 1)))
                      and math.dist(a, b) > 1]
            report["circles"].append({"class": name, "method": method,
                                      "point_count": len(points),
                                      "ordered_pixels": points,
                                      "boundary_break_after_indices": breaks,
                                      "boundary_break_reason": "same-border connection may bridge an off-screen arc" if breaks else None})
            report["review_required"] = True
        else:
            breaks = []
        layer = Image.new("L", mask.size, 0)
        draw = ImageDraw.Draw(layer)
        for i, (a, b) in enumerate(zip(points, points[1:])):
            if i not in breaks:
                draw.line([a, b], fill=255, width=line_width)
        # Explicit vertex coverage avoids single-pixel gaps in Pillow's even-width
        # diagonal strokes. Keep integer geometry and legal class IDs.
        radius = (line_width - 1) / 2
        for x, y in points:
            draw.ellipse((math.ceil(x - radius), math.ceil(y - radius),
                          math.floor(x + radius), math.floor(y + radius)), fill=255)
        coverage += np.asarray(layer) > 0
        mask.paste(CLASS_TO_ID[name], (0, 0, width, height), layer)
    report["overlap_pixels"] = int((coverage > 1).sum())
    return np.array(mask, dtype=np.uint8), report


def rasterize_annotation(annotation, height, width, line_width=4):
    """Shared project interface. Use rasterize_with_report to retain QA flags."""
    mask, report = rasterize_with_report(annotation, height, width, line_width)
    if report["review_required"]:
        warnings.warn("Circle topology requires visual review", UserWarning, stacklevel=2)
    return mask
