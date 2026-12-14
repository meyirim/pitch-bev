"""E1 wide-line scan conversion with explicit single-round float32 arithmetic.

Reproduce the Pillow 11.3 macOS arm64 line masks frozen in the E1 dataset.
Pillow's C scan conversion can contract multiply/add on arm64 but use separate
rounding on x86. All annotation geometry and endpoint discs stay unchanged.
Only two integer endpoints on an L layer are supported, as used by E1 V2.
"""
import math

import numpy as np
from PIL import ImageDraw


def _away(value):
    return int(math.copysign(math.floor(abs(value) + .5), value))


def _toward(value):
    return int(math.copysign(math.ceil(abs(value) - .5), value))


def draw_e1_line(layer, points, width=4, fill=255):
    if layer.mode != 'L' or len(points) != 2 or width != 4:
        raise ValueError('E1 portable lines require an L layer, two endpoints and width 4')
    (x0, y0), (x1, y1) = points
    if any(not isinstance(v, int) for v in (x0, y0, x1, y1)):
        raise ValueError('E1 portable line endpoints must already be integer pixels')
    draw = ImageDraw.Draw(layer)
    dx, dy = x1 - x0, y1 - y0
    if dx == dy == 0:
        draw.point((x0, y0), fill=fill)
        return
    length = math.hypot(dx, dy)
    low, high = 1 / length, 2 / length
    xa, xb = _toward(low * dy), _toward(high * dy)
    ya, yb = _toward(low * dx), _toward(high * dx)
    vertices = [(x0 - xa, y0 + yb), (x1 - xa, y1 + yb),
                (x1 + xb, y1 - ya), (x0 + xb, y0 - ya)]
    top = max(0, min(y for _, y in vertices))
    bottom = min(layer.height, max(y for _, y in vertices))
    if top > bottom:
        return
    rows = np.arange(top, bottom + 1)
    edges = []
    for (ax, ay), (bx, by) in zip(vertices, vertices[1:] + vertices[:1]):
        if ay == by:
            draw.line([(min(ax, bx), ay), (max(ax, bx), ay)], fill=fill)
            continue
        slope = float(np.float32(np.float32(bx - ax) / np.float32(by - ay)))
        # These products/sums are exact in float64 for E1 image dimensions.
        # Cast once, matching fused float32 multiply/add on the source Mac.
        intersections = ((rows - ay) * slope + ax).astype(np.float32)
        edges.append((ax, ay, min(ay, by), max(ay, by), slope, intersections))

    def at(edge, y):
        ax, ay, _, _, slope, _ = edge
        return float(np.float32((y - ay) * slope + ax))

    # Vectorize ordinary scan rows, then handle the few shared vertex rows.
    hits = []
    for _, _, lo, hi, _, intersections in edges:
        hits.append(np.where((rows >= lo) & (rows <= hi), intersections, np.inf))
        hits.append(np.where((rows == hi) & (rows < bottom), intersections, np.inf))
    if not hits:
        return
    hits = np.stack(hits, axis=1)
    vertex_rows = {y for _, y in vertices if top <= y <= bottom}
    for y in vertex_rows:
        values = []
        for i, edge in enumerate(edges):
            _, _, lo, hi, slope, _ = edge
            if not lo <= y <= hi:
                continue
            x = at(edge, y)
            if y == hi and y < bottom:
                values.extend([x, x])
                continue
            if y in (lo, hi) and slope:
                for other in edges[:i]:
                    if y not in (other[2], other[3]) or not other[4]:
                        continue
                    if _away(x) != _away(at(other, y)):
                        continue
                    neighbor_y = y + (-1 if y == hi else 1)
                    if other[2] <= neighbor_y <= other[3]:
                        a, b = at(edge, neighbor_y), at(other, neighbor_y)
                        if x > a + 1 and x > b + 1:
                            x = _away(max(a, b)) + 1
                        elif x < a - 1 and x < b - 1:
                            x = _away(min(a, b)) - 1
                        break
            values.append(x)
        hits[y - top] = np.inf
        hits[y - top, :len(values)] = values
    hits.sort(axis=1)
    # ImageDraw only receives horizontal integer spans here, so no native
    # floating-point polygon scan conversion remains.
    for row_index, y in enumerate(rows):
        if y >= layer.height:
            continue
        values = hits[row_index]
        for i in range(0, len(values) - 1, 2):
            if not np.isfinite(values[i + 1]):
                break
            left, right = _away(float(values[i])), _toward(float(values[i + 1]))
            if left <= right:
                draw.line([(left, int(y)), (right, int(y))], fill=fill)
