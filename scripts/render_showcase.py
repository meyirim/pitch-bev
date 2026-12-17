"""Showcase render: stable homography, tracked players with fixed team colours, and the ball.

Two passes over the clip:

1. Per frame: segmentation mask -> geometry.estimate_homography (a noisy, independent
   measurement), SIFT registration to the previous frame (camera motion), and YOLO
   tracking of people and the ball.
2. Offline smoothing, then drawing:
   - homography: the measurements of the frames within +-K are carried into frame t by
     the SIFT camera motion and fused with a per-point median (removes jitter and outliers);
   - players: ByteTrack ids, positions smoothed along each track, one team per track
     (majority vote), so colours do not flicker;
   - ball: one track picked by confidence and motion gating, short gaps interpolated.

Example:
    PYTHONPATH=src python scripts/render_showcase.py --input ../data/demo_videos/0bfacc_0.mp4 \
        --checkpoint checkpoints/best.pt --out outputs/demo/showcase.mp4
"""

import argparse
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pitchbev import pitch_model as pm  # noqa: E402
from pitchbev.demo import minimap, players, teams  # noqa: E402
from pitchbev.demo.pipeline import PITCH_POLYLINES, apply_homography  # noqa: E402

PERSON, BALL = 0, 32
WORK_WIDTH = 960


# --------------------------------------------------------------------------- pass 1

def sift_features(frame, sift):
    scale = WORK_WIDTH / frame.shape[1]
    gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    xy = np.array([k.pt for k in keypoints], dtype=np.float32).reshape(-1, 2) / scale
    return xy, descriptors


def register(a, b, matcher):
    """Image homography mapping frame a pixels to frame b pixels (full resolution)."""
    (xy_a, d_a), (xy_b, d_b) = a, b
    if d_a is None or d_b is None or len(xy_a) < 8 or len(xy_b) < 8:
        return None
    pairs = matcher.knnMatch(d_a, d_b, k=2)
    good = [m for m, *rest in pairs if rest and m.distance < 0.75 * rest[0].distance]
    if len(good) < 30:
        return None
    src = xy_a[[m.queryIdx for m in good]]
    dst = xy_b[[m.trainIdx for m in good]]
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if matrix is None or inliers is None or inliers.sum() < 30:
        return None
    return matrix


def first_pass(args):
    from pitchbev.geometry import estimate_homography
    from pitchbev.segmentation.predict import load_model, predict
    from ultralytics import YOLO

    seg_model = load_model(args.checkpoint, args.device)
    yolo = YOLO(args.yolo)          # people, tracked with ByteTrack
    ball_yolo = YOLO(args.yolo)     # ball, plain detection (the tracker drops low-confidence boxes)
    sift = cv2.SIFT_create(nfeatures=3000)
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    capture = cv2.VideoCapture(args.input)
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    data = {"fps": fps, "h_meas": [], "motion": [], "dets": [], "features": []}
    previous = None
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok or (args.max_frames and index >= args.max_frames):
            break
        data["shape"] = frame.shape[:2]
        mask = predict(seg_model, frame)
        data["h_meas"].append(estimate_homography(mask))

        features = sift_features(frame, sift)
        # motion[t]: frame t -> frame t-1 (identity guess for t = 0 or a failed match)
        data["motion"].append(register(features, previous, matcher) if previous is not None else np.eye(3))
        previous = features

        result = yolo.track(frame, classes=[PERSON], conf=0.1, imgsz=args.person_imgsz, persist=True,
                            tracker="bytetrack.yaml", verbose=False, device=args.device)[0]
        balls = ball_yolo.predict(frame, classes=[BALL], conf=0.05, imgsz=args.imgsz,
                                  verbose=False, device=args.device)[0].boxes
        boxes = result.boxes
        dets = {
            "xyxy": np.vstack([boxes.xyxy.cpu().numpy().reshape(-1, 4), balls.xyxy.cpu().numpy().reshape(-1, 4)]),
            "cls": np.concatenate([np.full(len(boxes), PERSON), np.full(len(balls), BALL)]),
            "conf": np.concatenate([boxes.conf.cpu().numpy(), balls.conf.cpu().numpy()]),
            "id": np.concatenate([boxes.id.cpu().numpy().astype(int) if boxes.id is not None
                                  else np.full(len(boxes), -1), np.full(len(balls), -1)]),
        }
        people = (dets["cls"] == PERSON) & (dets["conf"] >= args.person_conf)
        data["features"].append(teams.jersey_features(frame, dets["xyxy"][people]))
        data["dets"].append(dets)
        index += 1
        if index % 50 == 0:
            print(f"pass 1: {index} frames", file=sys.stderr)
    data.setdefault("shape", (1080, 1920))
    return data


# --------------------------------------------------------------------------- smoothing

def smooth_homographies(h_meas, motion, shape, window):
    """Fuse the measurements of frames t-window..t+window, carried into frame t by camera motion."""
    n = len(h_meas)
    # cumulative[t]: frame t pixels -> frame 0 pixels
    cumulative = [np.eye(3)]
    for t in range(1, n):
        step = motion[t] if motion[t] is not None else np.eye(3)
        cumulative.append(cumulative[-1] @ step)
    height, width = shape
    us, vs = np.meshgrid(np.linspace(0.05, 0.95, 7) * width, np.linspace(0.45, 0.95, 5) * height)
    grid = np.column_stack([us.ravel(), vs.ravel()])

    fused = [None] * n
    for t in range(n):
        estimates = []
        for s in range(max(0, t - window), min(n, t + window + 1)):
            if h_meas[s] is None:
                continue
            t_to_s = np.linalg.inv(cumulative[s]) @ cumulative[t]
            pitch = apply_homography(grid, h_meas[s] @ t_to_s)
            if np.isfinite(pitch).all():
                estimates.append(pitch)
        if len(estimates) < 3:
            fused[t] = h_meas[t]
            continue
        median = np.median(np.stack(estimates), axis=0)
        matrix, _ = cv2.findHomography(grid, median, 0)
        fused[t] = matrix
    # frames with no estimate nearby: hold the nearest fused one
    last = None
    for t in range(n):
        if fused[t] is None:
            fused[t] = last
        last = fused[t] if fused[t] is not None else last
    return fused


def player_tracks(data, homographies, team_model, args):
    """Per frame: list of (pitch xy, colour) for on-pitch players, smoothed along ByteTrack ids."""
    n = len(data["dets"])
    raw = defaultdict(dict)  # id -> frame -> pitch xy
    votes = defaultdict(list)
    lab = defaultdict(list)
    for t, dets in enumerate(data["dets"]):
        people = (dets["cls"] == PERSON) & (dets["conf"] >= args.person_conf)
        if homographies[t] is None or not people.any():
            continue
        feet = players.boxes_to_foot_points(dets["xyxy"][people])
        pitch = apply_homography(feet, homographies[t])
        labels = team_model.predict(data["features"][t]) if team_model is not None else np.full(len(feet), -2)
        for track_id, xy, label, feature in zip(dets["id"][people], pitch, labels, data["features"][t]):
            if track_id < 0 or not np.isfinite(xy).all():
                continue
            raw[track_id][t] = xy
            votes[track_id].append(int(label))
            if np.isfinite(feature).all():
                lab[track_id].append(feature)

    team_colors = team_model.colors() if team_model is not None else [(255, 255, 255), (0, 0, 255)]
    per_frame = [[] for _ in range(n)]
    for track_id, series in raw.items():
        frames = np.array(sorted(series))
        points = np.array([series[f] for f in frames])
        if len(frames) < 5:
            continue
        if np.median(np.abs(points[:, 1])) > pm.PITCH_WIDTH / 2 - 1.2:  # linesman / coach on the touchline
            continue
        # centred moving average along the track
        k = 4
        smoothed = np.array([points[max(0, i - k):i + k + 1].mean(axis=0) for i in range(len(points))])
        counted = Counter(v for v in votes[track_id] if v != teams.UNKNOWN)
        total = sum(counted.values())
        team = counted.most_common(1)[0][0] if counted else teams.UNKNOWN
        if total and counted[teams.OTHER] >= 0.3 * total:  # referee / goalkeeper: often not a team colour
            team = teams.OTHER
        if team >= 0:
            color = team_colors[team]
        elif lab[track_id]:
            color = teams.display_color(np.median(np.array(lab[track_id]), axis=0))
        else:
            color = (160, 160, 160)
        for f, xy in zip(frames, smoothed):
            if players.on_pitch_mask(xy[None], args.pitch_margin)[0]:
                per_frame[f].append((xy, color, track_id))
    return per_frame


def ball_track(data, homographies, max_gap=12):
    """One ball position per frame (pitch metres) or None, chosen by confidence + motion gating."""
    n = len(data["dets"])
    candidates = []
    for t, dets in enumerate(data["dets"]):
        ball = dets["cls"] == BALL
        items = []
        if ball.any() and homographies[t] is not None:
            boxes = dets["xyxy"][ball]
            centres = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)
            pitch = apply_homography(centres, homographies[t])
            for xy, image_xy, conf in zip(pitch, centres, dets["conf"][ball]):
                # strictly inside the lines: the far-side ad boards produce many round false positives
                if np.isfinite(xy).all() and players.on_pitch_mask(xy[None], -0.3)[0]:
                    items.append((xy, image_xy, float(conf)))
        candidates.append(items)

    chosen = [None] * n
    seeds = sorted(((c[2], t, i) for t, items in enumerate(candidates) for i, c in enumerate(items)), reverse=True)
    if not seeds or seeds[0][0] < 0.3:
        return chosen
    _, seed_t, seed_i = seeds[0]
    chosen[seed_t] = candidates[seed_t][seed_i][0]

    for direction in (1, -1):
        position, last = chosen[seed_t], seed_t
        t = seed_t + direction
        while 0 <= t < n:
            gap = abs(t - last)
            radius = min(2.5 + 1.4 * gap, 20.0)  # a hard shot travels ~1.2 m per frame at 25 fps
            min_conf = 0.06 if gap <= 3 else 0.15  # weak detections only right next to the last position
            near = [(c[2], c[0]) for c in candidates[t]
                    if c[2] >= min_conf and np.linalg.norm(c[0] - position) <= radius]
            if gap > max_gap:  # lost: re-acquire only from a confident detection anywhere
                near = [(c[2], c[0]) for c in candidates[t] if c[2] >= 0.3]
            if near:
                position = max(near, key=lambda item: item[0])[1]
                chosen[t], last = position, t
            t += direction

    # interpolate short gaps
    known = [t for t in range(n) if chosen[t] is not None]
    for a, b in zip(known, known[1:]):
        if 1 < b - a <= max_gap:
            for t in range(a + 1, b):
                w = (t - a) / (b - a)
                chosen[t] = (1 - w) * chosen[a] + w * chosen[b]
    return chosen


# --------------------------------------------------------------------------- drawing

def draw_pitch_lines(frame, homography, color=(255, 255, 255), alpha=0.55, thickness=3):
    if homography is None:
        return frame
    layer = frame.copy()
    height, width = frame.shape[:2]
    inverse = np.linalg.inv(homography)
    for line in PITCH_POLYLINES:
        image = apply_homography(line, inverse)
        valid = np.isfinite(image).all(axis=1) & (np.abs(image) < 4 * max(height, width)).all(axis=1)
        breaks = np.flatnonzero(np.diff(valid.astype(np.int8)) != 0) + 1
        for run, ok in zip(np.split(image, breaks), np.split(valid, breaks)):
            if ok[0] and len(run) > 1:
                cv2.polylines(layer, [np.round(run).astype(np.int32)], False, color, thickness, cv2.LINE_AA)
    return cv2.addWeighted(layer, alpha, frame, 1 - alpha, 0)


def draw_players(frame, homography, entries):
    if homography is None:
        return frame
    out = frame.copy()
    inverse = np.linalg.inv(homography)
    for xy, color, _ in entries:
        foot = apply_homography(np.asarray(xy)[None], inverse)[0]
        if not np.isfinite(foot).all():
            continue
        # ellipse on the grass under the player, sized by a 0.9 m radius on the pitch
        ring = np.array([[xy[0] + 0.9 * np.cos(a), xy[1] + 0.9 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 40)])
        ring_image = apply_homography(ring, inverse)
        if np.isfinite(ring_image).all():
            cv2.polylines(out, [np.round(ring_image).astype(np.int32)], True, color, 3, cv2.LINE_AA)
    return out


def draw_ball_marker(frame, homography, xy):
    if homography is None or xy is None:
        return frame
    point = apply_homography(np.asarray(xy)[None], np.linalg.inv(homography))[0]
    if not np.isfinite(point).all():
        return frame
    out = frame.copy()
    x, y = int(point[0]), int(point[1]) - 34
    triangle = np.array([[x - 11, y - 16], [x + 11, y - 16], [x, y]], np.int32)
    cv2.fillPoly(out, [triangle], (0, 230, 255), cv2.LINE_AA)
    cv2.polylines(out, [triangle], True, (0, 0, 0), 2, cv2.LINE_AA)
    return out


def draw_minimap(template, ppm, entries, ball_history):
    image = template.copy()
    trail = [p for p in ball_history if p is not None]
    if len(trail) > 1:
        pts = minimap.pitch_to_pixels(np.array(trail), ppm).round().astype(np.int32)
        cv2.polylines(image, [pts], False, (230, 230, 230), max(1, round(ppm * 0.25)), cv2.LINE_AA)
    radius = max(3, round(0.9 * ppm))
    for xy, color, _ in entries:
        u, v = minimap.pitch_to_pixels(np.asarray(xy)[None], ppm)[0]
        cv2.circle(image, (round(u), round(v)), radius, color, -1, cv2.LINE_AA)
        cv2.circle(image, (round(u), round(v)), radius, (20, 20, 20), max(1, round(ppm * 0.15)), cv2.LINE_AA)
    if ball_history and ball_history[-1] is not None:
        u, v = minimap.pitch_to_pixels(np.asarray(ball_history[-1])[None], ppm)[0]
        r = max(2, round(0.6 * ppm))
        cv2.circle(image, (round(u), round(v)), r, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(image, (round(u), round(v)), r, (0, 0, 0), max(1, round(ppm * 0.2)), cv2.LINE_AA)
    return image


def compose(frame, mini, args):
    height, width = frame.shape[:2]
    top = frame[round(args.crop_top * height):round(args.crop_bottom * height)]
    top = cv2.resize(top, (args.width, round(top.shape[0] * args.width / width) // 2 * 2), interpolation=cv2.INTER_AREA)
    map_w = round(args.width * args.map_scale) // 2 * 2
    map_h = round(mini.shape[0] * map_w / mini.shape[1]) // 2 * 2
    mini = cv2.resize(mini, (map_w, map_h), interpolation=cv2.INTER_AREA)
    pad = 8
    bottom = np.full((map_h + 2 * pad, args.width, 3), 17, np.uint8)
    x0 = (args.width - map_w) // 2
    bottom[pad:pad + map_h, x0:x0 + map_w] = mini
    return np.vstack([top, bottom])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--yolo", default="checkpoints/yolo11m.pt")
    parser.add_argument("--imgsz", type=int, default=1920)
    parser.add_argument("--person-conf", type=float, default=0.35)
    parser.add_argument("--person-imgsz", type=int, default=1280)
    parser.add_argument("--pitch-margin", type=float, default=0.0,
                        help="metres outside the touchlines still drawn (coaches stand at ~1-3 m)")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--window", type=int, default=12, help="homography smoothing window, +- frames")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--cache", help="pickle of pass 1 (reused if it exists)")
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--map-scale", type=float, default=0.5, help="mini-map width as a share of the video width")
    parser.add_argument("--crop-top", type=float, default=0.04)
    parser.add_argument("--crop-bottom", type=float, default=0.92)
    args = parser.parse_args()

    cache = Path(args.cache) if args.cache else None
    if cache is not None and cache.exists():
        data = pickle.loads(cache.read_bytes())
    else:
        data = first_pass(args)
        if cache is not None:
            cache.write_bytes(pickle.dumps(data))

    homographies = smooth_homographies(data["h_meas"], data["motion"], data["shape"], args.window)

    team_model = None
    features = [f for f in data["features"][:60] if len(f)]
    if features:
        try:
            team_model = teams.TeamClassifier().fit(np.vstack(features))
        except Exception as error:  # noqa: BLE001
            print(f"teams disabled: {error}", file=sys.stderr)
    per_frame = player_tracks(data, homographies, team_model, args)
    ball = ball_track(data, homographies)
    print(f"ball on {sum(b is not None for b in ball)}/{len(ball)} frames", file=sys.stderr)

    ppm = 10.0
    template = minimap.draw_pitch_template(ppm)
    capture = cv2.VideoCapture(args.input)
    writer = None
    trail_len = round(data["fps"] * 1.2)
    for t in range(len(data["h_meas"])):
        ok, frame = capture.read()
        if not ok:
            break
        shown = draw_pitch_lines(frame, homographies[t])
        shown = draw_players(shown, homographies[t], per_frame[t])
        shown = draw_ball_marker(shown, homographies[t], ball[t])
        mini = draw_minimap(template, ppm, per_frame[t], ball[max(0, t - trail_len):t + 1])
        out = compose(shown, mini, args)
        if writer is None:
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), data["fps"], (out.shape[1], out.shape[0]))
        writer.write(out)
    if writer is not None:
        writer.release()
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
