"""Click image <-> pitch correspondences for a fixed demo homography.

Opens the frame in a window. Left click adds a point, right click or 'u' removes
the last one, Enter / 'q' finishes. Then the terminal asks for the landmark name
of every point (or pass them with --names). Use at least 4 points, not 3 on one line,
spread over the visible part of the pitch.

    python scripts/pick_points.py --image ../data/test/00000.jpg --out outputs/demo/00000_points.json
    python scripts/pick_points.py --list          # show landmark names

For a video, save one frame first (e.g. with --frame N) and use the result with
run_demo.py --homography.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e .

from pitchbev.demo.pipeline import LANDMARKS, homography_from_correspondences

WINDOW = "pick points: left click = add, right click/u = undo, Enter/q = done"
MAX_DISPLAY_WIDTH = 1280


def read_frame(path: Path, frame_index: int) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is not None:
        return image
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, image = capture.read()
    capture.release()
    if not ok:
        raise SystemExit(f"cannot read {path} (frame {frame_index})")
    return image


def click_points(image: np.ndarray) -> list[tuple[float, float]]:
    scale = min(1.0, MAX_DISPLAY_WIDTH / image.shape[1])
    shown = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image.copy()
    points: list[tuple[float, float]] = []

    def redraw():
        canvas = shown.copy()
        for i, (u, v) in enumerate(points, 1):
            p = (round(u * scale), round(v * scale))
            cv2.circle(canvas, p, 5, (0, 0, 255), -1)
            cv2.putText(canvas, str(i), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(WINDOW, canvas)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x / scale, y / scale))
            redraw()
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()
            redraw()

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    redraw()
    while True:
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 10, ord("q")):
            break
        if key == ord("u") and points:
            points.pop()
            redraw()
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
    return points


def ask_names(count: int) -> list[str]:
    names = []
    for i in range(1, count + 1):
        while True:
            name = input(f"landmark for point {i}: ").strip()
            if name in LANDMARKS:
                names.append(name)
                break
            print("  unknown name; run with --list to see all landmarks")
    return names


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", help="image or video file")
    parser.add_argument("--frame", type=int, default=0, help="frame index when --image is a video")
    parser.add_argument("--out", help="correspondence .json to write")
    parser.add_argument("--names", help="comma-separated landmark names in click order (skips the prompts)")
    parser.add_argument("--list", action="store_true", help="print landmark names with pitch coordinates")
    args = parser.parse_args(argv)

    if args.list:
        for name, (x, y) in LANDMARKS.items():
            print(f"{name:34s} x={x:7.2f}  y={y:7.2f}")
        return 0
    if not args.image or not args.out:
        parser.error("--image and --out are required (or use --list)")
    if Path(args.out).exists():
        parser.error(f"{args.out} already exists; choose a fresh path")

    image = read_frame(Path(args.image), args.frame)
    points = click_points(image)
    if len(points) < 4:
        print(f"only {len(points)} point(s); at least 4 are needed", file=sys.stderr)
        return 1

    if args.names:
        names = [n.strip() for n in args.names.split(",")]
        unknown = [n for n in names if n not in LANDMARKS]
        if len(names) != len(points) or unknown:
            parser.error(f"--names must list {len(points)} known landmarks (unknown: {unknown})")
    else:
        names = ask_names(len(points))

    homography = homography_from_correspondences(points, [LANDMARKS[n] for n in names])
    data = {
        "source": str(args.image),
        "frame": args.frame,
        "points": [{"image": [round(u, 1), round(v, 1)], "pitch": n} for (u, v), n in zip(points, names)],
        "homography": homography.tolist(),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"saved {len(points)} correspondences to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
