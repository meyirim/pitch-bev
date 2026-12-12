"""Video + tactical mini-map demo.

Each frame: segmentation mask -> homography -> YOLO players -> mini-map next to the frame.

Until geometry.estimate_homography is ready, pass a fixed homography made from
hand-picked points (scripts/pick_points.py). This is exact for one image and
fine for a short clip from a camera that does not move.

Examples:
    # one SoccerNet frame with hand-picked points
    python scripts/run_demo.py --input ../data/test/00000.jpg --homography outputs/demo/00000_points.json \
        --checkpoint checkpoints/best.pt --out outputs/demo/00000.jpg

    # a panning broadcast clip: points picked on frame 0, then followed by camera-motion tracking
    python scripts/run_demo.py --input clip.mp4 --homography outputs/demo/clip_points.json --track \
        --checkpoint checkpoints/best.pt --imgsz 1280 --show-pitch --out outputs/demo/clip.mp4

    # a video, homography estimated per frame from the predicted mask (needs Anuar's geometry)
    python scripts/run_demo.py --input match.mp4 --checkpoint checkpoints/best.pt --out outputs/demo/match.mp4
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e .

from pitchbev.demo import pipeline as dp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", "--video", dest="input", required=True,
                        help="video file, folder of images, or one image")
    parser.add_argument("--out", required=True,
                        help=".mp4/.avi video, .jpg/.png for a single frame, otherwise a folder of frames")
    parser.add_argument("--checkpoint", help="segmentation best.pt; needed for --homography auto and the line overlay")
    parser.add_argument("--homography", default="auto",
                        help="'auto' (geometry.estimate_homography per frame), or a .npy / .json matrix, "
                             "or a correspondence .json from pick_points.py")
    parser.add_argument("--track", action="store_true",
                        help="with a homography file: it belongs to the first frame and follows the camera motion")
    parser.add_argument("--show-pitch", action="store_true",
                        help="draw the pitch model projected with the homography (calibration check)")
    parser.add_argument("--yolo", default="checkpoints/yolo11n.pt",
                        help="Ultralytics weights for the player detector (downloaded on first use)")
    parser.add_argument("--no-players", action="store_true", help="skip player detection")
    parser.add_argument("--no-teams", action="store_true", help="do not split players into teams by shirt colour")
    parser.add_argument("--team-frames", type=int, default=60,
                        help="the team colours are learned from players in this many first frames")
    parser.add_argument("--no-mask", action="store_true", help="do not draw the predicted lines on the frame")
    parser.add_argument("--conf", type=float, default=0.4, help="YOLO confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="YOLO inference size; 1280 finds small players in wide shots (slower)")
    parser.add_argument("--max-hold", type=int, default=10,
                        help="auto and --track: frames that may reuse the last homography after a failure")
    parser.add_argument("--stride", type=int, default=1, help="process every n-th frame")
    parser.add_argument("--max-frames", type=int, help="stop after this many processed frames")
    parser.add_argument("--out-width", type=int, default=1920, help="maximum width of the output frames (0 = keep)")
    parser.add_argument("--device", help="torch device for segmentation (default: as in predict.load_model)")
    return parser


def make_homography_source(args, parser):
    if args.homography != "auto":
        homography = dp.load_homography(args.homography)
        if args.track:
            return dp.TrackedHomography(homography, max_hold=args.max_hold)
        return dp.FixedHomography(homography)
    if args.track:
        parser.error("--track needs a homography file for the first frame")
    if not args.checkpoint:
        parser.error("--homography auto needs --checkpoint (the homography is estimated from the predicted mask)")
    from pitchbev.geometry.homography import estimate_homography

    try:  # fail early with a clear message while geometry is still a stub
        import numpy as np
        estimate_homography(np.zeros((288, 512), dtype=np.uint8))
    except NotImplementedError:
        parser.error("geometry.estimate_homography is not implemented yet; "
                     "use --homography with a file from scripts/pick_points.py")
    except Exception:  # an empty mask may legitimately fail; real frames decide
        pass
    return dp.AutoHomography(estimate_homography, args.max_hold)


def fit_team_colours(args, parser, segment, detector):
    """Learn the two shirt colours from the first --team-frames frames (separate pass, fresh homography)."""
    stride = max(1, args.team_frames // 20) * args.stride  # about 20 frames, in order for --track
    sampler = dp.DemoPipeline(segment=segment if args.homography == "auto" else None,
                              homography=make_homography_source(args, parser), detector=detector,
                              conf=args.conf, imgsz=args.imgsz, show_mask=False)
    frames = dp.iter_frames(args.input, stride, max(1, args.team_frames // stride))
    try:
        classifier = dp.fit_teams(sampler, frames)
    except ValueError as error:
        print(f"teams disabled: {error}", file=sys.stderr)
        return None
    print(f"team colours (BGR): A {classifier.colors()[0]}, B {classifier.colors()[1]}", file=sys.stderr)
    return classifier


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not Path(args.input).exists():
        parser.error(f"--input not found: {args.input}")
    if args.stride < 1:
        parser.error("--stride must be >= 1")

    homography = make_homography_source(args, parser)

    segment = None
    if args.checkpoint and (args.homography == "auto" or not args.no_mask):
        from pitchbev.segmentation.predict import load_model, predict

        model = load_model(args.checkpoint, args.device)
        segment = lambda frame: predict(model, frame)  # noqa: E731

    detector = None
    if not args.no_players:
        from pitchbev.demo.players import load_detector

        detector = load_detector(args.yolo)

    team_classifier = None
    if detector is not None and not args.no_teams:
        team_classifier = fit_team_colours(args, parser, segment, detector)

    demo = dp.DemoPipeline(segment=segment, homography=homography, detector=detector,
                           conf=args.conf, imgsz=args.imgsz, show_mask=not args.no_mask,
                           show_pitch=args.show_pitch, teams=team_classifier)
    writer = dp.FrameWriter(args.out, dp.source_fps(args.input) / args.stride)

    counts = {}
    start = time.perf_counter()
    try:
        for i, frame in enumerate(dp.iter_frames(args.input, args.stride, args.max_frames), 1):
            result = demo.process(frame)
            writer.write(dp.resize_to_width(result.image, args.out_width))
            counts[result.status] = counts.get(result.status, 0) + 1
            if i % 25 == 0:
                print(f"{i} frames, {i / (time.perf_counter() - start):.1f} fps", file=sys.stderr)
    finally:
        writer.close()

    if writer.count == 0:
        print("no frames were read from --input", file=sys.stderr)
        return 1
    statuses = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
    print(f"wrote {writer.count} frame(s) to {args.out} (homography {statuses})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
