# Mini-map demo

`scripts/run_demo.py` turns a broadcast clip into a video with the predicted pitch
lines, detected players and a tactical mini-map next to every frame.

## Demo clip

`0bfacc_0.mp4` (30 s, 1920×1080, 25 fps, wide camera in Stuttgart) is one of the
example clips of [roboflow/sports](https://github.com/roboflow/sports/tree/main/examples/soccer).
They come from the [DFL – Bundesliga Data Shootout](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout)
Kaggle competition; no licence is stated for the videos, so use them for the course
demo and poster only and do not upload them anywhere public.

Download (Google Drive id from their `setup.sh`) into `../data/demo_videos/`:

```bash
mkdir -p ../data/demo_videos
curl -L -o ../data/demo_videos/0bfacc_0.mp4 "https://drive.usercontent.google.com/download?id=12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF&export=download&confirm=t"
```

## Homography until geometry is ready

The camera pans, so one matrix is not enough. `configs/demo/0bfacc_points.json` holds the
image→pitch homography of **frame 0**; `--track` carries it to the following frames by
registering every frame to a keyframe (SIFT + RANSAC). `--show-pitch` draws the projected
pitch model, so drift is visible at once.

For another clip, pick at least 4 landmarks (not 3 on one line) on its first frame:

```bash
python scripts/pick_points.py --list
python scripts/pick_points.py --image clip.mp4 --frame 0 --out outputs/demo/clip_points.json
```

When `geometry.estimate_homography` is implemented, use `--homography auto` instead.

## Teams

Players are split into two teams by shirt colour (`src/pitchbev/demo/teams.py`):
the torso of every box (grass pixels removed) gives a median CIE Lab colour, and
k-means with two clusters is fitted once on the on-pitch players of the first
`--team-frames` frames (default 60), so the colours stay fixed for the whole clip.
A player far from both centres (referee, linesman, coach at the touchline,
goalkeeper) is drawn in their own shirt colour. Team A is the brighter shirt.
`--no-teams` switches it off.

## Render

```bash
python scripts/run_demo.py --input ../data/demo_videos/0bfacc_0.mp4 \
    --homography configs/demo/0bfacc_points.json --track \
    --checkpoint checkpoints/best.pt --imgsz 1280 --show-pitch \
    --out outputs/demo/0bfacc_demo.mp4
```

YOLO weights (`checkpoints/yolo11n.pt`) are downloaded by Ultralytics on first use.
`--imgsz 1280` is needed for the wide shot: at the default 640 many players are missed.
On a laptop CPU the clip takes about 1–2 s per frame.

## Showcase render (smoothed, with the ball)

`run_demo.py` processes one frame at a time, so the per-frame homography from
`--homography auto` jitters (median 2 px, worst frames 14 px of frame-to-frame jitter of
projected pitch points on `0bfacc_0.mp4`) and team colours can flicker. For the poster and
presentation video `scripts/render_showcase.py` makes two passes over the clip:

1. Per frame: mask → `estimate_homography` (one noisy measurement), SIFT registration to the
   previous frame (camera motion), YOLO tracking of people (ByteTrack) and YOLO detection of
   the ball (COCO `sports ball`, full resolution).
2. Offline: the measurements of the frames within ±12 are carried into frame t by the camera
   motion and fused with a per-point median (jitter median 0.2 px, worst 5.7 px on the same
   clip); player positions are smoothed along each track and each track gets one team by
   majority vote (linesmen and coaches on the touchline are dropped); the ball is one track
   chosen by confidence and motion gating, strictly inside the lines (the far-side ad boards
   give many round false positives), with short gaps interpolated.

The output puts the frame on top (pitch model drawn back, rings under players, a marker
above the ball) and a smaller mini-map with a one-second ball trail below.

```bash
PYTHONPATH=src python scripts/render_showcase.py --input ../data/demo_videos/0bfacc_0.mp4 \
    --checkpoint checkpoints/e2_best.pt --out outputs/demo/showcase.mp4 \
    --cache outputs/demo/showcase.pkl
```

`--cache` stores pass 1 so that drawing can be changed without rerunning the networks.
Defaults: `yolo11m.pt` at 1920 px for the ball, 1280 px for people, MPS device. On an M-series
laptop the 30 s clip takes about 10 minutes. On `0bfacc_0.mp4` the ball is shown on 592 of
750 frames; when it is hidden or too small it is not drawn rather than guessed.
The ball is assumed to be on the grass, so a lofted ball is drawn too far from the camera.

## Limitations

- Tracking cannot follow a cut to another camera; pick points again after a cut.
- Points of a player are the bottom-centre of the YOLO box; occluded or overlapping
  players are merged or missed. Two players in one box get a mixed colour and are
  usually labelled as "other".
- Goalkeepers are not a team of their own: they show up as "other".
- The bottom touchline is a few pixels off near the left edge (lens distortion is ignored).
