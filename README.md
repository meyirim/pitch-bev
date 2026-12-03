# Football Pitch Line Segmentation for Bird's-Eye View Reconstruction

POVa project, topic *Semantic image segmentation* (supervisor: Ing. Michal Hradiš, Ph.D.), FIT BUT.

A semantic segmentation model labels every pixel of a football broadcast frame with one of the
26 SoccerNet pitch-marking classes. From the masks we estimate the image-to-pitch homography,
warp the frame into a bird's-eye view, and place players from a pre-trained detector on a 2D
pitch template (tactical mini-map).

## Team and roles

| Member | Role | Code |
|---|---|---|
| Kenzhe Altynbek | data pipeline, mask rasterization, segmentation models | `src/pitchbev/data/`, `src/pitchbev/segmentation/` |
| Anuar Batyrbekov | line/ellipse fitting, correspondences, RANSAC homography, warping | `src/pitchbev/geometry/` |
| Meiirim Syzdykova | evaluation, player detection, mini-map demo, poster | `src/pitchbev/evaluation/`, `src/pitchbev/demo/` |

Shared files (`classes.py`, `pitch_model.py`, configs, README) are changed only after agreeing in the team chat.

## Interfaces between parts

These contracts let everyone work in parallel. Ground-truth masks from `rasterize.py` have
the same format as the model output, so geometry and evaluation can be developed before the
model is trained.

| From → To | Function | Returns |
|---|---|---|
| data → everyone | `rasterize_annotation(annotation, height, width, line_width)` | `np.ndarray` H×W `uint8`, values = class ids from `classes.py` (0 = background) |
| segmentation → geometry | `predict(model, image)` | same mask format as above |
| geometry → evaluation/demo | `estimate_homography(mask)` | 3×3 `np.ndarray` mapping image pixels → pitch metres, or `None` |

Pitch coordinates: metres, origin at the centre spot, x along the pitch length (105 m),
y along the width (68 m). See `src/pitchbev/pitch_model.py`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
pip install -e .
```

## Teammate guides

- [Dataset preparation and annotation limitations](docs/dataset_preparation.md):
  previews, audited V2 masks, ignore ID 255, exclusions and retained evidence.
- [Training and prediction](docs/training_and_prediction.md): reproduce the
  baseline, load shared `best.pt`, and save a new image's class-ID mask.
- [Baseline results and Google Drive artifacts](docs/model_and_results.md):
  ResNet-18 U-Net, 27 outputs, 1,000/200 images, 15 total epochs; best epoch 13,
  validation foreground mIoU **0.3151**. Calibration quality is not evaluated.

Download and extract official SoccerNet calibration archives separately into
`../data/train` and `../data/valid`. There is no repository download module.
Large files (`data/`, `checkpoints/`, `outputs/`) stay outside Git. The three guides include audit findings, exclusion decisions and reproduction
instructions; superseded narratives remain available in Git history.

## Repository layout

```
configs/            training and evaluation configs
src/pitchbev/       library code (one sub-package per role)
scripts/            entry points: train_seg.py, eval.py, run_demo.py
notebooks/          exploration and visualisation
tests/              small unit tests
docs/proposal/      project proposal (LaTeX)
docs/report/        final report (LaTeX)
docs/poster/        A3 poster
```

## Git workflow

1. Never commit directly to `main`. Create a branch per task: `kenzhe/rasterize`, `anuar/homography`, `meiirim/seg-metrics`.
2. Commit small, working steps with clear messages, e.g. `Add polyline rasterization`.
3. Push the branch and open a Pull Request into `main`; another team member reviews and merges it.
4. Before starting new work: `git checkout main` and `git pull`.

## References

- SoccerNet Camera Calibration devkit and baseline: https://github.com/SoccerNet/sn-calibration
- SoccerNet 2023 Challenges Results, arXiv:2309.06006
- Segmentation Models PyTorch: https://github.com/qubvel/segmentation_models.pytorch
- Ultralytics YOLO: https://github.com/ultralytics/ultralytics
