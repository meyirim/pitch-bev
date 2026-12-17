# Evaluation: segmentation (E0, E1, E2) and calibration

Every checkpoint is scored with `scripts/eval.py seg` on the full SoccerNet
calibration `valid` and `test` splits at 512×288. Three images per split are
skipped because no supported marking is left in their target after resizing (listed in `skipped.csv`).

- **E0**: baseline, ResNet-18 U-Net trained on 1,000 images ([model and results](model_and_results.md)).
- **E1**: the same architecture trained on 16,445 images for 15 epochs, no augmentation, best epoch 15.
- **E2**: E1's exact setup (data, seed, initialisation, class weights, 15 epochs) plus
  horizontal flip with probability 0.5 and left/right class remapping. Best epoch 15.

The best epoch was chosen on `valid` only; `test` was scored once per checkpoint.

| Metric | E0 valid | E1 valid | E2 valid | E0 test | E1 test | E2 test |
|---|---:|---:|---:|---:|---:|---:|
| Images evaluated | 3,209 | 3,209 | 3,209 | 3,138 | 3,138 | 3,138 |
| Foreground mIoU | 0.3203 | 0.3966 | **0.3986** | 0.3237 | 0.3941 | **0.3980** |
| Foreground mIoU, 2 px tolerance | 0.5453 | 0.6866 | **0.6952** | 0.5485 | 0.6709 | **0.6853** |
| Line IoU, class-agnostic | 0.4477 | 0.4905 | **0.4971** | 0.4498 | 0.4954 | **0.5011** |
| Wrong class on found line pixels | 22.6% | **13.2%** | 13.9% | 22.0% | **13.9%** | 14.1% |
| Left/right swaps on found line pixels | 7.4% | 7.4% | 8.1% | 7.9% | 8.1% | 8.3% |

"Found line pixels" are pixels that are a marking in both the target and the
prediction. The swap rate is the share of those pixels given the mirrored class
(for example `Big rect. left main` instead of `Big rect. right main`).

## E0 → E1: more data

- E1 is better on every summary metric. The gain holds on `test`, so it is not an
  artefact of picking the best epoch on `valid`.
- On `test`, IoU improved for 24 of 26 classes. The largest gains are on
  `Middle line` (+16.3 pp), `Small rect. right main` (+14.8), `Circle central` (+14.5)
  and `Side line top` (+11.9). `Goal left post left` (−2.9) and
  `Goal left crossbar` (−0.4) got slightly worse.
- Most of the gain comes from fewer wrong-class pixels; finding the lines at all
  (class-agnostic line IoU) improved less (+0.04–0.05).
- Left/right confusion did not improve: mirror swaps stay at about 7–8% of found line
  pixels and are more than half of all class errors.

## E1 → E2: horizontal flip

- E2 finds lines slightly better (mIoU +0.004 on both splits, line IoU +0.006,
  2 px tolerant mIoU +0.009–0.014), but this is one run each, so differences of this
  size are within what a different seed could give.
- It did not reduce left/right swaps; they rose a little (8.1% → 8.3% on `test`).
  Per class on `test`, 14 of 26 improved; the largest changes are
  `Big rect. right bottom` (+5.7 pp), `Big rect. left top` (+4.7) and
  `Big rect. left bottom` (−6.2).

### How the swaps happen (`scripts/swap_analysis.py`, `test`)

Per frame, take the line pixels whose class has a mirror and that are predicted as
either the right class or its mirror, and measure the share given the mirror:
clean < 10%, mixed 10–90%, flipped ≥ 90%.

| Frames on `test` | E1 | E2 |
|---|---:|---:|
| Clean | 2,314 | 2,211 |
| Mixed: some lines on the wrong side | 473 | 657 |
| Flipped: whole frame read as the other half | 127 | **45** |
| No sided lines | 224 | 225 |
| Swapped pixels in flipped frames | 41% | **6%** |
| Swapped pixels in mixed frames | 55% | 91% |

The flip changed the kind of error rather than its amount. E2 almost stopped
reading whole frames as the other half of the pitch (127 → 45 frames), but more
frames now mix sides within one image (473 → 657).

A one-side-per-frame vote (relabel the side with fewer predicted pixels to its
mirror) does not help: on E1 it fixes 562 frames but breaks 342, and the
pixel totals cancel out (mIoU 0.3941 → 0.3911; E2 0.3980 → 0.3936). The side
with more pixels is wrong too often. Only 133 test targets really contain both halves.

**Implication for homography.** Mixed frames are the easier case for geometry: in half of
them at most about 35–39% of sided pixels are mirrored, and such a minority can be
rejected as RANSAC outliers. Flipped frames
are not: every correspondence moves to the other half and the fit looks
consistent, giving a mirrored bird's-eye view. E2 has about three times fewer of
those, which matters more for calibration than the pixel swap rate suggests. Trying
both the predicted and the mirrored labelling and keeping the homography with
more inliers could handle what remains. This is not measured until
`geometry/` is implemented.

## Calibration on `test`

`scripts/eval.py calib` runs `geometry.estimate_homography` on each mask and
`geometry.to_camera` on the result, then scores with the SoccerNet camera protocol
(`evaluation/calib_eval.py`, re-implemented from `sn-calibration/src/evaluate_camera.py`):
accuracy@5 px at 960×540 (a class counts only if all its annotated points are within
5 px of the projected element), left/right mirror accepted, completeness = share of
frames with a camera, score = accuracy × completeness. "gt" runs the same geometry on
the rasterised annotation, which shows what perfect segmentation would give.

Scores with the current `geometry/` (camera fitted to the homography on an image
grid, PR #10). Segmentation mIoU is the `test` foreground mIoU from the table above.

| Mask | Segmentation mIoU | Official (camera) | Homography, ground lines only |
|---|---:|---:|---:|
| E0 | 0.324 | 0.540 × 0.677 = **0.366** | 0.602 × 0.740 = **0.445** |
| E1 | 0.394 | 0.573 × 0.738 = **0.423** | 0.673 × 0.777 = **0.522** |
| E2 | 0.398 | 0.578 × 0.737 = **0.426** | 0.675 × 0.772 = **0.521** |
| gt | (annotation) | 0.536 × 0.758 = **0.406** | 0.690 × 0.764 = **0.527** |

For reference, the proposal's numbers from the SoccerNet 2023 leaderboard (challenge
set, so not directly comparable with our `test` split): official DeepLabv3 baseline
0.135 × 0.615 = 0.08, winning solution 0.732 × 0.756 = 0.55.

"Homography" uses the same protocol but projects the ground elements with the
homography itself and drops the goal classes from the annotation, so it measures the
homography without the camera decomposition.

- **Better segmentation gives better calibration, up to a point.** E0 → E1 (+0.07 mIoU)
  raises the score from 0.366 to 0.423, mostly through completeness (more frames get a
  homography) and homography accuracy. From E1 on, the homography is within 0.02
  accuracy of what the annotation masks give, so segmentation is no longer the bottleneck.
- **E1 and E2 are equal after geometry** (homography accuracy: E2 better on 598
  frames, worse on 607): `estimate_homography` already tries the mirrored labelling,
  so E2's fewer whole-frame flips do not show up.
- **About a quarter of the frames get no homography**, even from annotation masks
  (close-ups with too few lines). This caps completeness at about 0.77.
- **Camera decomposition.** The first `to_camera` took the focal length from H&Z
  Alg. 8.2 and fell back to a fixed principal point when it was rejected (about two
  thirds of the frames); those cameras did not reproduce the homography and the E2
  score was 0.190. Fitting the camera to the homography on an image grid
  (`cv2.calibrateCamera`, PR #10) raised it to 0.426. The camera still scores below
  the homography (0.578 vs 0.675 accuracy). The two are not scored on the same classes:
  the camera is also judged on the goal posts and crossbars, which the homography cannot
  project; we have not separated this from the fitting error.
- The annotation masks ("gt") score slightly below E1/E2 with the camera (0.536 vs
  0.57 accuracy) but not with the homography alone. We have not investigated why.
- Mirrored solutions are not an error: on 182 annotation-mask frames the mirrored
  labelling fits better even when only the direct labelling is tried (172 of 174),
  so these frames are annotated as seen from the other side; the protocol accepts both.

On the demo clip `run_demo.py --homography auto` found a homography on every sampled
frame, and the projected pitch lines lie on the painted lines.

## Reproduce

```bash
PYTHONPATH=src python scripts/eval.py seg --checkpoint checkpoints/e2_best.pt \
    --data ../data/test --out outputs/eval/e2_test --device cpu

PYTHONPATH=src python scripts/swap_analysis.py --data ../data/test \
    --checkpoint E1=checkpoints/e1_best.pt --checkpoint E2=checkpoints/e2_best.pt \
    --out outputs/eval/swap_test

PYTHONPATH=src python scripts/eval.py calib --data ../data/test --out outputs/eval/calib_test \
    --source gt --source E0=checkpoints/best.pt --source E1=checkpoints/e1_best.pt \
    --source E2=checkpoints/e2_best.pt
```

Reports (metrics, per-class and per-image CSVs, confusion heatmap, overlays) are
kept locally in `outputs/eval/{valid_full_analysis,test_full_analysis,e1_*,e2_*,swap_test,calib_test}/`.
