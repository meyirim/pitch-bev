# Segmentation evaluation: E0, E1, E2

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

Homography from the predicted masks is not evaluated yet: `geometry/` is still a stub.

## Reproduce

```bash
PYTHONPATH=src python scripts/eval.py seg --checkpoint checkpoints/e2_best.pt \
    --data ../data/test --out outputs/eval/e2_test --device cpu

PYTHONPATH=src python scripts/swap_analysis.py --data ../data/test \
    --checkpoint E1=checkpoints/e1_best.pt --checkpoint E2=checkpoints/e2_best.pt \
    --out outputs/eval/swap_test
```

Reports (metrics, per-class and per-image CSVs, confusion heatmap, overlays) are
kept locally in `outputs/eval/{valid_full_analysis,test_full_analysis,e1_*,e2_*,swap_test}/`.
