# Segmentation evaluation: E0 vs E1

Both checkpoints are scored with `scripts/eval.py seg` on the full SoccerNet
calibration `valid` and `test` splits at 512×288. Three images per split are
skipped because no supported marking is left in their target after resizing (listed in `skipped.csv`).

- **E0**: baseline, ResNet-18 U-Net trained on 1,000 images ([model and results](model_and_results.md)).
- **E1**: the same architecture trained on 16,445 images for 15 epochs, no augmentation, best epoch 15.

| Metric | E0 valid | E1 valid | E0 test | E1 test |
|---|---:|---:|---:|---:|
| Images evaluated | 3,209 | 3,209 | 3,138 | 3,138 |
| Foreground mIoU | 0.3203 | **0.3966** | 0.3237 | **0.3941** |
| Foreground mIoU, 2 px tolerance | 0.5453 | **0.6866** | 0.5485 | **0.6709** |
| Line IoU, class-agnostic | 0.4477 | **0.4905** | 0.4498 | **0.4954** |
| Wrong class on found line pixels | 22.6% | **13.2%** | 22.0% | **13.9%** |
| Left/right swaps on found line pixels | 7.4% | 7.4% | 7.9% | 8.1% |

"Found line pixels" are pixels that are a marking in both the target and the
prediction. The swap rate is the share of those pixels given the mirrored class
(for example `Big rect. left main` instead of `Big rect. right main`).

## What changed

- E1 is better on every summary metric. The gain holds on `test`, which was
  not used to choose the checkpoint, so it is not an artefact of picking the best epoch on `valid`.
- On `test`, IoU improved for 24 of 26 classes. The largest gains are on
  `Middle line` (+16.3 pp), `Small rect. right main` (+14.8), `Circle central` (+14.5)
  and `Side line top` (+11.9). `Goal left post left` (−2.9) and
  `Goal left crossbar` (−0.4) got slightly worse.
- Most of the gain comes from fewer wrong-class pixels; finding the lines at all
  (class-agnostic line IoU) improved less (+0.04–0.05).
- Left/right confusion did not improve: mirror swaps stay at about 7–8% of found line
  pixels and are now more than half of all class errors. Horizontal-flip
  augmentation with left/right class remapping is the planned next experiment.

Homography from the predicted masks is not evaluated yet: `geometry/` is still a stub.

## Reproduce

```bash
PYTHONPATH=src python scripts/eval.py seg --checkpoint checkpoints/e1_best.pt \
    --data ../data/test --out outputs/eval/e1_test --device cpu
```

Reports (metrics, per-class and per-image CSVs, confusion heatmap, overlays) are
kept locally in `outputs/eval/{valid_full_analysis,test_full_analysis,e1_valid,e1_test}/`.
