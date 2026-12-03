# Reviewed targets and eight-image U-Net sanity check

Completed 2026-12-03. The preparation recommendations have been applied to all
16,463 training pairs in a new output version. A pretrained U-Net then passed
an eight-image overfit check. This is training-set memorization, not final
segmentation evaluation or calibration evaluation. No official validation/test
predictions or scores were used.

## What changed in preparation

Historical masks and `rasterize.py` remain unchanged for reproducibility.
The new implementation is `data/rasterize_reviewed.py`, called by
`data/reprepare.py`. Revised outputs are in
[`outputs/train/reviewed_v2/`](../outputs/train/reviewed_v2/):

- Straight-line segments are clipped geometrically in floating point before
  rounding. The clipping window is the continuous annotation rectangle
  `[0,width] × [0,height]`; only final raster coordinates map the right/bottom
  boundary to the last pixel. Off-screen endpoints retain their original slope.
  Finite off-screen continuations are allowed, logged, and clipped, rather than
  rejected solely for exceeding a two-pixel tolerance.
- The 175 self-crossing circle classes identified across the 174 audited samples
  are **excluded as labels**, not fixed by an unverified ellipse fit. Other
  markings in those images remain. Sixteen additional self-crossing classes
  detected in this pass are also excluded. Routine circle-review flags remain;
  all circle-bearing images are not discarded.
- Every unsupported class name was inspected: all 24 cases are exactly
  `Line unknown`. This is an ambiguous annotation, not a 28th class and not
  background. It is excluded without guessing a pitch correspondence. Trailing
  whitespace in supported goal labels is normalized and logged.
- The 146 single-point annotations and two duplicate-endpoint annotations cannot
  define line targets. Their labels are excluded rather than drawn as false
  lines or silently labelled background.
- **Ignore ID 255** is separate from project class IDs 0–26. If any label is
  excluded and its full extent is unknown, all otherwise unassigned background
  in that image becomes 255. Supported positive labels remain supervised. This
  conservative partial-supervision policy avoids false negatives for missing
  markings. It intentionally removes background supervision from affected
  images; it does not pretend to know the missing line's exact footprint.
- Losses exclude ID 255 in both cross-entropy and Dice. All-ignore targets return
  zero loss safely and are marked unusable for supervised sampling.

| Revised preparation result | Count |
|---|---:|
| Training pairs processed | 16,463 |
| Targets with at least one supported marking | 16,455 |
| Partial-supervision images | 354 |
| Images containing only unsupported labels; ignore-only target | 8 |
| Circle-bearing images retaining review flags | 13,183 |
| Excluded labels in total | 375 |

The 375 exclusions are 175 audited crossings, 16 newly detected crossings,
146 insufficient-point labels, two duplicate-endpoint labels, 24 unsupported
labels and 12 labels with no visible segment. Counts describe labels, not
mutually exclusive sample groups. The eight ignore-only images are retained
in outputs and logs but must not be sampled as supervised examples.

[summary.json](../outputs/train/reviewed_v2/summary.json),
[sample_status.csv](../outputs/train/reviewed_v2/sample_status.csv), and
[excluded_labels.csv](../outputs/train/reviewed_v2/excluded_labels.csv) identify
all outcomes. `samples.jsonl` records every normalization, circle ordering,
segment clipping/omission, label exclusion and ignore-policy decision, alongside
source/output hashes. The unsupported-name inspection is recorded in
[unsupported_class_decisions.json](../outputs/train/reviewed_v2/unsupported_class_decisions.json).
Grey in revised coloured masks/overlays denotes ignored pixels; it is not a class.

## Review of all nine clipping cases

Each original photo was compared with the old target and revised target for
that specific class. Comparison panels and raw-coordinate decisions are in
[`clipping_review/`](../outputs/train/reviewed_v2/clipping_review/), including
[decisions.json](../outputs/train/reviewed_v2/clipping_review/decisions.json).
The panels isolate the class in magenta; ignored background is transparent in
these diagnostic panels so geometry remains visible.

| Training stem | Affected class | Applied decision after review |
|---|---|---|
| 04137 | Middle line | Retain clipped segment; calculate the actual left-edge intersection. |
| 08134 | Side line bottom | Retain segment clipped at the lower edge with its slope preserved. |
| 08527 | Goal right crossbar | Retain visible segment clipped at the upper edge; remove unsupported extension. Still excluded from ground-plane homography use. |
| 16060 | Small rect. right bottom | Retain clipped segment; remove the previous approximately 26-pixel along-edge endpoint displacement. |
| 06024 | Side line bottom | Entire raw segment just below image: omit class; retain other labels with ignored background. |
| 09355 | Big rect. left main | Entire raw segment just below image: omit class conservatively; partial supervision. |
| 10466 | Side line bottom | Entire raw segment below image: omit false border stroke; partial supervision. |
| 11663 | Middle line | Entire raw segment just beyond right edge: omit class; partial supervision. |
| 14699 | Side line bottom | Entire raw segment below image: omit rather than snap; partial supervision. |

The four retained segments follow the annotated slope and look plausible in
photo comparisons. The five omitted border cases remain uncertain because
rounding noise could describe an intended boundary stroke. No attempt was made
to invent labels for those uncertain pixels. All nine retain QA metadata.

## Hardware and pretrained baseline

The initial hardware check found Apple arm64, eight logical CPU cores, **8 GiB
unified memory**, PyTorch 2.13.0 with **MPS available**, and no CUDA device.
Torchvision and Segmentation Models PyTorch were absent. To avoid replacing the
working Torch installation, the baseline implements a small U-Net decoder
around a torchvision-compatible ResNet-18 encoder in plain PyTorch.

The encoder loads the official
[ImageNet ResNet-18 weights](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py)
with download-hash verification and **strict state-dictionary matching**. The
U-Net decoder and 27-class head start randomly initialized; the encoder is
pretrained, not the entire football segmentation network. ImageNet normalization
uses RGB means `[0.485,0.456,0.406]` and standard deviations
`[0.229,0.224,0.225]`, as documented for
[ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18).

Implementation:

- `segmentation/models.py`: ResNet-18 encoder with skip connections and a compact
  bilinear-upsample U-Net decoder, 27 output logits at input size.
- `segmentation/losses.py`: weighted CE plus foreground multiclass soft Dice;
  explicit ignore handling.
- `segmentation/overfit.py`: reproducible eight-image experiment, saved config,
  histories, checkpoint, curves and prediction overlays.
- `segmentation/predict.py`: checkpoint loading and the repository's BGR-frame
  prediction interface. It uses the same PIL RGB resize and normalization as
  training, and returns original-sized uint8 class IDs.

## Reviewed subset and experiment settings

The eight train stems are **00000, 00001, 00002, 00004, 00007, 00008, 00009,
00010**. Their revised photos, targets and overlays were inspected in
[sanity_subset_review.jpg](../outputs/train/reviewed_v2/sanity_subset_review.jpg).
The first seven also have the earlier point-indexed circle review. No excluded
labels or partial-supervision targets are included. Routine circle flags remain
recorded; visual acceptance is for this pipeline sanity check, not a claim that
SoccerNet's annotations are exact ground truth.

The selected records, hashes and review notes are saved in
[`outputs/train/sanity_subset/samples.jsonl`](../outputs/train/sanity_subset/samples.jsonl).
All eight belong to the official training source and depict a small, correlated
set from one match. This deliberate selection is appropriate for a memorization
check and unsuitable as a test of generalization or a balanced class benchmark.
Only **12 foreground classes** are present; the 27-output head is retained.

Settings: 512×288 image resolution, bilinear photo resizing, nearest-neighbour
mask resizing, batch size 2, seed 42, AdamW with learning rate 0.001 and zero
weight decay, no augmentation, weighted CE plus Dice. Class weights are computed
only from the eight training targets. Encoder weights are trainable; encoder BN
running statistics are frozen for small-batch stability. Decoder BN trains
normally. All reported measurements use `model.eval()` on those same eight
images. No validation set was used for stopping or checkpoint selection.

The predeclared success condition was foreground mIoU ≥0.90 and minimum
per-image foreground mIoU ≥0.80, measured on the eight training images.

## Observed result

The check **passed at optimizer step 975**, in approximately 340 seconds on MPS:

| Same-eight-image measurement | Initial | Final |
|---|---:|---:|
| Weighted CE + foreground Dice loss | 4.4245 | 0.0913 |
| Aggregate foreground mIoU | 0.0000 | 0.9063 |
| Minimum per-image foreground mIoU | 0.0000 | 0.8471 |

This is enough to confirm the loader–target–loss–model–optimizer path can learn
these targets and is not achieving an apparent result merely by predicting
background. It does not show generalization. Fits are not pixel-perfect:
`Big rect. left bottom` has class IoU 0.634 and `Side line top` 0.771, while
other classes fit substantially better. The per-class and per-image values are
recorded in `result.json`; absent classes have null IoU, not invented scores.

I inspected all eight rows of the final photo/target/prediction sheet. Predictions
follow the target rectangles, goal frames and arcs, including targets crossing
occluding players. Remaining thin-line width/alignment differences are visible,
particularly in 00008/00009. The curve has a transient regression around step
325, followed by recovery; the full history is preserved without smoothing it away.

Open the results:

- [Loss and foreground-IoU curves](../outputs/train/unet_overfit8_v2/loss_curve.png)
- [Final prediction comparisons](../outputs/train/unet_overfit8_v2/final_contact_sheet.jpg)
- [Initial predictions](../outputs/train/unet_overfit8_v2/initial_contact_sheet.jpg)
- [Exact metrics](../outputs/train/unet_overfit8_v2/result.json)
- [Run configuration and subset hashes](../outputs/train/unet_overfit8_v2/config.json)
- [Best checkpoint](../outputs/train/unet_overfit8_v2/best.pt)

## Verification, preservation and rerunning

All 16,463 sources remain unchanged. The revised preparation verified **88,743
source/output hashes**, including the validation sources; there are still zero
exact train/validation image duplicates. All 175 audited bad class IDs are absent
from their revised targets. Ignore-only and partial-label targets are identifiable
and original output versions remain available. See
[verification.json](../outputs/train/reviewed_v2/verification.json).

The checkpoint was reloaded through the inference interface; predictions for
all eight resized input images exactly match the saved prediction-ID masks.
Checkpoint and executed code hashes were checked. See
[inference_verification.json](../outputs/train/unet_overfit8_v2/inference_verification.json).
Targeted tests cover proper clipping, excluded-class/ignore behaviour, all-ignore
loss, ignored-pixel gradients, output shape, and earlier data/audit checks.

Reproduce into fresh directories from `pitch-bev/` using the existing Python
3.13 environment. `requirements-sanity.txt` records the versions used.

```bash
PYTHONPATH=src python3 -m pitchbev.data.reprepare \
  --batch outputs/train/all --audit outputs/train/pretraining_audit \
  --out outputs/train/reviewed_v2_rerun
PYTHONPATH=src python3 -m pitchbev.segmentation.overfit \
  --data outputs/train/sanity_subset --out outputs/train/unet_overfit8_rerun \
  --max-steps 1200
python3 -m pytest tests/test_reviewed_targets.py tests/test_audit_pretraining.py \
  tests/test_prepare_batch.py tests/test_rasterize.py tests/test_prepare_split.py \
  tests/test_classes.py -q
```

The saved subset pins the inspected V2 masks using absolute paths and hashes;
regenerating all masks does not silently change the subset. The eight stem choices
are explicit in the sanity runner. A missing pretrained weight file is downloaded
from the official PyTorch host, never silently replaced by random weights. If
needed on this macOS Python installation, point `SSL_CERT_FILE` at certifi's CA
bundle; TLS verification stays enabled. The successful run used cached verified
weights.

An initial sanity attempt stopped at its first backward pass because MPS rejected
non-contiguous tensor strides. The successful `_v2` experiment explicitly uses
contiguous inputs/one-hot tensors and is the run reported here. That failed
attempt remains in `outputs/train/unet_overfit8/`, with no claim of success.
A preparation summary-only defaultdict counting error was also corrected; its
executed script is archived as `reprepare.executed.py`, and per-class decisions
and masks were unaffected.

Official validation remains separate and unevaluated. No full-dataset model
training, final evaluation, homography scoring or GitHub push was performed.
