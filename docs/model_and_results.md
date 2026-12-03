# Baseline results and shared checkpoint

[Google Drive: trained model and experiment results](https://drive.google.com/drive/folders/1s0Oue4dAMjbXwpGh06JIaFEuXx6NtnFL?usp=sharing)
contains `best.pt`, `comparison_learning_curves.png`,
`comparison_validation_overlays.jpg`, and `REPORT.md`.

| Item | Result |
|---|---|
| Model | ResNet-18 U-Net, 27 output classes (background + 26 markings) |
| Fixed subsets | 1,000 training / 200 validation images |
| Training | 15 total epochs (5 initial + 10 continuation) |
| Best checkpoint | Epoch 13 |
| Best validation foreground mIoU | **0.3151** |
| Calibration quality | **Not evaluated** |

This is a segmentation baseline on a fixed subset, not an official test-set
result or a demonstrated calibration solution. Annotation-derived targets have
known uncertainty; see [dataset preparation](dataset_preparation.md). Foreground
mIoU excludes background and ignored targets and averages classes with target
support. Per-class scores/support and the union-present metric remain in the
run reports. The same eight validation overlays were chosen before fitting,
not selected for prediction quality.

Local evidence remains under `outputs/experiment_1000_200/`: the frozen subset
manifest, five-epoch run, 15-epoch run, histories, per-class CSVs, source/target
hashes, resume verification and reports. The eight-image overfit success
(0.9063 training foreground mIoU) is only a pipeline sanity check and must not
be substituted for validation performance.

The best epoch-13 checkpoint and epoch-15 final predictions are distinct;
comparison panels retain both where appropriate. Open the local
[continuation report](../outputs/experiment_1000_200/run_15epochs/REPORT.md) and
[original five-epoch report](../outputs/experiment_1000_200/REPORT.md) for learning
curves, class IoU/support, artifact verification and the fixed validation overlays.

The separate eight-image training sanity check passed its predeclared
foreground mIoU ≥0.90 and minimum per-image mIoU ≥0.80 thresholds at optimizer
step 975 (about 340 seconds on MPS):

| Same-eight-image metric | Initial | Final |
|---|---:|---:|
| Weighted CE + foreground Dice | 4.4245 | 0.0913 |
| Foreground mIoU | 0.0000 | 0.9063 |
| Minimum per-image foreground mIoU | 0.0000 | 0.8471 |

This confirms the learning pipeline on those targets, not generalization.
`Big rect. left bottom` IoU was 0.634 and `Side line top` 0.771; thin-line
alignment/width differences remained, particularly in `00008`/`00009`.
The curve includes a transient regression around step 325. Absent-class IoUs
are null, not fabricated scores. All eight final comparison rows were inspected;
reloaded-checkpoint predictions matched saved IDs for all eight resized inputs.

Sanity evidence is preserved in `outputs/train/unet_overfit8_v2/`:
[metrics](../outputs/train/unet_overfit8_v2/result.json),
[configuration and subset hashes](../outputs/train/unet_overfit8_v2/config.json),
[curves](../outputs/train/unet_overfit8_v2/loss_curve.png),
[final comparisons](../outputs/train/unet_overfit8_v2/final_contact_sheet.jpg), and
[inference verification](../outputs/train/unet_overfit8_v2/inference_verification.json).
The failed original sanity attempt remains separate and is not reported as success.

Use [training and prediction](training_and_prediction.md) to load `best.pt`,
predict a class-ID mask, or reproduce training. The original detailed narratives
are preserved in Git at `3db717fe69e3fd4452c69cb849e28b474d51fa2f`; see the
[dataset provenance section](dataset_preparation.md#original-document-provenance).
Completed outputs and Google Drive files remain unchanged.
