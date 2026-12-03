# Fixed 1,000-training / 200-validation experiment

This experiment is limited to five epochs of the existing pretrained
ResNet-18 U-Net. The eight-image overfit checkpoint is not used as initialization.
The model starts with fresh ImageNet encoder weights and a random decoder.

The immutable selection and corrected validation targets are stored under
`outputs/experiment_1000_200/subsets/`. Training IDs use seed 42, validation IDs
seed 43. There are exactly 1,000 unique training image contents and 200 unique
validation image contents. IDs are qualified by split because the archives reuse
numeric filenames. Exact cross-split image duplicates are checked. No augmentation
is applied. All ignore-label and circle decisions remain in the manifests.

Preparation and training commands, from the repository root:

```bash
PYTHONPATH=src python3 -m pitchbev.data.experiment_subsets \
  --train-data outputs/train/reviewed_v2 --validation ../data/valid \
  --out outputs/experiment_1000_200/subsets
PYTHONPATH=src python3 -m pitchbev.segmentation.train \
  --subsets outputs/experiment_1000_200/subsets/manifest.json \
  --out outputs/experiment_1000_200/run_5epochs
PYTHONPATH=src python3 -m pitchbev.segmentation.experiment_report \
  --root outputs/experiment_1000_200
```

These output directories already belong to this experiment; use fresh paths to
reproduce rather than overwriting evidence. The training runner enforces exactly
five epochs and the fixed 1,000/200 sizes. Its `--resume` flag permits completion
of this same saved experiment after interruption, with matching configuration.
It does not extend the five-epoch limit. The older `configs/train.yaml` template
with 30 epochs is not used by this experiment.

The [result report](../outputs/experiment_1000_200/REPORT.md) contains epoch losses,
foreground mIoU, per-class IoU and target support, plus links to the best validation
checkpoint and the fixed validation prediction sheet. Primary foreground mIoU
excludes background, all target-255 pixels, and classes without ground-truth
support. Prediction support and the union-present alternative are also recorded,
so absent-class false positives remain visible. In this selection all 26
foreground classes have target support in both splits.

Training and validation evaluation use `model.eval()` and the same fixed
ignore-aware loss. Optimization-time training loss is separately recorded.
Class weights come only from the training subset. Checkpoint selection maximizes
validation foreground mIoU; no official test data are loaded.

After reviewing the five-epoch results, any further training or expansion needs
a new user instruction. No additional runs are implied by this implementation.
