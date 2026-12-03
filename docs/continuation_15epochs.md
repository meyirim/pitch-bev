# Existing experiment continued to 15 total epochs

This user-authorized continuation adds epochs 6–15 to the existing five-epoch
experiment. It does not restart training or create new subsets. Original outputs
under `outputs/experiment_1000_200/run_5epochs/` and the original five-epoch report
remain unchanged. The separate output directory is
`outputs/experiment_1000_200/run_15epochs/`.

The original `last.pt` supports model, AdamW optimizer, CPU RNG and shuffled
DataLoader generator restoration. Its optimizer state is at step 2,500. Restored
tensors were checked exactly, and the model reproduced epoch-5 validation metrics
before any new optimizer step. That diagnostic evaluation's RNG consumption was
undone by restoring the saved RNG/sampler state again before continuation.

The same original 1,000 training and 200 validation IDs, manifest hash, target
files, ResNet-18 U-Net, loss/class weights, 512×288 resolution, batch size 2,
learning rate 0.0003, AdamW weight decay 0, encoder BN running-stat policy, and no
augmentation are retained. The best validation checkpoint is chosen across all
15 epochs, retaining the original best checkpoint unless a new epoch improves it.
The original eight validation overlay IDs are retained exactly.

From the repository root:

```bash
PYTHONPATH=src python3 -m pitchbev.segmentation.continue_experiment \
  --parent outputs/experiment_1000_200/run_5epochs \
  --out outputs/experiment_1000_200/run_15epochs
PYTHONPATH=src python3 -m pitchbev.segmentation.continuation_report \
  --out outputs/experiment_1000_200/run_15epochs
```

The existing outputs belong to the completed run; use a fresh sibling directory
for reproduction. `--resume` can complete an interrupted continuation in its own
output directory with matching configuration and saved state. The hard stop is
total epoch 15, with 7,500 total optimizer steps, not 15 additional epochs.

The [continuation report](../outputs/experiment_1000_200/run_15epochs/REPORT.md)
compares learning curves, per-class IoU/support, and the same eight validation
predictions against the original five-epoch best. Both best-checkpoint overlays
and final epoch-15 overlays are retained if those epochs differ. The report's
verification rechecks original artifacts, source/target hashes, optimizer step
counts, unchanged class support, and predictions reproduced from the reloaded
best checkpoint.

Targeted tests include an optimizer/sampler restoration test that compares the
next AdamW update against uninterrupted training, plus the existing ignore-label,
clipping, segmentation and class-support tests. The original five-epoch trainer
and its code hashes are preserved; continuation logic is a separate module.

No training after epoch 15, new split, hyperparameter search, architecture change,
official test evaluation or GitHub push is authorized by this continuation.
