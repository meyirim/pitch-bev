# Baseline training and prediction

Use the existing environment; the cleanup requires no new dependencies.
`requirements-preview.txt` covers preparation and `requirements-sanity.txt`
records the successful Torch environment. `requirements.txt` includes the
broader team's demo dependencies. Commands below run from the repository root.
See [dataset preparation](dataset_preparation.md) before generating new targets.

## Train the baseline

The baseline is a plain-PyTorch ResNet-18 encoder with a U-Net decoder and
27 output logits. Keep `models.py` and `classes.py` compatible with shared
weights. Fresh training uses the official ImageNet encoder weights (cached or
downloaded); inference passes `encoder_weights=None` and makes no download.

The reproducible protocol is deliberately two stages: five initial epochs,
then continuation through **15 total epochs**, restoring optimizer, sampler and
CPU RNG state. Each stage requires a fresh directory; `--resume` resumes only
its own matching interrupted run. These commands start training; run them only
when training is intended.

```bash
PYTHONPATH=src python -m pitchbev.segmentation.train \
  --subsets outputs/experiment_1000_200/subsets/manifest.json \
  --out outputs/experiment_1000_200/run_5epochs_rerun
PYTHONPATH=src python -m pitchbev.segmentation.continue_experiment \
  --parent outputs/experiment_1000_200/run_5epochs_rerun \
  --out outputs/experiment_1000_200/run_15epochs_rerun
```

If you regenerated preparation, substitute its new subset manifest explicitly.
The alternative YAML launcher is
`PYTHONPATH=src python scripts/train_seg.py --config configs/train.yaml`;
it runs the same five-epoch stage with a flat config. The previous nested
ResNet-34/30-epoch config did not match the implemented trainer.

Settings: 512×288 RGB inputs, bilinear image resize, nearest-neighbour targets,
ImageNet mean/std, batch 2, AdamW lr 0.0003 and zero weight decay, seed 42, no
augmentation. Encoder batch-normalization running statistics are frozen;
affine parameters and decoder train normally. Training-only class weights feed
weighted cross entropy plus foreground soft Dice with ignore ID 255. Best
checkpoint selection maximizes validation foreground mIoU; earliest epoch wins ties.
The primary mean includes foreground classes with ground-truth support; an
additional union-present mean exposes false positives in absent classes.

`train.py`, `models.py`, `losses.py`, `experiment_metrics.py`, and the continuation
runner remain byte-for-byte unchanged in this cleanup so the saved strict
implementation checks remain meaningful. Historical runs pin source hashes and
Torch version/hardware; resume refuses mismatches rather than silently relaxing
reproducibility. The original implementation is also preserved in Git history.
`experiment_report --root <experiment-directory>` and
`continuation_report --out <15-epoch-run>` retain the historical reporting tools.
They write reports/artifacts; use copies or fresh reproduced runs to avoid
modifying completed outputs. `overfit` retains the separate eight-image sanity
check, not a generalization benchmark. Its subset is pinned separately.

## Load shared best.pt and predict

Download **best.pt (epoch 13)** manually from the existing
[Google Drive folder](https://drive.google.com/drive/folders/1s0Oue4dAMjbXwpGh06JIaFEuXx6NtnFL?usp=sharing)
and place your local copy at `checkpoints/best.pt` (ignored by Git). Do not use
the five-epoch or eight-image sanity checkpoint by mistake. The existing local
baseline is `outputs/experiment_1000_200/run_15epochs/best.pt`.

```bash
PYTHONPATH=src python -m pitchbev.segmentation.predict \
  --checkpoint checkpoints/best.pt --image /path/to/new_image.jpg \
  --out /tmp/pitchbev_new_image_ids.png --device cpu
```

The output must be a fresh PNG path. It is an original-image-sized, grayscale
uint8 class-ID mask with IDs 0–26; it will look dark in a photo viewer. It is not
a colour overlay, probability map or calibrated bird's-eye view. No ID 255 is
predicted. The command refuses to overwrite an existing file.

For integration with OpenCV callers, preserve the **BGR** array contract:

```python
from pitchbev.segmentation.predict import load_model, predict

model = load_model("checkpoints/best.pt", device="cpu")
mask = predict(model, bgr_frame)  # H×W uint8, same size as bgr_frame
```

Without an explicit device, loading uses MPS if available, otherwise CPU. An
explicit CUDA device is supported. Input preprocessing and logit resizing are
unchanged: logits are resized to the source dimensions before argmax. Training
and saved validation panels measure at 512×288, so those saved ID masks are not
a direct comparison to original-size inference on an unresized photo.

## Reproduction details and diagnostics

The fixed subsets contain exactly 1,000 unique train image contents and 200
unique validation image contents, qualified by split. All 26 foreground classes
have target support in both fixed subsets. The best-validation panels use the
first eight manifest entries, chosen before fitting. Optimization-time training
loss is recorded separately from train/validation evaluation in `model.eval()`.

Continuation starts from epoch-5 `last.pt`, not `best.pt`: it restores model,
AdamW state (step 2,500), shuffled-loader generator and CPU RNG. The diagnostic
validation evaluation reproduces epoch-5 metrics before any new optimizer step;
RNG/sampler state is restored again afterward because evaluation consumes RNG.
The same manifest hash, targets, weights, settings and eight overlay IDs remain
fixed. Best selection spans all 15 epochs, retaining the old best unless an
epoch improves it. The hard stop is 7,500 total optimizer steps at epoch 15.
`tests/test_continuation.py` checks the next optimizer update against uninterrupted
training. Reports verify artifact/source hashes, unchanged support and reloaded
checkpoint predictions; best and final-epoch overlays are both retained.

For report generation on fresh reproduced runs (these commands write artifacts):

```bash
PYTHONPATH=src python -m pitchbev.segmentation.experiment_report \
  --root /path/to/experiment_copy
PYTHONPATH=src python -m pitchbev.segmentation.continuation_report \
  --out outputs/experiment_1000_200/run_15epochs_rerun
```

The first command targets the experiment root and its conventional
`run_5epochs` directory. Run it on a separate copy of the experiment tree to
preserve the completed original report; do not point it at existing evidence
when only reading results.

The separate overfit runner uses train stems `00000`, `00001`, `00002`, `00004`,
`00007`, `00008`, `00009`, `00010`, with no partial-supervision targets. The
saved `outputs/train/sanity_subset/samples.jsonl` pins reviewed masks using
absolute paths and hashes; regenerating masks does not update that subset.
Its learning rate is 0.001, not the baseline's 0.0003; the other resize, seed,
batch-size, loss, optimizer weight-decay and BN policies match. It contains only
12 foreground classes from a small correlated set from one match. Reproduce
only when the eight-image sanity check is intended:

```bash
PYTHONPATH=src python -m pitchbev.segmentation.overfit \
  --data outputs/train/sanity_subset --out outputs/train/unet_overfit8_rerun \
  --max-steps 1200
PYTHONPATH=src python -m pytest -q
```

The successful environment was Python 3.13 on Apple arm64, eight logical CPU
cores, 8 GiB unified memory, Torch 2.13.0 with MPS and no CUDA. The custom
encoder avoids requiring torchvision/SMP. ImageNet weights are strictly loaded
with download-hash verification; missing cached weights are never replaced by
random initialization. If this macOS installation needs a CA bundle, set
`SSL_CERT_FILE` to certifi's bundle while retaining TLS verification.
The initial `outputs/train/unet_overfit8/` attempt failed on noncontiguous MPS
strides; the successful `_v2` run uses contiguous inputs and one-hot tensors.
Both output versions remain preserved.

See [baseline results](model_and_results.md) for scores and interpretation.
The superseded `fixed_subset_experiment.md` and `continuation_15epochs.md` were
confirmed unchanged apart from navigation banners against Git commit
`3db717fe69e3fd4452c69cb849e28b474d51fa2f` before removal. Inspect originals with
`git show <commit>:docs/<filename>`; no historical resume code was removed.
