# E1/E2 Kaggle training archive

These are the training programs behind the E1/E2 checkpoints evaluated in
[the team's evaluation](../../docs/evaluation.md). They preserve the executed
experiment code separately from the evolving `src/pitchbev/` demo and geometry.
The archived scripts are not new default trainers for the application.

- [E1 Notebook](../../notebooks/kaggle/E1.ipynb): full train, no augmentation.
- [E2 Notebook](../../notebooks/kaggle/E2.ipynb): the E1 setup plus horizontal
  reflection with probability 0.5 and semantic class remapping, **train only**.
- `runtime/e1/`: the portable disk loader, resumable trainer, initialization/RNG
  bridge, rasterization fix, integrity checker, smoke check and finalizer.
- `runtime/e2/`: the exact E2 overrides extracted from the downloaded, completed
  Kaggle Notebook. Other modules are inherited from the immutable E1 input bundle.
- `results.json`: recorded run settings, runtime, hashes and validation results.
  This is retained evidence, not a new evaluation or a claim that training was rerun.
- `provenance.json`: source hashes tying the notebooks/overlays to the saved runs.

## Required external inputs

Attach the original **Pitch BEV E1 Data** Kaggle Dataset (the extracted
`e1_kaggle.zip`, about 3 GiB). It contains `PACKAGE.json`, `CHECKSUMS.sha256`,
`manifests/e1.json`, `configs/e1_cuda.yaml`, the original code snapshot,
16,445 eligible train / 3,209 eligible valid masks and images, the 3 excluded
validation sources, and the fresh `initialization/seed42_imagenet.pt` weights.
The package is shared separately by the experiment author; it is not publicly
redistributed in Git. These notebooks cannot run from a Git clone alone.

This PR does not rebuild that bundle from raw SoccerNet archives. Source and
mask preparation remain documented in [dataset preparation](../../docs/dataset_preparation.md).
Preserve the original package and checkpoint archives outside Git. There are no
trained weights, photographs, masks or test data in this training archive.

The manifest and initial-weight hashes in `provenance.json` identify the input
bundle. The notebooks verify all file hashes, split membership, target support,
preprocessing and regenerated validation masks before training. Source artifacts
are read-only; only the code copy under `/kaggle/working` is patched.

## Run in Kaggle

1. Import **one** notebook into a new Kaggle Notebook; attach the original Dataset.
2. Select **GPU T4 x2** and the existing Torch **2.11.x** CUDA environment. Internet
   can stay off. The code uses `cuda:0`; the second GPU is not used for training.
3. The committed templates have **`RUN_TRAINING = False`**. Run checks first, or
   set it to `True` when intentionally starting the complete experiment.
4. For a full unattended run use **Save Version → Save & Run All (Commit)**.
   This starts a separate version, not a temporary interactive Draft Session.
   Do not start a second interactive trainer. A `Queued` version is not yet running.
5. After successful completion, open that version's **Output** and download
   `E1_cuda_results_and_resume.zip` or `E2_cuda_results_and_resume.zip` as a backup.
   Closing a Draft Session does not archive its working files. Runtime errors,
   quota exhaustion or time limits can still prevent a complete run.

Execute the notebook top-to-bottom. The resume cell sets `RESUME`; do not skip it.
`RESUME_FROM = None` starts from the shared fresh initialization, not E1 trained
weights. Reusing an output path is rejected. For an interrupted CUDA run, preserve
`last.pt`, `best.pt` (if present), config and history together and follow the resume
cell. Runtime/GPU topology, data and training-source hashes must match. Mac-trained
checkpoints are not accepted as CUDA resumes.

Training and verification are disk-backed. Integrity checking may take about
half an hour on Kaggle Input. Training logs appear at checkpoint intervals
(100 optimizer updates); full train/valid evaluation follows each epoch without
per-batch output. The completed runs took roughly 7.5 hours including checks and
final evaluation, but this is not a guaranteed runtime. Weights are zipped before
optional final report generation as well as after it.

The E2 smoke check runs the augmented training loader and verifies restoration
of the next optimizer update. Notebook QA checks all-class double reflection,
background/ignore preservation, CPU RNG replay, goal-post mapping, and train
photo/mask previews. CUDA execution is checked in Kaggle, not by local CPU tests.

## Settings and results

Both runs use 512×288 RGB inputs, bilinear image resize, nearest-neighbour masks,
ImageNet normalization, a ResNet-18 U-Net with 27 outputs, weighted CE + foreground
Dice (ignore 255), fixed E0 training-only loss weights, batch 2, AdamW lr 0.0003,
zero weight decay, seed 42, 15 epochs and frozen encoder BN running statistics.
There is no scheduler, AMP or other augmentation. E1/E2 share the same ordered
manifest and initial weights. E2 flips the normalized image and target together;
normalization is per-channel, so it commutes with the spatial reflection.
CPU Torch RNG is saved alongside sampler/optimizer state. The unaugmented base
train dataset is retained for evaluation; validation is never flipped.

Horizontal reflection swaps `left`/`right` in all semantic positions:
`Goal left post left → Goal right post right` and
`Goal left post right → Goal right post left`. Top/bottom, the centre circle,
middle line, background 0 and ignore 255 stay unchanged. `classes.FLIP_PAIRS`
from the input snapshot supplies the mapping; it is checked before training.

| Common full-validation metric (3,209 images) | E1 | E2 |
|---|---:|---:|
| Foreground mIoU | 0.396592 | 0.398577 |
| Foreground mIoU, 2 px tolerance | 0.686558 | 0.695248 |
| Wrong class on found line pixels | 13.25% | 13.94% |
| Mirror-pair swaps on found line pixels | 7.43% | 8.11% |
| Best epoch selected on valid | 15 | 15 |

“Found line pixels” means both target and prediction are a marking. Mirror-pair
swap rate is `wrong_class_rate_on_found_lines * left_right_swap_share_of_wrong_class`,
not the latter fraction alone. E2's small overlap improvement does not show a
reduction in left/right swaps. Each configuration has one run; no statistical
significance is claimed. Neither training run used test. Team-owned test and
calibration comparisons remain in `docs/evaluation.md`.

## Inspect the archived source outside Kaggle

The notebooks are self-contained adapters for the original bundle. To create a
readable runtime tree using the same archived source overlays, without training:

```bash
python experiments/kaggle/stage_runtime.py --package /path/to/e1_kaggle \
  --experiment E2 --out outputs/e2_runtime --results outputs/E2_reproduction
```

This checks package code/inventory and the pinned manifest identity, copies code
only, applies E1 then E2 overlays, and writes `experiment.yaml`. It refuses to
replace existing runtime or result directories. For an **intentional** full run
in the supported GPU environment, use absolute paths:

```bash
export E1_PACKAGE_ROOT=/absolute/path/to/e1_kaggle
cd /absolute/path/to/outputs/e2_runtime
PYTHONPATH=src python -m pitchbev.segmentation.experiment_train --config experiment.yaml
```

The original package supplies unchanged dependency modules; `runtime/` by itself
is not an installable Python package. Avoid combining arbitrary current-main
files with pinned training sources, because resume checks intentionally reject
changed implementations. The copied scripts generate large outputs outside Git.

## Notebook provenance

The repository notebooks clear saved outputs, execution counts, private Dataset
IDs and transient Kaggle execution metadata. Full training is off by default and
introductory text explains the batch workflow. The executable experiment logic
and embedded E2 source patches are retained. The downloaded executed E2 notebook's
SHA256 is recorded in `provenance.json`; it completed all 15 epochs without an
exception. The historical E1 template is supplied alongside it. The archived
source hashes that are present in each run's `implementation_sha256` match the
retained overlays. No GitHub inference/deployment behavior is changed.
