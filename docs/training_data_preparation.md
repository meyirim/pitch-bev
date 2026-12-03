# Preparing the official training split

The full training batch is now complete. See the [full-run summary](full_training_preparation.md)
for generated outputs, rejected samples and retained QA flags. No model has
been trained. Use `pitchbev.data.prepare_batch` for fault-tolerant full-split
processing; the older `prepare_split` preview entry point stops at the first
invalid annotation.

Update, 2026-12-03: training data is now located at `Project/data/train` and
validation at `Project/data/valid`. The first ten training previews have been
prepared and inspected; see [the completed run](training_preview_review.md).
The prior availability notes and paths below describe the earlier setup.
For current runs use `--source ../data/train --validation-source ../data/valid`.
No full-split run or model training has been performed. The current rasterizer
also logs and flags small boundary excursions; its policy is documented in
the completed run. The older strict [0,1] validation policy has been superseded.

The same rasterizer is ready for an extracted official `train` directory.
No training data has been prepared and no model has been trained. At this
inspection, neither `train` nor `train.zip` existed in the project directory
or `~/Downloads`. Training images must come from the official training archive;
do not rename or copy validation images to make a training folder.

Keep the extraction layout separate:

```text
Project/
  valid/                 existing official validation source; leave unchanged
  train/                 official training archive contents, when available
  pitch-bev/
    outputs/
      valid/reviewed_10/  reviewed validation previews
      train/preview_10/   future training inspection
      train/all/          future full training preparation
```

Install the small environment described in [data_preview.md](data_preview.md).
After separately downloading and extracting the official training archive to
`Project/train/`, first inspect ten training pairs:

```bash
PYTHONPATH=src python -m pitchbev.data.prepare_split \
  --split train --source ../train --validation-source ../valid \
  --out outputs/train/preview_10 --count 10 --line-width 4
PYTHONPATH=src python -m pitchbev.data.review_circles \
  --preview outputs/train/preview_10 --out outputs/train/circle_review_10
```

These commands have **not** been run on real training data because it is not
present. The split wrapper has been tested with synthetic train/valid folders.
It fails with a clear message if training data is absent. Folder naming cannot
certify archive provenance; keep the original archive's origin/checksum when
you obtain it.

Once the training preview has been reviewed, the prepared full-split command is:

```bash
PYTHONPATH=src python -m pitchbev.data.prepare_split \
  --split train --source ../train --validation-source ../valid \
  --out outputs/train/all --all --line-width 4
```

The workflow preflights annotation validity, then loads and writes one image
and mask at a time; it does not retain every photograph or allocate a giant
contact sheet. Each frame gets its class-ID mask, coloured mask, and overlay.
The contact sheet contains only the first ten frames, explicitly listed in the
manifest. All samples, hashes, class counts, circle boundary breaks, and QA
flags remain recorded in the full manifest. The same 4-pixel width, class IDs,
intersection priority, vertex coverage, and conservative border splitting apply.

The split wrapper requires an input directory named `train` and an output path
with a `train` component. It requires the separate `valid` source, rejects nested
or identical source directories, and checks **all training JPGs** against all
validation JPGs by SHA-256, even during a ten-frame run. Filename overlap alone
is allowed: split archives can reuse numeric stems. An exact cross-split image
duplicate stops preparation. Hashes cannot detect re-encoded copies, near-duplicate
frames, or shared matches, so this is not a complete leakage audit.

No validation targets are copied to training. Outputs must be outside source
datasets and must use fresh directories. The manifest explicitly records the
split; future model training should load only the `train` manifest and use
`valid` solely for validation. No training loader is implemented in this step.

Every circle remains marked for review, including circles in newly processed
training samples. MST ordering is a heuristic: branched fallbacks, disconnected
arcs, near-border cases, sparse samples, and occlusion need inspection. The
same-border split avoids the demonstrated `00009` error but could omit a real
marking running along an image edge; such samples stay flagged. See the
[ten-image review](circle_review.md) for the observed failure modes. Goalposts
and crossbars remain segmentation classes and must still be excluded from
ground-plane homography correspondences.
