# Full training preparation summary

Completed 2026-12-03. All **16,463 training image–annotation pairs were
checked** with the reviewed rasterizer. No model was trained. Training data
remains separate from validation, and no source image or annotation was edited.

| Result | Count |
|---|---:|
| Training JPG/JSON pairs checked | 16,463 |
| Masks, coloured masks and overlays successfully generated | 16,135 sets |
| Rejected annotations; no output mask produced | 328 |
| Missing image files / missing annotation files | 0 / 0 |
| Unreadable images / output-writing failures | 0 / 0 |
| Exact training–validation image duplicates | 0 |
| Samples with out-of-bounds coordinate values | 3,642 |
| Samples with uncertain circle annotations, including rejected samples | 13,183 |
| Processed samples retaining QA flags | 13,684 |
| Processed samples with no detected QA flags | 2,451 |

“Processed” means a target mask was generated and verified, not that its
annotation or geometry has been manually approved. All circles remain uncertain.
Samples without detected flags have not received an exhaustive visual review.

## Outputs and identifiable sample lists

The run is saved in [`outputs/train/all/`](../outputs/train/all/).
Unlike the ten-image preview's flat filenames, this larger run uses separate
subdirectories, keyed by the original numeric stem:

```text
outputs/train/all/
  mask_ids/00000.png       grayscale uint8 project class IDs
  mask_colors/00000.png    fixed display palette
  overlays/00000.png       colour strokes over original-resolution photograph
```

Use the CSV lists to find samples and the JSONL records for complete details:

- [summary.json](../outputs/train/all/summary.json): run totals, policies,
  split provenance, versions and execution hashes.
- [sample_status.csv](../outputs/train/all/sample_status.csv): **every sample**,
  status, general QA flag, circle flag, coordinate counts and first error.
- [failed_samples.csv](../outputs/train/all/failed_samples.csv): all 328 rejected
  annotations, their source paths and first rejection reason. No placeholder or
  partial masks were saved for them.
- [uncertain_circles.csv](../outputs/train/all/uncertain_circles.csv): one row
  per circle, including rejected samples. Includes class, ordering method,
  point count, border splits and relative mask path when available.
- [out_of_bounds.csv](../outputs/train/all/out_of_bounds.csv): every detected
  out-of-bounds coordinate, with raw class/index/axis/value, sample status and
  whether it is within the reviewed tolerance.
- [samples.jsonl](../outputs/train/all/samples.jsonl): one detailed record per
  sample, including input/output SHA-256, class pixel counts, normalized labels,
  circle point order, boundary splits and clipped endpoint values.
- [issues.jsonl](../outputs/train/all/issues.jsonl): records requiring review,
  including failures. [quality_summary.json](../outputs/train/all/quality_summary.json)
  provides further aggregates and priority sample lists.

## Rejected annotations

These are rejected under the existing class mapping and reviewed geometry
rules; they are not necessarily corrupt SoccerNet files. Rejections are
classified by the **first** rasterizer error per sample:

| First failure | Samples |
|---|---:|
| Coordinate exceeds the reviewed boundary tolerance | 169 |
| A marking has fewer than two usable points | 135 |
| Unsupported annotation class | 24 |

An annotation can have additional problems. The out-of-bounds scanner collects
all observable numeric coordinate issues before rasterization stops, rather
than reporting only the coordinate that caused failure. Source files remain
available for a later policy decision. Unsupported classes were not silently
mapped to background, and missing points were not invented. Retrying rejected
samples requires an explicit, documented policy change; no such change was made.

## Out-of-bounds coordinates

There are **5,323 coordinate values** outside [0,1], across 3,642 samples.
Of these, **208 values** exceed the allowed tolerance. These totals count
coordinate axes, not unique points. Successful samples contain **5,034 clipped
points** across **3,467 samples**; all adjustments are logged and flagged.
Another **175 rejected samples** contain out-of-bounds values. These counts
overlap the first-failure categories above.

The existing limit is unchanged: at most 2 pixels outside the boundary, capped
at 0.005 normalized. Small excursions are clipped to image bounds; larger ones
reject the sample. Nonfinite coordinates are invalid and recorded when present.

## Uncertain circles

**12,936 processed samples** and **247 rejected samples** have circle labels.
No circle flag was cleared by batch processing. Successfully generated masks
contain 14,584 circle annotations:

| Circle ordering result | Annotations |
|---|---:|
| Unbranched MST open path | 13,691 |
| Branched MST: supplied-order fallback | 575 |
| Only two distinct points: supplied-order fallback | 318 |

Prioritize the **572 samples with branched fallbacks**, **317 samples with
two-point circles**, and **824 samples with boundary splits**. These groups
overlap. There are 859 individual border breaks; two endpoints on the same
image border are not automatically joined across an off-screen arc. All other
circles also remain flagged because a simple MST path does not prove correct
topology. Provisional fallback masks are identifiable in `uncertain_circles.csv`
and must not be mistaken for validated geometric targets.

## Source preservation, validation separation and checks

Sources were `Project/data/train` and `Project/data/valid`. JPG and JSON files,
including the two dataset metadata JSON files, were hashed before and after the
run. **Both complete inventories are unchanged**; evidence is saved in
`source_inventory_before.json` and `source_inventory_after.json`.
The known metadata files were excluded from image/annotation pairing.

All 16,463 training images were checked against 3,212 validation images:
**zero exact cross-split duplicates**. Validation contains 3,211 unique byte
hashes because its own images `01463.jpg` and `01464.jpg` are identical; both
were preserved. Byte hashes do not detect re-encoded copies, near-duplicate
frames or shared matches. No validation outputs were written in this run.

Each generated mask passed dimension, uint8/class-ID and saved-PNG roundtrip
checks. All **48,405 output-file hashes** were independently rechecked after
completion. The first ten full-run masks are pixel-identical to the reviewed
training preview masks. All sample statuses reconcile to 16,463 and rejected
samples have no output files. See [verification.json](../outputs/train/all/verification.json).
**18 targeted tests passed**, covering batch continuation, missing files,
invalid JSON, out-of-bounds logging, rejected circle flags, output summaries,
and the earlier rasterization/split checks.

The rasterizer is unchanged: original-resolution 4-pixel strokes, project IDs,
higher-ID intersection priority, explicit vertex coverage and conservative
circle ordering. Lossless PNG compression level 1 speeds the batch; pixel
values match the preview. Four worker threads process independent samples.
The archived `prepare_batch.executed.py` matches the execution hash in the
summary. A subsequent reporting-only correction distinguishes validation file
count from unique hash count in the source script; generated masks are unaffected.

## Reproduce into a fresh output directory

From `Project/pitch-bev/` with the preview dependencies installed:

```bash
PYTHONPATH=src python3 -m pitchbev.data.prepare_batch \
  --source ../data/train --validation-source ../data/valid \
  --out outputs/train/all_rerun --workers 4
PYTHONPATH=src python3 -m pitchbev.data.summarize_batch \
  --out outputs/train/all_rerun
python3 -m pytest tests/test_prepare_batch.py tests/test_rasterize.py \
  tests/test_prepare_split.py tests/test_classes.py -q
```

The batch refuses existing output directories and stops on cross-split byte
duplicates. Annotation errors are recorded and skipped without stopping the
remaining samples. Nothing was pushed to GitHub. Model training remains a
separate future step.
