# First ten SoccerNet validation previews

This describes the initial run. The subsequent [circle review](circle_review.md)
found and fixed a false border connection in `00009` and five point-centre pixel
holes. Use `outputs/valid/reviewed_10/` for the corrected validation previews.
The [training preparation guide](training_data_preparation.md) describes the
split-aware entry point and the prepared commands for future official train data.
The original preview directory is retained for comparison.

This workflow inspects annotations. It does not train a model, download data,
change official splits, or edit the source dataset. The local checkout was
created from `meyirim/pitch-bev`, main commit `22aa416`, on branch
`kenzhe/rasterize`. At inspection, the data package was absent and segmentation
training and homography estimation still raised `NotImplementedError`.
Shared class definitions and teammate geometry code were left unchanged.

## Run it

From the local `pitch-bev` directory on macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-preview.txt
PYTHONPATH=src python -m pitchbev.data.prepare_preview \
  --source ../valid --out outputs/valid_preview_10 --count 10 --line-width 4
```

The requested run is already saved there. For another run choose a new `--out`
directory; existing results are deliberately not overwritten. Use Python 3.11+
with these pinned dependencies (the executed run used Python 3.13.3; see the
manifest for the exact environment). No PyTorch installation is needed.

## What the files mean

- `00000_mask_ids.png` through `00009_mask_ids.png`: grayscale 8-bit class IDs,
  one ID per pixel, at the original 960×540 size. Dark-looking masks are expected:
  these store numbers 0–26, not display colours. Use these as the machine format.
- `*_mask_colors.png`: fixed colours for those same IDs; black is background.
- `*_overlay.png`: coloured annotation strokes over the photograph.
- `contact_sheet.jpg`: original / overlay / coloured mask for all ten examples.
- `legend.png` and `class_ids.json`: colours and authoritative project IDs.
- `manifest.json`: selected filenames, source/output SHA-256 hashes, dependency
  versions, implementation hashes, pixel counts, overlap counts, normalized
  labels, ordered circle points, and validation results.
- `REVIEW_REQUIRED.txt`: all samples with circles and their ordering method.

## Rasterization choices

`classes.py` is imported directly; the prototype's copied mapping is not used.
Class names have leading/trailing whitespace stripped. This was needed for
`Goal left post left ` in seven examples. Unknown names and normalization
collisions fail rather than silently dropping annotations.

Normalized coordinates become `round(x * width), round(y * height)`, with 1.0
clipped to the last pixel. Strokes have width **4 pixels** at original resolution,
matching the earlier prototype and making thin markings visible for inspection.
This is a fixed annotation tolerance, not a measured physical line width. Revisit
it before training and document any resizing policy. Lines are not antialiased:
intermediate grayscale values would become invalid class IDs.

At intersections, **the higher project class ID wins**, independently of JSON
key order. The manifest counts pixels covered by more than one class. This
arbitrary but reproducible rule loses one label at crossings because a semantic
mask can store only one class per pixel.

Circle points are deduplicated after pixel conversion. A Euclidean minimum
spanning tree connects nearby points. When that tree is a simple path, its
endpoint-to-endpoint traversal supplies the order. A branched tree falls back
to the supplied order and records that fact. Curves are drawn as open piecewise
linear paths, without ellipse fitting, smoothing, or forced closure. Never
assume a full circle is visible. All 13 circle annotations in these ten samples
formed simple paths, but **all ten samples remain review-required**: proximity
alone cannot prove correct topology, especially with disconnected visible arcs
or sparse points. This is a conservative preview heuristic, not a validated
general-purpose circle reconstruction algorithm.

Straight annotations use their supplied point order. Strokes pass through
occluding players when the annotation connects across them. Unannotated pixels
are assigned background; this does not prove that no marking exists there.
These are annotation-derived targets, not model predictions.

Goalposts and crossbars retain their segmentation classes. They are above the
ground plane: Anuar's homography pipeline must exclude the `GOAL_CLASSES`
already defined in `classes.py`.

## Checks and observed results

The folder contains 3,212 JPG/annotation pairs. `match_info.json` and
`per_match_info.json` are explicitly recognized as dataset metadata, not image
annotations. All other unmatched files cause failure. Only the first ten
lexicographically sorted stems, `00000`–`00009`, are rasterized.

All ten saved masks passed original-dimension, uint8/class-ID, and PNG roundtrip
checks. Selected source image/JSON hashes were unchanged after processing.
The contact sheet and full-size `00007` overlay were visually inspected; arcs
look plausible at preview scale. Circle QA flags intentionally remain open.
No validation example has been reassigned to training, and no model was trained.

Targeted verification (requires pytest):

```bash
python -m pytest tests/test_rasterize.py tests/test_classes.py -q
```

This covers shuffled circle ordering, ambiguous branched fallback, intersection
priority, border coordinates, invalid labels/coordinates, whitespace handling,
pairing, source preservation, output roundtrips and overwrite protection.
The run passed 11 tests. Full training/demo dependencies are outside this step.

The root ignore rule was narrowed from `data/` to `/data/`: raw root data stays
ignored, while the new `src/pitchbev/data/` Python package is visible to Git.
Generated outputs remain ignored. Nothing has been pushed or committed.
