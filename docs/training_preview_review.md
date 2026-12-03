# First ten training examples: preparation and inspection

Completed 2026-12-03. Prepared **only train 00000–00009**; no full-split
rasterization and no model training. Training and validation outputs stay separate.

## Located data and duplicate checks

The source is `Project/data/train/`, with JPG/JSON pairs directly inside:
16,463 images and 16,463 per-image annotations, plus `match_info.json` and
`per_match_info.json` metadata. Pairing checks found no missing partners.
Only the selected ten annotation files were rasterized.

The existing validation source has moved to `Project/data/valid/`; the old
`Project/valid/` path is absent. The validation source contains 3,212 JPGs.
The workflow compared SHA-256 hashes of **all 16,463 train JPGs** against
**all 3,212 validation JPGs** and found **zero exact image duplicates**.
This read-only scan is separate from processing images into masks: only ten
training examples received masks. Byte hashes do not detect re-encoded copies,
near-duplicate frames, or shared matches. Numeric filenames are reused between
splits and must not be used alone as a leakage check.

## Results

- [Contact sheet: all ten originals, overlays and coloured masks](../outputs/train/preview_10/contact_sheet.jpg)
- [Preparation manifest and source/output checksums](../outputs/train/preview_10/manifest.json)
- [Circle audit](../outputs/train/circle_review_10/audit.json), with seven
  point-indexed photo/JSON/mask panels alongside it.
- [Retained QA flags](../outputs/train/preview_10/REVIEW_REQUIRED.txt)

Each sample has a grayscale class-ID mask, coloured mask, and overlay at
960×540. Masks use the shared 27-class mapping, 4-pixel strokes, and higher-ID
priority at intersections. Dimensions, legal IDs, uint8 format, PNG roundtrip,
and source-hash preservation checks passed. Circle audit checks passed for all
seven circles: each distinct JSON pixel point is used once and carries ID 8
(`Circle left`) in the saved mask, with no unexpected missing circle pixels.
All seven use an open, unbranched MST path; no border breaks or class
overwrites were needed. These checks verify rasterization, not annotation truth.

## Boundary coordinate adjustment

The first attempt stopped because real training JSON includes small excursions
outside [0,1]. Seven endpoints in five samples needed clipping. The rasterizer
now allows **at most 2 pixels outside the boundary, capped at 0.005 normalized**,
and clamps to the nearest valid pixel. Larger excursions, nonnumeric values,
and NaNs still fail. Every adjustment records the class, raw index, original
coordinates, and clamped normalized coordinates in
`samples[].clipped_annotation_points`; it sets the sample QA flag.

Observed adjustments:

| Sample | Class / zero-based JSON index | Original coordinate outside [0,1] |
|---|---|---|
| 00001 | Side line top / 1 | x = 1.0000052452 |
| 00001 | Side line left / 1 | y = 1.0000092983 |
| 00003 | Side line left / 1 | y = 1.0000092983 |
| 00005 | Goal left crossbar / 1 | y = -0.0017870370 |
| 00005 | Side line left / 0 | y = -0.0019351850 |
| 00006 | Side line left / 1 | y = 1.0000092983 |
| 00009 | Side line left / 0 | y = -0.0002222222 |

The largest excursion is approximately 1.045 pixels above the frame. This
change affects generated outputs only; no source annotation was edited.
Existing validation outputs were not regenerated or modified.

## Visual inspection findings

Inspected all ten rows of the original/overlay/mask contact sheet, all seven
point-indexed circle panels, and full-size overlays for the three circle-free
close-ups. No obvious spurious circle connection, missing annotated arc section,
or JSON-to-mask class mismatch was found. All flags remain open; image scale,
occlusion, sparse interpolation and source annotation uncertainty prevent a
claim of exact geometric accuracy.

| Train sample | Circle points | Findings and retained flags |
|---|---:|---|
| 00000 | 9 | Open penalty arc follows paint; sparse lower section and player-occluded upper junction remain uncertain. Circle flag retained. |
| 00001 | 15 | Arc follows the visible marking without a false closure; a player overlaps its outer side. Circle flag plus two boundary clips. |
| 00002 | 11 | Open arc follows paint; sparse lower chord and upper endpoint behind a player need caution. Circle flag retained. |
| 00003 | None in JSON | Close-up: rectangle strokes cross occluded regions consistently with annotation. No circle added. One boundary clip; QA flag retained. |
| 00004 | 10 | Wide, shallow penalty arc follows the foreground curve; sparse chords and player occlusion remain uncertain. Circle flag retained. |
| 00005 | None in JSON | Tight goal close-up; strokes follow provided goal/ground annotations and cross players. Two near-top endpoints clipped. QA flag retained. |
| 00006 | None in JSON | Goal close-up resembling 00003; masks preserve provided rectangles and occluded spans. One boundary clip; QA flag retained. Similar replay frames are not ruled out by byte-duplicate checks. |
| 00007 | 14 | Open arc follows paint; samples clustered near endpoints still form an unbranched path. Circle flag retained. |
| 00008 | 10 | Visible open arc is covered; lower junction is partly obscured by a player. Circle flag retained. |
| 00009 | 18 | Dense open arc follows paint, with crowded samples around the apex; no topology error observed. Circle flag plus one boundary clip. |

Circle-free samples do not acquire a circle-review label; their general QA
flags refer to boundary clipping. Every circle-bearing sample retains
`review_required: true`. Goal classes remain in segmentation masks and must
still be excluded from ground-plane homography correspondences.

## Commands executed

From `Project/pitch-bev/`:

```bash
PYTHONPATH=src python3 -m pitchbev.data.prepare_split \
  --split train --source ../data/train --validation-source ../data/valid \
  --out outputs/train/preview_10 --count 10 --line-width 4
PYTHONPATH=src python3 -m pitchbev.data.review_circles \
  --preview outputs/train/preview_10 --out outputs/train/circle_review_10
python3 -m pytest tests/test_rasterize.py tests/test_prepare_split.py tests/test_classes.py -q
```

**17 targeted tests passed**, including a regression for small boundary
excursions being clipped, logged and flagged while larger errors still fail.
Use fresh output directories for any rerun. No full-split processing or training
was performed, and nothing was pushed to GitHub.
