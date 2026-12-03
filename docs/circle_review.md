# Review of validation circles, 00000–00009

Reviewed on 2026-12-03 against original JSON points, cropped photographs,
previous saved class-ID masks, and corrected saved masks. This covers **all
13 circle annotations in all 10 images**, not just the contact sheet.
Point-indexed before/after panels are in
[`outputs/valid/circle_review_10/`](../outputs/valid/circle_review_10/).
The reproducible numerical audit is
[`audit.json`](../outputs/valid/circle_review_10/audit.json).

## Findings and corrections

1. **00009 had an incorrect connection.** Its shuffled points were ordered along
   the visible arc, but the MST also joined `(959,280)` to `(959,317)` along the
   right image edge. The photo shows two arc portions leaving the frame, so
   this straight border connector was unsupported. The revised rasterizer
   splits consecutive circle points on the same border when their distance is
   greater than one pixel. Both endpoints remain drawn; the off-screen section
   remains absent. This is a conservative heuristic, and every such split is
   recorded and flagged. It is not a general solution for disconnected arcs.
2. **Five raw point centres were missing their circle ID in the old masks:**
   `00000` left index 7, `00001` left index 7, `00002` central index 0,
   `00006` right index 2, and `00007` central index 7. These were background
   pixels caused by even-width diagonal rasterization, not omitted JSON points
   or wrong topology. Explicit filled vertex disks now cover every vertex.
3. **No circle class-ID mismatch against JSON was found.** Central = 7,
   left = 8, right = 9, imported from `classes.py`. “Left/right” follows dataset
   pitch semantics, not the side of the displayed photograph. This verifies
   faithful label conversion, not an independent certification of SoccerNet's
   semantic annotations.
4. No other obvious wrong connection or missing **annotated visible** arc
   section was found after correction. The path uses every distinct pixel
   point once. The audit checks the full saved mask against a regeneration and
   each circle against its isolated layer. In `00007`, 18 central-circle pixels
   are overwritten by the higher-ID middle line at its crossing, as specified
   by the overlap policy. No other circle pixels are lost to other classes.

## Per-image review

All images retain `review_required: true`. “Looks consistent” below means no
obvious connection error in this visual review; it does not certify geometric
calibration accuracy or subpixel alignment. Sparse piecewise linear strokes,
player occlusion, image clipping, and annotation uncertainty remain relevant.

| Image | JSON circles / class IDs | Connections, coverage, and remaining uncertainty |
|---|---|---|
| 00000 | Left: 11 points / 8 | Sequential open penalty arc follows the paint; both junctions covered. Fixed point-7 pixel hole. No missing annotated section found; retain flag for sparse interpolation. |
| 00001 | Left: 11 / 8 | Correct open arc; lower section crosses players, consistent with connected JSON annotation. Fixed point-7 hole. Occluded paint cannot be verified directly. |
| 00002 | Central: 9 / 7; left: 11 / 8 | Central arc is clipped at the top; final raw indexes ordered `6,8,7`, avoiding supplied-order backtracking. Fixed index-0 endpoint hole. Left arc follows the penalty marking, including player occlusion. No forced closure or missing annotated section. |
| 00003 | Left: 10 / 8 | Open path follows the penalty arc. The upper endpoint and nearby stroke pass behind a player. Lower samples are sparse, so straight chords approximate the paint. Keep flagged. |
| 00004 | Left: 13 / 8 | **Annotation uncertainty remains:** near-duplicate apex points 5–7 produce a tiny kink; the approximately 121-pixel step from raw 10 to 11 crosses a player. Raw endpoint 12 at `(924,126)` extends beyond the apparent penalty-area junction. Retained JSON geometry without guessing a correction. Priority follow-up. |
| 00005 | Left: 9 / 8 | Topology follows the penalty arc; the apex is visibly angular because of sparse points, and players obscure parts. No lost point/section found. Keep flagged for interpolation quality. |
| 00006 | Central: 16 / 7; right: 6 / 9 | Central raw points collapse to 14 distinct pixel locations; duplicate removal loses no distinct location. The path follows the visible central arc but has a roughly 104-pixel sparse segment. Right arc is a very small clipped fragment; raw tail indexes become `3,5,4`. Fixed right index-2 hole. Clipping and resolution limit certainty. |
| 00007 | Central: 16 / 7; right: 8 / 9 | Both arcs follow visible paint; central arc crosses the middle line. Its 18 overwritten pixels are expected overlap, not a missing section. Fixed central index-7 hole. Right arc exits the image; no off-screen completion added. |
| 00008 | Left: 12 / 8 | Raw indexes begin `0,2,1,3`, resolving out-of-order lower points. Remaining path follows the penalty arc without backtracking. Lower stroke is sparse and partly occluded; retain flag. |
| 00009 | Left: 12 / 8 | Strongly shuffled JSON is reordered `7,3,1,5,11,8,10,4,0,2,6,9`. **Removed false border bridge between raw 8 and 10.** Two visible portions now end at the right boundary. Missing off-screen section is intentional. Keep flagged for clipped topology. |

## Saved results and reproducibility

Use the corrected results in
[`outputs/valid/reviewed_10/`](../outputs/valid/reviewed_10/), including the
[contact sheet](../outputs/valid/reviewed_10/contact_sheet.jpg). The original
`outputs/valid_preview_10/` remains unchanged as the baseline. An intermediate
`outputs/valid_preview_10_reviewed/` is superseded by the split-labelled path.
No source photographs or JSON files were edited. Source and baseline mask
hashes were checked before the audit; corrected mask hashes are in its manifest.
All corrected raw circle points now have their expected circle ID. No masks
were manually redrawn. All flags remain open, particularly `00004`, `00006`,
and `00009`; no per-sample approval is silently transferred to training data.

From the repository root, reproduce into fresh output directories:

```bash
PYTHONPATH=src python -m pitchbev.data.prepare_split \
  --split valid --source ../valid --out outputs/valid/reviewed_10_rerun \
  --count 10 --line-width 4
PYTHONPATH=src python -m pitchbev.data.review_circles \
  --preview outputs/valid/reviewed_10_rerun \
  --baseline outputs/valid_preview_10 --out outputs/valid/circle_review_10_rerun
```

The panels use magenta to isolate the reviewed circle class; this diagnostic
colour differs from the fixed multiclass palette. Small crops are enlarged
with nearest-neighbour interpolation so pixel gaps remain visible.

Targeted verification passed **16 tests**:

```bash
python -m pytest tests/test_rasterize.py tests/test_prepare_split.py tests/test_classes.py -q
```

These include regression cases for the border bridge and vertex coverage,
plus split separation, duplicate detection, full-split mode on synthetic data,
and the earlier rasterization/pairing checks. The review panels and per-sample
findings provide evidence beyond those synthetic tests.
