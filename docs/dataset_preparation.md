# Dataset preparation and annotation limits

Run commands from the repository root with the existing Python environment and
`PYTHONPATH=src`. Source pairs are in `../data/train` (16,463 images) and
`../data/valid` (3,212). Obtain the official SoccerNet calibration archives
separately; this repository has no download module. Never substitute validation
frames for training. Keep sources read-only and use fresh output directories.

## Prepare targets for the baseline

The preparation stages have distinct purposes. `prepare_split` is a strict,
small preview; `prepare_batch` inventories the whole train split and records
failures; the audit diagnoses individual labels; `reprepare` builds the V2
partial-supervision targets used by the baseline. Do not train on the old preview
masks simply because they look plausible.

```bash
# Optional first-ten inspection (the train path must contain a train component).
PYTHONPATH=src python -m pitchbev.data.prepare_split \
  --split train --source ../data/train --validation-source ../data/valid \
  --out outputs/train/preview_cleanup_rerun --count 10 --line-width 4

# Full preparation and audit; each stage writes beside previous results.
PYTHONPATH=src python -m pitchbev.data.prepare_batch \
  --source ../data/train --validation-source ../data/valid \
  --out outputs/train/all_cleanup_rerun
PYTHONPATH=src python -m pitchbev.data.audit_pretraining \
  --batch outputs/train/all_cleanup_rerun --out outputs/train/audit_cleanup_rerun
PYTHONPATH=src python -m pitchbev.data.reprepare \
  --batch outputs/train/all_cleanup_rerun --audit outputs/train/audit_cleanup_rerun \
  --out outputs/train/reviewed_cleanup_rerun
PYTHONPATH=src python -m pitchbev.data.experiment_subsets \
  --train-data outputs/train/reviewed_cleanup_rerun --validation ../data/valid \
  --out outputs/experiment_1000_200/subsets_cleanup_rerun
```

For the existing experiment, use the existing
`outputs/experiment_1000_200/subsets/manifest.json` and its pinned masks instead
of rebuilding them. Subset selection freezes 1,000 train / 200 validation IDs
using seeds 42/43, excludes unusable or foreground-free resized targets, and
records skipped candidates. Training verifies mask hashes. Manifests contain
absolute paths: when moving machines, preserve originals and make a separately
reviewed manifest with relocated paths and unchanged IDs/hashes.

## Target contract and limitations

- `classes.py` is authoritative: background 0, pitch-marking classes 1–26.
  Targets are single-channel uint8 PNGs, not colour images. V2 additionally uses
  **255 for ignored supervision**. Losses and experiment metrics exclude those
  pixels; predictions contain only 0–26.
- V2 clips continuous segments before rounding to pixels, using 4-pixel strokes
  at source resolution. Higher class ID wins at overlaps. One pixel cannot
  express two crossing classes. Resize masks with nearest neighbour only.
- Circle ordering uses a minimum spanning tree and falls back to supplied order
  when branched. Arcs stay open; no fitted ellipse or hidden completion is added.
  Border splits, sparse samples, occlusion and annotation semantics remain
  uncertain. Routine circle-review flags are retained, not automatic exclusions.
- Audited or newly detected self-crossing circles, unsupported `Line unknown`,
  insufficient points, degenerate geometry and wholly offscreen labels are
  excluded individually. In affected frames, supported positive labels remain;
  all remaining background becomes 255 because the excluded label's extent is
  unknown. Ignore-only/foreground-free targets are unsuitable for training.
- The original strict rasterizer's small endpoint-clamping tolerance is a
  historical preview policy, not V2 geometric clipping. Both implementations
  remain to reproduce saved artifacts; they are not interchangeable.
- Unannotated background does not prove paint is absent. Exact image-hash checks
  detect byte duplicates across splits, not re-encoded copies, related frames
  or shared matches. Goal frames remain segmentation classes but lie above the
  pitch plane; geometry must exclude `GOAL_CLASSES` from planar correspondences.

## Audit evidence to retain

The first full pass made 16,135 masks and rejected 328 samples. The audit found
174 samples with self-crossing circle paths (175 affected class instances),
320 rejected frames with recoverable supported labels, and eight with no
supported target. Rejection by the old rasterizer did not mean a corrupt image.
V2 addresses label-level exclusions without inventing background supervision.

Keep `outputs/train/all/{samples.jsonl,failed_samples.csv,source_inventory_before.json}`,
`outputs/train/pretraining_audit/` (especially `geometry_evidence.json`,
`rejected_elements.csv`, sample assessments and clipping comparisons), and
`outputs/train/reviewed_v2/{samples.jsonl,summary.json,verification.json}`.
Keep subset manifests, skipped-candidate decisions, hashes and QA flags with runs.
These local artifacts are ignored by Git and are not replaced by this guide.

## Preparation audit and decisions

The initial full pass checked all 16,463 pairs with no missing partners,
unreadable images or writing failures. It retained 13,684 QA-flagged masks and
2,451 masks without detected flags; neither group is a manual approval.
Its 328 first-error rejections were 169 beyond endpoint tolerance, 135 with
fewer than two usable points, and 24 unsupported classes. Multiple problems
can occur in one annotation: these are first-error counts, not label totals.

The subsequent audit partitioned all training samples as follows:

| Assessment before V2 | Samples | Interpretation |
|---|---:|---|
| Usable candidates | 14,446 | No structural warning beyond routine circles/small clipping |
| Uncertain prepared targets | 1,515 | Fallback, sparse circle, border split or sensitive clipping |
| Known circle-mask geometry problems | 174 | Self-crossing paths; 175 affected class instances |
| Rejected but partly recoverable | 320 | At least one supported marking still usable |
| No supported class target | 8 | Only `Line unknown`; not corrupt photographs |

Across rejected annotations there were 146 single-point elements, two duplicate
endpoints, 182 elements outside tolerance and 24 unmapped elements. These label
counts overlap sample categories. All unsupported names were `Line unknown`;
16 of those 24 frames also had supported markings. For example, `00235` has a
single-point rectangle annotation, `10122` duplicate goalpost endpoints, and
`00703` only unknown labels. Their raw evidence remains in
[rejected_elements.csv](../outputs/train/pretraining_audit/rejected_elements.csv).

The full pass logged 5,323 out-of-bounds coordinate-axis values across 3,642
samples; 5,034 points were clamped in 3,467 successfully processed samples.
The old tolerance was at most two pixels, capped at 0.005 normalized. Larger
finite excursions can represent legitimate offscreen continuations, not corrupt
data. Comparing 3,610 two-point straight annotations showed that endpoint
snapping can distort slope. V2 instead clips to the continuous rectangle
`[0,width] × [0,height]` before mapping the final boundary to the last pixel.

The nine manually reviewed clipping decisions were:

| Train stem | Class | V2 decision |
|---|---|---|
| 04137 | Middle line | Keep geometric left-edge intersection; old displacement 4.22 px |
| 08134 | Side line bottom | Keep slope at lower edge; old displacement 4.24 px |
| 08527 | Goal right crossbar | Keep visible clipped portion; remove 11.39-px distortion |
| 16060 | Small rect. right bottom | Keep visible clipped portion; remove 26.38-px distortion |
| 06024 | Side line bottom | Omit wholly below-frame segment; partial supervision |
| 09355 | Big rect. left main | Omit wholly below-frame segment; partial supervision |
| 10466 | Side line bottom | Omit false snapped border stroke; partial supervision |
| 11663 | Middle line | Omit wholly right-of-frame segment; partial supervision |
| 14699 | Side line bottom | Omit wholly below-frame segment; partial supervision |

The last five remain uncertain: tiny rounding excursions might encode intended
boundary paint. No replacement labels were invented. All nine retain QA metadata;
[comparison panels and decisions](../outputs/train/reviewed_v2/clipping_review/decisions.json)
preserve the photo/old-target/V2 review.

The old circle masks contained 13,691 unbranched MST paths, 575 branched
fallbacks and 318 two-point fallbacks. Priority groups were 572 samples with
branched fallbacks, 317 with two-point circles and 824 with boundary splits
(overlapping groups). A self-crossing check ignores shared endpoints and jitter
within three pixels of segment ends. Its 174 problem samples are automated
findings, not 174 independent manual reviews. `00186` was visually confirmed to
have false internal chords; `00045`, `00118` and `00021` illustrate uncertain
fallback, sparse and border-split cases rather than blanket rejection.
Representative indexed-photo/JSON evidence is retained in
[the audit directory](../outputs/train/pretraining_audit/), including
`representative_json_evidence.json` and `*_evidence.jpg` panels.

| V2 outcome | Count |
|---|---:|
| Pairs processed | 16,463 |
| Targets with supported foreground | 16,455 |
| Partial-supervision images | 354 |
| Ignore-only images retained but not sampled | 8 |
| Circle-bearing images retaining flags | 13,183 |
| Excluded labels | 375 |

The 375 exclusions comprise 175 audited crossings, 16 new crossings, 146
insufficient-point labels, two duplicate endpoints, 24 unsupported labels and
12 labels with no visible segment. These are labels, not exclusive image groups.
Use `reviewed_v2/{samples.jsonl,sample_status.csv,excluded_labels.csv,summary.json}`
and `unsupported_class_decisions.json` to identify every decision. Gray display
pixels mean ignore ID 255. All-ignore targets return zero loss safely.

## Preview findings and reproduction

The validation review covered all 13 circles in stems `00000`–`00009` against
original photos/JSON. It removed a false right-border connector in `00009`
between `(959,280)` and `(959,317)`, and fixed five missing raw point centres
with filled vertex disks: `00000` left index 7, `00001` left index 7, `00002`
central index 0, `00006` right index 2, and `00007` central index 7.
Circle IDs agreed with JSON: central 7, left 8, right 9; left/right follows pitch
semantics rather than photograph position. In `00007`, 18 central-circle pixels
are legitimately overwritten by the higher-ID middle line. No other obvious
annotated visible-section loss was found, but all circle flags remain open.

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


The corrected validation previews are in `outputs/valid/reviewed_10/`;
`outputs/valid_preview_10/` is the original baseline and
`outputs/valid_preview_10_reviewed/` is an intermediate version. Keep their
manifests, contact sheets and `outputs/valid/circle_review_10/audit.json`.
The first ten train previews in `outputs/train/preview_10/` passed circle-ID
checks for all seven circles, with seven small boundary adjustments across
five images (largest about 1.045 px). Sparse interpolation, occluded paint and
related replay frames remain limitations, even where overlays looked plausible.

```bash
PYTHONPATH=src python -m pitchbev.data.prepare_split \
  --split valid --source ../data/valid --out outputs/valid/reviewed_cleanup_rerun \
  --count 10 --line-width 4
PYTHONPATH=src python -m pitchbev.data.review_circles \
  --preview outputs/valid/reviewed_cleanup_rerun --baseline outputs/valid_preview_10 \
  --out outputs/valid/circle_review_cleanup_rerun
PYTHONPATH=src python -m pitchbev.data.summarize_batch \
  --out outputs/train/all_cleanup_rerun
```

Preview files include `*_mask_ids.png`, `*_mask_colors.png`, `*_overlay.png`,
`contact_sheet.jpg`, `legend.png`, `class_ids.json`, `manifest.json` and
`REVIEW_REQUIRED.txt`. Batch runs instead use `mask_ids/`, `mask_colors/` and
`overlays/` plus `samples.jsonl`. Metadata files `match_info.json` and
`per_match_info.json` are not image annotations. Unknown labels fail strict
previews; V2 logs and excludes them. Whitespace normalization is logged and
colliding normalized names fail. Coordinates round `x*width, y*height`, with
boundary pixels clipped to the final pixel. Strokes are not antialiased.

Training preview preparation rejects nested/identical split sources and hashes
all train images against all validation images even for a ten-image preview.
There were zero exact cross-split duplicates. Validation itself has 3,211 unique
image hashes among 3,212 files (`01463.jpg` and `01464.jpg` are identical);
subset selection keeps unique image content. Numeric stems alone do not
identify a split. The original source/output inventories remain authoritative:
48,405 full-pass output hashes were checked, 87,759 files were checked during
the audit, and 88,743 during V2 verification. These are historical verification
results, not checks rerun by this documentation cleanup.

Keep `source_inventory_after.json`, `sample_status.csv`, `uncertain_circles.csv`,
`out_of_bounds.csv`, `issues.jsonl`, `quality_summary.json`, and `verification.json`
with the original full pass. Audit assessments and reason-specific stem lists
remain under `pretraining_audit/`, with `audit_verification.json`; revised
verification is in `reviewed_v2/verification.json`. Archived executed preparation
scripts record a reporting-only batch correction and a summary-only defaultdict
counting correction; neither changed the masks. No source or saved artifact is
removed by consolidating these guides.

## Original document provenance

The superseded `data_preview.md`, `circle_review.md`,
`training_data_preparation.md`, `training_preview_review.md`,
`full_training_preparation.md`, `pretraining_audit.md`, and
`reviewed_baseline_sanity.md` were confirmed byte-for-byte in Git commit
`3db717fe69e3fd4452c69cb849e28b474d51fa2f` before removal (excluding only the
cleanup's added navigation banner). To inspect any original without changing
this working tree:

```bash
git show 3db717fe69e3fd4452c69cb849e28b474d51fa2f:docs/pretraining_audit.md
```

The consolidated instructions above use current source paths; old availability
notes and stage-specific “no training yet” statements are superseded.
