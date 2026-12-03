# Preparation audit before training

Audit date: 2026-12-03. No training was started. No source files, generated
masks, existing flags or validation data were changed or discarded. This audit
adds a separate assessment beside the original preparation records.

The earlier `invalid_annotation` status means “rejected by our rasterizer”,
not necessarily corrupt data. Routine circle flags are also not rejection
decisions. Both distinctions materially change how these results should be used.

## Sample-level assessment

| Assessment | Samples | Meaning / recommendation |
|---|---:|---|
| Usable candidates | 14,446 | Generated targets with no detected structural warning beyond routine circles or ordinary small clipping. Retain them as candidates; not a claim that every pixel was manually verified. |
| Uncertain prepared targets | 1,515 | Circle fallback, two-point circle, border split, or sensitive endpoint clipping; inspect or repair affected elements before relying on them. Do not blanket-discard the images. |
| Known circle-mask geometry problems | 174 | A drawn circle path self-intersects away from endpoints. Its ordering is invalid for a projected pitch circle; repair affected targets. Source images remain useful. |
| Rejected but partly recoverable | 320 | At least one supported marking rasterizes on its own. Whole-frame rejection is too coarse; preparation needs a documented partial-label/ignore policy. No partial targets have been generated here. |
| No supported class targets | 8 | JSON contains only `Line unknown`. Not usable as supervised 27-class targets without relabelling or a task change. Images and JSON are readable, not corrupt. |
| Total | 16,463 | All samples accounted for. |

The first three rows total the 16,135 generated masks. The last two total the
328 rejected samples. There are **no demonstrated wholly corrupt image/JSON
samples** in this run. There are genuinely unusable *marking geometries*, such
as single-point lines and duplicate endpoints, plus masks with proven ordering
errors; that does not make the entire photograph invalid.

The assessment CSV and stem lists are the actionable outputs:

- [sample_assessments.csv](../outputs/train/pretraining_audit/sample_assessments.csv)
  has one row per sample, reasons, original preparation status, retained routine
  circle flag, clipped point count and relative mask path.
- Separate text lists named `usable_candidate.txt`, `uncertain_prepared.txt`,
  `known_mask_geometry_problem.txt`, `needs_preparation_repair.txt`, and
  `no_supported_class_targets.txt` are in
  [`outputs/train/pretraining_audit/`](../outputs/train/pretraining_audit/).
- [audit_summary.json](../outputs/train/pretraining_audit/audit_summary.json)
  records counts and audit hashes. These are recommendations, not an approved
  training manifest. All existing QA flags remain intact.

## The 328 rejections, grouped against original JSON

The exclusive groups below use the original **first rejection reason**:

| First reason | Samples | Representative JSON inspection |
|---|---:|---|
| Out-of-bounds coordinate beyond tolerance | 169 | `00067`: side-line endpoint y=1.0045138597, approximately 2.437 pixels outside. This is a marginal policy rejection, not obvious corrupt geometry. `00351`: goalpost y=-0.0833333, 45 pixels outside. `15348`: rectangle endpoint extends about 228.6 pixels outside; do not blindly clamp it. |
| Fewer than two usable points | 135 | `00235`: `Big rect. left main` has exactly one point `(1.0000117096, 0.7596458333)`; other markings remain usable. `00270` also has a single-point marking. `10122`: both `Goal right post left` endpoints are identical `(0.4544791579, 0.5971296430)`. `10410` similarly duplicates its side-line endpoint. |
| Unsupported class | 24 | All contain `Line unknown`; do not invent a class correspondence or silently turn those markings into background. `00703` contains only three unknown-class points; its close-up photo supplies no supported annotated target. Sixteen of these 24 samples also have supported markings. |

The insufficient-point first-rejection group contains 133 samples with
single-point elements and two with duplicate/collapsed endpoints. Across all
rejected JSONs, there are **146 single-point elements**, **2 duplicate-point
elements**, **182 elements outside tolerance**, and **24 unmapped elements**:
352 problematic elements in total. Overlapping sample-level issue counts are
173 outside-tolerance samples, 133 with single points, two with duplicated
points, and 24 with unknown labels. These overlapping counts must not be added
as if they were exclusive groups.

See [failed_samples.csv](../outputs/train/all/failed_samples.csv) for every
sample's first rejection, and
[rejected_elements.csv](../outputs/train/pretraining_audit/rejected_elements.csv)
for the per-element inspection, including raw JSON points. Every rejected
sample was re-read; supported elements were tested independently with the
unchanged rasterizer to establish partial recoverability. “Recoverable” does
not mean ready for dense training: omitted/unmapped elements need an explicit
ignore or partial-supervision policy, not automatic background labels.

## Are slightly out-of-bounds coordinates handled appropriately?

Mostly, but componentwise endpoint snapping has identifiable exceptions.
The policy still permits excursions up to two pixels, capped at 0.005 normalized;
larger ones reject the sample. No tolerance was widened during this audit.

| Excursion from normalized [0,1], measured in image pixels | Coordinate values |
|---|---:|
| Up to 0.01 px | 4,366 |
| Over 0.01 through 1 px | 541 |
| Over 1 through 2 px | 208 |
| Over 2 through 5 px | 140 |
| Over 5 through 10 px | 44 |
| Over 10 px | 24 |

These are 5,323 coordinate-axis values, not samples. No nonfinite values were
found. `00001` is representative of harmless precision noise: its top side-line
x overshoot is about 0.005 pixels and the overlay follows the visible marking.
Tiny excursions alone are not a reason to exclude an otherwise useful sample.
Of the 175 rejected samples with any out-of-bounds value, 65 have a maximum
excursion between 2 and 3 pixels, 56 between 3 and 5, 35 between 5 and 10,
and 17 over 10. Two have only small excursions and were rejected for other
reasons. This further shows why “out of bounds” is not equivalent to “bad image”.

I independently compared endpoint snapping with continuous line-segment
clipping for 3,610 processed two-point straight annotations having out-of-bounds
values. The comparison uses the continuous rectangle [0,width]×[0,height],
before the final last-pixel convention; it is a sensitivity check, not a
subpixel paint-accuracy metric.

- In **four samples**, snapping differs from segment clipping by more than
  the four-pixel stroke width: `04137` (4.22 px), `08134` (4.24 px),
  `08527` (11.39 px), and `16060` (26.38 px). Near-parallel segments can amplify
  a roughly one-pixel vertical excursion into a much larger displacement along
  the boundary. Full overlays for `08527` and `16060` were inspected. These are
  preparation concerns, not a justification to discard the whole frame.
- **Five segments lie just outside one boundary at both endpoints**:
  `06024`, `09355`, `10466`, `11663`, `14699`. Snapping turns them into a border
  stroke. Their excursions are tiny, so this may encode an intended boundary
  line, but geometry alone cannot decide. They remain uncertain rather than
  being declared wrong.

All nine are identified in the assessment CSV; one already had a circle
warning, so eight additional samples moved from candidate to uncertain.
The detailed [clipping comparison](../outputs/train/pretraining_audit/clipping_comparison.json)
stores original points and measured displacements. The broader
[coordinate audit](../outputs/train/pretraining_audit/coordinate_audit.csv)
includes all recorded out-of-bounds values.

Recommended future preparation change: apply geometric segment clipping rather
than merely clamping straight-line endpoints; preserve source coordinates and
review wholly outside or ambiguous segments. For larger excursions, inspect
whether the annotation describes a legitimate off-screen continuation before
calling it invalid. This audit makes no target changes.

## Routine circle flags versus geometry problems

A routine `review_required` flag was assigned to **every** circle, even simple
open paths that match the image. Most such flags should be retained as metadata,
not used as a blanket exclusion rule. For example, `00000` remains a usable
candidate; the previously inspected arc follows the paint despite sparse
sampling and player occlusion.

Structural warnings are different:

- A branched MST with supplied-order fallback may scramble an otherwise valid
  set of circle points. `00045` has this flag but the visible arc looks plausible;
  the player and broadcast graphic limit certainty. It stays uncertain, not
  automatically invalid.
- `00118` has only two distinct circle points in a tiny image-edge fragment.
  That is sparse evidence; it does not prove a false connection.
- `00021` has a central-circle boundary split and a separate left arc. The
  visible shapes look plausible; the split remains a review signal.
- **174 generated samples contain a circle path that self-intersects.** The
  automated check respects omitted boundary edges and excludes intersections
  within three pixels of either segment's endpoints. A single projected pitch
  circle cannot legitimately self-cross. The evidence includes the class,
  ordered edge indexes and crossing coordinates. The count is automated,
  not 174 independent manual inspections.

`00186` was inspected against its JSON, photo and saved overlay: the central
circle has 25 scattered points, its branched fallback connects across the
circle, and the saved target has obvious internal chords. This is a confirmed
target-generation problem. Repair the ordering or represent ambiguous portions
with an ignore policy; do not train on that circle as if its topology were
validated. Other classes in the same frame can still be useful.

See [geometry_evidence.json](../outputs/train/pretraining_audit/geometry_evidence.json)
and the known-problem stem list. Other kinds of wrong geometry, missing arc
closure and incorrect annotation semantics are not ruled out merely because
there is no self-crossing. Usable candidates remain candidates.

## Representative evidence, reproducibility and checks

Eleven original-photo / indexed-JSON / saved-overlay panels were inspected:
`00000`, `00001`, `00021`, `00045`, `00067`, `00118`, `00186`, `00235`,
`00703`, `10122`, and `15348`. They are named `*_evidence.jpg` in the audit
directory. Rejected samples explicitly show “NO MASK”; the middle panel draws
raw JSON order as diagnostic evidence, not a proposed corrected target.
[representative_json_evidence.json](../outputs/train/pretraining_audit/representative_json_evidence.json)
contains the exact selected raw points. The two clipping-sensitive full overlays
were also inspected separately.

Reproduce the systematic assessment from the repository root:

```bash
PYTHONPATH=src python3 -m pitchbev.data.audit_pretraining \
  --batch outputs/train/all --out outputs/train/pretraining_audit_rerun
python3 -m pytest tests/test_audit_pretraining.py tests/test_prepare_batch.py \
  tests/test_rasterize.py tests/test_prepare_split.py tests/test_classes.py -q
```

**20 targeted tests passed**, including tests that routine circle flags remain
usable candidates, partly valid annotations are not treated as invalid images,
unsupported-only samples are distinguished, and segment-clipping/intersection
checks behave correctly. The reusable audit regenerates numerical assessments;
the visual observations and representative panels document this manual review.

Keep all originals and masks for now. Use these lists to plan targeted repairs
and a partial-label policy. No samples were deleted, no old flags were cleared,
and no model was trained.

Final preservation check rehashed **87,759 source and generated files** against
the preparation inventories and output checksums; every hash matched. This
includes the validation sources. Assessment rows cover all 16,463 samples
exactly once. See [audit_verification.json](../outputs/train/pretraining_audit/audit_verification.json).
