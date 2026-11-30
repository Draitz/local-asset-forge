# Experimental outline preservation and consistency

`outline_consistency.py` is an opt-in, CPU/Pillow-only helper. It does not run
segmentation or inference, write sessions, register candidates or set approval.
No Finalization postprocessing is automatically enabled. The existing recovery,
matting, semantic contracts and production Type files remain unchanged.

## Reference detection

`detect_outline(source, OutlineConfig(...))` derives an exterior silhouette from
a nearly uniform light background or existing transparency. Small isolated
components are excluded and enclosed cavities are filled **for contour analysis
only**. Smoothed silhouette gradients give inward normals; the source image is
never blurred. Initial dark runs must lie near the exterior, contrast with both
background and sampled interior, and belong to sufficiently long connected
traces. An internal dark mark separated from that boundary is not selected.

The result includes `mask`, `silhouette`, ordered sampling points within each
normal profile, detection parameters, decoded-source RGBA SHA256, pixel count,
contour coverage and local widths. `APPLICABLE` requires enough connected
evidence. Missing/ambiguous outline or unsupported background gives
`NOT_APPLICABLE`, with a reason; this is not a semantic claim that no outline exists.
Persist the binary mask PNG, its **file** SHA256, source path/file SHA256 and the
returned profiles/parameters separately. File SHA256 and decoded RGBA digest are
different contracts and are labelled accordingly in the experiment.

Scope limitations: dark/complex opaque backgrounds, broad diffuse shading,
strongly overlapping shapes and very broad strokes may need another detector.
All distance/width parameters are native image pixels. Current defaults are
experimental and are not calibrated for arbitrary resolutions/styles.

## Source-relative width and loss

`analyze_outline(source, candidate, reference, OutlineTolerance(...))` keeps the
source's coordinates and normal profiles; it never registers, shifts or rescales
an output to conceal drift. Samples are 0.5 px apart; repeated raster samples
implement a deterministic nearest-neighbor profile integral.

Relative visibility is candidate alpha times remaining contrast against the
source's estimated background, divided by the original signal and capped at 1.
This detects both alpha loss and RGB erasure. For unchanged source pixels with
opaque source alpha it reduces to candidate alpha. C's decontaminated RGB can
slightly improve this contrast metric even though B/C alpha is identical.

Metrics include mean reference-outline coverage, lost pixels (visibility below
the configured threshold), lost equivalent pixels, effective width median,
p10/p90, informative min/max, source-relative width-drop fraction and connected
thin/interrupted contour segments with bounding boxes. These are **effective
source-relative widths**, not an exact subpixel ground-truth stroke measurement
or perceptual scores on every background.

Left/right comparisons use same-height bands and are only reported when their
source widths are comparable. They measure unequal *retention*, not enforced
geometrical symmetry. Segment counts depend on threshold fragmentation: many
short segments are not necessarily worse than one long thin segment. Always
inspect fractions, boxes and images together.

## Single preservation experiment

`preserve_outline(source, base, original_alpha, reference, radius=2)` uses the
existing original-alpha edge band. Only detected source-outline pixels inside
both that band and the source silhouette can increase alpha. Source RGB must
already match base RGB exactly; use B, not C. No decontamination is performed.

Local dark-core/background color evidence estimates coverage; a nonnegative
foreground color floor prevents implausibly transparent dark pixels. A 0.95
coverage scale retains uncertainty; recovered values are capped at 254 and at
source alpha if the source is already transparent. Existing opaque/safe pixels
are unchanged. This does not mean every recovered pixel gets the same alpha.
The existing connectivity/hole guard remains active. No global grow, new stroke,
or artwork generation occurs. The helper returns a new image and diagnostics;
save separately, reload PNG, verify constraints and run Technical QC.

The c041 experiment uses **one** fixed radius-2 B-based output. Missing source
outline outside that existing band cannot be recovered by this experiment.
No additional radius, matting or decontamination parameter sweep was run.

## Optional Asset Validation rule

`asset_validation.validate_artifact()` invokes the new check only when an
`outline` rule or `outline_consistency_lock` binding is explicitly present.
`resolve_rules()` already accepts Type `validation_rules`; no parallel registry
or production Type modification is needed. A future reviewed Type could declare:

```yaml
control:
  lock:
    exterior_outline: preserve the drawn exterior outline
  variable: []
  preference: {}
validation_rules:
  lock_bindings:
    exterior_outline: outline_consistency_lock
  outline:
    required: true
    reference: primary_reference
    consistency: preserve
    tolerance: {}  # Diagnostic defaults only; calibrate before production approval.
```

Available tolerance keys: `width_drop_ratio`, `review_drop_fraction`,
`lost_visibility_ratio`, `interrupted_width_ratio`, `min_segment_samples`,
`review_coverage`. Optional `detector` maps to `OutlineConfig` fields.
The current diagnostic defaults (e.g. 65% width retention, 85% total coverage)
are deliberately **not recommended production tolerances**. Synthetic tests and
one asset family establish behavior, not universal quality thresholds.

Results: PASS / REVIEW / NOT_APPLICABLE, never sole FAIL. Missing reference,
invalid parameters or hash failure within this advisory check become REVIEW.
If an Approved primary reference is declared, its path/hash takes precedence
over Precision's execution parent; its identity is recorded in metrics.
Without declared primary metadata, the explicit `reference_path` is used.

NOT_APPLICABLE is nonblocking by itself. A required outline or a bound LOCK
that cannot be evaluated adds REVIEW. Existing deterministic FAIL and REVIEW
remain authoritative. The legacy semantic provider contract still accepts
only PASS/REVIEW/FAIL. No automatic HUMAN_APPROVED transition exists.

## Offline evidence and tests

Real report and all zooms:
`workspace/project/sessions/e2e_fantasy_potions_20260922_105427_d044e8fb/finalization/finalize_51c1f4c7e47740e8aa44f88baf25392f/offline_outline_20260926_110911_1c8f1dfd/REPORT.md`

The hand-selected stopper/ring/base/body ROIs exist only in this experiment's
report harness. The reusable module and validation rule contain no anatomy or
Potion-specific branches.

```powershell
.\.venv\Scripts\python.exe -m py_compile outline_consistency.py asset_validation.py test_outline_consistency.py
.\.venv\Scripts\python.exe -B -m unittest test_outline_consistency test_edge_matting test_edge_preserve test_finalize_asset test_asset_validation test_semantic_validation test_validation_replay
```

Tests cover exterior-only detection, internal-detail rejection, no-outline
handling, artificial thinning, repeatability, optional validation routing,
reference hashes, protected-pixel precedence, RGB/band/silhouette immutability,
soft alpha and source-alpha cap, no new holes, PNG reload and Technical QC.
