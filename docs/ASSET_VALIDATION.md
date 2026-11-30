# Post-generation validation

Execution and quality are independent axes. Existing `run.status`, Precision
`job.status` and Series `job.output_status` describe execution. The new
`validation.status` describes **PASS / REVIEW / FAIL**. Neither axis assigns
`HUMAN_APPROVED`. A successful generation can have validation REVIEW or FAIL.

`asset_validation.py` performs local, offline image checks using Pillow. Preview,
Refine, Precision (including offline composites) and Series call its annotation
hooks after execution. Validation exceptions produce REVIEW, without changing a
successful generation, queuing another job or duplicating candidates.

Validation lives on mutable jobs/runs, never in immutable candidate generation
settings. Detailed reports are stored under
`sessions/<session>/validations/<run>/job_<index>_<report-digest>.json`.
Each report captures input hashes, type/control/rule snapshots, metrics and reasons.
Repeated checks of identical inputs/rules produce the same report digest.

## Requirements and configuration

Requirements come from the Approved Type's separate `control.lock`,
`control.variable` and `control.preference` groups. Every LOCK is represented.
Explicit `lock_bindings` connect properties to canvas/geometry/silhouette checks;
unmapped properties remain semantic requirements. Missing semantic evidence is
REVIEW, never an implicit PASS. Geometry and silhouette diagnostics only block
when the type explicitly binds a LOCK to them. This permits other types to declare
shape or position as VARIABLE rather than accidentally hard-locking them.

Rules use `config/asset_validation_rules.json` with generic defaults and optional
type-specific entries bound to the approved type's snapshot SHA256. New approved
types can also pass `validation_rules=` to the existing `approve_asset_type()`;
these rules become part of the type snapshot. Complete dictionary groups override
the corresponding defaults. The existing bottle type and saved generation plans
are not rewritten just to add validation rules.

Example for another type with LOCK keys `outline` and `position`:

```json
{
  "foreground": {"mode": "background", "rgb": [255, 255, 255], "distance": 24},
  "lock_bindings": {"outline": "silhouette", "position": "geometry"},
  "variable_bindings": {
    "accent": {
      "validator": "masked_hsv_color",
      "target": "panel",
      "values": {"green": {"hue_degrees": [90, 170]}}
    }
  }
}
```

No candidate IDs, potion shape rules or color names occur in validator logic.
The current family's property names and color ranges exist only in configuration.
Before an Approved Type exists, Preview/Refine still receive canvas and available
image checks, but the missing type contract remains REVIEW.

## Validators

| Check | Evidence | Policy |
|---|---|---|
| Artifact integrity | Expected SHA256 of image/reference/allowed/blend | mismatch FAIL |
| Protected pixel lock | Existing Precision `pixel_check`, decoded RGBA after PNG load | any protected difference FAIL |
| Canvas | Recipe/reference dimensions | mismatch FAIL |
| Geometry | Normalized foreground bounding-box center and extents | configured REVIEW/FAIL thresholds |
| Silhouette | Foreground-mask intersection over union | configured REVIEW/FAIL thresholds |
| Boundary seam | Local contour gradient excess and narrow inward overshoot/halo band | REVIEW only |
| Requested variable | Approved VARIABLE membership; configured HSV target-region evidence or provider | PASS/REVIEW/FAIL |
| Semantic LOCK | Explicit provider evidence per declared property | missing provider REVIEW |
| Preference | Advisory evidence, separate from LOCKs | never blocks or rejects |

For masked edits, a non-blocking appearance signal compares the spatial overlap
of each image's brightest 10% of the target region (HSV value). It can expose a
changed highlight layout without treating that variation as a LOCK violation.
It cannot attribute brightness differences solely to reflections rather than
intended color/shading changes; semantic preference interpretation remains optional.

Canvas dimensions come from the Approved Type's primary reference before generation
settings. A type rule can explicitly override them with `canvas_dimensions`.

The existing protected-pixel gate still runs **before** Precision candidate
registration. Post-validation does not weaken that execution contract. Masks remain
binary, soft blend values must stay inside Allowed, and allowed deviation stays zero.

Foreground extraction defaults to alpha. Fully opaque images do not silently become
full-canvas silhouettes: they require an explicit background-color rule or remain
REVIEW. Background threshold segmentation is an approximate image signal; use alpha
or a suitable future segmentation provider for complex backgrounds.

Color verification measures configured hue/saturation/value coverage inside the
actual target mask. It does not prove that the mask selected the correct semantic
object. Unknown colors/targets need a provider or human review. There is no image
classifier, Qwen-VL invocation, download or GPU work in these checks.

## Boundary-seam heuristic

The checker examines 4-neighbour contour crossings of Allowed, and, when present,
Blend isocontours at values 1, 128 and 254. For each crossing it measures:

```
excess = max(0, final cross-edge RGB gradient
               - max(parent cross-edge gradient, final adjacent inward gradient))
```

It also checks a small inward band for new local color overshoots relative to the
parent, catching narrow halos slightly inside the contour. Default band: 3 pixels.
Gradients use the maximum RGB-channel difference in 8-bit units. The default review
trigger is more than 48 units at at least 10% of sampled crossings. Reports include
counts, fractions, p95 and example coordinates. These are configurable heuristic
thresholds, not generally quality-validated settings for all asset families.

An unchanged natural edge does not create an excess signal. Internal reflection
changes far from the contour do not become boundary seams. A legitimate contrast
change can still trigger REVIEW; PASS means only that this detector did not cross
its threshold. It does not guarantee every seam or displaced liquid surface is absent.

## Semantic/provider extension

`validate_artifact(..., semantic_provider=provider)` accepts a batched, typed
semantic provider. It is disabled by default. The local implementation reuses
`image_visual_qc.encode_qc_image()` and the shared `call_vision_json()` transport,
including the existing Ollama URL and model configuration. See
[SEMANTIC_VALIDATION.md](SEMANTIC_VALIDATION.md) for rule mapping, strict JSON
parsing, confidence policy, evidence persistence and mock-only regressions.

Response contract v2 accepts `requirement_id`, `observed`, `status`, `confidence`
and `evidence` from the model. `expected` is supplied only by the Controller.
Legacy `id` responses remain readable; any legacy `expected` is non-authoritative
and ignored. Unknown, missing, duplicate or conflicting IDs require REVIEW.

For compatibility, `validate_artifact(..., providers={...})` accepts trusted callbacks named
`semantic_lock`, `requested_variable` and `preference`. Each callback receives a
requirement and context (image paths, type/rules/control snapshot), and returns
`{"status": "PASS|REVIEW|FAIL", "evidence": "..."}`. Missing, malformed or unavailable
providers remain REVIEW. Preference results are always non-blocking, even if a
provider reports FAIL. These callbacks are an extension point, not installed models.

New model adapters use the typed interface, not these legacy trusted callbacks.
Qwen-VL may supply counts, coarse component/material identity, perspective and
style-family evidence. It cannot certify exact fill-boundary geometry, subtle
rendering defects or commercial quality. Those remain with deterministic checks,
existing Pack Consistency and human review. Model results never constitute approval.

## Explicit human LOCK review

`verify_series_output()` retains the human checklist and pixel evidence. Its manual
PASS/REVIEW/FAIL is separate from execution status. A negative LOCK review prevents
new work for that item but does not rewrite an already completed GPU job from
SUCCEEDED to FAILED. Automatic findings remain available alongside manual review.
Preferences never become hard locks. Existing tests were updated to assert both
axes, retaining all pixel and semantic failure expectations.

## Real offline regressions

c040 and c041 remain existing, unchanged PNG fixtures. The test suite reads them
when this local session is present; isolated synthetic tests run without them.
Both retain 945,739 protected pixels with zero differences. With current rules,
c040 crosses the boundary-review threshold; c041 does not. Changed reflections
alone do not hard-fail c041. Both retain overall REVIEW because semantic LOCKs
remain unresolved without a provider. With explicitly simulated semantic PASS
evidence, c040 still remains REVIEW (seam), while c041 reaches automatic PASS.
Neither simulation changes the actual session or approves a candidate.

## Validation

```powershell
& .\.venv\Scripts\python.exe -B -m unittest test_preview_pipeline test_refine_pipeline test_qwen_refine test_precision_edit test_mask_provider test_series_production test_series_execution test_asset_validation test_semantic_validation
& .\.venv\Scripts\python.exe -m py_compile asset_validation.py semantic_validation.py image_visual_qc.py test_semantic_validation.py
```
