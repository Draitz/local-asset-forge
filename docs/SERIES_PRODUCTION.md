# Approved test types and controlled series execution

Planning remains offline. The Series adapter can now consume saved plans through
the existing Precision executor, with GPU work gated by `allow_generation=True`.
No QC or automatic output approval is performed.
The existing `approve_asset_type()` and `load_approved_type()` own type storage;
there is no parallel type registry.

## Explicit type approval

`production_session.approve_asset_type()` now requires a `human_approval` record:

```python
human_approval = {
    "approved": True,
    "approved_by": "user",
    "source": "explicit_user_request",
    "scope": "test_asset_type_and_controlled_series_planning",
    "note": "User explicitly approves this test family, not future outputs.",
}
```

Callers must supply this explicitly; omitting it fails instead of implicitly
assigning human approval. The type's existing `human_approved=True` field records
that explicit instruction. It does not change any candidate's decision or the
approval status of a generation recipe. The existing session transition to
`TYPE_APPROVED` and `approved_type_id` remain the authoritative link.

Additional optional approval arguments identify the primary/root, label family
references, attach validation notes and freeze a parent-bound mask reference.
Schema 1.1 retains `control.lock`, `control.variable` and `control.preference` as
separate, disjoint structures. Preferences are never promoted into locks.

References must exist as valid PNGs, with consistent root-to-candidate lineage.
The type stores durable reference/root PNG copies, hashes, dimensions, seed,
candidate/generation settings, recipe/workflow IDs, original payload copies and
available historical recipe snapshots. A canonical type snapshot digest prevents
silent edits. An existing type ID cannot be overwritten.

Storage still uses:

```text
asset_types/<type_id>.json
asset_types/<type_id>/references/<candidate_id>.png
asset_types/<type_id>/references/<candidate_id>_payload.json
asset_types/<type_id>/allowed_liquid_reference.png
```

## Planner

```python
from series_production import plan_series

plan = plan_series(
    session_id,
    asset_type_id="af_fantasy_potion_bottle_type_a",
    variable="liquid_color",
    values=["red", "green", "violet"],
    seeds=[5273902101, 5273902102, 5273902103],
    mask_bundle=approved_type["mask_reference"],
)
```

`liquid_color` is the only implemented series variable, even when the type lists
other future variables. Planning takes 1..6 distinct values with explicit distinct
64-bit seeds; each job has batch size 1. It resolves `qwen_masked_edit_v1` from the
existing recipe registry. The registry/executor builds the actual Comfy API
payload; business logic contains no workflow node IDs.

Every job uses the approved type's **Primary Reference**, never a previous variant
or an auxiliary family reference. The planner verifies current candidate metadata
and lineage against the approved snapshot and validates the existing Qwen parent
contract. The durable type PNG supplies the planned image bytes.

All existing mask providers are supported through the same normalized bundle:
`manual`, `color_seed`, `sam_points`. Planning does not recompute masks or run SAM.
The selected mask must be parent-bound, binary, nonempty, retain protected pixels,
and be a subset of the type's frozen liquid boundary. Exposing additional glass
pixels fails planning. Thus the previously tested uncorrected SAM proposal with
29 excess pixels cannot be silently used for this type.

The saved plan contains the full approved-type/control snapshot, recipe/settings,
workflow definition and output roles, durable parent/mask/provider snapshot, and
singleton job records with:

- asset type, primary reference, root and parent lineage;
- requested variable/value, recipe/workflow, mask provider/hash;
- actual edit instruction, positive/negative prompt, seed, batch size;
- immutable Comfy payload path/digest;
- mutable output status, prompt/candidate IDs and raw/final paths, initially empty.

No inherited image-generation prompt is recomposed. A direct liquid edit instruction
is generated from the requested color and type LOCK/PREFERENCE descriptions.
Changing potion function or potion variant is explicitly rejected in this phase.

Plans are stored under `sessions/<session>/series/<series_id>/series_plan.json`,
with a small `series_plans` index in the existing session. The immutable `plan`
and its digest are separate from mutable output/check results. Session phase stays
`TYPE_APPROVED`; no generation runs or candidates are added. Loading verifies type,
reference, mask, payload and job snapshots without rerouting or rebuilding them.

## LOCK policy without QC

`verify_series_output()` is the explicit offline LOCK-review interface.
It checks separate raw/final files and exact protected RGBA equality after loading
the saved PNG. A violation gives validation **FAIL** without rewriting technical
execution status. Precision's pre-registration pixel gate still fails the actual
generation job when a protected pixel, including alpha, differs.

Pixel equality outside the mask does not establish every semantic LOCK inside it.
For example, an edit could move the liquid surface within the permitted region.
Every semantic LOCK therefore needs an explicit human checklist:

```python
lock_review = {
    "source": "human",
    "reviewer": "reviewer identity",
    "checks": {lock_key: True for lock_key in approved_type["control"]["lock"]},
}
```

The example shows the data shape, not permission to infer checks automatically.
A reported violation gives `manual_validation.status=FAIL`. Missing review leaves
`lock_review_status=AWAITING_LOCK_REVIEW`; a complete positive review sets that field
to `LOCKS_VERIFIED_UNAPPROVED`. The review itself does not register a candidate or set
`HUMAN_APPROVED`. For generated jobs it must use their registered raw/final pair.
A failed review blocks new work for that item; a positive review remains separately
recorded. Preferences are excluded. No QC models are called.

Technical generation success and semantic review are separate: the adapter records
`SUCCEEDED` after Precision's exact pixel gate and candidate registration, while
`lock_review_status` remains `AWAITING_LOCK_REVIEW`. This is an unapproved candidate,
not a claim that semantic LOCKs inside the allowed region were automatically proved.

## Recorded test family

- Type: `af_fantasy_potion_bottle_type_a`
- Name: Asset Forge Fantasy Potion Bottle Type A
- Session: `e2e_fantasy_potions_20260922_105427_d044e8fb`
- Root c002; Primary c027; family c030 green and c039 violet
- Three planned jobs: red / green / violet, directly from c027
- Mask: manual gold reference, SHA256
  `50a2adc866c544c714ca2fabe07c0cd81758fa86fba697bbc006633200cc6c18`
- Recipe/workflow: `qwen_masked_edit_v1`, generation settings unchanged

The type documents Manual as the quality reference and Color Seed as the closest
automatic starting point in this specific family validation. SAM remains a
configurable proposal source, requiring correction if it exceeds the type boundary.
These findings are not general recommendations about model quality.

## Execution adapter

```python
from series_production import run_series, resume_series

# No HTTP/GPU: reuse the red reference and prepare two durable Precision jobs.
run = run_series(session_id, series_id=series_id)

# Only after explicit authorization for the real run:
run = run_series(session_id, series_id=series_id, allow_generation=True, timeout=600)
run = resume_series(session_id, series_id=series_id, allow_generation=True, timeout=600)
```

`run_series()` and `resume_series()` use the same durable path under the existing
session lock. Each item reloads explicit type approval and validates the session,
primary reference, hashes, lineage, VARIABLE/LOCK contract, recipe, workflow and
normalized mask provider. Changes to a frozen recipe/workflow require a new plan;
execution never silently reroutes or rebuilds payloads.

The adapter maps a generated item to a deterministic singleton Precision run and
uses its already saved API payload, parent and mask. The shared Precision execution
function handles uploads, queue/history, downloads, raw/final separation, exact
RGBA gate and candidate registration. No second queue engine was introduced.
The immutable plan's original `execution.mode=planning_only` describes its creation;
runtime outcomes are separate in each job's `execution` record.

Normal Preview/Refine/Precision entry points retain their phase restrictions. Only
the fully validated Series binding permits candidate registration while preserving
`TYPE_APPROVED` or `BATCH_READY`. Candidates carry `series_binding` and the complete
type control snapshot; parent remains Primary and root remains c002. Human decisions
and recipe production-approval flags are not modified.

### Reference reuse

If the requested `liquid_color` already occurs in the frozen primary's structured
`change_color(target=liquid)` metadata, the item becomes `REUSED_REFERENCE`.
For this validated family, c027's recorded `deep red` is treated as the user-defined
series value `red`. No image classifier or arbitrary color alias inference is used.
Targets such as `bottle/liquid color` do not qualify for this reuse rule.

The result points to the existing candidate and its image. No Precision run,
candidate, prompt ID, new seed or new lineage is created for that item. The immutable
old plan retains its unused *planned* seed; actual `job.execution.seed` and
`job.execution.prompt_id` are null. The source metadata and reuse reason are recorded.
Green and violet independently start from c027, never from another series output.

### Runtime metadata and resume

Every `job.execution` stores `series_run_id`, `series_job_id`, `asset_type_id`,
`requested_variable`, `requested_value`, `reference_candidate_id`, `root_candidate_id`,
`execution_mode`, `recipe_id`, `mask_provider`, `mask_sha256`, actual seed/prompt ID,
`resulting_candidate_id`, `final_image_path`, status and error. Generated items also
store their deterministic `precision_run_id`. Existing top-level candidate/prompt/
raw/final/output-status fields remain synchronized with Precision.

Precision state is authoritative after a crash: the adapter recovers a saved run or
candidate even when the Series file was not updated. Existing prompt IDs resume
history/download without another queue call. Unknown POST outcomes remain
`SUBMISSION_UNKNOWN` and require explicit reconciliation, never automatic requeue.
Retryable downloads/timeouts retain their prompt IDs. Permanent generation/pixel-gate
failures remain failed; completed siblings are retained (`PARTIAL_FAILED`). Visual
LOCK failures live on the independent validation axis. Persistence errors
stop execution before any further job. `SUCCEEDED` never implies `HUMAN_APPROVED`.

## Before the first real series run

The adapter is implemented and offline-tested. Explicitly authorize the small GPU
test and ensure local ComfyUI is available. The current saved plan was validated
read-only, including hashes and the red reuse rule; this implementation task did
not run it or change the real session/type/plan. Expected GPU count: **two**, for
green and violet. Review their semantic LOCKs afterwards. No new models, GUI or QC
integration are required.

Post-generation validation is now attached as `validation.status` on jobs/runs.
See [ASSET_VALIDATION.md](ASSET_VALIDATION.md) for type-driven checks, rules,
boundary-seam heuristics and the separate PASS/REVIEW/FAIL contract. Automatic
validation cannot assign human approval or overwrite technical SUCCEEDED states.

## Tests

Run from the repository root:

```powershell
& .\.venv\Scripts\python.exe -B -m unittest test_preview_pipeline test_refine_pipeline test_qwen_refine test_precision_edit test_mask_provider test_series_production test_series_execution
& .\.venv\Scripts\python.exe -m py_compile production_session.py precision_edit.py series_production.py test_series_execution.py
```

The new tests cover explicit type approval, durable provenance, separated controls,
missing/cyclic references, overwrite prevention, allowed/unsupported variables,
primary-only lineage, Precision routing, all mask-provider labels, mask-boundary
violations, pixel/alpha and semantic LOCK failures, missing review, raw/final
separation, snapshot tampering and unchanged candidate/human decisions.

Adapter tests run real Precision control flow against synthetic PNGs and mocked
Comfy transport; live HTTP is blocked. They additionally cover reference reuse,
singleton registration, approved-phase preservation, resume/crash recovery,
uncertain submissions, retries, partial failure and persistent semantic LOCK failures.
