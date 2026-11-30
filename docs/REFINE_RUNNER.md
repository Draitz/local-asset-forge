# Refinement: SDXL and explicitly selected experimental Qwen Image Edit

Only `action="more_like_this"` and experimental `action="change_color"` are
supported. The explicit parent supplies its prompts, SDXL Base model, Muapi Game
Icon LoRA and generation baseline. `more_like_this` inherits both prompts exactly;
`change_color` adds deterministic color guidance to the exact parent positive
prompt and inherits the negative prompt unchanged. There is no classification,
LLM prompt composition, QC, background removal, GUI, pack or controller.py integration.

## API

```python
from refine_runner import plan_refine, run_refine

# Offline planning; 0.60 is this recipe's tested more_like_this default (balanced).
plan = plan_refine(
    "existing_session_id",
    parent_candidate_id="explicit_parent_candidate_id",
    denoise=0.60,
    count=3,
)

# Executes real GPU work. Use only when generation is authorized.
result = run_refine(
    "existing_session_id",
    parent_candidate_id="explicit_parent_candidate_id",
    run_id=plan["run_id"],
)
```

`plan_refine()` always creates a new run. `run_refine()` requires that run ID
and its explicit parent; repeating it resumes the same jobs. It never implicitly
plans more work. Call `plan_refine()` again for intentional additional variants.
An explicitly supplied `change_request` is an annotation only: it does not modify
either prompt. For `change_color`, omitting it stores the generated color instruction.
The default remains `sdxl_game_icon_refine_v1`. The experimental Qwen path
requires `recipe_id="qwen_image_edit_2511_refine_v1"` and an explicit edit
instruction; it never participates in automatic selection.

CLI equivalents:

```powershell
# Offline:
python refine_runner.py SESSION --parent CANDIDATE --plan-only --denoise 0.60 --count 3
# Execution/resume (real GPU work):
python refine_runner.py SESSION --parent CANDIDATE --run-id refine_RETURNED_ID
```

Other CLI options: `--action more_like_this|change_color`, `--recipe` and `--change-request`
for planning, `--timeout 600` per job during execution. Plan parameters cannot
be combined with `--run-id`. Exit status is 0 for `PLANNED`/`SUCCEEDED`, 1 for
partial/failed runs. Validation, reference provisioning and durable persistence
errors raise; run-stage errors are saved where a run already exists.

## SDXL parent and recipe contract

Allowed phases: `PREVIEWING`, `REFINING`. Planning leaves the phase unchanged;
execution enters `REFINING`. Approved/batch-ready/closed sessions are rejected.

Parents must have an absolute local single-frame 1024x1024 PNG, complete
generation settings, a consistent seed and an intact payload snapshot/hash.
Their recipe must be `sdxl_game_icon_v1` or `sdxl_game_icon_refine_v1`, with the
matching workflow family and original Game Icon identity. Incompatible or
incomplete parents fail before uploads or GPU submission.

The recipe pins SDXL Base 1.0, `sdxl\game_icon\game-icon.safetensors`, LoRA
strengths 0.8/0.95, 1024x1024, 30 steps, CFG 5.0, `dpmpp_2m_sde`, `karras` and
batch size 1. Parent values must match and are inherited exactly. Both prompts
are copied without trimming, translation or recomposition for `more_like_this`;
the `change_color` positive-prompt extension is described below.

Denoise must be explicitly provided to planning. Its inclusive experimental
range is **0.01–0.99**. These are technical exploration bounds, not a claim of
visual suitability. The recipe labels 0.3 as `experimental_default` solely for
the workflow template's numeric placeholder; the runner never falls back to it.
Each job stores its effective denoise. By default, plans draw fresh, persisted
seeds. For a paired benchmark, pass `seeds=[seed_a, seed_b]` with `count=2`
(CLI: `--seeds SEED_A SEED_B`). Exactly `count` distinct uint64 integers are
required. An explicit list may be reused across separate plans at different
denoise values; order maps to job order. The list is stored as `requested_seeds`,
and every job/payload/candidate retains its seed. Resume uses saved seeds and
rejects seed overrides. Omitting `seeds` retains the previous random behavior.

## Benchmark presets for more_like_this

`generation_recipes.json` stores these recommendations under
`recipes.sdxl_game_icon_refine_v1.denoise_policy.actions.more_like_this`:

| Preset | Denoise | Qualitative validation |
| --- | --- | --- |
| `very_close` | 0.30 | Tested with c002 |
| `close` | 0.45 | Tested with c002 |
| `balanced` | 0.60 | Tested with c002; selected default |
| `creative` | 0.70 | Tested with c002 |

`tested_default_preset` is `balanced`; `tested_default_denoise` is **0.60**.
These are recipe metadata. The API/CLI still requires an explicit numeric
denoise; it does not automatically select a preset or apply a fallback.
Planning snapshots the recipe, including this metadata, with the run.

The real benchmark used **parent c002 for every variant**, in session
`e2e_fantasy_potions_20260922_105427_d044e8fb`, with SDXL Base 1.0 + Muapi Game
Icon, 1024x1024, 30 steps, CFG 5, `dpmpp_2m_sde` / `karras`, LoRA strengths
**model 0.8 / CLIP 0.95**, batch size 1 and unchanged parent prompts.
The six tested stages were **0.30, 0.45, 0.60, 0.65, 0.70 and 0.75**, with
**two distinct seeds per stage**. Direct visual assessment found
**Single Object 12/12**; it did not run the QC pipeline or grant human approval.

All four named presets represent real benchmark stages, each tested with two
distinct seeds against c002, and carry `qualitatively_validated: true`.
Values outside the marked tested presets
remain experimental and are not labelled qualitatively validated, including
the observed comparison stages 0.65 and 0.75. The inclusive allowable
range remains **0.01–0.99**.

These recommendations are specific to **sdxl_game_icon_refine_v1 /
sdxl_img2img** and this benchmark's parent/stack/settings, **not a general SDXL
recommendation**. Two seeds per stage form a small qualitative sample, not a
statistical quality threshold or commercial approval.

The original benchmark artifacts are preserved under
`workspace/project/sessions/e2e_fantasy_potions_20260922_105427_d044e8fb/denoise_benchmark_c002_extended_20260922_100108_8a9cb647`:
`verification.json` records execution checks, `visual_assessment.json` records
the visual comparison, and `vergleich_alle_stufen.html` shows all variants.
Their historical statement that no default had been selected describes the
benchmark run; the user has now selected `balanced` in the recipe above.

## Experimental change_color

This action uses the same `sdxl_game_icon_refine_v1` recipe, `sdxl_img2img`
workflow, reference image handling and singleton jobs. It has no live color
benchmark, qualitatively validated denoise or tested default. The tested
`more_like_this` presets/default do not validate color editing. Denoise must
still be explicitly supplied within 0.01–0.99. No production approval is granted.

Planning requires `target` and `target_color`: nonempty, printable single-line
strings of at most 80 characters each; surrounding spaces are stripped. These
parameters are rejected for `more_like_this`. Other actions remain rejected.

Offline planning example for the requested future c002/red comparison:

```python
color_plan = plan_refine(
    "e2e_fantasy_potions_20260922_105427_d044e8fb",
    parent_candidate_id="e2e_fantasy_potions_20260922_105427_d044e8fb_c002",
    action="change_color",
    target="bottle/liquid color",
    target_color="red",
    denoise=0.45,  # Experimental comparison value, not a tested color default.
    count=2,
)
```

This example is documentation, not an executed plan. CLI planning adds
`--action change_color --target "bottle/liquid color" --target-color red`
to `--plan-only --denoise 0.45 --count 2`. For a separately authorized future
execution/resume, supply the saved run ID, explicit parent and
`action="change_color"` / `--action change_color`. Resume rejects new target,
color, denoise or other plan parameters and does not generate a new prompt.

The recipe's `prompt_policy.actions.change_color` selects
`parent_color_edit_v1` and stores these constraint groups:

| Group | Properties |
| --- | --- |
| LOCK | Basic silhouette, proportions, neck shape, stopper, base, perspective, game-icon style, single object |
| VARIABLE | Primary color |
| PREFERENCE | Reflections, highlights |

The controller places `Change only {target} to {target_color}.` before the
exact parent positive prompt, then appends a short `Keep ...` clause for LOCK
and `Prefer similar ...` for PREFERENCE. Preferences are not converted to locks.
No classifier, model rerouting, translation, color-word replacement or LLM
composer is involved. A free-form `change_request` cannot override the structured
target/color. The parent negative prompt remains byte-for-byte unchanged.

For c002 and red, the resulting positive prompt is:

```text
Change only bottle/liquid color to red. fantasy potion bottle, stylized, 3/4 perspective, transparent background, inventory icon, isolated object, clean margins, readable silhouette Keep basic silhouette, proportions, neck shape, stopper, base, perspective, game-icon style, single object. Prefer similar reflections, highlights.
```

Each color run stores `action_snapshot` and its `action_snapshot_sha256` before
any possible submission. Every resulting candidate receives an independent copy
under `settings`. The snapshot contains `action`, `target`, `target_color`,
`change_request`, `constraints_snapshot` (LOCK/VARIABLE/PREFERENCE),
`parent_positive_prompt`, `parent_negative_prompt`, the actual `positive_prompt`
and `negative_prompt`, `prompt_strategy`, `experimental: true` and
`qualitatively_validated: false`. Existing run/candidate action, change-request,
prompt, generation settings and lineage fields are preserved as well. All data
is present when `add_candidate()` first saves, including if registration is
interrupted afterward.

Resume checks the action snapshot's hash and agreement with the saved action,
change request and effective prompts before provisioning or queuing. It uses
the persisted recipe, action and payload snapshots without rebuilding prompts.
Old `more_like_this` runs require no new metadata. Either supported refine action
may use a compatible child of the other while retaining the original root.
No human approval, candidate selection or QC is performed automatically.

LOCK describes requested preservation, not a guarantee from unmasked SDXL
Img2Img. The text target is not a spatial mask, so unrelated areas may also
change. Existing color terms in a parent prompt are retained and can conflict
with a new color instruction, especially across repeated color edits. The first
c002 prompt contains no explicit color term. Visual preservation and successful
recoloring both require a separately authorized real comparison and human review.

For that first comparison, use **0.30, 0.45 and 0.60**, two seeds per stage,
always directly from c002. This is an experimental comparison chosen from the
existing c002 similarity benchmark, not a validated color recommendation: compare
color uptake with retention of all LOCK properties. Consider **0.70** only as a
later extension if the red change is too weak at lower values; the existing
similarity benchmark already showed greater neck/stopper drift at that level.
Use the same explicit pair of seeds for every stage to compare each seed across
denoise values. Do not select a tested color default before the visual comparison.

## Workflow and registry

### SDXL (unchanged)

`image_refine_sdxl_lora_api.json` uses existing bundled ComfyUI nodes:

```text
LoadImage -> ImageFromBatch(index=0, length=1) -> ImageScale(1024x1024)
          -> VAEEncode -> KSampler -> VAEDecode -> SaveImage
Checkpoint -> Muapi LoRA -> model + CLIP positive/negative conditioning
Checkpoint VAE ----------> VAEEncode + VAEDecode
```

The singleton selector guarantees a one-image latent batch. The parent validator
also rejects animation/multiple frames. ImageScale uses Lanczos with crop disabled;
validated 1024x1024 parents retain their dimensions. No mask or EmptyLatentImage
is used. Alpha preservation is not provided by this RGB/VAE path.

`workflow_registry.json` maps the real checkpoint/LoRA inputs, prompts,
`image.reference -> LoadImage.image`, width/height to ImageScale, and
`image.batch_size -> ImageFromBatch.length`. Sampler and SaveImage inputs are
also mapped. The runner supplies every execution parameter using strict mapping
validation. It contains no workflow-specific node IDs.

### Qwen Image Edit 2511 (explicit experiment)

`qwen_image_edit_2511_refine_v1` supports only `change_color`. Select it explicitly
using `recipe_id` / `--recipe`; `change_color` alone still resolves to SDXL.
The recipe validates SDXL parents through the existing Game Icon contract
(`parent_validation_recipe_id`) and takes execution settings from its own recipe.
It also accepts children of the same Qwen recipe through `compatible_parent_recipes`,
including c027, after checking the Qwen stack, baseline, image contract, action
snapshot, payload and lineage. Selection remains explicit for both parent types.
The selected child becomes the direct parent/reference; the original preview root
is inherited unchanged (for c027: parent c027, root c002). Planning does not promote
a candidate to human approval or select a tested default. A user-requested visual
reference can be marked through the existing `set_candidate_decision(..., "reference")`.

The registry entry `qwen_image_edit_2511` points directly to the existing,
unchanged API workflow:

`workflows/api/image_edit_reference.json`

Its UI source remains:
`workflows/api/image_edit_reference.json`.
The API graph is authoritative; the sampler's linked values override any stale
unlinked UI widget values. With Lightning disabled, those linked values are:

| Parameter | Existing active workflow baseline |
| --- | --- |
| Diffusion model | `qwen_image_edit_2511_int8_convrot.safetensors` |
| Text/image encoder | `qwen_2.5_vl_7b_fp8_scaled.safetensors` (`qwen_image`, default device) |
| VAE | `qwen_image_vae.safetensors` |
| Lightning | Off; lazy model switch bypasses the existing Lightning LoRA branch |
| Steps / CFG | 40 / 4 |
| Sampler / scheduler | `euler` / `simple` |
| Denoise | 1.0, explicitly supplied and pinned for this first experiment |
| Sampling shift | 3.1 |
| CFGNorm | strength 1, `pre_cfg=false` |
| Positive / negative reference method | `index_timestep_zero` |
| Output | PNG, 8-bit, sRGB, `SaveImageAdvanced` |

These are experimental workflow baseline values, not qualitatively validated
production defaults. No tested default or approval is set. No model files,
workflow templates, automatic model/profile routes or SDXL recipes are changed.

```text
LoadImage -> FluxKontextImageScale -> VAEEncode -> KSampler -> VAEDecode -> SaveImageAdvanced
                                 -> Qwen positive/negative image+text conditioning
UNET -> sampling shift -> CFGNorm -> model switch (Lightning off) -> KSampler
```

All mutable inputs, including the shared Lightning toggle and active steps/CFG
primitive nodes, are mapped in `workflow_registry.json`. Executor mappings are
additive and still reject unmapped required parameters. There are no invented
width/height/batch inputs: one validated single-frame 1024x1024 PNG flows through
the existing graph without a repeat/batch node. The recipe's `image_contract`
records batch size 1 and expected 1024x1024 output; registration verifies it.
`FluxKontextImageScale` selects 1024x1024 for a square source, so no size/aspect
change is requested for c002. The Qwen encoder separately scales vision context
to 384x384 internally, while reference latents/output retain 1024x1024. The RGB/VAE
path does not preserve alpha; inspect the actual output background visually.

Example plan (offline until `run_refine` is explicitly called):

```python
instruction = (
    "Change the bottle color from blue to red.\n"
    "Preserve the exact bottle shape, proportions, neck, stopper, base,\n"
    "perspective, composition and game-icon style.\n"
    "Keep a single isolated bottle.\n"
    "Change only the color."
)
plan = plan_refine(
    "e2e_fantasy_potions_20260922_105427_d044e8fb",
    parent_candidate_id="e2e_fantasy_potions_20260922_105427_d044e8fb_c002",
    recipe_id="qwen_image_edit_2511_refine_v1",
    action="change_color", target="bottle/liquid color", target_color="red",
    edit_instruction=instruction, denoise=1.0, count=2,
)
```

The instruction is persisted verbatim. Qwen does not receive the SDXL parent
prompt as added generation text; both parent prompts remain in the action and
parent snapshots for provenance. The effective Qwen negative prompt is empty,
matching its existing reference-conditioned negative branch. `change_request`
defaults to the edit instruction; an explicit annotation does not rewrite it.
The CLI accepts `--edit-instruction` only during planning; SDXL rejects it.

Runs and candidates additionally retain `refine_method`, Qwen `model_ids`,
`edit_instruction`, `image_contract_snapshot`, parent/root IDs, reference path
and SHA256, actual execution parameters, seed, prompt ID, payload/hash, output
descriptor and local image path. The inherited `prompt_profile_id` remains parent
provenance; `action_snapshot.prompt_strategy` identifies the Qwen instruction
path. Qwen metadata is checked against the saved snapshots on resume. Existing
reference upload verification, singleton-job handling, locking, retry/resume,
candidate deduplication and human-decision rules are reused.

### Liquid-color chaining experiment (2026-09-22)

In session `e2e_fantasy_potions_20260922_105427_d044e8fb`, Qwen child c027 was
explicitly chosen and marked as a visual reference. Four further `change_color`
jobs used `target=liquid`, parent c027 and unchanged root c002: two green
(c029/c030) and two violet (c031/c032), with four distinct seeds and the same
workflow baseline. All four jobs and their lineage/payload/image checks succeeded.

Direct visual review found the requested liquid colors in all four outputs while
the glass and components stayed cyan. However, both violet outputs changed the
thin brown outline to a thicker black outline; c029 also changed shading/highlights.
Thus the requested condition that all four results be stable was not met. This
records functional liquid recoloring, not an unrestricted red/green/violet success
or stability validation for the asset family. Prior red-test limitations remain.
No production approval, tested default, automatic routing change or further
parameter experiments were applied.

The seven per-candidate visual checks, exact instructions, seeds, original images
and technical evidence are in
the original experiment report (not included).

## Reference and generation records

Planning writes:

```text
runs/<run_id>/reference.png
runs/<run_id>/job_01_payload.json
```

It persists all seeds, the recipe and parent snapshots, exact prompts, reference
SHA256, parent ID/original path, planned ComfyUI identifier, effective settings,
payloads and their canonical JSON SHA256. `plan_complete` is set only after all
artifacts exist. Incomplete plans require a new plan and cannot queue work.

Before execution the generic executor provisions the immutable reference through
the local ComfyUI `/upload/image` multipart API (`type=input`, `overwrite=false`).
The run-specific identifier is `asset-forge/<session>/<run>/reference.png`.
ComfyUI's response must match it, and a raw `/view?type=input` read must match the
reference SHA256. The upload descriptor is saved before `/prompt` submission.
No existing ComfyUI installation files or unrelated inputs are overwritten.

Successful images are saved atomically in `refinements/<run_id>/job_01.png`.
Candidates keep the existing `path` field and action/change_request/parent/root
fields from `production_session.add_candidate()`. Their settings retain the
executed recipe/workflow, original/source recipe IDs, actual prompts, stack,
parameters, reference identity/path/hash/input name, prompt ID, payload snapshot,
hash and output descriptor. No human decisions are copied or changed.

`add_candidate()` supplies the existing root inheritance: A -> B -> C yields
parent B and root A for C. The runner does not reimplement child root assignment.

## Resume and failures

Preview and Refine use the same `session_lock.py` OS lock, retaining the existing
`.preview.lock` filename. `generation_job.py` shares the existing durable queue,
history, download and candidate-registration sequence. Other direct session API
callers do not participate in this lock.

On every resume, all payload hashes and the durable reference hash are checked.
Parent generation metadata must still match its snapshot; human decision changes
do not invalidate it. Saved payloads and recipe snapshots drive the run, so later
registry changes do not rewrite an existing plan. Resume can restore ComfyUI input
from the durable copy even if the original parent file was subsequently removed.
New plans still require the actual parent file.

Jobs persist `SUBMITTING` before POST and save returned `prompt_id` before waiting.
Existing IDs are never requeued. Registration deduplicates by `(run_id, job_index)`
and candidate ID, including a crash after `add_candidate()` saved. Partial failure
keeps all successful children. Timeouts/download failures can resume; terminal
execution errors require an intentional new plan for further generation.

A lost POST response cannot be made exactly-once with this ComfyUI API. The job
becomes `SUBMISSION_UNKNOWN` and requires reconciliation of its prompt ID before
resume. The runner never guesses or retries that POST automatically. ComfyUI input
files are not deleted on timeout; durable reference copies remain authoritative.

Hashes detect changed reference/payload artifacts, not malicious rewriting of
the session manifest itself. Identical pixels also depend on model files and the
ComfyUI/runtime versions; model weights are neither copied nor hashed here.

## Validation

```powershell
Set-Location <path-to-local-asset-forge>
& '.\.venv\Scripts\python.exe' -B -m unittest -v test_preview_pipeline test_refine_pipeline test_qwen_refine
& '.\.venv\Scripts\python.exe' -B model_router.py
& '.\.venv\Scripts\python.exe' -B prompt_profile_router.py
```

Tests use temporary sessions, synthetic PNG fixtures and mocked network calls.
No live GPU work is part of the tests. Color tests cover required parameters,
actual payload prompts and baseline preservation, action/constraint snapshots,
candidate metadata, mixed-action lineage, resume/idempotence, snapshot tampering,
shared locks, phase guards, CLI planning and preservation of human decisions.
The completed, separately authorized c002 benchmark exercised only
`more_like_this`; it does not validate the new `change_color` action. Color
implementation and tests perform no new generation and leave existing sessions
and generation settings unchanged.

Qwen tests additionally cover explicit-only recipe selection, unchanged SDXL and
preview selection, active switch branches/model stack, real reference connections,
empty negative conditioning, lineage/decisions, complete execution metadata,
strict mappings and saved-payload resume. GPU runs are separate, authorized work;
their original images, instructions and technical/visual reports live in the
session's dedicated experiment directory.
