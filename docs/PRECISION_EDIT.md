# Phase 3C — experimental Precision / Masked Edit

`precision_edit.py` is a separate path. Preview, SDXL `more_like_this`, and the
existing Qwen `change_color` runner/workflow are unchanged. No production approval
or tested default is introduced. The initial proof was CPU-only; the subsequent
live test produced c034/c035 with zero changed protected pixels. The inward-blend
experiment described below reuses existing raw output and performs no GPU work.

## Pixel contract

The parent, source and masks must have identical geometry. Inputs are single-frame
8-bit PNGs; the parent/source may be RGB or RGBA. Masks are separate grayscale L
PNGs. White edits; black preserves. The allowed mask is binary; empty masks fail.
A completely white mask is explicitly flagged with zero protected pixels: its
outside-mask guarantee is vacuous, not evidence of successful preservation.

An optional, separate grayscale blend mask may be soft, but must be exactly zero
outside the allowed mask. No mask resize, inversion, growth, blur or feathering is
performed implicitly. Precomputed origin parameters and the actual mask files are
saved. The controller does not contain an automatic segmentation model.

`compose_png()` composites decoded channels on the CPU with Pillow. The parent is
never passed through a VAE, resized, cropped or color corrected. Final PNGs are
saved and reopened. `pixel_check()` compares all four decoded RGBA channels with
zero tolerance. RGB images acquire opaque alpha for comparison. PNG file bytes
are not used as the pixel-equality criterion; byte hashes protect artifact identity.

Any changed protected pixel fails registration. The exact count and a proof JSON
remain available. The gate checks preservation, not color accuracy or commercial
quality. Human review is still necessary.

## API and persistence

`plan_precision()` performs no HTTP. It takes an explicit parent, mask path,
mask origin/source, target and color. With `source_candidate_id`, it plans an
`offline_composite` from an existing direct Qwen child of that exact parent, or
from the separate raw artifact of a completed Precision GPU candidate. That
candidate remains a source of raw pixels, not the generation parent. The
source's target/color, reference hash, actual prompt and seed must match its
provenance. Without a source candidate it prepares a future ComfyUI plan requiring
an explicit edit instruction and 1–2 distinct integer seeds.

`run_precision(session_id, run_id=..., parent_candidate_id=...)` executes/resumes
an offline plan. ComfyUI execution requires the separate, explicit
`allow_generation=True` argument. It was never enabled against a real server here.
There is no implicit planning or seed generation during resume.

The initial recipe accepts existing `qwen_image_edit_2511_refine_v1` parents. A
Precision result is registered in the Production Session, but feeding that result
back into a generation runner requires a separately defined parent contract;
existing refine routing has deliberately not been expanded in this phase.

Each run has `kind=precision` and an immutable `plan` plus `plan_sha256`. This
snapshot contains the recipe, action, target/color, instruction, parent/root,
effective settings, source provenance, constraints, mask metadata, output roles
and per-job payload digests. Existing session locks and candidate/job matching are
reused. Resume checks durable inputs and snapshots, verifies completed final
images again, and recovers a saved candidate even if the final job link was not
persisted. An uncertain submission is never automatically queued again.

Artifact layout within the session:

```text
runs/<precision_run>/
  parent.png                 # byte-identical durable parent
  allowed_mask.png           # binary permission boundary
  blend_mask.png             # optional, separately hashed
  job_01_payload.json        # saved ComfyUI payload OR offline operation manifest
  raw_source.png             # offline source snapshot only
  source_comfy_payload.json  # original source generation payload, offline mode
precision/<precision_run>/
  job_01_raw.png              # raw Qwen result, never the candidate
  job_01.png                  # final candidate image
  job_01.proof.json           # reloaded RGBA check
```

Candidates retain raw/final/mask/parent paths and hashes, action/target/color,
parent/root, recipe/workflow/model/settings, instruction, constraints, seed,
prompt ID, payload provenance and pixel proof. The offline prompt ID and seed
explicitly refer to the existing source generation, not a new ComfyUI job.
`payload_kind=offline_composite` distinguishes its operation manifest from a
`comfy_api` payload. Existing human decisions, approvals and reference locks are
not modified. New candidates have the normal unapproved defaults.

## Separate future workflow: qwen_masked_edit_v1

The new recipe copies the existing Qwen baseline unchanged: Qwen Image Edit 2511
int8/convrot, Qwen 2.5 VL text encoder, Qwen VAE, 40 steps, CFG 4, Euler/simple,
denoise 1, shift 3.1, CFGNorm 1, Lightning disabled, 1024×1024, batch size 1.

```text
Parent LoadImage ──→ existing Qwen edit graph ──→ raw PNG
       │                           │
       └→ destination              └→ source
Mask LoadImageMask(red) ───────→ ImageCompositeMasked
                                x=0, y=0, resize_source=false
                                      ↓
                                  final PNG
                                      ↓
                          controller decoded RGBA gate
                                      ↓
                              one session candidate
```

The composite destination connects directly to LoadImage, bypassing the Qwen
scale/VAE branch. The existing Qwen workflow is a separate, unchanged file.
Node IDs and output roles are defined only in workflow JSON and the registry.
The executor gains two parameter aliases (mask and raw prefix).
`generation_job.process_job()` gains one optional output-selection callback;
its existing one-image contract remains unchanged for all current callers.
Precision accepts exactly one raw and one final output from the registered
nodes; missing, duplicate, aliased or extra debug outputs fail. Only the final
image proceeds to registration. A transient raw download can resume without
submitting another generation job.

The initial GPU graph accepts opaque RGB parents only, so alpha cannot silently
be lost through ComfyUI LoadImage. The CPU compositor and verification gate already
support RGBA. Extending the GPU parent contract to RGBA needs an explicit tested
alpha-preservation path. ComfyUI float arithmetic and PNG quantization have not
been exercised by this new graph on a real run; the exact acceptance gate remains
mandatory and will reject any discrepancy instead of accepting approximate pixels.

Local LoadImageMask and ImageCompositeMasked implementations were inspected.
ComfyUI at 127.0.0.1:8188 was not running during this task; no service was started.
Before the first live test, start ComfyUI, check registration of all template nodes
(including SaveImageAdvanced), review the mask/instruction, choose explicit seeds
and invoke the saved plan with generation explicitly enabled. No model download
or different model settings are required.

## Real offline proof, 2026-09-23

Session: `e2e_fantasy_potions_20260922_105427_d044e8fb`.
Parent **c027**, existing raw source **c032**, new final candidate **c033**.
Root remains **c002**; parent remains **c027**. Run:
`precision_f54cd4b190a74fdaa85a276a3d0d3a8a` (`SUCCEEDED`, `offline_composite`).

The asset-specific mask selects pixels where `R > G + 12` and `R > B + 12`,
within inclusive x=275..780, y=575..880, then retains only the four-connected
component containing (520,750). This removes the disconnected brown exterior
outline from the initial color selection. The overlay was visually inspected.
The mask is conservative and specifically derived from c027; this does not solve
general liquid segmentation. All transform parameters are recorded as zero/false;
the selection/ROI/seed parameters are retained separately as origin metadata.

- Allowed pixels: **100,877**; protected pixels: **947,699**.
- Changed protected RGBA pixels after PNG reload: **0** — **PASSED**.
- Pixels inside the mask that differ from raw c032: **0**.
- Mask SHA256: `39402b654c3f993c6be775cfd807819bb433699018dded7aca095016ddadfe68`.
- Final SHA256: `954b09d99d6119053e209c5c28380b820ded0f4d54d9142a9c9ef92abba7cd58`.
- Raw SHA256: `6e6aabb56eaa3c112cf6f0b6cfe72e21413c9239028715b981e132d35d942cdf`.
- 33 candidates, 15 runs; previous 32 candidates and 14 runs unchanged.
- Existing human-controlled fields unchanged; c027 remains the visual reference.
- Resume produced no duplicate; new GPU jobs: **0**.

Evidence and comparison sheet:
`workspace/project/sessions/e2e_fantasy_potions_20260922_105427_d044e8fb/precision_proof_c027_c032_20260923`.
`verification.json` contains full durable artifact paths, hashes and counts.
The normal add_candidate call appended one REFINING → REFINING history event.

Visible hard-mask transitions and differences within the mask remain possible.
Pixels outside the mask are protected; semantic mask accuracy remains a human
decision. This proof neither validates every possible mask nor grants production
approval to Qwen edits.

## Offline validation

```powershell
& python -B -m unittest test_preview_pipeline test_refine_pipeline test_qwen_refine test_precision_edit
& python -m py_compile precision_edit.py test_precision_edit.py generation_job.py comfy_executor.py
```

Run from the repository root. Tests block live HTTP. They cover geometry,
binary/empty/full masks, soft-mask containment, hashes/tampering, decoded RGB and
alpha, single-pixel failure, raw/final separation, lineage/human decisions, output
roles, uncertain submissions, download resume and duplicate prevention.

Validation on 2026-09-23: **140 tests passed** (110 existing + 30 Precision tests),
and `py_compile` passed for all four new/changed Python modules. The diff was
reviewed; old recipes/registry entries match their baseline, and preview_runner,
refine_runner and production_session remain byte-identical.

New files: `precision_edit.py`, `test_precision_edit.py`, this document, and
`workflows/api/qwen_masked_edit_v1.json`.
Changed files: `comfy_executor.py`, `generation_job.py`,
`config/generation_recipes.json`, `config/workflow_registry.json`.
Proof artifacts and one new unapproved candidate/run were added to the specified
session. No existing image/model/ComfyUI installation file was modified.

## Inward blend experiment — c034 raw, 2026-09-23

The binary `allowed_edit_mask` is still stored under the existing `allowed_mask`
snapshot key. It is the absolute permission boundary. The separate `blend_mask`
contains weights only; it cannot grant additional permission. The original
allowed PNG and its SHA256 remain unchanged.

`build_blend_mask(allowed_path, destination, erosion=..., feather=...,
expected_allowed_sha256=...)` performs explicit CPU preprocessing with Pillow:

1. Square erosion with radius `erosion` (kernel size `2*erosion+1`). Black padding
   makes the canvas edge a boundary too.
2. Gaussian blur of the eroded mask. Pillow's radius parameter is the Gaussian
   standard deviation in pixels; the implementation uses extended box filters.
3. Multiply by an inward smoothstep ramp over `feather` pixels. Distances use
   square erosion layers, not Euclidean distance. The first allowed boundary
   pixel layer is exactly zero; the deep interior reaches 255.
4. Multiply by the unchanged binary allowed mask. Validate the saved grayscale
   PNG: any nonzero blend weight outside allowed is an error.

Both Gaussian sigma and inward ramp length use the explicit `feather` value in
this version. Thus 2/2, 4/4, 6/6 mean erosion radius / Gaussian sigma and ramp
length. The allowed area never shrinks. Narrow regions that disappear entirely
are rejected instead of silently choosing different parameters. No defaults or
quality presets are selected.

The returned metadata contains algorithm/Pillow version, `erosion`, signed
`grow=-erosion`, `blur`, `feather`, taper semantics, allowed/blend SHA256, geometry,
allowed count, blend-positive count, soft/full-strength counts and protected
count. Pass it with `blend_path` and the optional `blend_metadata` keyword to
`plan_precision()`. The planner verifies hashes/counts against the actual files;
the metadata becomes part of the frozen plan, offline payload and candidate.
Precomputed external blend masks remain supported, with unknown processing
parameters explicitly recorded as null when metadata is not supplied.

Example (CPU-only reuse of an existing GPU result):

```python
metadata = build_blend_mask(allowed_path, blend_path, erosion=2, feather=2,
                            expected_allowed_sha256=known_allowed_hash)
plan = plan_precision(session_id, parent_candidate_id=c027_id,
                      source_candidate_id=c034_id, target="liquid", target_color="violet",
                      mask_path=allowed_path, mask_origin="validated c027 liquid mask",
                      blend_path=blend_path, blend_metadata=metadata)
run_precision(session_id, run_id=plan["run_id"], parent_candidate_id=c027_id)
```

The source job, saved GPU plan/payload, original parent reference, actual raw
path/hash, seed, instruction and lineage are checked. The c034 Final is not used
as input. Precision results still cannot be generation parents; this extension
only enables offline blending of a previously generated raw artifact. Resume
uses durable mask/raw/parent PNGs, never recomputes a blend or submits a new job.

All three real variants reuse **c034 raw**, parent **c027**, root **c002**, and the
same source seed/prompt. New candidates point to separate Final PNGs. Original
c034/c035 and all earlier candidates/runs remain unchanged.

| Variant | Candidate | Erosion / feather | Allowed | Blend > 0 | Blend = 255 | Protected differences |
|---|---|---|---:|---:|---:|---:|
| A | c036 | 2 / 2 px | 100,877 | 99,426 | 91,807 | 0 |
| B | c037 | 4 / 4 px | 100,877 | 99,426 | 83,307 | 0 |
| C | c038 | 6 / 6 px | 100,877 | 99,426 | 75,170 | 0 |

Every final PNG was saved, reloaded and checked over **947,699 protected RGBA
pixels**, with **zero** deviations. The original pixel gate, mask validator,
compositor, run/resume implementation, workflows, recipes and other runners are
unchanged. Blend metadata is stored separately from the existing allowed-mask
metadata, whose transform parameters correctly remain zero.

Visual result: transitions are smoother, but the grey/pink corner patches remain
where the unchanged allowed boundary protects them. Wider blending mixes more
red parent liquid into the edge, broadening the warm rim rather than removing it.
The area with full violet source strength decreases as feather increases, while
the permitted geometry is unchanged. No variant is declared a winner or an
approved production solution. Removing protected color remnants would require
a separately reviewed change of mask permission, outside this experiment.

Evidence, per-variant hashes and comparison/edge sheets:
`workspace/project/sessions/e2e_fantasy_potions_20260922_105427_d044e8fb/precision_blend_c034_20260923_01`.

Validation: **152 offline tests passed** (all 140 existing tests plus 12 new blend
and raw-reuse tests), and `py_compile` passed for `precision_edit.py` and
`test_precision_edit.py`. New tests cover boundary/holes, monotone soft ramps,
alpha, deterministic hashes, tampering, durable resume, original-parent lineage
and separate GPU blend/allowed inputs. The real experiment blocked all HTTP and
GPU submission calls; resume produced no duplicates. No production approval.

## Mask providers — manual, color_seed, sam_points

`mask_provider.py` normalizes local mask proposals before Precision planning:

```text
manual / color_seed / sam_points
  -> allowed_edit_mask.png + mask_manifest.json
  -> validate_mask(parent ID, parent hash, mask hash, geometry, binary/nonempty)
  -> optional existing internal blend mask
  -> unchanged composite + exact decoded RGBA gate
```

All providers emit single-frame 8-bit grayscale PNGs, binary 0/255, original
parent geometry, white=edit. No resize or implicit morphology is performed.
The provider applies explicitly recorded inversion followed by `>= threshold`
(default 128). Empty masks and wrong sizes fail. Full masks remain explicitly
flagged with zero protected pixels, matching the existing Precision contract.

The immutable manifest binds the allowed mask to **both** Parent Candidate ID and
Parent Image SHA256. It includes origin, source metadata, durable path/SHA256,
dimensions, encoding/convention, threshold/invert and grow/erosion/feather
(all zero for these initial providers). Its canonical metadata digest also catches
accidental provenance edits. Validation establishes technical integrity, not
semantic correctness; every proposal has `REQUIRES_HUMAN_REVIEW` status.

```python
from mask_provider import provide_mask

bundle = provide_mask(
    "manual", parent_candidate_id=c027_id, parent_image_path=parent_path,
    parent_image_sha256=known_parent_hash, output_directory=mask_directory,
    mask_origin="Manually traced liquid reference",
    options={"path": manual_png, "sha256": known_manual_hash,
             "annotations": {"method": "manual polygon"}},
)
run = plan_precision(
    session_id, parent_candidate_id=c027_id, source_candidate_id=c034_id,
    target="liquid", target_color="violet", mask_bundle=bundle,
)
run_precision(session_id, run_id=run["run_id"], parent_candidate_id=c027_id)
```

The previous `mask_path`/`mask_origin` API remains supported, including old run
snapshots. A provider bundle must not be mixed with legacy mask arguments.
Planning copies the normalized allowed PNG into the existing durable run directory
and freezes the relocated provider manifest. Provenance is retained in the plan,
candidate settings and offline payload mask metadata. Resume validates the saved
copy; it neither reruns segmentation nor depends on the original import/provider
directory. The original mask validator, compositor, pixel gate and run executor
are unchanged. Preview, Refine, Qwen recipes/workflows and human decisions are
unchanged.

Provider-specific options:

- **manual:** an explicit 8-bit L PNG `path` and `sha256`; optional JSON
  `annotations` for tracing/painting provenance. The original input is snapshotted.
- **color_seed:** integer `seed=[x,y]`, inclusive `roi=[left,top,right,bottom]`,
  optional `red_green_margin` and `red_blue_margin` (both default 12). The existing
  `R>G+margin && R>B+margin` selection retains only the four-connected component
  containing the seed. This version is a red-dominance color selector, not an
  arbitrary-color segmentation model. No Grow/Feather tuning was added.
- **sam_points:** explicit existing `python_executable` and `checkpoint`,
  `positive_points=[[x,y],...]` and `negative_points=[[x,y],...]`. The small
  `sam_points_worker.py` adapter uses the installed `segment_anything.SamPredictor`
  API in its own local runtime. ViT-B runs on **CPU**, with one output mask,
  no morphology and no automatic quality acceptance. Checkpoint SHA256, points,
  source request, predicted score and runtime versions are retained. Identical
  requests reuse their hashed mask; a changed checkpoint is rejected. No package
  installation, model download, ComfyUI queue or image-generation model is used.

The local SAM stack was verified at
`<ComfyUI install>\models\sams\sam_vit_b_01ec64.pth` (375,042,383 bytes), using
`<ComfyUI install>\.venv\Scripts\python.exe`. Impact Pack also exposes SAMLoader
and `/sam/detect` through the same installed library. The CPU adapter avoids
coupling the controller to the server's shared mutable SAM preview state.

### Manual reference proof and comparison, 2026-09-23

Parent c027 / root c002 / raw c034. Manual polygon additions correct the missing
corner/rim area of the original mask; two individually inspected cyan boundary
pixels are explicitly excluded. Points and corrections are stored as annotations.
This is a manually constructed comparison reference, not a human production approval.
No blend is used for this coverage reference; no further morphology experiment.

Final **c039** uses 102,837 allowed pixels and preserves **945,739 protected RGBA
pixels with zero differences** after PNG reload. Raw remains separate; c039 points
to Final. All earlier candidates/runs and human fields remain unchanged; resume
adds no duplicate. The upper residual patches are substantially reduced. A very
fine warm boundary is still visible at the bottom under magnification, so complete
absence of a seam is not claimed.

| Proposal | IoU vs manual | Missing allowed | Excess allowed | Excess on cyan-color proxy |
|---|---:|---:|---:|---:|
| SAM points, one CPU pass | 0.882614 | 12,046 | 29 | 14 |
| Original color_seed | 0.980941 | 1,960 | 0 | 0 |

The cyan diagnostic is `G-R>=12 && B-R>=12` in the Parent, not a complete semantic
annotation of every glass pixel. SAM misses much of the transparent liquid rim;
its predicted score (~0.9696) does not replace measured overlap or visual review.
SAM was not accepted or used to create a candidate. Color-seed output is
pixel-identical to the original validated mask and still misses the known corners.

Evidence, masks, annotations, individual difference masks and comparisons:
`workspace/project/sessions/e2e_fantasy_potions_20260922_105427_d044e8fb/precision_mask_providers_c027_20260923_01`.

For an initial GUI, prioritize manual import/painting/polygon correction, then
SAM points as an editable suggestion, with color_seed as a simple fallback for
well-separated colors. On this asset specifically, the existing color selection
is a closer starting point than this SAM result. No GUI is implemented here.
