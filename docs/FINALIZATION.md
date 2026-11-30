# Candidate Finalization (offline/mock integration)

`finalize_asset.py` owns one candidate's finalization. It does not run pack
ranking, pack consistency, approval or export. Importing or planning does not
contact ComfyUI/Ollama or load models.

An additional explicit `plan_background_strategy()` API now returns a read-only
strategy proposal through the same source-validation gate. It does not create a
run or replace the existing BiRefNet execution/resume path. See
[BACKGROUND_STRATEGIES.md](BACKGROUND_STRATEGIES.md) for native alpha, controlled
solid matting, semantic removal and background retention. BiRefNet remains a
specialized capability, not the new resolver's universal default.

## API and input gate

```python
from finalize_asset import plan_finalization, run_finalization

# Offline; use the full persisted Production Candidate ID.
run = plan_finalization(session_id, candidate_id)

# ONLY in a separately authorized live task: BiRefNet and Qwen-VL may use GPU.
run = run_finalization(session_id, run["run_id"], allow_processing=True)
# Resume with the same session_id/run_id. Default allow_processing=False rejects execution.
```

The candidate must have a persisted `validation.status == PASS`. The adapter
resolves existing `generation_runs[*].jobs[*].validation` pointers, including
series bindings. If the candidate has `current_validation`, that versioned
report is authoritative and supersedes the historical generation-time pointers;
its candidate/revision binding must match. Invalid CURRENT evidence never falls
back to an older report. Without CURRENT, every candidate binding must be PASS. It verifies the
canonical report digest, aggregate checks, source path and source SHA256, and
the Approved Type's explicit approval, snapshot and requirement definitions.
REVIEW, FAIL, missing/stale evidence and conflicting reports are rejected.
There is no override. Both planning and resume check this gate.

The source Validation Report remains immutable. Its protected-pixel and other
deterministic checks describe the generated source, not the new alpha PNG.
Background removal intentionally changes background/alpha pixels. Finalization
therefore creates separate evidence and never rewrites that earlier validation.

## Existing background-removal workflow

Registry ID: `image_background_remove`, method BiRefNet, local model
`birefnet.safetensors`. Template:
`workflows/api/image_background_remove.json`.

This is the same LoadImage -> RemoveBackground -> InvertMask ->
JoinImageWithAlpha -> SaveImage workflow used by
`executor_remove_background.py`. Its template and installed nodes are unchanged.
`recipe_id` is null: no generation recipe is invented for this existing workflow.
The registry snapshot, workflow ID, model name, template digest and fully
parameterized payload snapshot identify the execution.

The legacy one-shot executor owns its own upload/queue/wait/cleanup and cannot
resume safely. Finalization instead reuses `comfy_executor.provision_image`,
`build_workflow_payload`, and `generation_job.process_job`. Node mappings and
the final output role live in `workflow_registry.json`, never business logic.
Preview/mask outputs from the workflow are excluded by the registered final role.

## Artifacts and states

`session.finalization_runs` is added lazily. Each run is also the finalized
asset record, avoiding a second asset catalogue. It stores source candidate,
type, lineage, source hash, report references, frozen plan/digest, workflow
metadata, prompt ID, payload snapshot, background output/hash, final image/hash,
alpha statistics, QC results, QC cache/history, timestamps and errors.

Files live under `<session>/finalization/<run_id>/`:

- `background_payload.json`: immutable ComfyUI API payload.
- `job_01.png`: original downloaded BiRefNet result (hash protected).
- `final.png`: independent durable delivery copy, used by both QC stages.

The source candidate and its raw image are retained. No new Production Candidate
is registered. Existing phase, lineage, generation status, candidate decisions,
Approved Type and Validation Reports are untouched. No base64 image payload is
stored in manifests (the existing vision transport encodes only in memory).

`finalization.status` follows:

`PLANNED -> BACKGROUND_REMOVING -> BACKGROUND_READY -> QC_RUNNING`

- Background/technical errors or hard semantic FAIL: `FAILED`.
- Technical WARN, semantic REVIEW/UNRESOLVED, ambiguous/low-confidence evidence
  or unavailable provider: `REVIEW`.
- All automatic checks PASS: `QC_PASS -> READY_FOR_HUMAN_REVIEW`.

The background job independently keeps its execution status, e.g. SUCCEEDED
even if subsequent QC fails. `human_approved` starts false and is never changed
by this layer. READY_FOR_HUMAN_REVIEW is neither approval nor export readiness.

## QC adapters

Technical QC calls the existing `image_qc.technical_qc` on **final.png** with the
Approved Type's classification (explicit briefing category is the fallback).
Existing Inventory/UI Icon profiles check PNG, resolution, aspect ratio,
alpha, visible-content bounding box and transparent margins. Original technical
results keep PASS/WARN/FAIL; WARN maps to finalization REVIEW. All categories
also require the requested PNG-with-alpha delivery contract, including profiles
that ordinarily accept RGB/JPEG. No sharpness, aesthetic or sales metric is added.

`finalization_semantic_qc.py` is a small adapter over `semantic_validation.evaluate`
and `LocalQwenSemanticProvider`. Those already use `image_visual_qc`'s local
model, image encoder and JSON transport. It compares the validated source with
the final alpha image and reuses the controller's typed semantic requirements.
Additional finalization requirements check subject identity, subject count,
preservation of main parts and absence of major artifacts. Single-object
requirements remain type/source driven; environments are not forced to one object.

The adapter uses existing visual-profile hard-fail flags for the corresponding
structural failures and the existing semantic confidence/ambiguity policy.
Preferences remain nonblocking. `expected` is controller owned, and the v2
requirement-ID parser handles duplicates, omissions and malformed responses.
There is no professional-finish/commercial-readiness prompt or scoring. The
older `visual_qc()` two-part commercial-quality evaluation is deliberately not
invoked. No existing QC/provider implementation is changed.

## Resume and failures

- Shared `session_lock` excludes concurrent generation/finalization runners.
- Candidate/source/report bindings identify an existing run on repeated planning.
- A persisted prompt ID is waited/downloaded, never submitted again.
- Uncertain POST outcome stays SUBMISSION_UNKNOWN; finalization becomes FAILED
  pending explicit reconciliation, following the shared transport policy.
- Completed background bytes are reused. Missing downloads can be fetched from
  the same prompt's history; no repeat generation is needed.
- The original background output's hash is fixed. A modified original fails.
- QC is cached by final/source hashes, profiles/requirements, provider/model
  identity and adapter version. A changed final file invalidates both QC results,
  preserves previous evidence in `qc_history`, and runs QC on the new bytes.
- Provider outages become REVIEW with error evidence; resume retries semantic
  QC only. Valid semantic REVIEW/FAIL evidence is cached for unchanged inputs.
- Input hashes are rechecked after semantic evaluation. Session persistence
  failures stop execution immediately rather than risking an untracked job.

No new model-fingerprint service is added: replacing weights behind an unchanged
model identifier is not detected by the QC cache. A new model ID/version is
required for a distinct cached evaluation. Finalization has no automatic retry
of definitively failed ComfyUI jobs.

## Separate pack stage (documented, not executed here)

For a later pack adapter, consume only finalized artifacts with current matching
SHA256, valid PASS QC and READY_FOR_HUMAN_REVIEW. Reuse their QC records.

1. At least two comparable finalized candidates: call
   `quality_gate.reward_rank(prompt, image_paths)` directly for relative ranking.
   Never force a singleton score or treat rank as approval.
2. With at least two suitable finalized anchors, call
   `pack_consistency.build_pack_reference` and `evaluate_pack_consistency` for
   geometry, then `pack_style_consistency.clip_style_consistency` for soft style
   evidence. `evaluate_pack_consistency_v2` already combines these stages.
3. Geometry may reject; CLIP disagreement can request review, never independently
   hard-reject. Present the result for Pack Review.

Do not call `quality_gate.evaluate_candidates` here: it repeats technical/visual
QC and couples correctness with the older commercial-quality evaluation before
ImageReward. Direct calls to its ranking bridge avoid both duplicate QC and
invented production-quality scores. The existing ImageReward/CLIP scripts already
use local QC environments and offline model loading.

## Existing Pack Manager transition (no migration in this task)

Production Candidate -> Finalization Run/Finalized Asset -> Pack Candidate ->
Pack Consistency -> explicit Human Approval -> Export Ready.

A future small importer should use `pack_manager.add_candidate` with **final.png**,
retain session/candidate/finalization IDs and SHA256 provenance, and attach cached
technical and semantic-only evidence via `record_candidate_result`. That storage
accepts dictionaries; mark the `visual_qc` payload's stage/scope as semantic-only
instead of fabricating the old production score fields. Consumers needing those
old fields require an explicit adapter, not another Qwen evaluation.

Replay existing state transitions with verified evidence:
GENERATED -> TECHNICAL_PASS -> SEMANTIC_PASS -> RANKED -> PACK_CONSISTENT/REVIEW.
Wait for a real comparison set before the RANKED transition. Store ranking and
consistency in their existing candidate fields. Only an explicit human action
calls `approve_asset`; only then may `mark_export_ready` perform the existing
HUMAN_APPROVED -> EXPORT_READY transition. There is no parallel pack state machine.

## Offline verification and next live test

`test_finalize_asset.py` uses temporary sessions/types, synthetic PNGs, real
technical QC and mocked ComfyUI/semantic inference. HTTP and model subprocesses
are blocked. Run the full existing Preview/Refine/Precision/Series/Validation
suite together with these tests and py_compile the new Python files.

Next live task: select a candidate whose **persisted** validation is PASS,
preflight the local ComfyUI workflow/model and local Qwen service, plan one
finalization, explicitly allow processing, then inspect the alpha edge, retained
main parts and saved QC evidence. A previous offline replay alone does not
upgrade a persisted REVIEW report to PASS.

BiRefNet and Qwen-VL inference are PC/GPU-heavy and should run sequentially with
attention to local VRAM occupancy. File hashing, PNG writes and technical QC are
CPU/disk work. Later ImageReward and CLIP belong to a separately authorized pack
run and can also load GPU models. No such inference, downloads or production
session changes were performed during this implementation.
