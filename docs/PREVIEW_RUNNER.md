# Raw session previews

This path generates raw previews only. It does not invoke QC, background
removal, pack production or human approval. `controller.py` is not involved.
No additional Python packages are required.

## API and execution

The session must already contain a proposal from
`production_session.build_proposal()`. Allowed phases are `PROPOSED`,
`PREVIEWING` and `REFINING`. Starting execution changes `PROPOSED` to
`PREVIEWING`; run success never closes or approves the session.

```python
from preview_runner import plan_preview, run_preview

plan = plan_preview("existing_session_id")
result = run_preview("existing_session_id", run_id=plan["run_id"])
```

`plan_preview()` intentionally creates a **new** run. It uses local Ollama to
compose prompts, records all seeds, and writes payload snapshots. It queues no
ComfyUI work. `run_preview()` executes jobs sequentially. Without `run_id`, it
reuses the latest preview run, even when that run has already succeeded; it
creates a plan only if no preview run exists. Repeated execution therefore
does not silently request another set of previews.

Equivalent PowerShell commands (execution starts actual GPU work):

```powershell
& 'python' 'preview_runner.py' existing_session_id --plan-only
& 'python' 'preview_runner.py' existing_session_id --run-id preview_RETURNED_ID
```

Optional arguments: `--recipe sdxl_game_icon_v1`, `--timeout 600` (per job).
CLI exit status is 0 for `PLANNED` or `SUCCEEDED`, 1 for failed/partial runs.
Configuration or session-persistence failures raise an exception.

## Recipe and prompt contract

`config/generation_recipes.json` declares `sdxl_game_icon_v1` with `kind: preview`.
Preview resolution excludes Refine recipes. Existing preview snapshots without
`kind` remain resumable; their generation parameters are unchanged.
Resolution requires both `selected_model=muapi_game_icon` and the exact ordered
stack `[sdxl_base_1_0, muapi_game_icon]`. Workflow-family equality alone never
selects a recipe. `workflow_registry.json` continues to provide the generic
template and node mappings; all 16 execution parameters are supplied explicitly
by the recipe, composed prompts and per-job plan. Strict payload construction
rejects missing mappings instead of silently retaining example defaults.

The tested generation size is 1024x1024. A proposal requesting a different
generation size is rejected rather than silently overridden. Preview count
comes from the proposal, capped at six. Each job has `batch_size=1`, its own
explicit seed and its own ComfyUI prompt ID.

The composer receives the existing proposal classification, prompt profile,
model route and original structured briefing. It does not reclassify or reroute.
The optional `short_direct` policy applies to composition and fidelity review:
concise English phrases, trigger `icon`, at most 60 positive/40 negative words.
Exact repeated comma phrases are removed. Overlong results fail before queueing;
requested properties are never silently truncated. Fidelity review and existing
hard cleanup remain active. Transparency requests are recorded as final intent;
these raw previews use a segmentation-friendly background, without an alpha
guarantee.

## Persistence and resume

Session schema additions are lazy and backward compatible: `generation_runs`
stores the recipe/proposal/context snapshots, composed prompts, effective
settings, jobs and per-job error history. Existing session functions are reused.

Files are relative to the existing `session_path(session_id)` directory:

```text
runs/<run_id>/job_01_payload.json
previews/<run_id>/job_01.png
```

The payload file contains the exact workflow graph sent as `/prompt`'s `prompt`
value. Its canonical JSON SHA-256 detects later edits before submission. Resume
uses this snapshot, not newly read workflow defaults. Candidate settings also
record recipe/model identities, prompts, all generation parameters, job ID,
snapshot reference and original ComfyUI output descriptor. Local `/view` image
bytes are saved via a temporary file before candidate registration.

Before submitting, the job is persisted as `SUBMITTING`. The returned prompt ID
is saved immediately, before waiting. Jobs with a prompt ID are never requeued.
Timeouts and download/storage failures may resume with that same ID. Terminal
execution errors or invalid output counts remain failed; create an explicit
new plan to request new GPU work.

Registration is deduplicated by `(run_id, job_index)` as well as `candidate_id`.
This covers interruption after `add_candidate()` saved but before the job link
was saved. Five successful jobs plus one failed job yield `PARTIAL_FAILED` and
retain all five candidates. Human decisions on existing candidates are untouched.

Preview and Refine runners cannot work on the same session concurrently: the
`.preview.lock` file carries an OS lock released automatically on process exit.
The shared lock lives in `session_lock.py`; durable singleton-job execution is
shared through `generation_job.py`. Candidate policy remains in each runner.
Other callers of `production_session` do not participate in this lock; avoid
editing a session through other code while its runner is active.

## Limits and recovery

- A lost POST response or a crash between server acceptance and local prompt-ID
  persistence cannot be made exactly-once with the current ComfyUI API. Such jobs
  become `SUBMISSION_UNKNOWN` and are not automatically submitted again. Inspect
  ComfyUI history/queue, identify the matching saved payload/output prefix, and
  reconcile that job's `prompt_id` before resuming. No automatic reconciliation
  or cancellation is performed.
- Existing prompt IDs depend on ComfyUI retaining history/output until download.
  Completed local previews no longer depend on the ComfyUI output directory.
- Recipe, proposal or briefing changes require an explicit new plan. Payload
  snapshots are immutable inputs to a run; do not repair them by hand.
- Seeds and payloads reproduce generation inputs. Identical pixels still depend
  on unchanged model weights, ComfyUI/custom-node versions and runtime behavior.
  This integration neither copies nor hashes model weights.

## Offline validation

```powershell
Set-Location <path-to-local-asset-forge>
& '.\.venv\Scripts\python.exe' -B -m unittest -v test_preview_pipeline
```

Tests use temporary sessions, fake image bytes, mocked Ollama/ComfyUI calls and
the real registry/template parameterization. They do not load models or start
GPU jobs.
