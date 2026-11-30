"""Session-owned raw previews. No QC, postprocessing or human decisions.

plan_preview(session_id) explicitly creates a new persisted plan.
run_preview(session_id, run_id=...) executes/resumes that plan. Without a run_id
it reuses the latest preview run, creating one only if none exists.
"""

from __future__ import annotations

import argparse
import copy
import json
import secrets
import uuid
from pathlib import Path

import comfy_executor as comfy
import image_prompt_composer as composer
import production_session as sessions
from session_lock import session_lock as _session_lock
from generation_job import (
    SessionPersistenceError, GenerationOutputError,
    save as _save, error as _error, payload_digest as _payload_digest, process_job,
)


RECIPE_PATH = Path(__file__).resolve().parent / "config" / "generation_recipes.json"


class PreviewOutputError(GenerationOutputError):
    """Retain the existing preview error type in persisted job failures."""


def _validate_session(session):
    if not session.get("proposal"):
        raise ValueError("Preview requires an existing proposal; call build_proposal first.")
    if session.get("phase") not in {"PROPOSED", "PREVIEWING", "REFINING"}:
        raise ValueError(f"Preview is not allowed in session phase {session.get('phase')!r}.")


def resolve_recipe(proposal, recipe_id=None):
    recipes = comfy.read_json(RECIPE_PATH)["recipes"]
    route = proposal.get("model_route") or {}
    if recipe_id is not None and recipe_id not in recipes:
        raise ValueError(f"Unknown generation recipe: {recipe_id}")
    candidates = [recipes[recipe_id]] if recipe_id else list(recipes.values())
    matches = [
        recipe for recipe in candidates
        if recipe.get("kind", "preview") == "preview"
        and route.get("selected_model") == recipe["model_route"]["selected_model"]
        and route.get("stack") == recipe["model_route"]["stack"]
    ]
    if len(matches) != 1:
        raise ValueError(
            "Unsupported or ambiguous model stack for preview: "
            f"selected_model={route.get('selected_model')!r}, stack={route.get('stack')!r}"
        )
    return copy.deepcopy(matches[0])


def build_preview_context(session, recipe):
    """Use the existing proposal; never reclassify or invoke plan-mode routing."""
    proposal = session["proposal"]
    profile = copy.deepcopy(proposal["prompt_profile"])
    profile.pop("match", None)
    if profile.get("id") != proposal["prompt_profile_id"]:
        raise ValueError("Proposal prompt profile ID is inconsistent.")
    route = copy.deepcopy(proposal["model_route"])
    return {
        "user_request": session["briefing"]["user_request"],
        "structured_briefing": copy.deepcopy(session["briefing"]),
        "classification": copy.deepcopy(proposal["classification"]),
        "classification_sources": copy.deepcopy(proposal.get("classification_sources")),
        "prompt_profile": profile,
        "model_route": route,
        "routing": {
            "model": route["selected_model"],
            "model_stack": route["stack"],
            "routing_mode": route.get("mode"),
            "prompt_profile": proposal["prompt_profile_id"],
            "workflow": recipe["workflow_id"],
            "recipe_id": recipe["recipe_id"],
        },
        "prompt_policy": copy.deepcopy(recipe["prompt_policy"]),
        "preview_stage": "raw_preview",
    }


def _plan(session, recipe_id):
    _validate_session(session)
    proposal = session["proposal"]
    recipe = resolve_recipe(proposal, recipe_id)
    suggestion = proposal["workflow_suggestion"]
    if suggestion.get("workflow_family") != recipe["workflow_family"]:
        raise ValueError("Proposal workflow family does not match the generation recipe.")
    size = suggestion.get("generation_size")
    if size != recipe["settings"]["width"] or size != recipe["settings"]["height"]:
        raise ValueError("This recipe supports only 1024x1024 raw previews.")
    count = suggestion.get("preview_count")
    if type(count) is not int or count < 1:
        raise ValueError("Proposal preview_count must be a positive integer.")
    count = min(count, recipe["preview"]["max_count"], 6)
    if recipe["settings"]["batch_size"] != 1:
        raise ValueError("Preview recipe must use batch_size=1.")
    definition = comfy.load_workflow_definition(recipe["workflow_id"])
    config = definition["config"]
    if config.get("family") != recipe["workflow_family"] or not config.get("comfy_api_format"):
        raise ValueError("Recipe requires a matching ComfyUI API workflow.")
    output_node_id = config["node_map"]["output.filename_prefix"][0]
    context = build_preview_context(session, recipe)
    composed = composer.compose(context)
    positive = composed.get("positive_prompt")
    negative = composed.get("negative_prompt")
    if not isinstance(positive, str) or not positive.strip() or not isinstance(negative, str):
        raise ValueError("Composer must return a nonempty positive and a string negative prompt.")
    run_id = "preview_" + uuid.uuid4().hex
    session_dir = sessions.session_path(session["id"]).parent
    run_dir = session_dir / "runs" / run_id
    common = {
        **recipe["settings"],
        "positive_prompt": positive,
        "negative_prompt": negative,
    }
    seeds = set()
    jobs = []
    while len(jobs) < count:
        seed = secrets.randbits(63)
        if seed in seeds:
            continue
        seeds.add(seed)
        index = len(jobs) + 1
        jobs.append({
            "job_index": index,
            "seed": seed,
            "status": "PLANNED",
            "prompt_id": None,
            "candidate_id": None,
            "filename_prefix": f"AF/{session['id']}/{run_id}/job_{index:02d}",
            "payload_snapshot_path": str(run_dir / f"job_{index:02d}_payload.json"),
            "output_descriptor": None,
            "local_image_path": None,
            "error": None,
            "errors": [],
        })
    run = {
        "run_id": run_id,
        "kind": "preview",
        "recipe_id": recipe["recipe_id"],
        "workflow_id": recipe["workflow_id"],
        "created_at": sessions.now_iso(),
        "status": "PLANNED",
        "positive_prompt": positive,
        "negative_prompt": negative,
        "prompt_profile_id": proposal["prompt_profile_id"],
        "effective_settings": common,
        "recipe_snapshot": recipe,
        "proposal_snapshot": copy.deepcopy(proposal),
        "prompt_context": context,
        "prompt_composition": composed,
        "output_node_id": output_node_id,
        "jobs": jobs,
        "error": None,
    }
    session.setdefault("generation_runs", []).append(run)
    _save(session)  # All distinct seeds are durable before any GPU submission.
    try:
        for job in jobs:
            payload = comfy.build_workflow_payload(recipe["workflow_id"], overrides={
                **common, "seed": job["seed"], "filename_prefix": job["filename_prefix"],
            }, strict=True)
            sessions.atomic_write_json(job["payload_snapshot_path"], payload)
            job["payload_sha256"] = _payload_digest(payload)
    except Exception as exc:
        run["status"] = "FAILED"
        run["error"] = _error(exc, "plan_payloads")
        _save(session)
        raise
    _save(session)
    return run


def plan_preview(session_id, *, recipe_id=None):
    """Create a new plan and payload snapshots; compose prompts but queue nothing."""
    with _session_lock(session_id):
        return _plan(sessions.load_session(session_id), recipe_id)


def _register_candidate(session, run, job):
    recipe = run["recipe_snapshot"]
    settings = {
        **copy.deepcopy(run["effective_settings"]),
        "run_id": run["run_id"],
        "job_index": job["job_index"],
        "recipe_id": run["recipe_id"],
        "workflow_id": run["workflow_id"],
        "workflow_family": recipe["workflow_family"],
        "prompt_profile_id": run["prompt_profile_id"],
        "prompt_id": job["prompt_id"],
        "seed": job["seed"],
        "base_model_id": recipe["base_model_id"],
        "adapter_id": recipe["adapter_id"],
        "filename_prefix": job["filename_prefix"],
        "payload_snapshot_path": job["payload_snapshot_path"],
        "payload_sha256": job["payload_sha256"],
        "output_descriptor": copy.deepcopy(job["output_descriptor"]),
    }
    try:
        candidate = sessions.add_candidate(
            session, image_path=job["local_image_path"], seed=job["seed"],
            settings=settings, parent_candidate_id=None, action="initial",
        )
    except OSError as exc:
        raise SessionPersistenceError(f"Cannot save preview candidate: {exc}") from exc
    # add_candidate saves before this link. Resume also finds candidates by
    # (run_id, job_index), covering a crash between these two writes.
    job["candidate_id"] = candidate["id"]


def run_preview(session_id, *, run_id=None, recipe_id=None, timeout=600):
    """Execute/resume sequential singleton jobs, returning durable run metadata.

    Technical job failures are reported in the run; configuration and durable
    session-write failures raise. Call plan_preview for an intentional new run.
    """
    with _session_lock(session_id):
        session = sessions.load_session(session_id)
        _validate_session(session)
        runs = [run for run in session.get("generation_runs", []) if run["kind"] == "preview"]
        if run_id is not None:
            run = next((run for run in runs if run["run_id"] == run_id), None)
            if run is None:
                raise ValueError(f"Unknown preview run: {run_id}")
        else:
            run = runs[-1] if runs else _plan(session, recipe_id)
        recipe = resolve_recipe(session["proposal"], recipe_id or run["recipe_id"])
        # Pre-Phase-3 preview snapshots did not yet carry the kind field.
        snapshot = {"kind": "preview", **run["recipe_snapshot"]}
        if recipe != snapshot:
            raise ValueError("Recipe changed since planning; create an explicit new plan.")
        if (session["proposal"] != run["proposal_snapshot"]
                or session["briefing"] != run["prompt_context"]["structured_briefing"]):
            raise ValueError("Briefing/proposal changed since planning; create an explicit new plan.")
        if session["phase"] == "PROPOSED":
            sessions.set_phase(session, "PREVIEWING")
        run["status"] = "RUNNING"
        _save(session)
        for job in run["jobs"]:
            process_job(
                session, run, job, timeout, register=_register_candidate,
                output_directory="previews",
                output_type=run["recipe_snapshot"]["preview"]["output_type"], label="preview",
                output_error=PreviewOutputError,
            )
        succeeded = sum(job["status"] == "SUCCEEDED" for job in run["jobs"])
        run["success_count"] = succeeded
        run["status"] = (
            "SUCCEEDED" if succeeded == len(run["jobs"])
            else "PARTIAL_FAILED" if succeeded else "FAILED"
        )
        run["updated_at"] = sessions.now_iso()
        from asset_validation import annotate_run
        annotate_run(session, run)
        _save(session)
        return run


def main():
    parser = argparse.ArgumentParser(description="Plan or resume local raw session previews")
    parser.add_argument("session_id")
    parser.add_argument("--recipe", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.plan_only and args.run_id:
        parser.error("--plan-only creates a new plan; do not combine it with --run-id")
    run = (
        plan_preview(args.session_id, recipe_id=args.recipe) if args.plan_only
        else run_preview(args.session_id, run_id=args.run_id, recipe_id=args.recipe, timeout=args.timeout)
    )
    print(json.dumps({
        "run_id": run["run_id"], "status": run["status"],
        "jobs": [{key: job.get(key) for key in (
            "job_index", "seed", "status", "prompt_id", "candidate_id", "error",
        )} for job in run["jobs"]],
    }, indent=2, ensure_ascii=False))
    return 0 if run["status"] in {"PLANNED", "SUCCEEDED"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
