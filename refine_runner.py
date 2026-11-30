"""SDXL refinements and explicitly selected experimental Qwen image edits.

Planning is offline. Execution/resume requires the saved run ID and explicit
parent ID, and never rebuilds prompts, reroutes models or changes decisions.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import secrets
import uuid
from pathlib import Path

from PIL import Image

import comfy_executor as comfy
import production_session as sessions
from generation_job import (
    SessionPersistenceError, error, existing_candidate, payload_digest, process_job, save,
)
from session_lock import session_lock


RECIPE_PATH = Path(__file__).resolve().parent / "config" / "generation_recipes.json"
SUPPORTED_ACTIONS = ("more_like_this", "change_color")


def _validate_session(session):
    if session.get("phase") not in {"PREVIEWING", "REFINING"}:
        raise ValueError(f"Refine is not allowed in session phase {session.get('phase')!r}.")


def _validate_action(action):
    if action not in SUPPORTED_ACTIONS:
        raise ValueError("Refine supports only action=more_like_this or action=change_color.")


def _color_parameter(value, name):
    if (not isinstance(value, str) or not value.strip() or len(value.strip()) > 80
            or not value.isprintable()):
        raise ValueError(f"change_color requires {name}: a nonempty single-line string (max 80 characters).")
    return value.strip()


def _color_action_snapshot(parent, recipe, target, target_color, change_request, edit_instruction=None):
    """Deterministic edit guidance, without a classifier or prompt-composer call."""
    policy = recipe["prompt_policy"]["actions"]["change_color"]
    if policy["mode"] not in {"parent_color_edit_v1", "qwen_color_edit_v1"}:
        raise ValueError("Unsupported change_color prompt policy.")
    constraints = copy.deepcopy(policy["constraints"])
    parent_positive = parent["settings"]["positive_prompt"]
    parent_negative = parent["settings"]["negative_prompt"]
    instruction = f"Change only {target} to {target_color}."
    positive = (
        f"{instruction} {parent_positive} "
        f"Keep {', '.join(constraints['LOCK'])}. "
        f"Prefer similar {', '.join(constraints['PREFERENCE'])}."
    )
    negative = parent_negative
    if policy["mode"] == "qwen_color_edit_v1":
        if not isinstance(edit_instruction, str) or not edit_instruction.strip():
            raise ValueError("Qwen change_color requires an explicit nonempty edit_instruction.")
        positive = edit_instruction
        negative = policy["negative_prompt"]
        instruction = edit_instruction
    elif edit_instruction is not None:
        raise ValueError("edit_instruction is only supported by the explicit Qwen recipe.")
    snapshot = {
        "action": "change_color", "target": target, "target_color": target_color,
        "change_request": instruction if change_request is None else change_request,
        "constraints_snapshot": constraints, "prompt_strategy": policy["mode"],
        "parent_positive_prompt": parent_positive, "parent_negative_prompt": parent_negative,
        "positive_prompt": positive, "negative_prompt": negative,
        "experimental": True, "qualitatively_validated": False,
    }
    if policy["mode"] == "qwen_color_edit_v1":
        snapshot["edit_instruction"] = edit_instruction
        snapshot["refine_method"] = recipe["reference_method"]
    return snapshot


def _denoise(value, recipe):
    policy = recipe["denoise_policy"]
    if (type(value) not in (int, float) or not math.isfinite(value)
            or not policy["min"] <= value <= policy["max"]):
        raise ValueError(
            f"Explicit experimental denoise must be in [{policy['min']}, {policy['max']}]."
        )
    return float(value)


def resolve_recipe(parent, *, action="more_like_this", recipe_id=None):
    _validate_action(action)
    recipes = comfy.read_json(RECIPE_PATH)["recipes"]
    if recipe_id is not None and recipe_id not in recipes:
        raise ValueError(f"Unknown refine recipe: {recipe_id}")
    candidates = [recipes[recipe_id]] if recipe_id else recipes.values()
    settings = parent.get("settings") or {}
    if not isinstance(settings, dict):
        raise ValueError("Parent generation settings must be an object.")
    matches = []
    for recipe in candidates:
        if (recipe.get("kind") != "refine" or action not in recipe.get("supported_actions", [])
                or (recipe_id is None and recipe.get("requires_explicit_selection"))):
            continue
        contract = recipe
        if (recipe.get("parent_validation_recipe_id")
                and settings.get("recipe_id") not in recipe.get("compatible_parent_recipes", {})):
            contract = recipes[recipe["parent_validation_recipe_id"]]
        if (settings.get("base_model_id") == contract["base_model_id"]
                and settings.get("adapter_id") == contract["adapter_id"]
                and settings.get("recipe_id") in contract["compatible_parent_recipes"]):
            matches.append(recipe)
    if len(matches) != 1:
        raise ValueError("Unsupported or ambiguous parent model stack / refine recipe.")
    return copy.deepcopy(matches[0])


def _parent_snapshot(parent):
    # Human decisions may change without invalidating an immutable generation plan.
    return {key: copy.deepcopy(parent.get(key)) for key in
            ("id", "path", "seed", "settings", "parent_candidate_id", "root_candidate_id", "action")}


def _validate_parent(session, parent_id, recipe_id, action):
    if not parent_id:
        raise ValueError("An explicit parent_candidate_id is required.")
    parent = sessions.get_candidate(session, parent_id)
    recipe = resolve_recipe(parent, action=action, recipe_id=recipe_id)
    settings = parent["settings"]
    contract = recipe
    if (recipe.get("parent_validation_recipe_id")
            and settings["recipe_id"] not in recipe.get("compatible_parent_recipes", {})):
        contract = resolve_recipe(parent, action=action, recipe_id=recipe["parent_validation_recipe_id"])
    required_settings = dict(contract["settings"])
    if contract.get("image_contract"):
        required_settings.update({key: contract["image_contract"][key] for key in ("width", "height", "batch_size")})
    for key, expected in required_settings.items():
        if (settings.get(key) != expected
                or isinstance(settings.get(key), bool) != isinstance(expected, bool)):
            raise ValueError(f"Incompatible or incomplete parent generation setting: {key}")
    for key in ("positive_prompt", "negative_prompt"):
        if not isinstance(settings.get(key), str):
            raise ValueError(f"Missing parent {key}")
    if not settings["positive_prompt"].strip():
        raise ValueError("Parent positive_prompt is empty.")
    origin = contract["compatible_parent_recipes"][settings["recipe_id"]]
    if any(settings.get(key) != value for key, value in origin.items()):
        raise ValueError("Parent workflow is incompatible with its recipe.")
    if settings["recipe_id"] == contract["recipe_id"]:
        if (parent.get("action") not in contract["supported_actions"]
                or settings.get("origin_recipe_id") != contract["origin_recipe_id"]):
            raise ValueError("Incompatible refine parent origin.")
        _denoise(settings.get("denoise"), contract)
    elif settings.get("denoise") != 1.0:
        raise ValueError("Incompatible preview parent denoise.")
    required = ("run_id", "job_index", "prompt_id", "prompt_profile_id",
                "payload_snapshot_path", "payload_sha256", "output_descriptor")
    if any(not settings.get(key) for key in required):
        raise ValueError("Parent is missing reproducible generation settings.")
    for key in ("run_id", "prompt_id", "prompt_profile_id", "payload_snapshot_path", "payload_sha256"):
        if not isinstance(settings[key], str) or not settings[key].strip():
            raise ValueError(f"Invalid parent generation setting: {key}")
    descriptor = settings["output_descriptor"]
    if (type(settings["job_index"]) is not int or settings["job_index"] < 1
            or not isinstance(descriptor, dict) or not descriptor.get("filename")
            or descriptor.get("type") != "output"):
        raise ValueError("Invalid parent job index or output descriptor.")
    source_payload = Path(settings["payload_snapshot_path"])
    if not source_payload.is_absolute() or not source_payload.is_file():
        raise ValueError("Parent payload snapshot is missing or its SHA256 differs.")
    parent_payload = comfy.read_json(source_payload)
    if payload_digest(parent_payload) != settings["payload_sha256"]:
        raise ValueError("Parent payload snapshot is missing or its SHA256 differs.")
    seed = settings.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**64 or parent.get("seed") != seed:
        raise ValueError("Parent seed is missing or inconsistent.")
    root_id = parent.get("root_candidate_id")
    if not root_id:
        raise ValueError("Parent root lineage is missing.")
    sessions.get_candidate(session, root_id)
    if contract.get("model_ids"):
        snapshot = settings.get("action_snapshot")
        if (settings.get("model_ids") != contract["model_ids"]
                or settings.get("image_contract_snapshot") != contract["image_contract"]
                or not isinstance(snapshot, dict)
                or payload_digest(snapshot) != settings.get("action_snapshot_sha256")
                or snapshot.get("action") != parent["action"]
                or snapshot.get("change_request") != parent.get("change_request")
                or snapshot.get("edit_instruction") != settings.get("edit_instruction")
                or settings.get("edit_instruction") != settings["positive_prompt"]
                or any(snapshot.get(key) != settings[key] for key in ("positive_prompt", "negative_prompt"))):
            raise ValueError("Inconsistent Qwen parent execution metadata.")
        ancestor_id = parent.get("parent_candidate_id")
        if (not ancestor_id or ancestor_id == parent["id"]
                or settings.get("parent_candidate_id") != ancestor_id
                or settings.get("root_candidate_id") != root_id
                or sessions.get_candidate(session, ancestor_id).get("root_candidate_id") != root_id):
            raise ValueError("Inconsistent Qwen parent lineage.")
        mapping = comfy.load_workflow_definition(contract["workflow_id"])["config"]["node_map"]
        for key, node_path in mapping.items():
            value = parent_payload
            for part in node_path:
                value = value[part]
            expected = settings.get(comfy.PARAMETER_MAP[key])
            if value != expected or isinstance(value, bool) != isinstance(expected, bool):
                raise ValueError(f"Qwen parent payload differs from its settings: {key}")
    path = Path(parent.get("path") or "")
    if not path.is_absolute() or path.anchor.startswith("\\\\") or not path.is_file():
        raise FileNotFoundError(f"Parent image must be an existing local file: {path}")
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or getattr(image, "n_frames", 1) != 1 or image.size != (1024, 1024):
            raise ValueError("Phase 3A requires a single-frame 1024x1024 PNG parent.")
        image.verify()
    return parent, recipe, data


def plan_refine(session_id, *, parent_candidate_id, denoise, count=1,
                action="more_like_this", recipe_id=None, change_request=None,
                target=None, target_color=None, seeds=None, edit_instruction=None):
    """Create a NEW offline plan; denoise is always explicit and experimental."""
    _validate_action(action)
    if change_request is not None and not isinstance(change_request, str):
        raise ValueError("change_request must be a string or None (annotation only).")
    if action == "change_color":
        target = _color_parameter(target, "target")
        target_color = _color_parameter(target_color, "target_color")
    elif target is not None or target_color is not None:
        raise ValueError("target and target_color are only allowed for change_color.")
    if action != "change_color" and edit_instruction is not None:
        raise ValueError("edit_instruction is only supported for Qwen change_color.")
    with session_lock(session_id):
        session = sessions.load_session(session_id)
        _validate_session(session)
        parent, recipe, reference_bytes = _validate_parent(
            session, parent_candidate_id, recipe_id, action,
        )
        denoise = _denoise(denoise, recipe)
        if type(count) is not int or not 1 <= count <= min(6, recipe["refine"]["max_count"]):
            raise ValueError("Refine count must be an integer from 1 to 6.")
        if seeds is not None:
            if (not isinstance(seeds, (list, tuple)) or len(seeds) != count
                    or any(type(seed) is not int or not 0 <= seed < 2**64 for seed in seeds)
                    or len(set(seeds)) != count):
                raise ValueError("seeds must contain count distinct uint64 integers.")
            seeds = list(seeds)
        definition = comfy.load_workflow_definition(recipe["workflow_id"])
        config = definition["config"]
        if config.get("family") != recipe["workflow_family"] or not config.get("comfy_api_format"):
            raise ValueError("Recipe requires a matching ComfyUI API workflow.")
        run_id = "refine_" + uuid.uuid4().hex
        run_dir = sessions.session_path(session_id).parent / "runs" / run_id
        reference_path = run_dir / "reference.png"
        reference = {
            "candidate_id": parent["id"], "parent_image_path": parent["path"],
            "path": str(reference_path), "sha256": hashlib.sha256(reference_bytes).hexdigest(),
            "input_name": f"asset-forge/{session_id}/{run_id}/reference.png",
            "upload_descriptor": None,
        }
        common = (copy.deepcopy(recipe["settings"]) if recipe.get("settings_source") == "recipe"
                  else {key: parent["settings"][key] for key in recipe["settings"]})
        common.update(positive_prompt=parent["settings"]["positive_prompt"],
                      negative_prompt=parent["settings"]["negative_prompt"],
                      denoise=denoise, reference_image=reference["input_name"])
        action_snapshot = None
        if action == "change_color":
            action_snapshot = _color_action_snapshot(parent, recipe, target, target_color, change_request, edit_instruction)
            common["positive_prompt"] = action_snapshot["positive_prompt"]
            common["negative_prompt"] = action_snapshot["negative_prompt"]
            change_request = action_snapshot["change_request"]
        jobs = []
        used_seeds = {c.get("seed") for c in session["candidates"]}
        for previous in session.get("generation_runs", []):
            used_seeds.update(job.get("seed") for job in previous.get("jobs", []))
        while len(jobs) < count:
            seed = seeds[len(jobs)] if seeds is not None else secrets.randbits(63)
            if seeds is None and seed in used_seeds:
                continue
            used_seeds.add(seed)
            index = len(jobs) + 1
            jobs.append({
                "job_index": index, "seed": seed, "denoise": denoise, "status": "PLANNED",
                "prompt_id": None, "candidate_id": None,
                "filename_prefix": f"AF/{session_id}/{run_id}/job_{index:02d}",
                "payload_snapshot_path": str(run_dir / f"job_{index:02d}_payload.json"),
                "output_descriptor": None, "local_image_path": None, "error": None, "errors": [],
            })
        run = {
            "run_id": run_id, "kind": "refine", "action": action,
            "change_request": change_request, "parent_candidate_id": parent["id"],
            "root_candidate_id": parent["root_candidate_id"],
            "recipe_id": recipe["recipe_id"], "workflow_id": recipe["workflow_id"],
            "origin_recipe_id": recipe["origin_recipe_id"],
            "created_at": sessions.now_iso(), "status": "PLANNING",
            "positive_prompt": common["positive_prompt"], "negative_prompt": common["negative_prompt"],
            "prompt_profile_id": parent["settings"]["prompt_profile_id"],
            "effective_settings": common, "recipe_snapshot": recipe,
            "parent_snapshot": _parent_snapshot(parent), "reference": reference,
            "output_node_id": config["node_map"]["output.filename_prefix"][0],
            "jobs": jobs, "error": None,
        }
        if action_snapshot is not None:
            run["action_snapshot"] = action_snapshot
            run["action_snapshot_sha256"] = payload_digest(action_snapshot)
        if seeds is not None:
            run["requested_seeds"] = seeds
        if recipe.get("image_contract"):
            run["image_contract_snapshot"] = copy.deepcopy(recipe["image_contract"])
            run["refine_method"] = recipe["reference_method"]
            run["model_ids"] = copy.deepcopy(recipe["model_ids"])
            run["edit_instruction"] = action_snapshot["edit_instruction"]
        session.setdefault("generation_runs", []).append(run)
        save(session)
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            temporary = reference_path.with_suffix(".png.tmp")
            temporary.write_bytes(reference_bytes)
            temporary.replace(reference_path)
            for job in jobs:
                payload = comfy.build_workflow_payload(recipe["workflow_id"], overrides={
                    **common, "seed": job["seed"], "filename_prefix": job["filename_prefix"],
                }, strict=True)
                sessions.atomic_write_json(job["payload_snapshot_path"], payload)
                job["payload_sha256"] = payload_digest(payload)
            run["plan_complete"] = True
            run["status"] = "PLANNED"
        except Exception as exc:
            run["status"] = "FAILED"
            run["error"] = error(exc, "plan")
            save(session)
            raise
        save(session)
        return run


def _register_candidate(session, run, job):
    reference = run["reference"]
    recipe = run["recipe_snapshot"]
    settings = {
        **copy.deepcopy(run["effective_settings"]),
        "run_id": run["run_id"], "job_index": job["job_index"],
        "recipe_id": run["recipe_id"], "workflow_id": run["workflow_id"],
        "workflow_family": recipe["workflow_family"], "reference_method": recipe["reference_method"],
        "origin_recipe_id": run["origin_recipe_id"],
        "source_recipe_id": run["parent_snapshot"]["settings"]["recipe_id"],
        "prompt_profile_id": run["prompt_profile_id"], "prompt_id": job["prompt_id"],
        "seed": job["seed"], "denoise": job["denoise"],
        "denoise_experimental": True, "base_model_id": recipe["base_model_id"],
        "adapter_id": recipe["adapter_id"], "filename_prefix": job["filename_prefix"],
        "reference_candidate_id": reference["candidate_id"],
        "reference_image_path": reference["path"], "reference_sha256": reference["sha256"],
        "parent_image_path": reference["parent_image_path"],
        "comfy_input_name": reference["input_name"],
        "payload_snapshot_path": job["payload_snapshot_path"], "payload_sha256": job["payload_sha256"],
        "output_descriptor": copy.deepcopy(job["output_descriptor"]),
    }
    if "action_snapshot" in run:
        settings["action_snapshot"] = copy.deepcopy(run["action_snapshot"])
        settings["action_snapshot_sha256"] = run["action_snapshot_sha256"]
    if "image_contract_snapshot" in run:
        contract = run["image_contract_snapshot"]
        with Image.open(job["local_image_path"]) as output:
            if (output.format != "PNG" or getattr(output, "n_frames", 1) != contract["batch_size"]
                    or output.size != (contract["width"], contract["height"])):
                raise ValueError("Refine output violates the saved image contract.")
            output.verify()
        settings.update({key: contract[key] for key in ("width", "height", "batch_size")})
        settings.update(refine_method=run["refine_method"], model_ids=copy.deepcopy(run["model_ids"]),
                        edit_instruction=run["edit_instruction"], image_contract_snapshot=copy.deepcopy(contract),
                        local_image_path=job["local_image_path"], parent_candidate_id=run["parent_candidate_id"],
                        root_candidate_id=run["root_candidate_id"])
    try:
        candidate = sessions.add_candidate(
            session, image_path=job["local_image_path"], seed=job["seed"], settings=settings,
            parent_candidate_id=run["parent_candidate_id"], action=run["action"],
            change_request=run["change_request"],
        )
    except OSError as exc:
        raise SessionPersistenceError(f"Cannot save refine candidate: {exc}") from exc
    job["candidate_id"] = candidate["id"]


def _record_run_error(session, run, exc, stage):
    run["error"] = error(exc, stage)
    run.setdefault("errors", []).append(run["error"])
    run["success_count"] = sum(job["status"] == "SUCCEEDED" for job in run["jobs"])
    run["status"] = "PARTIAL_FAILED" if run["success_count"] else "FAILED"
    from asset_validation import annotate_run
    annotate_run(session, run)
    save(session)


def run_refine(session_id, *, run_id, parent_candidate_id, action="more_like_this", timeout=600):
    """Execute/resume an explicit persisted run. No implicit new plans or seeds."""
    _validate_action(action)
    with session_lock(session_id):
        session = sessions.load_session(session_id)
        _validate_session(session)
        run = next((r for r in session.get("generation_runs", [])
                    if r.get("kind") == "refine" and r["run_id"] == run_id), None)
        if run is None:
            raise ValueError(f"Unknown refine run: {run_id}")
        if not parent_candidate_id or parent_candidate_id != run["parent_candidate_id"]:
            raise ValueError("Explicit parent does not match the planned refine run.")
        parent = sessions.get_candidate(session, parent_candidate_id)
        if _parent_snapshot(parent) != run["parent_snapshot"]:
            raise ValueError("Parent generation data changed since planning; create a new plan.")
        if not run.get("plan_complete"):
            raise ValueError("Incomplete refine plan; create a new plan before execution.")
        if run["action"] != action:
            raise ValueError("Action differs from the saved plan.")
        reference = run["reference"]
        try:
            if action == "change_color":
                snapshot = run.get("action_snapshot")
                if (not isinstance(snapshot, dict)
                        or payload_digest(snapshot) != run.get("action_snapshot_sha256")
                        or any(snapshot.get(key) != run.get(key) for key in
                               ("action", "change_request", "positive_prompt", "negative_prompt"))
                        or any(snapshot.get(key) != run["effective_settings"].get(key) for key in
                               ("positive_prompt", "negative_prompt"))):
                    raise ValueError("Color action snapshot is missing, modified or inconsistent.")
                if "edit_instruction" in snapshot:
                    recipe = run["recipe_snapshot"]
                    if (snapshot["edit_instruction"] != run.get("edit_instruction")
                            or run["edit_instruction"] != run["positive_prompt"]
                            or run.get("model_ids") != recipe.get("model_ids")
                            or run.get("refine_method") != recipe.get("reference_method")
                            or run.get("image_contract_snapshot") != recipe.get("image_contract")):
                        raise ValueError("Qwen execution metadata differs from its saved snapshots.")
            if hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() != reference["sha256"]:
                raise ValueError("Reference SHA256 mismatch; durable reference was modified.")
            # Verify every snapshot even for queued/completed jobs, without rebuilding it.
            for job in run["jobs"]:
                if payload_digest(comfy.read_json(job["payload_snapshot_path"])) != job.get("payload_sha256"):
                    raise ValueError(f"Payload snapshot was modified: job {job['job_index']}")
        except Exception as exc:
            _record_run_error(session, run, exc, "integrity")
            raise
        # A completed download/candidate no longer needs a ComfyUI input/server.
        needs_input = any(
            not existing_candidate(session, run, job) and not job.get("output_descriptor")
            and (job["status"] != "FAILED" or job.get("retryable"))
            and (job.get("prompt_id") or job["status"] not in {"SUBMITTING", "SUBMISSION_UNKNOWN"})
            for job in run["jobs"]
        )
        if needs_input:
            try:
                reference["upload_descriptor"] = comfy.provision_image(
                    reference["path"], input_name=reference["input_name"],
                    expected_sha256=reference["sha256"],
                )
                reference["uploaded_at"] = sessions.now_iso()
            except Exception as exc:
                _record_run_error(session, run, exc, "provision_reference")
                raise
            save(session)  # Input identifier/descriptor are durable before /prompt.
        sessions.set_phase(session, "REFINING")
        run["status"] = "RUNNING"
        run["error"] = None
        save(session)
        for job in run["jobs"]:
            process_job(session, run, job, timeout, register=_register_candidate,
                        output_directory="refinements",
                        output_type=run["recipe_snapshot"]["refine"]["output_type"], label="refine")
        succeeded = sum(job["status"] == "SUCCEEDED" for job in run["jobs"])
        run["success_count"] = succeeded
        run["status"] = ("SUCCEEDED" if succeeded == len(run["jobs"])
                         else "PARTIAL_FAILED" if succeeded else "FAILED")
        run["updated_at"] = sessions.now_iso()
        from asset_validation import annotate_run
        annotate_run(session, run)
        save(session)
        return run


def main():
    parser = argparse.ArgumentParser(description="Plan/execute refinements; Qwen requires an explicit recipe")
    parser.add_argument("session_id")
    parser.add_argument("--parent", required=True)
    parser.add_argument("--action", default="more_like_this")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--run-id")
    parser.add_argument("--denoise", type=float)
    parser.add_argument("--count", type=int)
    parser.add_argument("--recipe")
    parser.add_argument("--change-request")
    parser.add_argument("--target")
    parser.add_argument("--target-color")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--edit-instruction")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.plan_only:
        if args.denoise is None:
            parser.error("--plan-only requires explicit --denoise (experimental)")
        run = plan_refine(args.session_id, parent_candidate_id=args.parent, action=args.action,
                          denoise=args.denoise, count=args.count if args.count is not None else 1,
                          recipe_id=args.recipe, change_request=args.change_request,
                          target=args.target, target_color=args.target_color, seeds=args.seeds,
                          edit_instruction=args.edit_instruction)
    else:
        if any(v is not None for v in (args.denoise, args.count, args.recipe, args.change_request,
                                       args.target, args.target_color, args.seeds, args.edit_instruction)):
            parser.error("Resume uses saved settings; use --plan-only for an intentional new plan")
        run = run_refine(args.session_id, run_id=args.run_id, parent_candidate_id=args.parent,
                         action=args.action, timeout=args.timeout)
    print(json.dumps({key: run.get(key) for key in
                      ("run_id", "status", "action", "parent_candidate_id", "recipe_id", "success_count")}, indent=2))
    return 0 if run["status"] in {"PLANNED", "SUCCEEDED"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
