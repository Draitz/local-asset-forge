"""Controlled-series plans and a narrow adapter to the existing Precision runner."""

import copy
import uuid
from pathlib import Path

from PIL import ImageChops

import comfy_executor as comfy
import mask_provider as masks
import precision_edit as precision
import production_session as sessions
import refine_runner as refine
from generation_job import SessionPersistenceError, error, existing_candidate, payload_digest, save
from session_lock import session_lock


class SeriesError(ValueError):
    pass


def resolve_recipe(variable):
    if variable != "liquid_color":
        raise SeriesError("Series planning currently supports only liquid_color.")
    recipe = copy.deepcopy(comfy.read_json(refine.RECIPE_PATH)["recipes"][precision.RECIPE_ID])
    if (recipe["kind"] != "precision" or "change_color" not in recipe["supported_actions"]
            or recipe["precision"]["protected_pixel_tolerance"] != 0):
        raise SeriesError("liquid_color requires the exact Precision pixel contract.")
    return recipe


def _validate_type(asset_type):
    digest = payload_digest({k: v for k, v in asset_type.items() if k != "snapshot_sha256"})
    if asset_type.get("snapshot_sha256") != digest:
        raise SeriesError("Approved type snapshot SHA256 mismatch.")
    approval = asset_type.get("human_approval") or {}
    if (asset_type.get("human_approved") is not True or approval.get("approved") is not True
            or any(not isinstance(approval.get(k), str) or not approval[k].strip()
                   for k in ("approved_by", "source", "scope", "note"))):
        raise SeriesError("An explicitly human-approved type is required.")
    control = asset_type["control"]
    lock, variable, preference = (set(control[key]) for key in ("lock", "variable", "preference"))
    if not lock or lock & variable or lock & preference or variable & preference:
        raise SeriesError("LOCK / VARIABLE / PREFERENCE contract is invalid.")
    references = asset_type["references"]
    primary = next((r for r in references if r["candidate_id"] == asset_type["primary_reference_candidate_id"]), None)
    if primary is None:
        raise SeriesError("Primary reference is missing.")
    for reference in references + [asset_type["root_reference"]]:
        precision.check_hash(reference["path"], reference["sha256"], "type reference")
        if (reference["lineage"][0] != asset_type["root_candidate_id"]
                or reference["lineage"][-1] != reference["candidate_id"]):
            raise SeriesError("Type reference lineage differs from root/candidate.")
        if reference.get("generation_payload"):
            artifact = reference["generation_payload"]
            precision.check_hash(artifact["path"], artifact["sha256"], "reference payload")
    if "mask_reference" not in asset_type:
        raise SeriesError("liquid_color series requires a frozen type mask boundary.")
    masks.validate_mask(asset_type["mask_reference"], parent_candidate_id=primary["candidate_id"],
                        parent_image_path=primary["path"])
    return primary


def _instruction(color, control):
    locks = "; ".join(f"{key.replace('_', ' ')}: {value}" for key, value in control["lock"].items())
    preferences = "; ".join(f"{key.replace('_', ' ')}: {value}" for key, value in control["preference"].items())
    return (f"Change only the liquid inside the lower bottle body to {color}. "
            f"Keep the glass cyan and transparent. Preserve {locks}. "
            "Do not recolor the glass, outline, neck, rings, stopper or base. "
            "Do not add objects or design elements. Do not change the fill level. "
            f"Prefer similar {preferences}. Only the liquid color may change.")


def _check_mask_boundary(bundle, asset_type, parent):
    metadata = masks.validate_mask(bundle, parent_candidate_id=parent["candidate_id"], parent_image_path=parent["path"])
    if metadata["full_white_mask"]:
        raise SeriesError("LOCK protection requires protected pixels.")
    allowed, _, _ = precision.read_masks(metadata["durable_mask_path"], (parent["width"], parent["height"]))
    boundary = precision._png(asset_type["mask_reference"]["metadata"]["durable_mask_path"], ("L",))
    if ImageChops.subtract(allowed, boundary).getbbox():
        raise SeriesError("LOCK violation: mask exposes pixels outside the frozen type liquid boundary.")
    return metadata


def plan_series(session_id, *, asset_type_id, variable, values, seeds, mask_bundle):
    """Freeze singleton jobs from Primary Reference. Never queue or mutate human decisions."""
    with session_lock(session_id):
        session = sessions.load_session(session_id)
        if session["phase"] not in {"TYPE_APPROVED", "BATCH_READY"} or session.get("approved_type_id") != asset_type_id:
            raise SeriesError("Session must refer to this approved asset type.")
        asset_type = sessions.load_approved_type(asset_type_id)
        primary = _validate_type(asset_type)
        if asset_type["source_session_id"] != session_id:
            raise SeriesError("Type belongs to a different source session.")
        if variable not in asset_type["control"]["variable"]:
            raise SeriesError("Requested property is not VARIABLE in this type.")
        recipe = resolve_recipe(variable)
        if (not isinstance(values, list) or not 1 <= len(values) <= 6
                or not isinstance(seeds, list) or len(seeds) != len(values)
                or any(type(seed) is not int or not 0 <= seed < 2**64 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise SeriesError("Supply 1..6 values and one distinct integer seed per singleton job.")
        values = [refine._color_parameter(value, "liquid_color") for value in values]
        if len(set(values)) != len(values):
            raise SeriesError("Series values must be distinct.")
        candidate = sessions.get_candidate(session, primary["candidate_id"])
        if (refine._parent_snapshot(candidate) != primary["candidate_snapshot"]
                or sessions.candidate_lineage(session, candidate["id"]) != primary["lineage"]):
            raise SeriesError("Primary reference generation metadata/lineage has changed.")
        # Validate the existing model/workflow contract against the durable type reference.
        validation_session = copy.deepcopy(session)
        sessions.get_candidate(validation_session, candidate["id"])["path"] = primary["path"]
        refine._validate_parent(validation_session, candidate["id"], recipe["parent_validation_recipe_id"], "change_color")
        if primary["recipe_id"] not in recipe["compatible_parent_recipe_ids"]:
            raise SeriesError("Primary reference is incompatible with the Precision recipe.")
        metadata = _check_mask_boundary(mask_bundle, asset_type, primary)
        definition = comfy.load_workflow_definition(recipe["workflow_id"])
        if set(definition["config"].get("output_roles", {})) != {"raw", "final"}:
            raise SeriesError("Precision workflow must preserve separate raw/final output roles.")
        series_id = "series_" + uuid.uuid4().hex
        directory = sessions.session_path(session_id).parent / "series" / series_id
        reference = precision._artifact(primary["path"], directory / "parent.png",
            input_name=f"AF/{session_id}/{series_id}/parent.png")
        allowed = precision._artifact(metadata["durable_mask_path"], directory / "allowed_mask.png",
            input_name=f"AF/{session_id}/{series_id}/allowed_mask.png")
        saved_bundle = masks.relocate_manifest(mask_bundle, allowed["path"])
        snapshot = {
            "series_id": series_id, "source_session_id": session_id, "asset_type_id": asset_type_id,
            "asset_type_snapshot": copy.deepcopy(asset_type), "asset_type_snapshot_sha256": asset_type["snapshot_sha256"],
            "reference_candidate_id": primary["candidate_id"], "root_candidate_id": asset_type["root_candidate_id"],
            "reference": reference, "allowed_mask": allowed, "mask_provider_manifest": saved_bundle,
            "recipe_id": recipe["recipe_id"], "recipe_snapshot": recipe,
            "workflow_id": recipe["workflow_id"], "workflow_snapshot": definition,
            "control_snapshot": copy.deepcopy(asset_type["control"]),
            "lock_policy": {
                "protected_pixel_tolerance": 0, "mask_must_stay_inside_type_boundary": True,
                "all_semantic_locks_require_explicit_human_check": True,
                "missing_lock_review": "AWAITING_LOCK_REVIEW", "any_violation": "FAILED",
                "preferences_are_not_locks": True, "automatic_human_approval": False,
            },
            "execution": {"mode": "planning_only", "gpu_dispatch_enabled": False,
                          "intended_runner": "precision_edit", "qc_enabled": False},
            "jobs": [],
        }
        for index, (color, seed) in enumerate(zip(values, seeds), 1):
            instruction = _instruction(color, asset_type["control"])
            prefix = f"AF/{session_id}/{series_id}/job_{index:02d}"
            payload = comfy.build_workflow_payload(recipe["workflow_id"], overrides={
                **recipe["settings"], "positive_prompt": instruction, "negative_prompt": "", "seed": seed,
                "reference_image": reference["input_name"], "mask_image": allowed["input_name"],
                "filename_prefix": prefix + "_final", "raw_filename_prefix": prefix + "_raw",
            }, strict=True)
            payload_path = directory / f"job_{index:02d}_payload.json"
            masks._json_once(payload_path, payload)
            snapshot["jobs"].append({
                "job_index": index, "asset_type_id": asset_type_id,
                "reference_candidate_id": primary["candidate_id"], "parent_candidate_id": primary["candidate_id"],
                "root_candidate_id": asset_type["root_candidate_id"], "lineage": primary["lineage"],
                "lineage_policy": "direct_from_primary_reference", "requested_variable": variable, "variable_value": color,
                "action": "change_color", "target": "liquid", "target_color": color,
                "recipe_id": recipe["recipe_id"], "workflow_id": recipe["workflow_id"],
                "mask_provider": metadata["mask_source"], "mask_sha256": allowed["sha256"],
                "edit_instruction": instruction, "positive_prompt": instruction, "negative_prompt": "",
                "seed": seed, "batch_size": 1, "payload_snapshot_path": str(payload_path),
                "payload_sha256": payload_digest(payload),
            })
        plan = {
            "schema_version": "1.0", "series_id": series_id, "created_at": sessions.now_iso(),
            "status": "PLANNED", "plan": snapshot, "plan_sha256": payload_digest(snapshot),
            "jobs": [{**copy.deepcopy(job), "output_status": "PLANNED", "prompt_id": None,
                      "candidate_id": None, "raw_path": None, "final_path": None, "error": None}
                     for job in snapshot["jobs"]],
        }
        sessions.atomic_write_json(directory / "series_plan.json", plan)
        session.setdefault("series_plans", []).append({"series_id": series_id, "path": str(directory / "series_plan.json"),
                                                       "asset_type_id": asset_type_id, "plan_sha256": plan["plan_sha256"]})
        sessions.save_session(session)
        return plan


def load_series_plan(session_id, series_id):
    if not series_id or series_id != sessions.slugify(series_id):
        raise SeriesError("Use a normalized saved series ID.")
    session = sessions.load_session(session_id)
    entry = next((s for s in session.get("series_plans", []) if s["series_id"] == series_id), None)
    if entry is None:
        raise SeriesError("Series plan is not registered in this session.")
    path = sessions.session_path(session_id).parent / "series" / series_id / "series_plan.json"
    if Path(entry["path"]).resolve() != path.resolve():
        raise SeriesError("Series plan path differs from its registered location.")
    run = comfy.read_json(path)
    snapshot = run["plan"]
    if run["plan_sha256"] != payload_digest(snapshot) or run["plan_sha256"] != entry["plan_sha256"]:
        raise SeriesError("Series plan snapshot SHA256 mismatch.")
    current_type = sessions.load_approved_type(snapshot["asset_type_id"])
    if current_type != snapshot["asset_type_snapshot"]:
        raise SeriesError("Approved type changed after series planning.")
    primary = _validate_type(current_type)
    for artifact in (snapshot["reference"], snapshot["allowed_mask"]):
        precision.check_hash(artifact["path"], artifact["sha256"], "series input")
    _check_mask_boundary(snapshot["mask_provider_manifest"], current_type, primary)
    if len(run["jobs"]) != len(snapshot["jobs"]):
        raise SeriesError("Series jobs changed.")
    for job, spec in zip(run["jobs"], snapshot["jobs"]):
        if (any(job.get(k) != v for k, v in spec.items())
                or spec["parent_candidate_id"] != primary["candidate_id"]
                or spec["reference_candidate_id"] != primary["candidate_id"]
                or spec["root_candidate_id"] != current_type["root_candidate_id"]):
            raise SeriesError("Series job metadata/primary lineage changed.")
        if payload_digest(comfy.read_json(spec["payload_snapshot_path"])) != spec["payload_sha256"]:
            raise SeriesError("Series payload SHA256 mismatch.")
    return run


def verify_series_output(session_id, *, series_id, job_index, raw_path, final_path, lock_review=None):
    """Explicit LOCK validation; never rewrite technical execution status or approve.

    Outside-mask preservation is automatic and exact. Semantic locks need an
    explicit human review; no QC model or inferred pass is substituted for it.
    """
    with session_lock(session_id):
        run = load_series_plan(session_id, series_id)
        job = next((j for j in run["jobs"] if j["job_index"] == job_index), None)
        if job is None:
            raise SeriesError("Unknown job.")
        snapshot = run["plan"]
        try:
            execution = job.get("execution") or {}
            if execution.get("resulting_candidate_id"):
                if execution["execution_mode"] == "reused_reference":
                    raise SeriesError("A reused reference has no generated raw/final pair to review.")
                if (Path(raw_path).resolve() != Path(job["raw_path"]).resolve()
                        or Path(final_path).resolve() != Path(execution["final_image_path"]).resolve()):
                    raise SeriesError("LOCK review must use the registered Series raw/final pair.")
            if Path(raw_path).resolve() == Path(final_path).resolve():
                raise SeriesError("Raw must remain separate from Final.")
            if precision.rgba(raw_path).size != precision.rgba(snapshot["reference"]["path"]).size:
                raise SeriesError("Raw geometry differs from Primary Reference.")
            proof = precision.pixel_check(snapshot["reference"]["path"], final_path, snapshot["allowed_mask"]["path"])
            job.update(raw_path=str(Path(raw_path).resolve()), final_path=str(Path(final_path).resolve()),
                       raw_sha256=precision.sha256(raw_path), final_sha256=precision.sha256(final_path), pixel_proof=proof)
            if proof["changed_protected_pixel_count"]:
                raise SeriesError("LOCK violation: protected pixels differ from Primary Reference.")
            if lock_review is None:
                job["lock_review_status"] = "AWAITING_LOCK_REVIEW"
                job["manual_validation"] = {"status": "REVIEW", "reason": "Human LOCK review is missing"}
            else:
                keys = set(snapshot["control_snapshot"]["lock"])
                if (not isinstance(lock_review, dict) or lock_review.get("source") != "human"
                        or not isinstance(lock_review.get("reviewer"), str) or not lock_review["reviewer"].strip()
                        or not isinstance(lock_review.get("checks"), dict)
                        or set(lock_review["checks"]) != keys
                        or any(type(v) is not bool for v in lock_review["checks"].values())):
                    raise SeriesError("Explicit human checks for every LOCK are required.")
                job["lock_review"] = copy.deepcopy(lock_review)
                if not all(lock_review["checks"].values()):
                    raise SeriesError("LOCK violation reported by human review.")
                job["lock_review_status"] = "LOCKS_VERIFIED_UNAPPROVED"
                job["manual_validation"] = {"status": "PASS", "automatic_human_approval": False}
        except (ValueError, OSError) as exc:
            job.update(lock_review_status="FAILED", manual_validation={"status": "FAIL", "error": error(exc, "series_locks")})
        from asset_validation import aggregate, result
        automatic = copy.deepcopy(job.get("automatic_validation") or job.get("validation", {"status": "REVIEW"}))
        job["automatic_validation"] = automatic
        job["validation"] = {**automatic, "automatic_status": automatic["status"], "manual_status": job["manual_validation"]["status"],
                             "status": aggregate([result("automatic", automatic["status"]),
                                                  result("manual", job["manual_validation"]["status"])])}
        run["validation"] = {"status": aggregate([result("job", j.get("validation", {}).get("status", "REVIEW")) for j in run["jobs"]])}
        sessions.atomic_write_json(sessions.session_path(session_id).parent / "series" / series_id / "series_plan.json", run)
        return run


def _execution_contract(session, run):
    """Validate saved authority and inputs before reuse, preparation or execution."""
    snapshot = run["plan"]
    if (session["phase"] not in {"TYPE_APPROVED", "BATCH_READY"}
            or session.get("approved_type_id") != snapshot["asset_type_id"]
            or snapshot["source_session_id"] != session["id"]):
        raise SeriesError("Series execution requires its approved session/type binding.")
    asset_type = sessions.load_approved_type(snapshot["asset_type_id"])
    if asset_type != snapshot["asset_type_snapshot"] or asset_type["source_session_id"] != session["id"]:
        raise SeriesError("Approved type differs from the series snapshot/session.")
    primary = _validate_type(asset_type)
    candidate = sessions.get_candidate(session, primary["candidate_id"])
    if (refine._parent_snapshot(candidate) != primary["candidate_snapshot"]
            or sessions.candidate_lineage(session, candidate["id"]) != primary["lineage"]
            or snapshot["reference_candidate_id"] != primary["candidate_id"]
            or snapshot["root_candidate_id"] != asset_type["root_candidate_id"]
            or snapshot["reference"]["sha256"] != primary["sha256"]
            or snapshot["control_snapshot"] != asset_type["control"]):
        raise SeriesError("Primary reference, lineage or LOCK snapshot changed.")
    precision.check_hash(candidate["path"], primary["sha256"], "primary candidate")
    image = precision._png(snapshot["reference"]["path"], ("RGB",))
    recipe = resolve_recipe("liquid_color")
    if recipe != snapshot["recipe_snapshot"] or recipe["recipe_id"] != snapshot["recipe_id"]:
        raise SeriesError("Precision recipe differs from the frozen series recipe.")
    if primary["recipe_id"] not in recipe["compatible_parent_recipe_ids"]:
        raise SeriesError("Primary Reference is incompatible with the Precision recipe.")
    contract = recipe["image_contract"]
    if image.size != (contract["width"], contract["height"]) or "transparency" in image.info:
        raise SeriesError("Precision series requires the opaque RGB parent image contract.")
    if (snapshot["workflow_id"] != recipe["workflow_id"]
            or comfy.load_workflow_definition(recipe["workflow_id"]) != snapshot["workflow_snapshot"]):
        raise SeriesError("Precision workflow differs from the saved series workflow.")
    refine._validate_parent(session, primary["candidate_id"], recipe["parent_validation_recipe_id"], "change_color")
    metadata = _check_mask_boundary(snapshot["mask_provider_manifest"], asset_type, primary)
    if (metadata["durable_mask_path"] != snapshot["allowed_mask"]["path"]
            or metadata["mask_sha256"] != snapshot["allowed_mask"]["sha256"]):
        raise SeriesError("Series mask/provider binding changed.")
    for job in snapshot["jobs"]:
        if (job["requested_variable"] not in asset_type["control"]["variable"]
                or job["requested_variable"] != "liquid_color"):
            raise SeriesError("Unsupported series variable; only approved liquid_color is executable.")
        if (job["parent_candidate_id"] != primary["candidate_id"]
                or job["reference_candidate_id"] != primary["candidate_id"]
                or job["root_candidate_id"] != asset_type["root_candidate_id"]
                or job["lineage"] != primary["lineage"]
                or job["asset_type_id"] != asset_type["id"]
                or job["recipe_id"] != recipe["recipe_id"] or job["workflow_id"] != recipe["workflow_id"]
                or job["mask_provider"] != metadata["mask_source"]
                or job["mask_sha256"] != metadata["mask_sha256"]
                or job["action"] != "change_color" or job["target"] != "liquid"
                or job["target_color"] != job["variable_value"] or job["batch_size"] != 1
                or job["positive_prompt"] != job["edit_instruction"] or job["negative_prompt"] != ""):
            raise SeriesError("Series job differs from its Precision/reference contract.")
    return primary


def _reference_color(primary):
    settings = primary["generation_settings"]
    action = settings.get("action_snapshot", settings)
    if action.get("action") != "change_color" or action.get("target") != "liquid":
        return None
    value = action.get("target_color")
    if not isinstance(value, str):
        return None
    # Explicit family-level color: the validated c027 metadata calls its red
    # liquid 'deep red'. No pixel/classifier inference and no arbitrary aliases.
    normalized = value.strip().casefold()
    return "red" if normalized == "deep red" else normalized


def _series_binding(run, spec):
    return {
        "series_run_id": run["series_id"], "series_job_id": f"{run['series_id']}_job_{spec['job_index']:02d}",
        "series_job_index": spec["job_index"], "series_plan_sha256": run["plan_sha256"],
        "asset_type_id": spec["asset_type_id"], "requested_variable": spec["requested_variable"],
        "requested_value": spec["variable_value"], "reference_candidate_id": spec["reference_candidate_id"],
        "root_candidate_id": spec["root_candidate_id"], "execution_mode": "generated_precision",
        "recipe_id": spec["recipe_id"], "mask_provider": spec["mask_provider"], "mask_sha256": spec["mask_sha256"],
    }


def _precision_plan(run, spec):
    """Map an immutable series job into Precision's existing saved-plan contract.

    Reuses the already saved parent, mask and exact API payload; no rerouting,
    prompt construction, workflow manipulation or generation happens here.
    """
    snapshot = run["plan"]
    primary = next(r for r in snapshot["asset_type_snapshot"]["references"]
                   if r["candidate_id"] == spec["reference_candidate_id"])
    parent = primary["candidate_snapshot"]
    return {
        "run_id": f"precision_{run['series_id']}_job_{spec['job_index']:02d}",
        "recipe_id": spec["recipe_id"], "recipe_snapshot": copy.deepcopy(snapshot["recipe_snapshot"]),
        "execution_mode": "comfy_generation", "workflow_id": spec["workflow_id"],
        "output_roles": copy.deepcopy(snapshot["workflow_snapshot"]["config"]["output_roles"]),
        "action": "change_color", "target": "liquid", "target_color": spec["variable_value"],
        "change_request": spec["edit_instruction"], "edit_instruction": spec["edit_instruction"],
        "refine_method": "qwen_masked_edit", "parent_candidate_id": spec["reference_candidate_id"],
        "root_candidate_id": spec["root_candidate_id"], "parent_snapshot": copy.deepcopy(parent),
        "reference": copy.deepcopy(snapshot["reference"]), "allowed_mask": copy.deepcopy(snapshot["allowed_mask"]),
        "blend_mask": None, "mask_metadata": copy.deepcopy(snapshot["mask_provider_manifest"]["metadata"]),
        "mask_provider_manifest": copy.deepcopy(snapshot["mask_provider_manifest"]),
        "effective_settings": copy.deepcopy(snapshot["recipe_snapshot"]["settings"]),
        "constraints_snapshot": {k.upper(): copy.deepcopy(v) for k, v in snapshot["control_snapshot"].items()},
        "parent_positive_prompt": parent["settings"]["positive_prompt"],
        "parent_negative_prompt": parent["settings"]["negative_prompt"],
        "series_binding": _series_binding(run, spec),
        "jobs": [{"job_index": 1, "seed": spec["seed"], "payload_snapshot_path": spec["payload_snapshot_path"],
                  "payload_sha256": spec["payload_sha256"]}],
    }


def _validate_precision_binding(session, precision_run):
    binding = precision_run["plan"]["series_binding"]
    run = load_series_plan(session["id"], binding["series_run_id"])
    _execution_contract(session, run)
    spec = next((j for j in run["plan"]["jobs"] if j["job_index"] == binding["series_job_index"]), None)
    if spec is None or precision_run["plan"] != _precision_plan(run, spec):
        raise SeriesError("Precision run differs from its immutable Series job binding.")
    if precision_run["run_id"] != precision_run["plan"]["run_id"]:
        raise SeriesError("Precision run identity differs from its Series job.")
    job = precision_run["jobs"][0]
    candidate = existing_candidate(session, precision_run, job)
    if candidate:
        settings = candidate["settings"]
        if (candidate["parent_candidate_id"] != spec["reference_candidate_id"]
                or candidate["root_candidate_id"] != spec["root_candidate_id"]
                or candidate["seed"] != spec["seed"]
                or settings.get("series_binding") != binding
                or settings.get("prompt_id") != job.get("prompt_id")
                or settings.get("allowed_mask_sha256") != spec["mask_sha256"]):
            raise SeriesError("Registered Series candidate lineage/metadata changed.")


def _validate_candidate_registration(session, settings, parent_id, image_path):
    """Narrow approved-phase exception; regular refinement retains its phase guard."""
    run = next((r for r in session.get("generation_runs", [])
                if r["run_id"] == (settings or {}).get("run_id") and r.get("kind") == "precision"), None)
    if not run or "series_binding" not in run["plan"]:
        raise SeriesError("Preserving an approved phase requires a bound Series Precision job.")
    _validate_precision_binding(session, run)
    job = run["jobs"][0]
    if (settings.get("series_binding") != run["plan"]["series_binding"]
            or parent_id != run["plan"]["parent_candidate_id"] or settings.get("job_index") != 1
            or str(image_path) != job.get("local_image_path")
            or str(image_path) == job.get("raw_qwen_output_path")
            or existing_candidate(session, run, job) is not None):
        raise SeriesError("Invalid or duplicate Series candidate registration.")
    precision._check_result(run, job)


def _prepare_precision(session, run, spec):
    plan = _precision_plan(run, spec)
    matches = [r for r in session.get("generation_runs", []) if r["run_id"] == plan["run_id"]
               or r.get("plan", {}).get("series_binding", {}).get("series_job_id") == plan["series_binding"]["series_job_id"]]
    if len(matches) > 1:
        raise SeriesError("Multiple Precision runs refer to the same Series job.")
    if matches:
        result = matches[0]
        if result.get("kind") != "precision" or result["plan"] != plan:
            raise SeriesError("Saved Precision run differs from the Series job.")
        try:
            precision._integrity(session, result)
        except Exception as exc:
            result.update(status="FAILED", error=error(exc, "series_integrity"))
            save(session)
            raise
        return result
    result = {
        "run_id": plan["run_id"], "kind": "precision", "created_at": sessions.now_iso(),
        "status": "PLANNED", "plan": plan, "plan_sha256": payload_digest(plan),
        "output_node_id": plan["output_roles"]["final"], "error": None,
        "jobs": [{**copy.deepcopy(plan["jobs"][0]), "status": "PLANNED", "errors": [], "error": None,
                  "candidate_id": None, "output_descriptor": None, "prompt_id": None}],
    }
    session.setdefault("generation_runs", []).append(result)
    save(session)  # Deterministic link survives a crash before the series file is saved.
    return result


def _save_execution(session_id, run):
    try:
        sessions.atomic_write_json(sessions.session_path(session_id).parent / "series" / run["series_id"]
                                   / "series_plan.json", run)
    except OSError as exc:
        raise SessionPersistenceError(f"Cannot save Series execution state: {exc}") from exc


def run_series(session_id, *, series_id, allow_generation=False, timeout=600):
    """Resume saved Series jobs; default only reuses references and prepares jobs.

    GPU execution requires allow_generation=True. The session lock spans validation,
    Precision execution and Series synchronization, with no phase spoofing.
    """
    with session_lock(session_id):
        session = sessions.load_session(session_id)
        run = load_series_plan(session_id, series_id)
        primary = _execution_contract(session, run)
        for job, spec in zip(run["jobs"], run["plan"]["jobs"]):
            try:
                # Reload approval and verify all immutable inputs for every item.
                primary = _execution_contract(session, run)
                execution = {**_series_binding(run, spec), "seed": None, "prompt_id": None,
                             "resulting_candidate_id": None, "final_image_path": None,
                             "status": "PLANNED", "error": None}
                # A visual LOCK failure blocks new work, without rewriting successful execution.
                if (job.get("execution_blocked") or
                        job.get("manual_validation", {}).get("status") == "FAIL" or
                        job.get("lock_review") and not all(job["lock_review"]["checks"].values())):
                    job["validation"] = {"status": "FAIL", "note": "Explicit LOCK failure remains binding"}
                    continue
                if _reference_color(primary) == spec["variable_value"].casefold():
                    execution.update(execution_mode="reused_reference", resulting_candidate_id=primary["candidate_id"],
                                     final_image_path=primary["original_path"], status="REUSED_REFERENCE",
                                     reason="Requested liquid_color already present in approved Primary Reference.",
                                     reference_value_source=copy.deepcopy(primary["generation_settings"].get(
                                         "action_snapshot", primary["generation_settings"])))
                    job.update(candidate_id=primary["candidate_id"], prompt_id=None, raw_path=None,
                               final_path=primary["original_path"], output_status="REUSED_REFERENCE", error=None,
                               execution=execution)
                else:
                    precision_run = _prepare_precision(session, run, spec)
                    precision_job = precision_run["jobs"][0]
                    execution.update(seed=spec["seed"], precision_run_id=precision_run["run_id"])
                    job["execution"] = execution
                    _save_execution(session_id, run)
                    if allow_generation or existing_candidate(session, precision_run, precision_job):
                        precision._run_precision_locked(session, precision_run,
                                                       allow_generation=allow_generation, timeout=timeout)
                    status = precision_job["status"]
                    execution.update(status=status, prompt_id=precision_job.get("prompt_id"),
                                     resulting_candidate_id=precision_job.get("candidate_id"),
                                     final_image_path=precision_job.get("local_image_path"),
                                     error=copy.deepcopy(precision_job.get("error")))
                    job.update(output_status=status, candidate_id=execution["resulting_candidate_id"],
                               prompt_id=execution["prompt_id"], final_path=execution["final_image_path"],
                               raw_path=precision_job.get("raw_qwen_output_path"), error=execution["error"])
                    if precision_job.get("pixel_proof"):
                        job["pixel_proof"] = copy.deepcopy(precision_job["pixel_proof"])
                    if status == "SUCCEEDED":
                        job.setdefault("lock_review_status", "AWAITING_LOCK_REVIEW")
            except SessionPersistenceError:
                raise  # Never dispatch another job after losing durable state.
            except Exception as exc:
                job.update(output_status="FAILED", error=error(exc, "series_execution"))
                job.setdefault("execution", {**_series_binding(run, spec), "seed": None, "prompt_id": None,
                                             "resulting_candidate_id": None, "final_image_path": None})
                job["execution"].update(status="FAILED", error=copy.deepcopy(job["error"]))
            _save_execution(session_id, run)
        completed = sum(j["output_status"] in {"SUCCEEDED", "REUSED_REFERENCE"} for j in run["jobs"])
        failed = any(j["output_status"] in {"FAILED", "SUBMISSION_UNKNOWN"} for j in run["jobs"])
        run.update(status="SUCCEEDED" if completed == len(run["jobs"]) else
                   "PARTIAL_FAILED" if failed and completed else "FAILED" if failed else "PENDING",
                   updated_at=sessions.now_iso())
        from asset_validation import annotate_series
        annotate_series(session, run)
        _save_execution(session_id, run)
        return run


def resume_series(session_id, *, series_id, allow_generation=False, timeout=600):
    """Same durable adapter; no new plan, seed, prompt or candidate on resume."""
    return run_series(session_id, series_id=series_id, allow_generation=allow_generation, timeout=timeout)
