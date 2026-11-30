"""Candidate-level finalization; explicit execution, durable resume, no approval.

Planning is offline. Execution reuses the existing BiRefNet API workflow and
shared singleton job transport. Pack ranking/consistency are separate stages.
"""
import copy
import shutil
import uuid
from pathlib import Path

import asset_validation as validation
import comfy_executor as comfy
import finalization_semantic_qc as semantic_qc
import image_qc
import image_visual_qc
import production_session as sessions
import semantic_validation
from generation_job import SessionPersistenceError, error, payload_digest, process_job, save
from session_lock import session_lock

VERSION = "1.0"
WORKFLOW_ID = "image_background_remove"


def plan_background_strategy(session_id, candidate_id, *, recipe_id=None, desired_background=None,
                             background_context=None, transparency_risk=None):
    """Read-only proposal under the existing source gate; does not create/update a run.

    Legacy plan_finalization/run_finalization retain their frozen BiRefNet contract.
    This explicit planning API is not an execution switch for those runs.
    """
    from background_strategy import resolve_background_strategy
    session = sessions.load_session(session_id)
    candidate, source, _, _, asset_type, _ = _validated_source(session, candidate_id)
    recorded_recipe = (candidate.get("settings") or {}).get("recipe_id")
    if recipe_id and recorded_recipe and recipe_id != recorded_recipe:
        raise ValueError("Background planning cannot replace the recorded generation recipe")
    selected = recipe_id or recorded_recipe
    recipes = comfy.read_json(Path(__file__).parent / "config" / "generation_recipes.json")["recipes"]
    if selected and selected not in recipes:
        raise ValueError("Unknown generation recipe for background planning")
    recipe = recipes.get(selected)
    registry = comfy.read_json(Path(__file__).parent / "config" / "workflow_registry.json")
    workflow = registry.get((recipe or {}).get("workflow_id"))
    report = resolve_background_strategy(source["path"], recipe=recipe, workflow=workflow, asset_type=asset_type,
        desired_background=desired_background, background_context=background_context,
        transparency_risk=transparency_risk, semantic_available=WORKFLOW_ID in registry)
    if report["source_sha256"] != source["sha256"] or image_qc.file_sha256(source["path"]) != source["sha256"]:
        raise ValueError("Source changed during strategy planning")
    report.update(candidate_id=candidate_id, planning_only=True, legacy_run_unchanged=True,
                  recipe_snapshot_sha256=payload_digest(recipe) if recipe else None,
                  workflow_snapshot_sha256=payload_digest(workflow) if workflow else None)
    return report


def _validated_source(session, candidate_id):
    candidate = sessions.get_candidate(session, candidate_id)
    source = {"path": str(Path(candidate["path"]).resolve()),
              "sha256": image_qc.file_sha256(candidate["path"])}
    linked = [{"run_id": run.get("run_id", run.get("series_id")), "job_index": job["job_index"],
               "pointer": job.get("validation") or {}}
              for run in session.get("generation_runs", []) for job in run.get("jobs", [])
              if job.get("candidate_id") == candidate_id]
    current = candidate.get("current_validation")
    if current is not None:
        # A versioned candidate report supersedes historical generation-time QC.
        # Never rewrite generation jobs or fall back if the CURRENT report fails.
        linked = [{"validation_revision_id": current["validation_revision_id"], "pointer": current}]
    if not linked:
        raise ValueError("Candidate has no persisted validation binding")
    bindings, reports = [], []
    for binding in linked:
        pointer = binding["pointer"]
        if pointer.get("status") != "PASS":
            raise ValueError("Finalization requires validation.status == PASS on every candidate binding")
        report = comfy.read_json(pointer["report_path"])
        if current is not None and (report.get("candidate_id") != candidate_id
                or report.get("validation_revision_id") != current["validation_revision_id"]):
            raise ValueError("Current validation report belongs to another candidate/revision")
        if (payload_digest(report) != pointer.get("report_sha256") or report.get("status") != "PASS"
                or validation.aggregate(report.get("checks", [])) != "PASS"):
            raise ValueError("Validation report integrity/status mismatch")
        if (report.get("input_hashes", {}).get("image") != source["sha256"]
                or Path(report.get("paths", {}).get("image", "")).resolve() != Path(source["path"])):
            raise ValueError("Validation report is not bound to the current source image")
        bindings.append({**{k: v for k, v in binding.items() if k != "pointer"},
                         "status": "PASS", "report_path": pointer["report_path"],
                         "report_sha256": pointer["report_sha256"],
                         "report_file_sha256": image_qc.file_sha256(pointer["report_path"])})
        reports.append(report)
    req = reports[0]["requirements"]
    if any(report["requirements"] != req for report in reports):
        raise ValueError("Conflicting validation requirements for this candidate")
    type_id = req.get("asset_type_id")
    if not type_id:
        raise ValueError("Validation must be bound to an Approved Asset Type")
    asset_type = sessions.load_approved_type(type_id)
    # Verify explicit type approval, snapshot and the controller-owned requirements.
    current_req = validation.requirements(asset_type, req["rules_snapshot"],
                                          req.get("requested_variable"), req.get("requested_value"))
    if current_req != req:
        raise ValueError("Approved Type/validation requirements changed")
    category = (asset_type.get("classification") or {}).get("asset_type") or session["briefing"].get("asset_type")
    image_qc.load_profile(category)
    image_visual_qc.load_profile(category)
    return candidate, source, bindings, req, asset_type, category


def _state(session, run, status):
    if run["finalization"]["status"] != status:
        run["history"].append({"timestamp": sessions.now_iso(), "status": status})
    run["finalization"] = {"status": status, "updated_at": sessions.now_iso()}
    save(session)


def plan_finalization(session_id, candidate_id):
    """Offline, idempotent plan. Never calls any model or changes a candidate."""
    with session_lock(session_id):
        session = sessions.load_session(session_id)
        candidate, source, bindings, req, asset_type, category = _validated_source(session, candidate_id)
        identity = payload_digest({"candidate": candidate_id, "source": source, "validation": bindings})
        existing = [r for r in session.get("finalization_runs", []) if r["identity_sha256"] == identity]
        if len(existing) > 1:
            raise ValueError("Duplicate finalization run identity")
        if existing:
            _verify_plan(session, existing[0])
            return existing[0]
        definition = comfy.load_workflow_definition(WORKFLOW_ID)
        config = definition["config"]
        if config.get("family") != "background_removal":
            raise ValueError("Background-removal workflow required")
        run_id = "finalize_" + uuid.uuid4().hex
        directory = sessions.session_path(session_id).parent / "finalization" / run_id
        input_name = f"asset-forge/finalization/{run_id}/source{Path(source['path']).suffix.lower()}"
        payload = comfy.build_workflow_payload(WORKFLOW_ID, {
            "reference_image": input_name, "filename_prefix": f"asset-forge/finalization/{run_id}/final"}, strict=True)
        payload_path = directory / "background_payload.json"
        plan = {"source_candidate_id": candidate_id, "asset_type_id": asset_type["id"],
                "source": source, "validation_reports": bindings,
                "validation_requirements": req, "qc_asset_type": category,
                "subject": session["briefing"]["user_request"],
                "approved_type": {k: asset_type.get(k) for k in ("id", "display_name", "snapshot_sha256")},
                "lineage": {k: candidate.get(k) for k in ("parent_candidate_id", "root_candidate_id")},
                "background_removal": {"method": config["method"], "model": config["model"],
                    "workflow_id": WORKFLOW_ID, "recipe_id": None, "workflow_registry_snapshot": config,
                    "template_sha256": payload_digest(definition["template"]), "input_name": input_name},
                "output_node_id": config["output_roles"]["final"],
                "payload_snapshot_path": str(payload_path), "payload_sha256": payload_digest(payload)}
        run = {"schema_version": VERSION, "run_id": run_id, "finalization_run_id": run_id,
               "identity_sha256": identity, "plan": plan, "plan_sha256": payload_digest(plan),
               "source_candidate_id": candidate_id, "asset_type_id": asset_type["id"],
               "output_node_id": plan["output_node_id"], "created_at": sessions.now_iso(),
               "finalization": {"status": "PLANNED"}, "human_approved": False,
               "background_output": None, "final_image": None,
               "technical_qc": None, "semantic_qc": None, "qc_cache_key": None,
               "qc_history": [], "errors": [], "history": [],
               "jobs": [{"job_index": 1, "status": "PLANNED", "prompt_id": None,
                         "payload_snapshot_path": str(payload_path), "payload_sha256": plan["payload_sha256"],
                         "errors": [], "error": None}]}
        sessions.atomic_write_json(payload_path, payload)
        session.setdefault("finalization_runs", []).append(run)
        save(session)
        return run


def _verify_plan(session, run):
    plan = run["plan"]
    if payload_digest(plan) != run["plan_sha256"]:
        raise ValueError("Finalization plan was modified")
    candidate, source, bindings, req, asset_type, category = _validated_source(session, plan["source_candidate_id"])
    if (source != plan["source"] or bindings != plan["validation_reports"]
            or req != plan["validation_requirements"] or category != plan["qc_asset_type"]
            or asset_type["id"] != plan["asset_type_id"]
            or {k: candidate.get(k) for k in plan["lineage"]} != plan["lineage"]):
        raise ValueError("Finalization source/validation binding changed")
    if (run["run_id"] != run["finalization_run_id"] or sessions.slugify(run["run_id"]) != run["run_id"]
            or run["source_candidate_id"] != plan["source_candidate_id"]
            or run["asset_type_id"] != plan["asset_type_id"]):
        raise ValueError("Finalization run identity changed")
    if len(run["jobs"]) != 1 or run["output_node_id"] != plan["output_node_id"]:
        raise ValueError("Finalization job binding changed")
    job = run["jobs"][0]
    if job["job_index"] != 1 or job.get("candidate_id"):
        raise ValueError("Finalization is one artifact job, not candidate generation")
    if any(job[key] != plan[key] for key in ("payload_snapshot_path", "payload_sha256")):
        raise ValueError("Finalization payload binding changed")
    if payload_digest(comfy.read_json(plan["payload_snapshot_path"])) != plan["payload_sha256"]:
        raise ValueError("Finalization payload snapshot changed")
    directory = sessions.session_path(session["id"]).parent / "finalization" / run["run_id"]
    if Path(plan["payload_snapshot_path"]).resolve() != (directory / "background_payload.json").resolve():
        raise ValueError("Finalization payload path escaped its run")
    for record, name in ((run.get("background_output"), "job_01.png"), (run.get("final_image"), "final.png")):
        if record and Path(record["path"]).resolve() != (directory / name).resolve():
            raise ValueError("Finalization output path escaped its run")
    if job.get("local_image_path") and Path(job["local_image_path"]).resolve() != (directory / "job_01.png").resolve():
        raise ValueError("Background output path changed")


def _select_output(run, job, images):
    selected = [image for image in images if image.get("node_id") == run["output_node_id"]
                and image.get("type") == "output"]
    if len(selected) != 1:
        raise ValueError("Expected one final background-removal output")
    return selected[0]


def _register_background(session, run, job):
    # Register an artifact on this run only: never a new Production Candidate.
    path = job["local_image_path"]
    digest = image_qc.file_sha256(path)
    previous = run.get("background_output")
    if previous and previous["sha256"] != digest:
        raise ValueError("Original background-removal output changed")
    run["background_output"] = {"path": path, "sha256": digest, "prompt_id": job["prompt_id"]}


def _prepare_final(session, run):
    background = run["background_output"]
    if image_qc.file_sha256(background["path"]) != background["sha256"]:
        raise ValueError("Original background-removal output changed")
    path = Path(background["path"]).with_name("final.png")
    if not path.is_file():
        temporary = path.with_suffix(".png.tmp")
        shutil.copyfile(background["path"], temporary)
        temporary.replace(path)
    run["final_image"] = {"path": str(path), "sha256": image_qc.file_sha256(path)}
    save(session)


def _run_qc(session, run, provider):
    plan = run["plan"]
    image = run["final_image"]
    category = plan["qc_asset_type"]
    visual_profile = image_visual_qc.load_profile(category)
    requirements = semantic_qc.build_requirements(plan["validation_requirements"], visual_profile, plan["subject"])
    cache_key = payload_digest({"final": image["sha256"], "source": plan["source"]["sha256"],
        "technical_profile": image_qc.load_profile(category), "requirements": requirements,
        "provider": str(getattr(provider, "provider_id", "custom_semantic_provider")),
        "model": str(getattr(provider, "model_id", "unspecified")),
        "adapter_version": semantic_qc.VERSION, "version": VERSION})
    if run["qc_cache_key"] != cache_key:
        if run["technical_qc"] is not None or run["semantic_qc"] is not None:
            run["qc_history"].append({"invalidated_at": sessions.now_iso(), "cache_key": run["qc_cache_key"],
                "technical_qc": run["technical_qc"], "semantic_qc": run["semantic_qc"]})
        run.update(technical_qc=None, semantic_qc=None, qc_cache_key=cache_key)
    _state(session, run, "QC_RUNNING")
    if run["technical_qc"] is None:
        report = image_qc.technical_qc(image["path"], category)
        metadata = report.get("metadata", {})
        # Universal delivery contract, including profiles that do not require alpha.
        if metadata.get("format") != "PNG" or metadata.get("has_alpha") is not True:
            image_qc.add_check(report["checks"], check_id="final_png_alpha", passed=False,
                               message="Finalization requires a readable PNG with an alpha channel.")
            report["status"] = "FAIL"
            report["summary"]["failed"] += 1
        run["technical_qc"] = report
        run["alpha_stats"] = metadata.get("alpha")
        save(session)
    technical = run["technical_qc"]["status"]
    if technical == "FAIL":
        _state(session, run, "FAILED")
        return
    old_semantic = run["semantic_qc"]
    # Valid REVIEW/FAIL evidence is cached; provider outages may be retried on resume.
    if old_semantic is None or old_semantic.get("error"):
        if old_semantic:
            run.setdefault("semantic_attempts", []).append(old_semantic)
        run["semantic_qc"] = semantic_qc.evaluate(plan["source"]["path"], image["path"],
            requirements=requirements, provider=provider,
            context={"approved_type": plan["approved_type"], "vision_asset_type": category},
            hashes={"reference": plan["source"]["sha256"], "image": image["sha256"]})
        if run["semantic_qc"].get("error"):
            run["errors"].append({"stage": "semantic_qc", "timestamp": sessions.now_iso(),
                                   "message": run["semantic_qc"]["error"]})
        save(session)
    if (image_qc.file_sha256(image["path"]) != image["sha256"]
            or image_qc.file_sha256(plan["source"]["path"]) != plan["source"]["sha256"]):
        run["qc_cache_key"] = None
        raise ValueError("QC input changed during evaluation; results invalidated")
    semantic = run["semantic_qc"]["status"]
    if semantic == "FAIL":
        _state(session, run, "FAILED")
    elif semantic != "PASS" or technical != "PASS":
        _state(session, run, "REVIEW")
    else:
        _state(session, run, "QC_PASS")
        _state(session, run, "READY_FOR_HUMAN_REVIEW")


def run_finalization(session_id, run_id, *, allow_processing=False, timeout=900, semantic_provider=None):
    """Explicitly run/resume local BiRefNet + semantic QC. No ranking or approval.

    Offline callers leave allow_processing false, or inject mocked transport and
    a semantic provider in tests. No network/model activity occurs on import/plan.
    """
    if not allow_processing:
        raise ValueError("Local model execution requires allow_processing=True")
    with session_lock(session_id):
        session = sessions.load_session(session_id)
        run = next((r for r in session.get("finalization_runs", []) if r["run_id"] == run_id), None)
        if run is None:
            raise KeyError("Unknown finalization run")
        stage = "verify_plan"
        try:
            _verify_plan(session, run)
            job = run["jobs"][0]
            plan = run["plan"]
            if not run["background_output"] or not Path(run["background_output"]["path"]).is_file():
                stage = "background_removal"
                _state(session, run, "BACKGROUND_REMOVING")
                # Never re-upload or POST when a persisted prompt_id already exists.
                if job["status"] == "PLANNED" and not job.get("prompt_id"):
                    job["input_upload"] = comfy.provision_image(plan["source"]["path"],
                        input_name=plan["background_removal"]["input_name"], expected_sha256=plan["source"]["sha256"])
                    save(session)
                process_job(session, run, job, timeout, register=_register_background,
                    output_directory="finalization", output_type="output", label="background removal",
                    select_output=_select_output)
                if job["status"] != "SUCCEEDED":
                    if job.get("error"):
                        run["errors"].append(copy.deepcopy(job["error"]))
                    _state(session, run, "FAILED")
                    return run
            stage = "prepare_final"
            _prepare_final(session, run)
            _state(session, run, "BACKGROUND_READY")
            stage = "qc"
            _run_qc(session, run, semantic_provider if semantic_provider is not None
                    else semantic_validation.LocalQwenSemanticProvider())
        except SessionPersistenceError:
            raise
        except Exception as exc:
            run["errors"].append(error(exc, stage))
            _state(session, run, "FAILED")
        return run
