"""Publish versioned validation from bound, recorded evidence without inference.

Historical generation/series validation remains unchanged. Only the candidate's
CURRENT pointer and history change after two identical PASS replays.
"""
import copy
import json
import uuid
from pathlib import Path

import asset_validation as validation
import comfy_executor as comfy
import precision_edit as precision
import production_session as sessions
import semantic_validation as semantic
from generation_job import payload_digest
from session_lock import session_lock


def _file_reference(path):
    return {"path": str(Path(path).resolve()), "sha256": precision.sha256(path)}


def _stable(value):
    if isinstance(value, dict):
        return {k: _stable(v) for k, v in value.items() if k != "timestamp"}
    if isinstance(value, list):
        return [_stable(v) for v in value]
    return value


def _deterministic(report):
    semantic_checks = {r["check"] for r in report["requirements"]["semantic_requirements"]}
    return {r["check"]: r for r in report["checks"]
            if r["check"] not in semantic_checks and not r["check"].startswith("semantic_")}


def replay_validation(session_id, candidate_id, *, live_directory, expected_response_sha256, publish=False):
    """Offline even with publish=True; no provider/model/transport is invoked.

    expected_response_sha256 must come from the earlier evidence record, not an
    unverified response. publish=False calculates the report without writing it.
    """
    with session_lock(session_id):
        session_path = sessions.session_path(session_id)
        session_bytes = session_path.read_bytes()
        session = sessions.load_session(session_id)
        candidate = sessions.get_candidate(session, candidate_id)
        original_candidate = copy.deepcopy(candidate)
        suffix = candidate_id.rsplit("_", 1)[-1]
        directory = Path(live_directory)
        paths = {name: directory / f"{suffix}_{filename}.json" for name, filename in (
            ("response", "ollama_response"), ("request", "request_without_images"),
            ("runtime", "runtime"), ("live_report", "after"))}
        references = {name: _file_reference(path) for name, path in paths.items()}
        if references["response"]["sha256"] != expected_response_sha256:
            raise ValueError("Historical Qwen response hash mismatch")
        evidence = {name: comfy.read_json(path) for name, path in paths.items()}
        envelope, runtime, historic = evidence["response"], evidence["runtime"], evidence["live_report"]
        model_id = envelope.get("model")
        if (runtime.get("candidate_id") != candidate_id or runtime.get("status") != "COMPLETED"
                or envelope.get("done") is not True or not model_id
                or any(m != model_id for m in (runtime.get("actual_model"), evidence["request"].get("model"),
                                               historic.get("semantic_validation", {}).get("model_id")))):
            raise ValueError("Live evidence candidate/model/completion binding mismatch")
        runs = [r for r in session.get("generation_runs", [])
                if r.get("run_id") == candidate.get("settings", {}).get("run_id")]
        if len(runs) != 1:
            raise ValueError("Ambiguous source generation run")
        context = validation._artifact_context(session, candidate, runs[0])
        req = validation.requirements(context["asset_type"], context["rules"],
                                      context["requested_variable"], context["requested_value"])
        if historic.get("requirements") != req:
            raise ValueError("Controller requirements differ from the original live request")
        request = json.loads(next(m["content"] for m in evidence["request"]["messages"] if m["role"] == "user"))
        sent = request["requirements"]
        sent_by_id = {r.get("requirement_id", r.get("id")): r for r in sent}
        if len(sent_by_id) != len(sent) or set(sent_by_id) != {r["id"] for r in req["semantic_requirements"]}:
            raise ValueError("Original live request IDs do not match")
        for requirement in req["semantic_requirements"]:
            if any(sent_by_id[requirement["id"]].get(key) != requirement[key]
                   for key in ("group", "property", "validator", "expected", "supplemental_to")):
                raise ValueError("Original live request definition changed")
        if request["approved_type"]["snapshot_sha256"] != req["asset_type_snapshot_sha256"]:
            raise ValueError("Original live request Type snapshot mismatch")
        source_paths = {"image": candidate["path"], "reference": context["reference_path"],
                        "allowed_mask": context["allowed_mask_path"], "blend_mask": context["blend_mask_path"]}
        hashes = {key: precision.sha256(path) for key, path in source_paths.items() if path}
        if hashes != historic["input_hashes"]:
            raise ValueError("Live evidence is not bound to the current image/reference/masks")
        current = candidate.get("current_validation")
        previous = ([copy.deepcopy(current)] if current else [copy.deepcopy(j["validation"])
            for r in session.get("generation_runs", []) for j in r.get("jobs", [])
            if j.get("candidate_id") == candidate_id and j.get("validation")])
        if not previous:
            raise ValueError("Previous validation report missing")
        # Preserve full history, but deduplicate references copied into series jobs.
        previous = list({p["report_path"]: p for p in previous}.values())
        for pointer in previous:
            old = comfy.read_json(pointer["report_path"])
            if payload_digest(old) != pointer["report_sha256"] or old["status"] != pointer["status"]:
                raise ValueError("Previous validation report was modified")
            if old.get("input_hashes") != hashes:
                raise ValueError("Previous validation report refers to different artifacts")
            pointer["report_file_sha256"] = precision.sha256(pointer["report_path"])
        watched = {ref["path"]: ref["sha256"] for ref in references.values()}
        watched.update({str(path): hashes[key] for key, path in source_paths.items() if path})
        watched.update({p["report_path"]: p["report_file_sha256"] for p in previous})
        type_path = sessions.TYPE_ROOT / (sessions.slugify(req["asset_type_id"]) + ".json")
        watched[str(type_path)] = precision.sha256(type_path)
        watched[str(validation.RULES_PATH)] = precision.sha256(validation.RULES_PATH)
        raw = envelope["message"].get("content") or envelope["message"].get("thinking")
        saved = {"response": raw, "input_hashes": hashes, "model_id": model_id}
        first = validation.validate_artifact(candidate["path"], **context, saved_semantic_evidence=saved)
        second = validation.validate_artifact(candidate["path"], **context, saved_semantic_evidence=saved)
        if (first["status"] != "PASS" or second["status"] != "PASS" or _stable(first) != _stable(second)
                or _deterministic(first) != _deterministic(historic)):
            raise ValueError("Replay is not reproducibly PASS with unchanged deterministic evidence; nothing published")
        if (first["input_hashes"] != hashes or first["semantic_validation"]["response_contract_version"] != 2
                or first["automatic_human_approval"] is not False):
            raise ValueError("Replay contract/integrity mismatch")
        if session_path.read_bytes() != session_bytes or any(precision.sha256(p) != h for p, h in watched.items()):
            raise ValueError("Historical evidence or inputs changed during replay")
        if current:
            old = comfy.read_json(current["report_path"])
            if (old.get("replay_provenance", {}).get("historical_qwen_evidence", {}) == references["response"]
                    and old.get("semantic_contract_version") == 2 and old["status"] == "PASS"
                    and _stable(old["semantic_validation"]) == _stable(first["semantic_validation"])
                    and old["checks"] == first["checks"] and old["requirements"] == req):
                return {"status": "PASS", "published": True, "already_current": True, "pointer": current}
        revision = "replay_v2_" + uuid.uuid4().hex
        provenance = {"replayed_from_existing_evidence": True, "replay_timestamp": sessions.now_iso(),
            "reproducible_pass_runs": 2, "model_inference_calls": 0,
            "original_model_id": model_id,
            "original_provider_id": historic["semantic_validation"]["provider_id"],
            "original_live_timestamp": runtime.get("finished_at"),
            "historical_qwen_evidence": references["response"], "evidence_files": references,
            "previous_validation_reports": previous,
            "asset_type_snapshot": {"id": req["asset_type_id"], "snapshot_sha256": req["asset_type_snapshot_sha256"],
                                    **_file_reference(type_path)},
            "validation_rules": {"version": comfy.read_json(validation.RULES_PATH)["schema_version"],
                                 "rules_sha256": req["rules_sha256"], **_file_reference(validation.RULES_PATH)},
            "validator_version": validation.VERSION,
            "implementation": {name: _file_reference(Path(__file__).parent / name)
                               for name in ("semantic_validation.py", "asset_validation.py", "validation_replay.py")},
            "human_approval_unchanged": True, "candidate_human_approved": candidate.get("human_approved", False),
            "candidate_decision": candidate.get("decision")}
        report = {**first, "candidate_id": candidate_id, "candidate_image_sha256": hashes["image"],
                  "validation_revision_id": revision, "semantic_contract_version": semantic.CONTRACT_VERSION,
                  "replayed_from_existing_evidence": True, "replay_provenance": provenance}
        if not publish:
            return {"status": "PASS", "published": False, "report": report}
        report_path = session_path.parent / "validations" / "replays" / f"{suffix}_{revision}.json"
        if report_path.exists():
            raise FileExistsError("A historical validation report must never be overwritten")
        sessions.atomic_write_json(report_path, report)
        pointer = {"status": "PASS", "validation_revision_id": revision, "report_path": str(report_path),
                   "report_sha256": payload_digest(report), "report_file_sha256": precision.sha256(report_path)}
        candidate.setdefault("validation_history", []).extend(previous)
        candidate["current_validation"] = pointer
        if {k: v for k, v in candidate.items() if k not in {"current_validation", "validation_history"}} != {
                k: v for k, v in original_candidate.items() if k not in {"current_validation", "validation_history"}}:
            raise ValueError("Candidate fields changed unexpectedly")
        sessions.save_session(session)
        return {"status": "PASS", "published": True, "already_current": False, "pointer": pointer}
