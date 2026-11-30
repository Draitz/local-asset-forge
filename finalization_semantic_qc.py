"""Finalization adapter for the existing typed semantic provider / Vision-QC transport.

No production-quality scoring. Source validation remains a separate, immutable
prerequisite. Here the source is the reference for the background-removed image.
"""
import copy
import time

import asset_validation as validation
import semantic_validation as semantic

VERSION = "1.1"  # Invalidates live QC caches after typed integer normalization.


def build_requirements(validation_requirements, visual_profile, subject):
    requirements = copy.deepcopy(validation_requirements["semantic_requirements"])
    confidence = validation_requirements["rules_snapshot"].get("semantic_min_confidence", .85)
    # Reuse the existing semantic hard-flag policy, without production scores.
    hard_flags = visual_profile.get("hard_fail_flags", [])
    definitions = [
        ("subject", "semantic_property_lock",
         f"Same requested subject as the validated source ({subject}); only background removal is intended.",
         "subject_mismatch"),
        ("object_count", "semantic_property_lock",
         "Same number of intended subjects as the source; no additional subjects. Preserve a single object when the source has one.",
         "multiple_unrequested_subjects"),
        ("main_parts", "semantic_property_lock",
         "All visible main parts of the source subject remain present; no missing main parts or severe clipping.",
         "severe_crop"),
        ("major_artifact", "semantic_presence_lock", False, "major_artifact"),
    ]
    for key, validator, expected, flag in definitions:
        rid = f"finalization:{key}"
        if any(r["id"] == rid for r in requirements):
            raise ValueError("Reserved finalization requirement ID")
        requirements.append({"id": rid, "check": rid, "group": "lock", "property": key,
                             "validator": validator, "expected": expected, "min_confidence": confidence,
                             "hard_semantic_lock": flag in hard_flags, "supplemental_to": []})
    return requirements


def evaluate(source_path, final_path, *, requirements, context, hashes, provider):
    started = time.monotonic()
    report = semantic.evaluate(provider, source_path, final_path, requirements, context, hashes)
    return _aggregate(report, requirements, started)


def replay(raw, *, requirements, hashes, recorded_hashes, model_id, provider_id):
    """Replay only the originally evaluated image pair; never invoke a provider."""
    started = time.monotonic()
    report = semantic.evaluate_saved_response(raw, requirements, hashes,
        recorded_hashes=recorded_hashes, model_id=model_id, provider_id=provider_id)
    return {**_aggregate(report, requirements, started), "replayed_from_existing_evidence": True}


def _aggregate(report, requirements, started):
    groups = {r["id"]: r["group"] for r in requirements}
    checks = [validation.result(row["id"], row["validation_status"],
                                blocking=groups[row["id"]] != "preference")
              for row in report["requirements"]]
    checks.append(validation.result("semantic_response_contract",
                                    "REVIEW" if report["protocol_issues"] or report["error"] else "PASS"))
    return {**report, "stage": "finalization_semantic_qc", "version": VERSION,
            "status": validation.aggregate(checks), "checks": checks,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "automatic_human_approval": False}
