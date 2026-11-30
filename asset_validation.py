"""Offline, type-driven validation. PASS never means HUMAN_APPROVED."""
import copy
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter

import comfy_executor as comfy
import precision_edit as precision
import production_session as sessions
import semantic_validation as semantic
from generation_job import payload_digest

VERSION = "1.1"
RULES_PATH = Path(__file__).parent / "config" / "asset_validation_rules.json"
STATES = {"PASS", "REVIEW", "FAIL"}


class NeedsReview(ValueError):
    pass


def result(check, status, *, blocking=True, metrics=None, note=None):
    if status not in STATES and not (check == "outline_consistency_lock" and status == "NOT_APPLICABLE"):
        raise ValueError("Unknown validation result")
    if status == "NOT_APPLICABLE":
        blocking = False  # A required/unresolved outline is separately REVIEW, never an implicit PASS.
    return {"check": check, "status": status, "blocking": blocking,
            "metrics": metrics or {}, "note": note}


def aggregate(checks):
    states = {c["status"] for c in checks if c["blocking"]}
    return "FAIL" if "FAIL" in states else "REVIEW" if "REVIEW" in states or not states else "PASS"


def resolve_rules(asset_type):
    registry = comfy.read_json(RULES_PATH)
    if registry.get("schema_version") != 1:
        raise ValueError("Unsupported validation rules schema")
    rules = copy.deepcopy(registry["defaults"])
    specific = registry.get("asset_types", {}).get((asset_type or {}).get("id"), {})
    if specific and specific.get("asset_type_snapshot_sha256") != asset_type.get("snapshot_sha256"):
        raise ValueError("Validation rules belong to a different approved type snapshot")
    rules.update(copy.deepcopy(specific))
    rules.update(copy.deepcopy((asset_type or {}).get("validation_rules", {})))
    return rules


def requirements(asset_type, rules, requested_variable=None, requested_value=None):
    control = copy.deepcopy((asset_type or {}).get("control", {"lock": {}, "variable": [], "preference": {}}))
    groups = [set(control[k]) for k in ("lock", "variable", "preference")]
    if any(groups[a] & groups[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("LOCK / VARIABLE / PREFERENCE overlap")
    if asset_type:
        digest = payload_digest({k: v for k, v in asset_type.items() if k != "snapshot_sha256"})
        if asset_type.get("snapshot_sha256") != digest or not asset_type.get("human_approved"):
            raise ValueError("Approved type snapshot is invalid")
        if asset_type.get("human_approval", {}).get("approved") is not True:
            raise ValueError("Explicit type approval is missing")
    bindings = rules.get("lock_bindings", {})
    if set(bindings) - groups[0] or set(rules.get("variable_bindings", {})) - groups[1]:
        raise ValueError("Validation bindings refer to undeclared properties")
    for binding in bindings.values():
        if binding not in {"geometry", "silhouette", "canvas", "semantic", "outline_consistency_lock"}:
            raise ValueError("Unknown LOCK validator")
    return {"asset_type_id": (asset_type or {}).get("id"),
            "asset_type_snapshot_sha256": (asset_type or {}).get("snapshot_sha256"),
            "control": control, "lock_bindings": bindings,
            "semantic_requirements": semantic.build_requirements(control, rules, requested_variable, requested_value),
            "requested_variable": requested_variable, "requested_value": requested_value,
            "rules_snapshot": copy.deepcopy(rules), "rules_sha256": payload_digest(rules)}


def _foreground(image, rule):
    mode = rule.get("mode", "alpha")
    if mode == "alpha":
        alpha = image.getchannel("A")
        if alpha.getextrema()[0] == 255:
            raise NeedsReview("Opaque image: configure background segmentation or supply an alpha image")
        mask = alpha.point(lambda x: 255 if x > rule.get("threshold", 8) else 0)
    elif mode == "background":
        background = Image.new("RGB", image.size, tuple(rule["rgb"]))
        bands = ImageChops.difference(image.convert("RGB"), background).split()
        distance = ImageChops.lighter(ImageChops.lighter(bands[0], bands[1]), bands[2])
        mask = distance.point(lambda x: 255 if x > rule.get("distance", 24) else 0)
        mask = ImageChops.multiply(mask, image.getchannel("A").point(lambda x: 255 if x > 8 else 0))
    else:
        raise ValueError("Unknown foreground extraction mode")
    if not mask.getbbox() or mask.histogram()[0] == 0:
        raise NeedsReview("Foreground extraction is empty or covers the entire canvas")
    return mask


def _outline_check(parent, image, rule, primary):
    """Opt-in only. Keep Precision's parent separate from an Approved primary reference."""
    from outline_consistency import outline_consistency_lock
    try:
        if rule is None:
            raise ValueError("Outline LOCK binding needs an explicit outline rule")
        if primary:
            if not primary.get("path") or not primary.get("sha256"):
                raise ValueError("Approved outline reference needs path and SHA256")
            if precision.sha256(primary["path"]) != primary["sha256"]:
                raise ValueError("Approved outline reference SHA256 mismatch")
            parent = precision.rgba(primary["path"])
        report = outline_consistency_lock(parent, image, rule)
        if primary:
            if precision.sha256(primary["path"]) != primary["sha256"]:
                raise ValueError("Approved outline reference changed during analysis")
            report["approved_reference"] = {k: primary.get(k) for k in ("candidate_id", "path", "sha256")}
        return result("outline_consistency_lock", report["status"],
                      blocking=report["status"] != "NOT_APPLICABLE", metrics=report,
                      note="Experimental source-relative outline evidence; never sole FAIL")
    except Exception as exc:
        return result("outline_consistency_lock", "REVIEW", note=str(exc))


def geometry(reference_mask, candidate_mask, rule):
    w, h = candidate_mask.size
    a, b = reference_mask.getbbox(), candidate_mask.getbbox()
    center = max(abs((a[0] + a[2] - b[0] - b[2]) / (2*w)),
                 abs((a[1] + a[3] - b[1] - b[3]) / (2*h)))
    extent = max(abs((a[2]-a[0])-(b[2]-b[0]))/w, abs((a[3]-a[1])-(b[3]-b[1]))/h)
    status = "FAIL" if center > rule["center_fail"] or extent > rule["extent_fail"] else (
        "REVIEW" if center > rule["center_review"] or extent > rule["extent_review"] else "PASS")
    return result("geometry", status, metrics={"center_shift_fraction": center, "extent_change_fraction": extent,
                                               "reference_bbox": list(a), "candidate_bbox": list(b)})


def silhouette(reference_mask, candidate_mask, rule):
    overlap = ImageChops.multiply(reference_mask, candidate_mask).histogram()[255]
    union = ImageChops.lighter(reference_mask, candidate_mask).histogram()[255]
    iou = overlap / union
    return result("silhouette", "FAIL" if iou < rule["fail_iou"] else "REVIEW" if iou < rule["review_iou"] else "PASS",
                  metrics={"iou": iou, "intersection_pixels": overlap, "union_pixels": union})


def boundary_seam(parent, final, allowed, blend=None, *, jump_threshold=48, review_fraction=0.10, band_width=3):
    """Directional RGB gradient excess along permission/blend contours, in 8-bit units.

    Excess = max(0, final cross-edge gradient - max(parent cross-edge gradient,
    final adjacent inward gradient)). This detects abrupt local transitions, not
    semantic correctness. Legitimate high-contrast edits may also need review.
    """
    if not 0 < jump_threshold <= 255 or not 0 < review_fraction <= 1 or type(band_width) is not int or not 2 <= band_width <= 16:
        raise ValueError("Invalid boundary seam thresholds")
    contours = [("allowed", allowed)]
    if blend is not None:
        contours.extend((f"blend_{level}", blend.point(lambda v, t=level: 255 if v >= t else 0))
                        for level in (1, 128, 254))
    before, after = parent.convert("RGB").load(), final.convert("RGB").load()
    w, h = final.size
    reports = []
    def delta(a, b):
        return max(abs(x-y) for x, y in zip(a, b))
    for name, mask in contours:
        boundary = ImageChops.subtract(mask, precision._erode_mask(mask, 1))
        bbox = boundary.getbbox()
        if not bbox:
            continue
        mp, bp = mask.load(), boundary.load()
        values, halos, locations = [], [], []
        for y in range(bbox[1], bbox[3]):
            for x in range(bbox[0], bbox[2]):
                if not bp[x, y]:
                    continue
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    outside, inside = (x+dx, y+dy), (x-dx, y-dy)
                    if not (0 <= x+dx < w and 0 <= y+dy < h and 0 <= x-dx < w and 0 <= y-dy < h):
                        continue
                    if mp[outside] or not mp[inside]:
                        continue
                    excess = max(0, delta(after[x,y], after[outside]) -
                                 max(delta(before[x,y], before[outside]), delta(after[x,y], after[inside])))
                    halo = 0
                    for depth in range(1, band_width):
                        points = [(x-k*dx, y-k*dy) for k in (depth-1, depth, depth+1)]
                        if not all(0 <= a < w and 0 <= b < h and mp[a,b] for a,b in points):
                            continue
                        def overshoot(pixels):
                            a, b, c = (pixels[p] for p in points)
                            return max(max(0, mid-max(left,right), min(left,right)-mid)
                                       for left,mid,right in zip(a,b,c))
                        halo = max(halo, overshoot(after)-overshoot(before))
                    values.append(excess)
                    halos.append(halo)
                    if max(excess,halo) > jump_threshold and len(locations) < 32:
                        locations.append([x, y, excess, halo])
        if values:
            fraction = sum(max(v,h) > jump_threshold for v,h in zip(values,halos))/len(values)
            values.sort()
            reports.append({"contour": name, "samples": len(values),
                            "suspicious_fraction": fraction,
                            "halo_fraction": sum(h > jump_threshold for h in halos)/len(halos),
                            "p95_gradient_excess": values[int((len(values)-1)*.95)],
                            "example_locations": locations})
    review = not reports or any(r["suspicious_fraction"] >= review_fraction for r in reports)
    return result("boundary_seam", "REVIEW" if review else "PASS",
                  metrics={"contours": reports, "jump_threshold": jump_threshold, "review_fraction": review_fraction, "band_width": band_width},
                  note="Heuristic seam/halo signal only; never a hard rejection or a proof of visual quality")


def _provider_check(name, requirement, context, providers, *, blocking=True):
    provider = providers.get(name)
    if provider is None:
        return result(requirement["check"], "REVIEW", blocking=blocking,
                      note="No provider configured; semantic/human verification remains open")
    try:
        response = provider(copy.deepcopy(requirement), copy.deepcopy(context))
    except Exception as exc:
        raise NeedsReview(f"Provider unavailable: {exc}") from exc
    if not isinstance(response, dict) or response.get("status") not in STATES or not response.get("evidence"):
        raise NeedsReview("Provider must return PASS/REVIEW/FAIL with evidence")
    return result(requirement["check"], response["status"] if blocking else "REVIEW", blocking=blocking,
                  note=str(response["evidence"]))


def _color_check(image, mask, binding, value):
    target = binding.get("values", {}).get(str(value).casefold())
    if mask is None or target is None:
        raise NeedsReview("Color verification requires a target-region mask and a configured value")
    hue, saturation, brightness = image.convert("RGB").convert("HSV").split()
    low, high = target["hue_degrees"]
    selected_hue = hue.point(lambda v: 255 if (low <= v*360/255 <= high if low <= high
                                             else v*360/255 >= low or v*360/255 <= high) else 0)
    chromatic = ImageChops.multiply(saturation.point(lambda v: 255 if v/255 >= binding.get("min_saturation", .25) else 0),
                                   brightness.point(lambda v: 255 if v/255 >= binding.get("min_value", .12) else 0))
    matched = ImageChops.multiply(ImageChops.multiply(selected_hue, chromatic), mask).histogram()[255]
    count = mask.histogram()[255]
    fraction = matched/count
    status = "PASS" if fraction >= binding.get("pass_fraction", .60) else (
        "FAIL" if fraction < binding.get("fail_fraction", .20) else "REVIEW")
    return result("requested_variable", status, metrics={"matching_pixels": matched, "region_pixels": count,
                                                         "matching_fraction": fraction},
                  note="Configured HSV evidence in target region; does not prove semantic target identity")


def _appearance_signal(parent, image, region, minimum_iou=.5):
    """Advisory brightness-pattern evidence, not a semantic reflection judgment."""
    if parent is None or region is None or parent.size != image.size:
        raise NeedsReview("Appearance comparison needs a comparable reference and explicit region")
    masks, thresholds = [], []
    for source in (parent, image):
        value = source.convert("RGB").convert("HSV").getchannel("V")
        histogram = value.histogram(mask=region)
        total, cumulative, threshold = sum(histogram), 0, 255
        if sum(bool(n) for n in histogram) < 2:
            raise NeedsReview("Region has insufficient brightness structure for a preference signal")
        for level, count in enumerate(histogram):
            cumulative += count
            if cumulative >= total*.90:
                threshold = level
                break
        thresholds.append(threshold)
        masks.append(ImageChops.multiply(region, value.point(lambda v: 255 if v >= threshold else 0)))
    overlap = ImageChops.multiply(*masks).histogram()[255]
    union = ImageChops.lighter(*masks).histogram()[255]
    iou = overlap/union
    return result("preference_appearance", "REVIEW" if iou < minimum_iou else "PASS", blocking=False,
                  metrics={"bright_region_iou": iou, "value_thresholds": thresholds},
                  note="Relative bright-area layout differs; cannot attribute this solely to reflections or distinguish intended color effects")


def validate_artifact(image_path, *, asset_type=None, rules=None, reference_path=None,
                      allowed_mask_path=None, blend_mask_path=None, dimensions=None,
                      requested_variable=None, requested_value=None, expected_hashes=None, providers=None,
                      semantic_provider=None, saved_semantic_evidence=None):
    """Offline by default; an explicit provider may use the existing local vision API.

    Never writes candidates or approval decisions. Legacy callbacks remain supported.
    """
    if saved_semantic_evidence is not None and semantic_provider is not None:
        raise ValueError("Choose saved evidence or a live provider, never both")
    rules = copy.deepcopy(rules if rules is not None else resolve_rules(asset_type))
    req = requirements(asset_type, rules, requested_variable, requested_value)
    checks, hashes = [], {}
    semantic_report = None
    paths = {"image": image_path, "reference": reference_path, "allowed_mask": allowed_mask_path, "blend_mask": blend_mask_path}
    context = {"paths": {k: str(v) if v else None for k,v in paths.items()}, "requirements": req}
    def check(name, fn, blocking=True):
        try:
            item = fn()
        except NeedsReview as exc:
            item = result(name, "REVIEW", blocking=blocking, note=str(exc))
        except Exception as exc:
            item = result(name, "FAIL" if blocking else "REVIEW", blocking=blocking, note=str(exc))
        checks.append(item)
        return item
    def integrity():
        for key, path in paths.items():
            if (expected_hashes or {}).get(key) and not path:
                raise ValueError(f"Missing required {key} artifact")
            if path:
                hashes[key] = precision.sha256(path)
                if (expected_hashes or {}).get(key) and hashes[key] != expected_hashes[key]:
                    raise ValueError(f"{key} SHA256 mismatch")
        return result("artifact_integrity", "PASS")
    check("artifact_integrity", integrity)
    if asset_type is None:
        checks.append(result("approved_type", "REVIEW", note="No Approved Asset Type yet; no LOCK contract can be claimed"))
    try:
        image = precision.rgba(image_path)
        parent = precision.rgba(reference_path) if reference_path else None
        primary = next((r for r in (asset_type or {}).get("references", [])
                        if r["candidate_id"] == (asset_type or {}).get("primary_reference_candidate_id")), None)
        type_size = [primary["width"], primary["height"]] if primary else None
        selected_size = rules.get("canvas_dimensions") or type_size or dimensions
        expected_size = tuple(selected_size) if selected_size else parent.size if parent else None
        checks.append(result("canvas", "REVIEW" if expected_size is None else "PASS" if image.size == expected_size else "FAIL",
                             metrics={"actual": list(image.size), "expected": list(expected_size) if expected_size else None}))
        allowed, blend = None, None
        if blend_mask_path and not allowed_mask_path:
            checks.append(result("protected_pixel_lock", "FAIL", note="Blend mask requires a separate Allowed mask"))
        if allowed_mask_path:
            try:
                allowed, blend, _ = precision.read_masks(allowed_mask_path, image.size, blend_mask_path)
                if parent is None:
                    raise NeedsReview("Protected pixel lock requires its parent image")
                proof = precision.pixel_check(reference_path, image_path, allowed_mask_path)
                checks.append(result("protected_pixel_lock", "FAIL" if proof["changed_protected_pixel_count"] else "PASS", metrics=proof))
                check("boundary_seam", lambda: boundary_seam(parent, image, allowed, blend if blend_mask_path else None,
                                                             **rules["boundary_seam"]))
            except Exception as exc:
                checks.append(result("protected_pixel_lock", "REVIEW" if isinstance(exc, NeedsReview) else "FAIL", note=str(exc)))
        if parent and parent.size == image.size:
            try:
                rm, cm = _foreground(parent, rules["foreground"]), _foreground(image, rules["foreground"])
                checks.extend((geometry(rm, cm, rules["geometry"]), silhouette(rm, cm, rules["silhouette"])))
            except Exception as exc:
                for name in ("geometry", "silhouette"):
                    checks.append(result(name, "REVIEW", note=str(exc)))
        else:
            for name in ("geometry", "silhouette"):
                checks.append(result(name, "REVIEW", note="Comparable reference/canvas unavailable"))
        for item in checks:
            if item["check"] in {"geometry", "silhouette"}:
                item["blocking"] = item["check"] in req["lock_bindings"].values()
        if "outline" in rules or "outline_consistency_lock" in req["lock_bindings"].values():
            outline = _outline_check(parent, image, rules.get("outline"), primary)
            checks.append(outline)
            if outline["status"] == "NOT_APPLICABLE" and (rules.get("outline") or {}).get("required"):
                checks.append(result("outline_required", "REVIEW", note="Required outline could not be established"))
        by_name = {c["check"]: c for c in checks}
        semantic_checks = {}
        if (semantic_provider is not None or saved_semantic_evidence is not None) and req["semantic_requirements"]:
            # Do not send untrusted or dimensionally invalid artifacts to a model.
            usable = all(by_name[name]["status"] == "PASS" for name in ("artifact_integrity", "canvas"))
            if saved_semantic_evidence is not None:
                evidence = saved_semantic_evidence
                semantic_report = semantic.evaluate_saved_response(evidence["response"] if usable else None,
                    req["semantic_requirements"], hashes, recorded_hashes=evidence["input_hashes"],
                    model_id=evidence["model_id"], provider_id="saved_response_replay_v2")
            else:
                semantic_report = semantic.evaluate(semantic_provider if usable else None,
                    reference_path, image_path, req["semantic_requirements"],
                    {"approved_type": {k: (asset_type or {}).get(k) for k in ("id", "display_name", "snapshot_sha256")},
                     "vision_asset_type": ((asset_type or {}).get("classification") or {}).get("asset_type", "object"),
                     "deterministic_evidence": copy.deepcopy(checks)}, hashes)
            stable = all(precision.sha256(paths[k]) == hashes[k] for k in ("image", "reference") if paths[k] and k in hashes)
            checks.append(result("semantic_input_stability", "PASS" if stable else "FAIL",
                                 note="Reference/candidate bytes must remain unchanged during semantic validation"))
            checks.append(result("semantic_response_contract", "REVIEW" if semantic_report["protocol_issues"] else "PASS",
                                 metrics={"issues": semantic_report["protocol_issues"]},
                                 note="Requirement IDs must be known, complete and unambiguous"))
            evidence_by_id = {e["id"]: e for e in semantic_report["requirements"]}
            for requirement in req["semantic_requirements"]:
                evidence = evidence_by_id[requirement["id"]]
                semantic_checks[requirement["check"]] = result(requirement["check"], evidence["validation_status"],
                    blocking=requirement["group"] != "preference",
                    metrics={"semantic_requirement_id": requirement["id"], "validator_id": requirement["validator"]},
                    note=evidence["error"] or evidence["evidence"])
        for key, description in req["control"]["lock"].items():
            evaluator = req["lock_bindings"].get(key, "semantic")
            if evaluator != "semantic":
                base = by_name[evaluator]
                checks.append(result("lock:"+key, "REVIEW" if base["status"] == "NOT_APPLICABLE" else base["status"],
                                     metrics={"evaluator": evaluator}, note=str(description)))
            elif "lock:"+key in semantic_checks:
                checks.append(semantic_checks["lock:"+key])
            else:
                check("lock:"+key, lambda k=key, d=description: _provider_check("semantic_lock",
                    {"check": "lock:"+k, "property": k, "description": d}, context, providers or {}))
        if requested_variable is None and requested_value is not None:
            checks.append(result("requested_variable", "REVIEW", note="Edit target has no configured VARIABLE mapping"))
        if requested_variable is not None:
            if requested_variable not in req["control"]["variable"]:
                checks.append(result("requested_variable", "FAIL" if asset_type else "REVIEW", note="Variable is not declared by an Approved Type"))
            else:
                binding = rules.get("variable_bindings", {}).get(requested_variable, {})
                if binding.get("validator") == "masked_hsv_color":
                    check("requested_variable", lambda: _color_check(image, allowed, binding, requested_value))
                elif "requested_variable" in semantic_checks:
                    checks.append(semantic_checks["requested_variable"])
                else:
                    check("requested_variable", lambda: _provider_check("requested_variable", {
                        "check": "requested_variable", "property": requested_variable, "value": requested_value}, context, providers or {}))
        if req["control"]["preference"]:
            check("preference_appearance", lambda: _appearance_signal(parent, image, allowed,
                  rules.get("preference_appearance_minimum_iou", .5)), blocking=False)
        for key, description in req["control"]["preference"].items():
            if "preference:"+key in semantic_checks:
                checks.append(semantic_checks["preference:"+key])
                continue
            check("preference:"+key, lambda k=key, d=description: _provider_check("preference", {
                "check": "preference:"+k, "property": k, "description": d}, context, providers or {}, blocking=False), blocking=False)
    except Exception as exc:
        checks.append(result("image_contract", "FAIL", note=str(exc)))
    report = {"schema_version": VERSION, "status": aggregate(checks), "checks": checks, "requirements": req,
            "input_hashes": hashes, "paths": context["paths"], "automatic_human_approval": False}
    if semantic_report is not None:
        report["semantic_validation"] = semantic_report
    return report


def _artifact_context(session, candidate, run):
    plan = run.get("plan", run)
    settings = candidate.get("settings") or {}
    binding = settings.get("series_binding") or plan.get("series_binding") or {}
    type_id = binding.get("asset_type_id") or session.get("approved_type_id")
    asset_type = sessions.load_approved_type(type_id) if type_id else None
    rules = resolve_rules(asset_type)
    reference = plan.get("reference") or {}
    if not reference and asset_type:
        reference = next(r for r in asset_type["references"] if r["candidate_id"] == asset_type["primary_reference_candidate_id"])
    allowed = plan.get("allowed_mask") or {}
    blend = plan.get("blend_mask") or {}
    variable, value = binding.get("requested_variable"), binding.get("requested_value")
    if variable is None:
        action = settings.get("action_snapshot", settings)
        matches = [k for k,v in rules.get("variable_bindings", {}).items() if v.get("target") == action.get("target")]
        if action.get("target_color") is not None and len(matches) == 1:
            variable, value = matches[0], action["target_color"]
        elif action.get("target_color") is not None:
            value = action["target_color"]
    size = plan.get("effective_settings", settings)
    dimensions = [size["width"], size["height"]] if size.get("width") and size.get("height") else None
    return dict(asset_type=asset_type, rules=rules, reference_path=reference.get("path"),
                allowed_mask_path=allowed.get("path"), blend_mask_path=blend.get("path"), dimensions=dimensions,
                requested_variable=variable, requested_value=value, expected_hashes={
                    "image": settings.get("final_sha256"), "reference": reference.get("sha256"),
                    "allowed_mask": allowed.get("sha256"), "blend_mask": blend.get("sha256")})


def annotate_run(session, run, *, semantic_provider=None):
    """Attach validation to jobs/run only; generation settings and decisions are immutable."""
    for job in run["jobs"]:
        try:
            if not job.get("candidate_id") and not job.get("local_image_path"):
                report = {"status": "REVIEW", "checks": [result("output_available", "REVIEW", note="No registered output")],
                          "automatic_human_approval": False}
            else:
                plan = run.get("plan", run)
                candidate = sessions.get_candidate(session, job["candidate_id"]) if job.get("candidate_id") else {
                    "path": job["local_image_path"], "settings": {**plan.get("effective_settings", {}),
                    "series_binding": plan.get("series_binding", {}), "action_snapshot": plan.get("action_snapshot", plan)}}
                report = validate_artifact(candidate["path"], **_artifact_context(session, candidate, run),
                                           semantic_provider=semantic_provider)
        except Exception as exc:
            report = {"status": "REVIEW", "checks": [result("validator_error", "REVIEW", note=str(exc))],
                      "automatic_human_approval": False}
        # Validation persistence failure is independent from technical generation success.
        try:
            digest = payload_digest(report)
            path = sessions.session_path(session["id"]).parent / "validations" / run["run_id"] / f"job_{job['job_index']:02d}_{digest[:16]}.json"
            sessions.atomic_write_json(path, report)
            report = {"status": report["status"], "report_path": str(path), "report_sha256": digest}
        except OSError as exc:
            report = {"status": "REVIEW", "error": str(exc)}
        job["validation"] = report
    run["validation"] = {"status": aggregate([result("job", j["validation"]["status"]) for j in run["jobs"]])}


def annotate_series(session, run):
    for job in run["jobs"]:
        precision_id = (job.get("execution") or {}).get("precision_run_id")
        source = next((r for r in session.get("generation_runs", []) if r["run_id"] == precision_id), None)
        if source:
            job["validation"] = copy.deepcopy(source.get("validation", {"status": "REVIEW"}))
            if source["jobs"][0].get("validation"):
                job["validation"] = copy.deepcopy(source["jobs"][0]["validation"])
        else:
            probe = {"run_id": run["series_id"], "plan": {**run["plan"], "series_binding": {
                     "asset_type_id": job["asset_type_id"], "requested_variable": job["requested_variable"],
                     "requested_value": job["variable_value"]}},
                     "jobs": [{"job_index": job["job_index"], "candidate_id": job.get("candidate_id")} ]}
            annotate_run(session, probe)
            job["validation"] = probe["jobs"][0]["validation"]
        if job.get("manual_validation"):
            job["automatic_validation"] = copy.deepcopy(job["validation"])
            automatic = job["validation"]["status"]
            job["validation"].update(automatic_status=automatic, manual_status=job["manual_validation"]["status"],
                status=aggregate([result("automatic", automatic), result("manual", job["manual_validation"]["status"])]))
    run["validation"] = {"status": aggregate([result("job", j["validation"]["status"]) for j in run["jobs"]])}
