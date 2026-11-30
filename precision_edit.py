"""Experimental precision edits: explicit masks and a decoded RGBA acceptance gate.

No model is involved in compose_png(). Existing generation runners are not used
for offline composites. A successful pixel check is mandatory before registration.
"""

import copy
import hashlib
import uuid
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter, ImageOps, __version__ as PILLOW_VERSION

import production_session as sessions
import comfy_executor as comfy
import refine_runner as refine
from generation_job import (SessionPersistenceError, error, existing_candidate,
                            payload_digest, process_job, save)
from session_lock import session_lock


RECIPE_ID = "qwen_masked_edit_v1"


class ArtifactDownloadError(RuntimeError):
    """An auxiliary download can resume using the already persisted prompt ID."""


class PrecisionError(ValueError):
    pass


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_hash(path, expected, label):
    if not expected or sha256(path) != expected:
        raise PrecisionError(f"{label} SHA256 mismatch: {path}")


def _png(path, modes):
    path = Path(path)
    with path.open("rb") as stream:
        header = stream.read(26)
    with Image.open(path) as image:
        if (image.format != "PNG" or getattr(image, "n_frames", 1) != 1
                or image.mode not in modes or len(header) < 26 or header[24] != 8):
            raise PrecisionError("Expected a single-frame 8-bit PNG with mode " + str(modes))
        if image.getexif().get(274, 1) != 1:
            raise PrecisionError("EXIF orientation must be normalized explicitly before planning.")
        image.load()
        return image.copy()


def rgba(path):
    # Conversion adds opaque alpha to RGB; no color management or geometry change.
    return _png(path, ("RGB", "RGBA")).convert("RGBA")


def read_masks(allowed_path, size, blend_path=None):
    allowed = _png(allowed_path, ("L",))
    if allowed.size != size:
        raise PrecisionError("Mask size must equal parent size; no resizing is allowed.")
    histogram = allowed.histogram()
    if sum(histogram[1:255]):
        raise PrecisionError("Allowed mask must be binary (0/255); supply soft weights separately.")
    if not histogram[255]:
        raise PrecisionError("Empty allowed mask.")
    blend = _png(blend_path, ("L",)) if blend_path else allowed.copy()
    if blend.size != size:
        raise PrecisionError("Blend mask size must equal parent size.")
    if ImageChops.multiply(blend, ImageChops.invert(allowed)).getbbox():
        raise PrecisionError("Blend mask must be zero outside the allowed mask.")
    if not blend.getbbox():
        raise PrecisionError("Empty blend mask.")
    return allowed, blend, {
        "allowed_pixel_count": histogram[255],
        "full_white_mask": histogram[0] == 0,
        "protected_pixel_count": histogram[0],
    }


def _erode_mask(mask, radius):
    if radius == 0:
        return mask.copy()
    # Black padding treats the canvas edge as a boundary, including full masks.
    padded = ImageOps.expand(mask, border=radius, fill=0)
    return padded.filter(ImageFilter.MinFilter(2 * radius + 1)).crop(
        (radius, radius, radius + mask.width, radius + mask.height))


def _blend_facts(allowed_path, blend_path, size):
    _, blend, counts = read_masks(allowed_path, size, blend_path)
    histogram = blend.histogram()
    return {
        "allowed_mask_sha256": sha256(allowed_path), "blend_mask_sha256": sha256(blend_path),
        "width": size[0], "height": size[1], **counts,
        "blend_positive_pixel_count": sum(histogram[1:]),
        "blend_soft_pixel_count": sum(histogram[1:255]),
        "blend_full_strength_pixel_count": histogram[255], "blend_nonzero_outside_allowed": 0,
    }


def build_blend_mask(allowed_path, destination, *, erosion, feather, expected_allowed_sha256):
    """Explicit CPU preprocessing; never alter or expand the binary permission mask.

    Square erosion -> Gaussian blur (sigma=feather px) -> inward smoothstep taper
    -> binary allowed clamp. The innermost boundary pixels are exactly zero.
    The taper uses square erosion distance, not Euclidean distance.
    """
    import io

    check_hash(allowed_path, expected_allowed_sha256, "allowed mask")
    allowed = _png(allowed_path, ("L",))
    read_masks(allowed_path, allowed.size)
    if (type(erosion) is not int or type(feather) is not int or erosion < 0 or feather < 1
            or max(erosion, feather) >= min(allowed.size)):
        raise PrecisionError("erosion must be a nonnegative integer; feather a positive integer below image size.")
    if Path(allowed_path).resolve() == Path(destination).resolve():
        raise PrecisionError("Blend mask must be separate from the allowed mask.")
    inner = _erode_mask(allowed, erosion)
    if not inner.getbbox():
        raise PrecisionError("Erosion removes the entire target; use smaller explicit parameters.")
    blurred = inner.filter(ImageFilter.GaussianBlur(feather))
    taper = Image.new("L", allowed.size, 0)
    inset = allowed
    for depth in range(1, feather + 1):
        inset = _erode_mask(inset, 1)
        if not inset.getbbox():
            break
        t = depth / feather
        weight = round(255 * t * t * (3 - 2 * t))
        taper = ImageChops.lighter(taper, inset.point(lambda v: weight if v else 0))
    blend = ImageChops.multiply(ImageChops.multiply(blurred, taper), allowed)
    if not blend.getbbox():
        raise PrecisionError("No blend support remains inside the allowed mask.")
    buffer = io.BytesIO()
    blend.save(buffer, format="PNG")
    _write_once(destination, buffer.getvalue())
    return {
        "method": "inward_erode_gaussian_smoothstep_v1", "pillow_version": PILLOW_VERSION,
        "erosion": erosion, "grow": -erosion, "blur": feather, "feather": feather,
        "erosion_kernel": "square", "blur_semantics": "Gaussian sigma in pixels",
        "boundary_taper_px": feather, "boundary_value": 0,
        "convention": "white_edit", "allowed_mask_modified": False,
        **_blend_facts(allowed_path, destination, allowed.size),
    }


def pixel_check(parent_path, final_path, allowed_path):
    """Reload both files and compare decoded values of all four channels."""
    parent, final = rgba(parent_path), rgba(final_path)
    if final.size != parent.size:
        raise PrecisionError("Final size must equal parent size.")
    allowed, _, counts = read_masks(allowed_path, parent.size)
    differences = ImageChops.difference(parent, final).split()
    changed = differences[0]
    for band in differences[1:]:
        changed = ImageChops.lighter(changed, band)
    changed = changed.point(lambda value: 255 if value else 0)
    outside = ImageChops.multiply(changed, ImageChops.invert(allowed)).histogram()[255]
    return {
        **counts, "protected_pixel_check": "PASSED" if outside == 0 else "FAILED",
        "changed_protected_pixel_count": outside,
        "changed_allowed_pixel_count": ImageChops.multiply(changed, allowed).histogram()[255],
        "comparison": "decoded_RGBA_exact", "allowed_deviation": 0,
        "width": parent.width, "height": parent.height,
    }


def _write_once(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise PrecisionError(f"Refusing to overwrite a different artifact: {path}")
        return
    # Artifact directories are unique and protected by the session lock.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def compose_png(parent_path, source_path, allowed_path, final_path, *, blend_path=None):
    """CPU-only proof. No resize, crop, VAE, color correction or tolerance."""
    import io

    parent, source = rgba(parent_path), rgba(source_path)
    if source.size != parent.size:
        raise PrecisionError("Source size must equal parent size; no resizing is allowed.")
    allowed, blend, _ = read_masks(allowed_path, parent.size, blend_path)
    if Path(final_path).resolve() in {
        Path(path).resolve() for path in (parent_path, source_path, allowed_path)
    } or (blend_path and Path(final_path).resolve() == Path(blend_path).resolve()):
        raise PrecisionError("Final must be separate from all input artifacts.")
    output = Image.composite(source, parent, blend)
    buffer = io.BytesIO()
    output.save(buffer, format="PNG")
    _write_once(final_path, buffer.getvalue())
    # Deliberately check the file, never just the in-memory composite.
    result = pixel_check(parent_path, final_path, allowed_path)
    result["final_sha256"] = sha256(final_path)
    return result


def _artifact(source, destination, *, input_name=None):
    _write_once(destination, Path(source).read_bytes())
    result = {"path": str(destination), "sha256": sha256(destination),
              "original_path": str(Path(source).resolve())}
    if input_name:
        result["input_name"] = input_name
    return result


def _precision_raw_source(session, source):
    """Read a completed GPU job's raw artifact, never use its final as raw/parent."""
    settings = source["settings"]
    run = next((r for r in session.get("generation_runs", []) if r.get("kind") == "precision"
                and r["run_id"] == settings.get("run_id")), None)
    if not run or payload_digest(run["plan"]) != run["plan_sha256"]:
        raise PrecisionError("Raw source precision plan is missing or modified.")
    plan = run["plan"]
    job = next((j for j in run["jobs"] if j["job_index"] == settings.get("job_index")), None)
    if (plan["execution_mode"] != "comfy_generation" or not job or job["status"] != "SUCCEEDED"
            or existing_candidate(session, run, job) != source):
        raise PrecisionError("Raw source must belong to a completed precision GPU job.")
    spec = next(j for j in plan["jobs"] if j["job_index"] == job["job_index"])
    if (any(job.get(k) != v for k, v in spec.items())
            or settings.get("execution_mode") != "comfy_generation"
            or settings.get("positive_prompt") != plan["edit_instruction"]
            or settings.get("negative_prompt") != ""
            or settings.get("raw_qwen_output_path") == source.get("path")
            or settings.get("model_ids") != plan["recipe_snapshot"]["model_ids"]
            or any(settings.get(k) != plan[k] for k in
                   ("action", "target", "target_color", "edit_instruction", "parent_candidate_id", "root_candidate_id"))
            or any(settings.get(k) != job.get(k) for k in
                   ("seed", "prompt_id", "payload_snapshot_path", "payload_sha256", "raw_qwen_output_path", "raw_qwen_output_sha256"))
            or source.get("seed") != job["seed"]
            or source.get("path") != job.get("local_image_path")
            or source.get("parent_candidate_id") != plan["parent_candidate_id"]
            or source.get("root_candidate_id") != plan["root_candidate_id"]
            or settings.get("parent_image_sha256") != plan["reference"]["sha256"]
            or any(settings.get(k) != v for k, v in plan["effective_settings"].items())):
        raise PrecisionError("Raw source metadata differs from its saved GPU job.")
    if payload_digest(comfy.read_json(spec["payload_snapshot_path"])) != spec["payload_sha256"]:
        raise PrecisionError("Raw source GPU payload SHA256 mismatch.")
    check_hash(settings["raw_qwen_output_path"], settings["raw_qwen_output_sha256"], "raw source")
    check_hash(source["path"], settings["final_sha256"], "source candidate final")
    return settings["raw_qwen_output_path"]


def plan_precision(session_id, *, parent_candidate_id, mask_path=None, mask_origin=None,
                   mask_source=None, mask_parameters=None, blend_path=None,
                   blend_metadata=None, mask_bundle=None,
                   source_candidate_id=None, target="liquid", target_color=None,
                   edit_instruction=None, seeds=None):
    """Plan without HTTP. A source candidate selects CPU-only offline composition.

    Future GPU plans require explicit instruction and 1-2 distinct explicit seeds.
    The initial experimental contract accepts existing Qwen candidates as parents.
    """
    with session_lock(session_id):
        session = sessions.load_session(session_id)
        refine._validate_session(session)
        recipe = comfy.read_json(refine.RECIPE_PATH)["recipes"][RECIPE_ID]
        parent, _, _ = refine._validate_parent(
            session, parent_candidate_id, recipe["parent_validation_recipe_id"], "change_color")
        if parent["settings"]["recipe_id"] not in recipe["compatible_parent_recipe_ids"]:
            raise PrecisionError("Precision currently requires an existing Qwen parent.")
        parent_image = _png(parent["path"], ("RGB", "RGBA"))
        contract = recipe["image_contract"]
        if parent_image.size != (contract["width"], contract["height"]):
            raise PrecisionError("Parent size differs from the precision image contract.")
        provider_metadata = None
        if mask_bundle is not None:
            from mask_provider import validate_mask
            provider_metadata = validate_mask(mask_bundle, parent_candidate_id=parent["id"],
                                               parent_image_path=parent["path"])
            if any(value is not None for value in (mask_path, mask_origin, mask_source, mask_parameters)):
                raise PrecisionError("Use a mask_bundle or legacy mask arguments, not both.")
            mask_path = provider_metadata["durable_mask_path"]
            mask_origin = provider_metadata["mask_origin"]
            mask_source = provider_metadata["mask_source"]
        elif mask_path is None:
            raise PrecisionError("An explicit mask_bundle or mask_path is required.")
        mask_source = "manual" if mask_source is None else mask_source
        _, _, counts = read_masks(mask_path, parent_image.size, blend_path)
        if blend_metadata is not None and not blend_path:
            raise PrecisionError("blend_metadata requires a separate blend_path.")
        if blend_path:
            facts = _blend_facts(mask_path, blend_path, parent_image.size)
            if blend_metadata is not None and any(blend_metadata.get(k) != v for k, v in facts.items()):
                raise PrecisionError("Blend metadata hashes/counts differ from the actual masks.")
            blend_metadata = copy.deepcopy(blend_metadata) if blend_metadata is not None else {
                "method": "external_precomputed", "erosion": None, "grow": None,
                "blur": None, "feather": None, **facts,
            }
        if not isinstance(mask_origin, str) or not mask_origin.strip():
            raise PrecisionError("Explicit mask_origin is required.")
        mask_source = refine._color_parameter(mask_source, "mask_source")
        target = refine._color_parameter(target, "target")
        target_color = refine._color_parameter(target_color, "target_color")
        source = None
        if source_candidate_id:
            source = sessions.get_candidate(session, source_candidate_id)
            if source["settings"].get("recipe_id") == RECIPE_ID:
                source_path = _precision_raw_source(session, source)
                action = source["settings"]
                source_reference_sha256 = source["settings"]["parent_image_sha256"]
            else:
                source, _, _ = refine._validate_parent(
                    session, source_candidate_id, recipe["parent_validation_recipe_id"], "change_color")
                source_path = source["path"]
                action = source["settings"].get("action_snapshot", {})
                source_reference_sha256 = source["settings"].get("reference_sha256")
            if (source["parent_candidate_id"] != parent["id"]
                    or source["root_candidate_id"] != parent["root_candidate_id"]
                    or action.get("target") != target or action.get("target_color") != target_color):
                raise PrecisionError("Offline source must be the requested edit of this exact parent.")
            if rgba(source_path).size != parent_image.size:
                raise PrecisionError("Source size must equal parent size.")
            if source_reference_sha256 != sha256(parent["path"]):
                raise PrecisionError("Offline source reference SHA256 differs from this parent image.")
            if (edit_instruction is not None and edit_instruction != source["settings"]["edit_instruction"]
                    or seeds is not None):
                raise PrecisionError("Offline source retains its actual instruction and seed.")
            edit_instruction = source["settings"]["edit_instruction"]
            seeds = [source["seed"]]
        else:
            if parent_image.mode not in contract["gpu_parent_modes"] or "transparency" in parent_image.info:
                raise PrecisionError("Initial GPU workflow accepts opaque RGB parents only; CPU supports RGBA.")
            if (not isinstance(edit_instruction, str) or not edit_instruction.strip()
                    or len(edit_instruction) > 8000):
                raise PrecisionError("An explicit edit_instruction (1-8000 characters) is required.")
            if (not isinstance(seeds, list) or not 1 <= len(seeds) <= recipe["precision"]["max_count"]
                    or any(type(seed) is not int or not 0 <= seed < 2**64 for seed in seeds)
                    or len(set(seeds)) != len(seeds)):
                raise PrecisionError("Supply 1-2 distinct explicit integer seeds in [0, 2**64).")
        definition = comfy.load_workflow_definition(recipe["workflow_id"])
        config = definition["config"]
        roles = config.get("output_roles", {})
        if (set(roles) != {"raw", "final"} or len(set(roles.values())) != 2
                or config.get("family") != recipe["workflow_family"]
                or not config.get("comfy_api_format")
                or roles["final"] != config["node_map"]["output.filename_prefix"][0]):
            raise PrecisionError("Invalid precision workflow output contract.")
        run_id = "precision_" + uuid.uuid4().hex
        directory = sessions.session_path(session_id).parent / "runs" / run_id
        reference = _artifact(parent["path"], directory / "parent.png",
                              input_name=f"AF/{session_id}/{run_id}/parent.png")
        allowed = _artifact(mask_path, directory / "allowed_mask.png",
                            input_name=f"AF/{session_id}/{run_id}/allowed_mask.png")
        blend = (_artifact(blend_path, directory / "blend_mask.png",
                           input_name=f"AF/{session_id}/{run_id}/blend_mask.png") if blend_path else None)
        mask = {
            "mask_source": mask_source, "mask_origin": mask_origin,
            "original_mask_path": allowed["original_path"], "durable_mask_path": allowed["path"],
            "mask_sha256": allowed["sha256"], "width": parent_image.width, "height": parent_image.height,
            "channel": "L", "convention": "white_edit", "threshold": 128,
            "invert": False, "grow": 0, "blur": 0, "feather": 0,
            "processing": "precomputed binary mask; no implicit transforms",
            "origin_parameters": copy.deepcopy(mask_parameters or {}),
            "parent_candidate_id": parent["id"], "parent_image_sha256": reference["sha256"], **counts,
        }
        provider_snapshot = None
        if provider_metadata is not None:
            from mask_provider import relocate_manifest
            provider_snapshot = relocate_manifest(mask_bundle, allowed["path"])
            mask.update(copy.deepcopy(provider_snapshot["metadata"]))
        snapshot = {
            "run_id": run_id, "recipe_id": RECIPE_ID, "recipe_snapshot": recipe,
            "execution_mode": "offline_composite" if source else "comfy_generation",
            "workflow_id": recipe["workflow_id"], "output_roles": copy.deepcopy(roles),
            "action": "change_color", "target": target, "target_color": target_color,
            "change_request": edit_instruction, "edit_instruction": edit_instruction,
            "refine_method": "qwen_masked_edit", "parent_candidate_id": parent["id"],
            "root_candidate_id": parent["root_candidate_id"],
            "parent_snapshot": refine._parent_snapshot(parent), "reference": reference,
            "allowed_mask": allowed, "blend_mask": blend, "mask_metadata": mask,
            "effective_settings": copy.deepcopy(recipe["settings"]),
            "constraints_snapshot": {
                "LOCK": ["all decoded RGBA pixels outside allowed mask"],
                "VARIABLE": [f"{target} color inside allowed mask -> {target_color}"],
                "PREFERENCE": ["reflections and highlights inside allowed mask"],
            },
            "parent_positive_prompt": parent["settings"]["positive_prompt"],
            "parent_negative_prompt": parent["settings"]["negative_prompt"],
            "jobs": [],
        }
        if blend_metadata is not None:
            snapshot["blend_metadata"] = blend_metadata
        if provider_snapshot is not None:
            snapshot["mask_provider_manifest"] = provider_snapshot
        if source:
            snapshot["source_candidate_id"] = source["id"]
            snapshot["source_snapshot"] = refine._parent_snapshot(source)
            snapshot["raw_source"] = _artifact(source_path, directory / "raw_source.png")
            snapshot["source_payload"] = _artifact(source["settings"]["payload_snapshot_path"],
                                                   directory / "source_comfy_payload.json")
            snapshot["effective_settings"] = {key: source["settings"][key] for key in recipe["settings"]}
        for index, seed in enumerate(seeds, 1):
            prefix = f"AF/{session_id}/{run_id}/job_{index:02d}"
            if source:
                payload = {
                    "operation": "offline_masked_composite", "new_gpu_generation": False,
                    "parent": reference, "raw_source": snapshot["raw_source"],
                    "allowed_mask": allowed, "blend_mask": blend, "mask_metadata": mask,
                    "source_payload": snapshot["source_payload"],
                    "source_prompt_id": source["settings"]["prompt_id"],
                    "source_seed": seed, "actual_edit_instruction": edit_instruction,
                }
                if blend_metadata is not None:
                    payload["blend_metadata"] = blend_metadata
            else:
                payload = comfy.build_workflow_payload(recipe["workflow_id"], overrides={
                    **snapshot["effective_settings"], "positive_prompt": edit_instruction,
                    "negative_prompt": "", "seed": seed, "reference_image": reference["input_name"],
                    "mask_image": (blend or allowed)["input_name"],
                    "filename_prefix": prefix + "_final", "raw_filename_prefix": prefix + "_raw",
                }, strict=True)
            path = directory / f"job_{index:02d}_payload.json"
            sessions.atomic_write_json(path, payload)
            snapshot["jobs"].append({"job_index": index, "seed": seed,
                                     "payload_snapshot_path": str(path), "payload_sha256": payload_digest(payload)})
        run = {
            "run_id": run_id, "kind": "precision", "created_at": sessions.now_iso(),
            "status": "PLANNED", "plan": snapshot, "plan_sha256": payload_digest(snapshot),
            "output_node_id": roles["final"], "jobs": [], "error": None,
        }
        for spec in snapshot["jobs"]:
            run["jobs"].append({**spec, "status": "PLANNED", "errors": [], "error": None,
                                "candidate_id": None, "output_descriptor": None,
                                "prompt_id": source["settings"]["prompt_id"] if source else None})
        session.setdefault("generation_runs", []).append(run)
        save(session)
        return run


def select_precision_output(run, job, images):
    """Only the two explicit roles are valid; auxiliary raw is never a candidate."""
    roles = run["plan"]["output_roles"]
    selected = {}
    for role, node in roles.items():
        matching = [item for item in images if item.get("node_id") == node]
        if len(matching) != 1 or matching[0].get("type") != "output" or not matching[0].get("filename"):
            raise PrecisionError(f"Expected exactly one {role} output from the registered node.")
        selected[role] = matching[0]
    if len(images) != 2 or all(selected["raw"].get(k) == selected["final"].get(k)
                               for k in ("filename", "subfolder", "type")):
        raise PrecisionError("Unexpected auxiliary output or aliased raw/final artifacts.")
    job["raw_output_descriptor"] = copy.deepcopy(selected["raw"])
    return selected["final"]


def _check_result(run, job):
    plan = run["plan"]
    proof = pixel_check(plan["reference"]["path"], job["local_image_path"], plan["allowed_mask"]["path"])
    proof["final_sha256"] = sha256(job["local_image_path"])
    job["pixel_proof"] = proof
    proof_path = Path(job["local_image_path"]).with_suffix(".proof.json")
    sessions.atomic_write_json(proof_path, proof)
    job["protected_pixel_check_path"] = str(proof_path)
    if proof["changed_protected_pixel_count"]:
        raise PrecisionError(f"Protected pixel check FAILED: {proof['changed_protected_pixel_count']} pixels differ.")
    return proof


def _register(session, run, job):
    plan = run["plan"]
    directory = Path(job["local_image_path"]).parent
    raw = directory / f"job_{job['job_index']:02d}_raw.png"
    if not job.get("raw_qwen_output_path"):
        if plan["execution_mode"] == "offline_composite":
            data = Path(plan["raw_source"]["path"]).read_bytes()
        else:
            try:
                data = comfy.get_image_bytes(job["raw_output_descriptor"])
            except Exception as exc:
                raise ArtifactDownloadError(str(exc)) from exc
        _write_once(raw, data)
        if rgba(raw).size != rgba(plan["reference"]["path"]).size:
            raise PrecisionError("Raw source size differs from parent.")
        job.update(raw_qwen_output_path=str(raw), raw_qwen_output_sha256=sha256(raw))
        save(session)
    proof = _check_result(run, job)
    save(session)  # Gate evidence is durable before a candidate exists.
    recipe = plan["recipe_snapshot"]
    settings = {
        **copy.deepcopy(plan["effective_settings"]),
        "run_id": run["run_id"], "job_index": job["job_index"], "recipe_id": RECIPE_ID,
        "workflow_id": plan["workflow_id"], "workflow_family": recipe["workflow_family"],
        "execution_mode": plan["execution_mode"], "refine_method": plan["refine_method"],
        "action": plan["action"], "target": plan["target"], "target_color": plan["target_color"],
        "change_request": plan["change_request"], "edit_instruction": plan["edit_instruction"],
        "positive_prompt": plan["edit_instruction"], "negative_prompt": "",
        "parent_positive_prompt": plan["parent_positive_prompt"],
        "parent_negative_prompt": plan["parent_negative_prompt"],
        "constraints_snapshot": copy.deepcopy(plan["constraints_snapshot"]),
        "parent_candidate_id": plan["parent_candidate_id"], "root_candidate_id": plan["root_candidate_id"],
        "parent_image_path": plan["reference"]["original_path"],
        "parent_image_sha256": plan["reference"]["sha256"], "reference_image_path": plan["reference"]["path"],
        "raw_qwen_output_path": job["raw_qwen_output_path"], "raw_qwen_output_sha256": job["raw_qwen_output_sha256"],
        "allowed_mask_path": plan["allowed_mask"]["path"], "allowed_mask_sha256": plan["allowed_mask"]["sha256"],
        "blend_mask_path": plan["blend_mask"]["path"] if plan["blend_mask"] else None,
        "blend_mask_sha256": plan["blend_mask"]["sha256"] if plan["blend_mask"] else None,
        "mask_metadata": copy.deepcopy(plan["mask_metadata"]),
        "final_composite_path": job["local_image_path"], "local_image_path": job["local_image_path"],
        **proof, "protected_pixel_check_path": job["protected_pixel_check_path"],
        "payload_snapshot_path": job["payload_snapshot_path"], "payload_sha256": job["payload_sha256"],
        "payload_kind": "offline_composite" if plan["execution_mode"] == "offline_composite" else "comfy_api",
        "prompt_id": job["prompt_id"], "seed": job["seed"], "model_ids": copy.deepcopy(recipe["model_ids"]),
        "base_model_id": recipe["base_model_id"], "adapter_id": recipe["adapter_id"], "batch_size": 1,
        "output_descriptor": copy.deepcopy(job.get("output_descriptor")),
        "raw_output_descriptor": copy.deepcopy(job.get("raw_output_descriptor")),
    }
    if plan.get("source_candidate_id"):
        settings.update(source_candidate_id=plan["source_candidate_id"],
                        source_workflow_id=plan["source_snapshot"]["settings"]["workflow_id"],
                        source_payload=copy.deepcopy(plan["source_payload"]),
                        prompt_id_origin="existing source generation; no new GPU job")
    if "blend_metadata" in plan:
        settings["blend_metadata"] = copy.deepcopy(plan["blend_metadata"])
    if "mask_provider_manifest" in plan:
        settings["mask_provider_manifest"] = copy.deepcopy(plan["mask_provider_manifest"])
    if "series_binding" in plan:
        settings["series_binding"] = copy.deepcopy(plan["series_binding"])
        settings["asset_type_control"] = copy.deepcopy(plan["constraints_snapshot"])
        settings["series_lock_review_status"] = "AWAITING_LOCK_REVIEW"
    try:
        candidate = sessions.add_candidate(
            session, image_path=job["local_image_path"], seed=job["seed"], settings=settings,
            parent_candidate_id=plan["parent_candidate_id"], action=plan["action"],
            change_request=plan["change_request"],
            _preserve_approved_phase="series_binding" in plan,
        )
    except OSError as exc:
        raise SessionPersistenceError(f"Cannot save precision candidate: {exc}") from exc
    job["candidate_id"] = candidate["id"]


def _integrity(session, run):
    plan = run["plan"]
    if payload_digest(plan) != run["plan_sha256"] or run["run_id"] != plan["run_id"]:
        raise PrecisionError("Precision plan snapshot was modified.")
    if "series_binding" in plan:
        from series_production import _validate_precision_binding
        _validate_precision_binding(session, run)
    if run["output_node_id"] != plan["output_roles"]["final"] or len(run["jobs"]) != len(plan["jobs"]):
        raise PrecisionError("Precision output/job contract differs from the saved plan.")
    parent = sessions.get_candidate(session, plan["parent_candidate_id"])
    if refine._parent_snapshot(parent) != plan["parent_snapshot"]:
        raise PrecisionError("Parent generation metadata changed.")
    if Path(parent["path"]).is_file():
        check_hash(parent["path"], plan["reference"]["sha256"], "original parent")
    for key in ("reference", "allowed_mask", "blend_mask", "raw_source", "source_payload"):
        artifact = plan.get(key)
        if artifact:
            check_hash(artifact["path"], artifact["sha256"], key)
    read_masks(plan["allowed_mask"]["path"], rgba(plan["reference"]["path"]).size,
               plan["blend_mask"]["path"] if plan["blend_mask"] else None)
    if "mask_provider_manifest" in plan:
        from mask_provider import validate_mask
        metadata = validate_mask(plan["mask_provider_manifest"], parent_candidate_id=plan["parent_candidate_id"],
                                 parent_image_path=plan["reference"]["path"])
        if (metadata["durable_mask_path"] != plan["allowed_mask"]["path"]
                or metadata["mask_sha256"] != plan["allowed_mask"]["sha256"]
                or any(plan["mask_metadata"].get(k) != v for k, v in metadata.items())):
            raise PrecisionError("Mask provider snapshot differs from the saved allowed mask.")
    for job, spec in zip(run["jobs"], plan["jobs"]):
        if any(job.get(key) != value for key, value in spec.items()):
            raise PrecisionError("Job differs from immutable specification.")
        if (plan["execution_mode"] == "offline_composite"
                and job.get("prompt_id") != plan["source_snapshot"]["settings"]["prompt_id"]):
            raise PrecisionError("Offline prompt ID must retain the actual source generation ID.")
        if payload_digest(comfy.read_json(job["payload_snapshot_path"])) != spec["payload_sha256"]:
            raise PrecisionError("Payload snapshot SHA256 mismatch.")
        if job.get("raw_qwen_output_path"):
            check_hash(job["raw_qwen_output_path"], job["raw_qwen_output_sha256"], "raw output")
        candidate = existing_candidate(session, run, job)
        if candidate:
            if candidate["path"] != job.get("local_image_path"):
                raise PrecisionError("Registered candidate must refer to the final composite.")
            try:
                proof = _check_result(run, job)
                if proof["final_sha256"] != candidate["settings"]["final_sha256"]:
                    raise PrecisionError("Final composite SHA256 mismatch.")
            except Exception as exc:
                job.update(status="FAILED", retryable=False, error=error(exc, "integrity"))
                job["errors"].append(job["error"])
                raise


def run_precision(session_id, *, run_id, parent_candidate_id, allow_generation=False, timeout=600):
    """Resume the saved plan. Real ComfyUI work always requires allow_generation=True."""
    with session_lock(session_id):
        session = sessions.load_session(session_id)
        refine._validate_session(session)
        run = next((r for r in session.get("generation_runs", [])
                    if r.get("kind") == "precision" and r["run_id"] == run_id), None)
        if not run or run["plan"]["parent_candidate_id"] != parent_candidate_id:
            raise PrecisionError("An explicit matching precision run and parent are required.")
        return _run_precision_locked(session, run, allow_generation=allow_generation, timeout=timeout)


def _run_precision_locked(session, run, *, allow_generation=False, timeout=600):
    """Shared executor. Caller owns the session lock and validates its phase/context."""
    plan = run["plan"]
    try:
        _integrity(session, run)
        offline = plan["execution_mode"] == "offline_composite"
        if not offline and not allow_generation and any(
                not existing_candidate(session, run, job) for job in run["jobs"]):
            raise PrecisionError("ComfyUI execution requires explicit allow_generation=True.")
        needs_input = not offline and any(
            not existing_candidate(session, run, job) and not job.get("output_descriptor")
            and (job["status"] != "FAILED" or job.get("retryable"))
            and job["status"] not in {"SUBMITTING", "SUBMISSION_UNKNOWN"} for job in run["jobs"])
        if needs_input:
            run["uploads"] = {}
            for key, artifact in (("parent", plan["reference"]),
                                  ("mask", plan["blend_mask"] or plan["allowed_mask"])):
                run["uploads"][key] = comfy.provision_image(
                    artifact["path"], input_name=artifact["input_name"], expected_sha256=artifact["sha256"])
            save(session)
        run["status"] = "RUNNING"
        run["error"] = None
        save(session)
        for job in run["jobs"]:
            if offline:
                try:
                    candidate = existing_candidate(session, run, job)
                    if not candidate:
                        final = (sessions.session_path(session["id"]).parent / "precision" / run["run_id"]
                                 / f"job_{job['job_index']:02d}.png")
                        job["local_image_path"] = str(final)
                        job["pixel_proof"] = compose_png(
                            plan["reference"]["path"], plan["raw_source"]["path"],
                            plan["allowed_mask"]["path"], final,
                            blend_path=plan["blend_mask"]["path"] if plan["blend_mask"] else None)
                        _register(session, run, job)
                    else:
                        job["candidate_id"] = candidate["id"]
                    job.update(status="SUCCEEDED", error=None)
                except SessionPersistenceError:
                    raise
                except Exception as exc:
                    job.update(status="FAILED", error=error(exc, "composite"))
                    job["errors"].append(job["error"])
                save(session)
            else:
                process_job(session, run, job, timeout, register=_register,
                            output_directory="precision", output_type="output", label="precision",
                            select_output=select_precision_output)
                if (job.get("error") or {}).get("type") == "ArtifactDownloadError":
                    job["retryable"] = True
                    save(session)
        count = sum(job["status"] == "SUCCEEDED" for job in run["jobs"])
        run.update(success_count=count, status="SUCCEEDED" if count == len(run["jobs"])
                   else "PARTIAL_FAILED" if count else "FAILED", updated_at=sessions.now_iso())
        from asset_validation import annotate_run
        annotate_run(session, run)
        save(session)
        return run
    except SessionPersistenceError:
        raise
    except Exception as exc:
        run.update(status="FAILED", error=error(exc, "precision"))
        from asset_validation import annotate_run
        annotate_run(session, run)
        save(session)
        raise
