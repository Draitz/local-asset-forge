"""Local mask sources -> one parent-bound, immutable binary allowed-mask contract."""

import copy
import io
import json
import math
import subprocess
from collections import deque
from pathlib import Path

from PIL import Image, ImageOps

import precision_edit as precision
from generation_job import payload_digest


SOURCES = {"manual", "color_seed", "sam_points"}


def _json_once(path, value):
    precision._write_once(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def _png_once(path, image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    precision._write_once(path, stream.getvalue())


def _point(point, size):
    if (not isinstance(point, (list, tuple)) or len(point) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)
            or not 0 <= point[0] < size[0] or not 0 <= point[1] < size[1]):
        raise precision.PrecisionError("Points must be finite XY coordinates inside the parent.")
    return list(point)


def color_seed_mask(parent, *, seed, roi, red_green_margin=12, red_blue_margin=12):
    """Original red-dominance selection + four-connected component, without morphology."""
    seed = _point(seed, parent.size)
    if any(type(v) is not int for v in seed):
        raise precision.PrecisionError("Color seed must use integer pixel coordinates.")
    if (not isinstance(roi, (list, tuple)) or len(roi) != 4
            or any(type(v) is not int for v in roi)
            or not 0 <= roi[0] <= roi[2] < parent.width
            or not 0 <= roi[1] <= roi[3] < parent.height
            or any(type(v) is not int or not 0 <= v <= 255 for v in (red_green_margin, red_blue_margin))):
        raise precision.PrecisionError("Color selection needs an inclusive XYXY ROI and integer RGB margins.")
    rgb = parent.convert("RGB").load()
    eligible = Image.new("L", parent.size)
    ep = eligible.load()
    for y in range(roi[1], roi[3] + 1):
        for x in range(roi[0], roi[2] + 1):
            r, g, b = rgb[x, y]
            if r > g + red_green_margin and r > b + red_blue_margin:
                ep[x, y] = 255
    if not ep[tuple(seed)]:
        raise precision.PrecisionError("Color seed is outside the selected color region.")
    result = Image.new("L", parent.size)
    rp = result.load()
    queue = deque([tuple(seed)])
    ep[tuple(seed)] = 0
    while queue:
        x, y = queue.popleft()
        rp[x, y] = 255
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= nx < parent.width and 0 <= ny < parent.height and ep[nx, ny]:
                ep[nx, ny] = 0
                queue.append((nx, ny))
    return result


def validate_mask(bundle, *, parent_candidate_id, parent_image_path):
    """Validate the normalized artifact; correctness of its semantic target is human-reviewed."""
    if not isinstance(bundle, dict) or set(bundle) != {"metadata", "manifest_sha256"}:
        raise precision.PrecisionError("Invalid mask manifest.")
    metadata = bundle["metadata"]
    if payload_digest(metadata) != bundle["manifest_sha256"]:
        raise precision.PrecisionError("Mask manifest SHA256 mismatch.")
    if (metadata.get("schema_version") != 1 or metadata.get("mask_source") not in SOURCES
            or metadata.get("parent_candidate_id") != parent_candidate_id
            or metadata.get("convention") != "white_edit" or metadata.get("channel") != "L"
            or metadata.get("format") != "PNG" or metadata.get("bit_depth") != 8
            or not isinstance(metadata.get("source_metadata"), dict)
            or type(metadata.get("threshold")) is not int or not 1 <= metadata["threshold"] <= 255
            or type(metadata.get("invert")) is not bool
            or any(type(metadata.get(k)) is not int or metadata[k] != 0 for k in ("grow", "erosion", "feather"))
            or not isinstance(metadata.get("mask_origin"), str) or not metadata["mask_origin"].strip()):
        raise precision.PrecisionError("Mask contract or parent binding mismatch.")
    precision.check_hash(parent_image_path, metadata["parent_image_sha256"], "mask parent")
    parent = precision.rgba(parent_image_path)
    precision.check_hash(metadata["durable_mask_path"], metadata["mask_sha256"], "allowed mask")
    _, _, counts = precision.read_masks(metadata["durable_mask_path"], parent.size)
    if (metadata.get("width"), metadata.get("height")) != parent.size or any(metadata.get(k) != v for k, v in counts.items()):
        raise precision.PrecisionError("Mask geometry/count metadata mismatch.")
    return copy.deepcopy(metadata)


def relocate_manifest(bundle, durable_mask_path):
    """Freeze a verified provider manifest alongside a run's durable mask copy."""
    metadata = copy.deepcopy(bundle["metadata"])
    precision.check_hash(durable_mask_path, metadata["mask_sha256"], "durable allowed mask")
    metadata["durable_mask_path"] = str(Path(durable_mask_path).resolve())
    return {"metadata": metadata, "manifest_sha256": payload_digest(metadata)}


def provide_mask(source, *, parent_candidate_id, parent_image_path, parent_image_sha256,
                 output_directory, mask_origin, options, threshold=128, invert=False):
    """Create a mask proposal. No generation, session changes or human approvals.

    Manual options: path, sha256, optional annotations.
    Color options: seed, roi, optional red_green_margin/red_blue_margin.
    SAM options: python_executable, checkpoint, positive_points, negative_points.
    SAM runs the already installed local API on CPU, without downloading anything.
    """
    if source not in SOURCES:
        raise precision.PrecisionError("Unsupported mask source.")
    if (not isinstance(parent_candidate_id, str) or not parent_candidate_id.strip()
            or not isinstance(mask_origin, str) or not mask_origin.strip()
            or not isinstance(options, dict) or type(threshold) is not int or not 1 <= threshold <= 255
            or type(invert) is not bool):
        raise precision.PrecisionError("Explicit origin, parent, options and valid threshold/invert required.")
    precision.check_hash(parent_image_path, parent_image_sha256, "mask parent")
    parent = precision.rgba(parent_image_path)
    directory = Path(output_directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    source_meta = copy.deepcopy(options)
    if source == "manual":
        if set(options) - {"path", "sha256", "annotations"} or not {"path", "sha256"} <= set(options):
            raise precision.PrecisionError("Manual mask requires a path and SHA256.")
        precision.check_hash(options["path"], options["sha256"], "manual input")
        mask = precision._png(options["path"], ("L",))
        source_meta["path"] = str(Path(options["path"]).resolve())
        source_meta["input_snapshot_path"] = str(directory / "manual_input.png")
        precision._write_once(source_meta["input_snapshot_path"], Path(options["path"]).read_bytes())
    elif source == "color_seed":
        if set(options) - {"seed", "roi", "red_green_margin", "red_blue_margin"} or not {"seed", "roi"} <= set(options):
            raise precision.PrecisionError("Color source requires seed and ROI.")
        mask = color_seed_mask(parent, **options)
        source_meta.update(method="red_dominance_4_connected_v1", connectivity=4,
                           red_green_margin=options.get("red_green_margin", 12),
                           red_blue_margin=options.get("red_blue_margin", 12))
    else:
        required = {"python_executable", "checkpoint", "positive_points", "negative_points"}
        if set(options) != required or not options["positive_points"]:
            raise precision.PrecisionError("SAM requires local runtime/checkpoint and positive/negative points.")
        positive = [_point(p, parent.size) for p in options["positive_points"]]
        negative = [_point(p, parent.size) for p in options["negative_points"]]
        if any(p in negative for p in positive):
            raise precision.PrecisionError("A SAM point cannot be both positive and negative.")
        executable, checkpoint = Path(options["python_executable"]).resolve(), Path(options["checkpoint"]).resolve()
        if not executable.is_file() or not checkpoint.is_file():
            raise precision.PrecisionError("Local SAM runtime/checkpoint missing; no download is performed.")
        request = {
            "parent_path": str(Path(parent_image_path).resolve()), "parent_sha256": parent_image_sha256,
            "checkpoint": str(checkpoint), "model_type": "vit_b", "device": "cpu",
            "positive_points": positive, "negative_points": negative,
        }
        request_path, response_path = directory / "sam_request.json", directory / "sam_response.json"
        _json_once(request_path, request)
        if not response_path.exists():
            worker = Path(__file__).with_name("sam_points_worker.py")
            completed = subprocess.run([str(executable), "-B", str(worker), str(request_path)],
                                       capture_output=True, text=True, timeout=600, check=False)
            if completed.returncode:
                raise precision.PrecisionError("Local SAM failed: " + completed.stderr[-2000:])
        response = json.loads(response_path.read_text(encoding="utf-8"))
        if response["request_sha256"] != precision.sha256(request_path):
            raise precision.PrecisionError("SAM response request SHA256 mismatch.")
        from sam_points_worker import sha256 as checkpoint_sha256
        if checkpoint_sha256(checkpoint) != response["checkpoint_sha256"]:
            raise precision.PrecisionError("SAM checkpoint SHA256 mismatch; use a separate provider request.")
        raw_path = directory / "sam_mask.png"
        precision.check_hash(raw_path, response["mask_sha256"], "SAM output")
        mask = precision._png(raw_path, ("L",))
        source_meta.update(response, request=request, python_executable=str(executable), checkpoint=str(checkpoint),
                           device="cpu", semantic_validation="NOT_APPROVED")
    if mask.size != parent.size:
        raise precision.PrecisionError("Mask size must equal parent; no resizing is allowed.")
    if invert:
        mask = ImageOps.invert(mask)
    mask = mask.point(lambda v: 255 if v >= threshold else 0)
    if not mask.getbbox():
        raise precision.PrecisionError("Empty allowed mask.")
    path = directory / "allowed_edit_mask.png"
    if path == Path(parent_image_path).resolve() or source == "manual" and path == Path(options["path"]).resolve():
        raise precision.PrecisionError("Normalized output must be separate from inputs.")
    _png_once(path, mask)
    _, _, counts = precision.read_masks(path, parent.size)
    metadata = {
        "schema_version": 1, "mask_source": source, "mask_origin": mask_origin,
        "source_metadata": source_meta, "durable_mask_path": str(path), "mask_sha256": precision.sha256(path),
        "width": parent.width, "height": parent.height, "format": "PNG", "channel": "L", "bit_depth": 8,
        "convention": "white_edit", "threshold": threshold, "invert": invert,
        "normalization_order": "invert then threshold >= value", "grow": 0, "erosion": 0, "feather": 0,
        "parent_candidate_id": parent_candidate_id, "parent_image_sha256": parent_image_sha256,
        "semantic_validation": "REQUIRES_HUMAN_REVIEW", **counts,
    }
    bundle = {"metadata": metadata, "manifest_sha256": payload_digest(metadata)}
    validate_mask(bundle, parent_candidate_id=parent_candidate_id, parent_image_path=parent_image_path)
    _json_once(directory / "mask_manifest.json", bundle)
    return bundle
