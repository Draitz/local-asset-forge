from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import re
import time
import urllib.parse
import urllib.request
import uuid
import forge_paths


CONFIG_ROOT = pathlib.Path(
    forge_paths.CONFIG_ROOT
)

WORKFLOW_REGISTRY_PATH = (
    CONFIG_ROOT / "workflow_registry.json"
)

COMFYUI_URL = "http://127.0.0.1:8188"


PARAMETER_MAP = {
    "checkpoint.ckpt_name": "checkpoint",
    "lora.lora_name": "lora_name",
    "lora.strength_model": "strength_model",
    "lora.strength_clip": "strength_clip",
    "prompt.positive": "positive_prompt",
    "prompt.negative": "negative_prompt",
    "image.width": "width",
    "image.height": "height",
    "image.batch_size": "batch_size",
    "image.reference": "reference_image",
    "image.mask": "mask_image",
    "sampler.seed": "seed",
    "sampler.steps": "steps",
    "sampler.cfg": "cfg",
    "sampler.sampler_name": "sampler_name",
    "sampler.scheduler": "scheduler",
    "sampler.denoise": "denoise",
    "output.filename_prefix": "filename_prefix",
    "output.raw_filename_prefix": "raw_filename_prefix",
    "diffusion_model.unet_name": "unet_name",
    "diffusion_model.weight_dtype": "weight_dtype",
    "text_encoder.clip_name": "clip_name",
    "text_encoder.type": "clip_type",
    "text_encoder.device": "clip_device",
    "vae.vae_name": "vae_name",
    "sampling.shift": "sampling_shift",
    "cfg_norm.strength": "cfg_norm_strength",
    "cfg_norm.pre_cfg": "cfg_norm_pre_cfg",
    "lightning.enabled": "lightning_enabled",
    "reference.positive_method": "positive_reference_method",
    "reference.negative_method": "negative_reference_method",
    "output.format": "output_format",
    "output.bit_depth": "output_bit_depth",
    "output.color_space": "output_color_space",
}


def provision_image(source_path, *, input_name, expected_sha256):
    """Upload an immutable local reference through ComfyUI's /upload/image API.

    input_name is a caller-owned, run-specific relative identifier. Never
    overwrite an unrelated input or silently accept ComfyUI's collision rename.
    Re-uploading identical bytes is supported by the local server's deduplication.
    """
    if (not isinstance(input_name, str)
            or not re.fullmatch(r"[A-Za-z0-9_./-]+", input_name)
            or any(part in {"", ".", ".."} for part in input_name.split("/"))):
        raise ValueError("Input name must be a safe relative ComfyUI identifier.")
    data = pathlib.Path(source_path).read_bytes()
    if not data or hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Reference SHA256 mismatch before upload.")
    relative = pathlib.PurePosixPath(input_name)
    subfolder = str(relative.parent) if str(relative.parent) != "." else ""
    boundary = "asset-forge_" + uuid.uuid4().hex
    body = bytearray()
    for key, value in (("type", "input"), ("subfolder", subfolder), ("overwrite", "false")):
        body.extend((f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"'
                     f'\r\n\r\n{value}\r\n').encode("utf-8"))
    body.extend((f'--{boundary}\r\nContent-Disposition: form-data; name="image"; '
                 f'filename="{relative.name}"\r\nContent-Type: application/octet-stream'
                 '\r\n\r\n').encode("utf-8"))
    body.extend(data)
    body.extend(f"\r\n--{boundary}--\r\n".encode("ascii"))
    request = urllib.request.Request(
        f"{COMFYUI_URL}/upload/image", data=bytes(body), method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        uploaded = json.loads(response.read().decode("utf-8"))
    if (uploaded.get("type") != "input" or uploaded.get("name") != relative.name
            or uploaded.get("subfolder", "") != subfolder):
        raise ValueError("ComfyUI changed the planned input identifier; refusing to queue.")
    descriptor = {"filename": uploaded["name"], "subfolder": subfolder, "type": "input"}
    # Check the stored input, not merely the response name, before it reaches /prompt.
    if hashlib.sha256(get_image_bytes(descriptor)).hexdigest() != expected_sha256:
        raise ValueError("Uploaded reference SHA256 mismatch.")
    return {**descriptor, "input_name": input_name}


def read_json(path):
    return json.loads(
        pathlib.Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def load_workflow_registry():
    return read_json(
        WORKFLOW_REGISTRY_PATH
    )


def load_workflow_definition(
    workflow_id
):
    registry = load_workflow_registry()

    if workflow_id not in registry:
        raise KeyError(
            f"Workflow not found: {workflow_id}"
        )

    config = registry[workflow_id]

    workflow_file = config.get(
        "workflow_file"
    )

    if not workflow_file:
        raise ValueError(
            f"workflow_file missing for {workflow_id}"
        )

    workflow_path = pathlib.Path(workflow_file)
    if not workflow_path.is_absolute():
        workflow_path = forge_paths.REPO_ROOT / workflow_path

    template = read_json(
        workflow_path
    )

    return {
        "config": config,
        "template": template
    }


def set_nested_value(
    data,
    path,
    value
):
    current = data

    for key in path[:-1]:
        current = current[key]

    current[path[-1]] = value


def build_workflow_payload(
    workflow_id,
    overrides=None,
    *,
    strict=False
):
    loaded = load_workflow_definition(
        workflow_id
    )

    config = loaded["config"]

    template = copy.deepcopy(
        loaded["template"]
    )

    defaults = config.get(
        "defaults",
        {}
    )

    node_map = config.get(
        "node_map",
        {}
    )

    merged = dict(defaults)

    if overrides:
        merged.update(overrides)

    if strict:
        supported = {PARAMETER_MAP[key] for key in node_map if key in PARAMETER_MAP}
        for parameter, value in (overrides or {}).items():
            if parameter not in supported or value is None:
                raise ValueError(f"Workflow cannot apply required parameter: {parameter}")

    values = {key: merged.get(parameter) for key, parameter in PARAMETER_MAP.items()}

    for key, path in node_map.items():
        value = values.get(key)

        if value is None:
            continue

        if strict:
            # A typo must not silently create an unused ComfyUI input field.
            current = template
            for part in path:
                current = current[part]

        set_nested_value(
            template,
            path,
            value
        )

    return template


def queue_prompt(
    workflow
):
    payload = {
        "prompt": workflow
    }

    data = json.dumps(
        payload
    ).encode("utf-8")

    request = urllib.request.Request(
        f"{COMFYUI_URL}/prompt",
        data=data,
        headers={
            "Content-Type":
                "application/json"
        },
        method="POST"
    )

    with urllib.request.urlopen(
        request,
        timeout=180
    ) as response:

        return json.loads(
            response.read().decode(
                "utf-8"
            )
        )


def get_prompt_history(
    prompt_id
):
    url = (
        f"{COMFYUI_URL}/history/"
        f"{prompt_id}"
    )

    with urllib.request.urlopen(
        url,
        timeout=30
    ) as response:

        data = json.loads(
            response.read().decode(
                "utf-8"
            )
        )

    return data.get(
        prompt_id
    )


def build_view_url(
    image
):
    query = urllib.parse.urlencode(
        {
            "filename":
                image.get(
                    "filename",
                    ""
                ),

            "subfolder":
                image.get(
                    "subfolder",
                    ""
                ),

            "type":
                image.get(
                    "type",
                    "output"
                ),
        }
    )

    return (
        f"{COMFYUI_URL}/view?"
        f"{query}"
    )


def extract_images(
    history_entry
):
    images = []

    if not history_entry:
        return images

    outputs = history_entry.get(
        "outputs",
        {}
    )

    for node_id, node_output in (
        outputs.items()
    ):
        for image in node_output.get(
            "images",
            []
        ):
            item = {
                "node_id":
                    node_id,

                "filename":
                    image.get(
                        "filename"
                    ),

                "subfolder":
                    image.get(
                        "subfolder",
                        ""
                    ),

                "type":
                    image.get(
                        "type",
                        "output"
                    ),
            }

            item["view_url"] = (
                build_view_url(
                    item
                )
            )

            images.append(
                item
            )

    return images


class ComfyExecutionError(RuntimeError):
    """A terminal execution failure reported by ComfyUI history."""


def check_history_error(history_entry):
    status = history_entry.get("status", {})
    messages = status.get("messages", [])
    failures = [
        message for message in messages
        if isinstance(message, (list, tuple)) and message
        and message[0] in {"execution_error", "execution_interrupted"}
    ]
    if status.get("status_str") == "error" or failures:
        raise ComfyExecutionError(
            "ComfyUI execution failed: "
            + json.dumps(failures or status, ensure_ascii=False)
        )


def get_image_bytes(image):
    """Fetch from this executor's local ComfyUI, never an arbitrary view_url."""
    if not image.get("filename"):
        raise ValueError("ComfyUI image descriptor has no filename.")
    with urllib.request.urlopen(build_view_url(image), timeout=60) as response:
        data = response.read()
    if not data:
        raise RuntimeError("ComfyUI /view returned an empty image.")
    return data


def wait_for_prompt(
    prompt_id,
    timeout=600,
    poll_interval=1.0
):
    started = time.monotonic()

    while True:
        history_entry = (
            get_prompt_history(
                prompt_id
            )
        )

        if history_entry:
            check_history_error(history_entry)
            status = history_entry.get(
                "status",
                {}
            )

            if status.get(
                "completed"
            ):
                return history_entry

        if (
            time.monotonic()
            - started
            > timeout
        ):
            raise TimeoutError(
                f"ComfyUI prompt timed out: "
                f"{prompt_id}"
            )

        time.sleep(
            poll_interval
        )


def run_workflow(
    workflow_id,
    overrides=None,
    wait=True,
    timeout=600
):
    workflow = build_workflow_payload(
        workflow_id,
        overrides=overrides
    )

    queued = queue_prompt(
        workflow
    )

    prompt_id = queued.get(
        "prompt_id"
    )

    result = {
        "workflow_id":
            workflow_id,

        "prompt_id":
            prompt_id,

        "number":
            queued.get(
                "number"
            ),

        "node_errors":
            queued.get(
                "node_errors",
                {}
            ),

        "overrides":
            overrides or {}
    }

    if not wait:
        return result

    if not prompt_id:
        raise RuntimeError(
            "ComfyUI returned no prompt_id."
        )

    history_entry = wait_for_prompt(
        prompt_id,
        timeout=timeout
    )

    status = history_entry.get(
        "status",
        {}
    )

    result["status"] = (
        status.get(
            "status_str"
        )
    )

    result["completed"] = (
        status.get(
            "completed",
            False
        )
    )

    result["images"] = (
        extract_images(
            history_entry
        )
    )

    return result


if __name__ == "__main__":

    print(
        "comfy_executor.py ready"
    )
