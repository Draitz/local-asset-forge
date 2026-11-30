import argparse
import json
import pathlib
import re
import shutil
import time
import urllib.request
import uuid
import forge_paths

COMFY_URL = "http://127.0.0.1:8188"

API_WORKFLOW = pathlib.Path(
    forge_paths.WORKFLOWS_ROOT / "api" / "image_control_structure.json"
)

COMFY_INPUT = pathlib.Path(
    forge_paths.COMFYUI_INPUT
)

COMFY_OUTPUT = pathlib.Path(
    forge_paths.PIPELINE_ROOT / "output" / "images"
)


def slugify(value):
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_")


def check_server():
    try:
        with urllib.request.urlopen(
            f"{COMFY_URL}/system_stats",
            timeout=5
        ) as response:
            return response.status == 200
    except Exception:
        return False


def prepare_input(source_image):
    source = pathlib.Path(source_image)

    if not source.exists():
        raise FileNotFoundError(
            f"Input image does not exist: {source}"
        )

    if not source.is_file():
        raise ValueError(
            f"Input image is not a file: {source}"
        )

    COMFY_INPUT.mkdir(parents=True, exist_ok=True)

    target_name = (
        f"controller_{uuid.uuid4().hex[:8]}_{source.name}"
    )

    target = COMFY_INPUT / target_name
    shutil.copy2(source, target)

    return target_name, target


def load_workflow():
    if not API_WORKFLOW.exists():
        raise FileNotFoundError(
            f"API workflow missing: {API_WORKFLOW}"
        )

    return json.loads(
        API_WORKFLOW.read_text(encoding="utf-8-sig")
    )


def patch_workflow(
    workflow,
    input_filename,
    source_image,
    instruction
):
    source = pathlib.Path(source_image)

    slug = slugify(source.stem)

    if not slug:
        slug = "image"

    if not instruction.strip():
        raise ValueError("Control instruction is empty.")

    # Reference image
    workflow["121"]["inputs"]["image"] = input_filename

    # Positive prompt
    workflow["86:81"]["inputs"]["text"] = instruction.strip()

    # Keep tested Canny settings
    workflow["122"]["inputs"]["low_threshold"] = 0.33
    workflow["122"]["inputs"]["high_threshold"] = 0.35

    # Keep tested ControlNet strength
    workflow["86:129"]["inputs"]["strength"] = 1

    # Output filename
    workflow["60"]["inputs"]["filename_prefix"] = (
        f"controlled/{slug}_control"
    )

    return workflow, slug


def queue_prompt(workflow):
    payload = {
        "prompt": workflow,
        "client_id": f"local-ai-controller-{uuid.uuid4().hex}",
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        f"{COMFY_URL}/prompt",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(
        request,
        timeout=30
    ) as response:
        result = json.loads(
            response.read().decode("utf-8")
        )

    prompt_id = result.get("prompt_id")

    if not prompt_id:
        raise RuntimeError(
            f"ComfyUI did not return a prompt_id: {result}"
        )

    return prompt_id


def wait_for_completion(prompt_id, timeout=1800):
    start = time.time()

    while True:
        if time.time() - start > timeout:
            raise TimeoutError(
                f"Generation timed out after {timeout} seconds."
            )

        try:
            with urllib.request.urlopen(
                f"{COMFY_URL}/history/{prompt_id}",
                timeout=10
            ) as response:
                history = json.loads(
                    response.read().decode("utf-8")
                )
        except Exception:
            time.sleep(2)
            continue

        entry = history.get(prompt_id)

        if entry:
            status = entry.get("status", {})

            for message in status.get("messages", []):
                if (
                    isinstance(message, list)
                    and len(message) > 0
                    and message[0] == "execution_error"
                ):
                    raise RuntimeError(
                        f"ComfyUI execution error: {message}"
                    )

            if status.get("completed") is True:
                return entry

        time.sleep(2)


def get_saved_output(history_entry):
    outputs = history_entry.get("outputs", {})
    save_node = outputs.get("60", {})

    images = save_node.get("images", [])

    if not images:
        return None

    item = images[0]

    filename = item.get("filename")
    subfolder = item.get("subfolder", "")

    if not filename:
        return None

    output_path = (
        COMFY_OUTPUT / subfolder / filename
    )

    if not output_path.exists():
        return None

    return str(output_path.resolve())


def run(source_image, instruction):
    if not check_server():
        raise RuntimeError(
            "Main ComfyUI is not running on port 8188. "
            "Start ComfyUI first (for example from Local AI Studio)."
        )

    input_filename, temp_input = prepare_input(source_image)

    try:
        workflow = load_workflow()

        workflow, slug = patch_workflow(
            workflow,
            input_filename,
            source_image,
            instruction,
        )

        prompt_id = queue_prompt(workflow)

        print(
            f"Queued structure-control job: {prompt_id}",
            flush=True,
        )

        print(
            f"Input: {source_image}",
            flush=True,
        )

        print(
            f"Instruction: {instruction}",
            flush=True,
        )

        print(
            "Waiting for Qwen ControlNet...",
            flush=True,
        )

        history_entry = wait_for_completion(prompt_id)

        output_path = get_saved_output(history_entry)

        return {
            "success": output_path is not None,
            "prompt_id": prompt_id,
            "output": output_path,
        }

    finally:
        try:
            temp_input.unlink(missing_ok=True)
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(
        description="Structure control production executor"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Reference image path",
    )

    parser.add_argument(
        "--instruction",
        required=True,
        help="Desired output description",
    )

    args = parser.parse_args()

    try:
        result = run(
            args.image,
            args.instruction,
        )

        print()
        print(
            json.dumps(
                result,
                indent=2,
                ensure_ascii=False,
            )
        )

        if not result["success"]:
            raise SystemExit(1)

    except Exception as exc:
        print()
        print(f"EXECUTOR ERROR: {exc}")
        raise


if __name__ == "__main__":
    main()

