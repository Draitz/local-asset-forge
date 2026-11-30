import argparse
import json
import pathlib
import random
import time
import urllib.request
import uuid
import forge_paths

COMFY_URL = "http://127.0.0.1:8188"

API_WORKFLOW = pathlib.Path(
    forge_paths.WORKFLOWS_ROOT / "api" / "image_generate_base.json"
)

COMFY_OUTPUT = pathlib.Path(
    forge_paths.PIPELINE_ROOT / "output" / "images"
)


def check_server():
    try:
        with urllib.request.urlopen(
            f"{COMFY_URL}/system_stats",
            timeout=5
        ) as response:
            return response.status == 200
    except Exception:
        return False


def load_workflow():
    if not API_WORKFLOW.exists():
        raise FileNotFoundError(
            f"API workflow missing: {API_WORKFLOW}"
        )

    return json.loads(
        API_WORKFLOW.read_text(encoding="utf-8-sig")
    )


def patch_workflow(workflow, prompt, seed=None):
    if not prompt.strip():
        raise ValueError("Image prompt is empty.")

    # Positive prompt
    workflow["67"]["inputs"]["text"] = prompt.strip()

    # Keep the tested negative prompt from the production workflow.
    # Node 71 is intentionally not overwritten here.

    # Fixed tested production settings
    workflow["68"]["inputs"]["width"] = 1024
    workflow["68"]["inputs"]["height"] = 1024
    workflow["68"]["inputs"]["batch_size"] = 1

    workflow["70"]["inputs"]["steps"] = 8
    workflow["70"]["inputs"]["cfg"] = 1
    workflow["70"]["inputs"]["sampler_name"] = "res_multistep"
    workflow["70"]["inputs"]["scheduler"] = "simple"

    if seed is None:
        seed = random.SystemRandom().randint(
            0,
            1125899906842624
        )

    workflow["70"]["inputs"]["seed"] = seed

    # Output
    unique_id = uuid.uuid4().hex[:10]

    workflow["9"]["inputs"]["filename_prefix"] = (
        f"generated/image_{unique_id}"
    )

    return workflow, seed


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


def wait_for_completion(prompt_id, timeout=900):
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
            time.sleep(1)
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

        time.sleep(1)


def get_saved_output(history_entry):
    outputs = history_entry.get("outputs", {})
    save_node = outputs.get("9", {})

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


def run(prompt, seed=None):
    if not check_server():
        raise RuntimeError(
            "Main ComfyUI is not running on port 8188. "
            "Start ComfyUI first (for example from Local AI Studio)."
        )

    workflow = load_workflow()

    workflow, used_seed = patch_workflow(
        workflow,
        prompt,
        seed,
    )

    prompt_id = queue_prompt(workflow)

    print(
        f"Queued image generation job: {prompt_id}",
        flush=True,
    )

    print(
        f"Seed: {used_seed}",
        flush=True,
    )

    print(
        "Waiting for Z-Image...",
        flush=True,
    )

    history_entry = wait_for_completion(prompt_id)

    output_path = get_saved_output(history_entry)

    return {
        "success": output_path is not None,
        "prompt_id": prompt_id,
        "seed": used_seed,
        "output": output_path,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Z-Image production executor"
    )

    parser.add_argument(
        "--prompt",
        required=True,
        help="Image description",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional fixed seed",
    )

    args = parser.parse_args()

    try:
        result = run(
            args.prompt,
            args.seed,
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


