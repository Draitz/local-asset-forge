import argparse
import json
import pathlib
import re
import shutil
import time
import urllib.request
import uuid
import forge_paths

TRIPO_URL = "http://127.0.0.1:8190"

API_WORKFLOW = pathlib.Path(
    forge_paths.WORKFLOWS_ROOT / "api" / "triposg_production_main_api.json"
)

TRIPO_INPUT = pathlib.Path(
    forge_paths.TRIPOSG_INPUT
)

OUTPUT_ROOT = pathlib.Path(
    forge_paths.PIPELINE_ROOT / "output"
)


def slugify(value):
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_")


def check_server():
    try:
        with urllib.request.urlopen(
            f"{TRIPO_URL}/system_stats",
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

    TRIPO_INPUT.mkdir(parents=True, exist_ok=True)

    target_name = (
        f"controller_{uuid.uuid4().hex[:8]}_{source.name}"
    )

    target = TRIPO_INPUT / target_name

    shutil.copy2(source, target)

    return target_name


def load_workflow():
    if not API_WORKFLOW.exists():
        raise FileNotFoundError(
            f"API workflow missing: {API_WORKFLOW}"
        )

    return json.loads(
        API_WORKFLOW.read_text(encoding="utf-8-sig")
    )


def patch_workflow(workflow, input_filename, asset_name):
    slug = slugify(asset_name)

    if not slug:
        raise ValueError("Invalid asset name.")

    # Input image
    workflow["85"]["inputs"]["image"] = input_filename

    # Output filenames
    workflow["67"]["inputs"]["filename_prefix"] = (
        f"master/{slug}_master"
    )

    workflow["96"]["inputs"]["filename_prefix"] = (
        f"game_150k/{slug}_150k"
    )

    workflow["99"]["inputs"]["filename_prefix"] = (
        f"game_50k/{slug}_50k"
    )

    workflow["100"]["inputs"]["filename_prefix"] = (
        f"game_15k/{slug}_15k"
    )

    return workflow, slug


def queue_prompt(workflow):
    payload = {
        "prompt": workflow,
        "client_id": f"local-ai-controller-{uuid.uuid4().hex}"
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        f"{TRIPO_URL}/prompt",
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
                f"{TRIPO_URL}/history/{prompt_id}",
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

            messages = status.get("messages", [])

            for message in messages:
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


def find_outputs(slug, started_at):
    expected = {
        "master": (
            OUTPUT_ROOT / "master",
            f"{slug}_master*.glb",
        ),
        "150k": (
            OUTPUT_ROOT / "game_150k",
            f"{slug}_150k*.glb",
        ),
        "50k": (
            OUTPUT_ROOT / "game_50k",
            f"{slug}_50k*.glb",
        ),
        "15k": (
            OUTPUT_ROOT / "game_15k",
            f"{slug}_15k*.glb",
        ),
    }

    result = {}

    for label, (folder, pattern) in expected.items():
        files = []

        if folder.exists():
            files = [
                f for f in folder.glob(pattern)
                if f.stat().st_mtime >= started_at - 2
            ]

        files.sort(
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        result[label] = (
            str(files[0]) if files else None
        )

    return result


def run(source_image, asset_name):
    if not check_server():
        raise RuntimeError(
            "TripoSG is not running on port 8190. "
            "Start TripoSG first (for example from Local AI Studio)."
        )

    input_filename = prepare_input(source_image)

    workflow = load_workflow()

    workflow, slug = patch_workflow(
        workflow,
        input_filename,
        asset_name,
    )

    started_at = time.time()

    prompt_id = queue_prompt(workflow)

    print(
        f"Queued TripoSG job: {prompt_id}",
        flush=True,
    )

    print(
        f"Asset: {slug}",
        flush=True,
    )

    print(
        "Waiting for generation...",
        flush=True,
    )

    wait_for_completion(prompt_id)

    outputs = find_outputs(
        slug,
        started_at,
    )

    missing = [
        key
        for key, value in outputs.items()
        if value is None
    ]

    result = {
        "success": len(missing) == 0,
        "prompt_id": prompt_id,
        "asset_name": slug,
        "outputs": outputs,
        "missing_outputs": missing,
    }

    return result


def main():
    parser = argparse.ArgumentParser(
        description="TripoSG production executor"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Source image path",
    )

    parser.add_argument(
        "--name",
        required=True,
        help="Asset name",
    )

    args = parser.parse_args()

    try:
        result = run(
            args.image,
            args.name,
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
