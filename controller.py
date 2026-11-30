import argparse
import json
import pathlib
import urllib.request

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
from prompt_enhancer import enhance_prompt
import forge_paths


MODEL = "qwen3-vl-local:8b"

SKILLS_ROOT = pathlib.Path(forge_paths.SKILLS_ROOT)
CONTROLLER_ROOT = pathlib.Path(forge_paths.REPO_ROOT)

SKILL_REGISTRY = {
    "generate_image": {
        "category": "image",
        "file": SKILLS_ROOT / "image" / "generate_image.md",
        "workflow": pathlib.Path(
            forge_paths.WORKFLOWS_ROOT / "api" / "image_generate_base.json"
        ),
        "runtime": "comfyui",
        "port": 8188,
        "requires_image": False,
        "requires_asset_name": False,
        "executor": "generate_image",
    },

    "edit_image": {
        "category": "image",
        "file": SKILLS_ROOT / "image" / "edit_image.md",
        "workflow": pathlib.Path(
            forge_paths.WORKFLOWS_ROOT / "api" / "image_edit_reference.json"
        ),
        "runtime": "comfyui",
        "port": 8188,
        "requires_image": True,
        "requires_asset_name": False,
        "executor": "edit_image",
    },

    "control_structure": {
        "category": "image",
        "file": SKILLS_ROOT / "image" / "control_structure.md",
        "workflow": pathlib.Path(
            forge_paths.WORKFLOWS_ROOT / "api" / "image_control_structure.json"
        ),
        "runtime": "comfyui",
        "port": 8188,
        "requires_image": True,
        "requires_asset_name": False,
        "executor": "control_structure",
    },

    "remove_background": {
        "category": "image",
        "file": SKILLS_ROOT / "image" / "remove_background.md",
        "workflow": pathlib.Path(
            forge_paths.WORKFLOWS_ROOT / "api" / "image_background_remove.json"
        ),
        "runtime": "comfyui",
        "port": 8188,
        "requires_image": True,
        "requires_asset_name": False,
        "executor": "remove_background",
    },

    "decompose_layers": {
        "category": "image",
        "file": SKILLS_ROOT / "image" / "decompose_layers.md",
        "workflow": pathlib.Path(
            forge_paths.WORKFLOWS_ROOT / "api" / "image_layer_decompose.json"
        ),
        "runtime": "comfyui",
        "port": 8188,
        "requires_image": True,
        "requires_asset_name": False,
        "executor": "decompose_layers",
    },

    "upscale_image": {
        "category": "image",
        "file": SKILLS_ROOT / "image" / "upscale_image.md",
        "workflow": pathlib.Path(
            forge_paths.WORKFLOWS_ROOT / "api" / "image_upscale_general.json"
        ),
        "runtime": "comfyui",
        "port": 8188,
        "requires_image": True,
        "requires_asset_name": False,
        "executor": "upscale_image",
    },

    "colorize_linework": {
        "category": "image",
        "file": SKILLS_ROOT / "image" / "colorize_linework.md",
        "workflow": pathlib.Path(
            forge_paths.WORKFLOWS_ROOT / "api" / "image_linework_colorize.json"
        ),
        "runtime": "comfyui",
        "port": 8188,
        "requires_image": True,
        "requires_asset_name": False,
        "executor": "colorize_linework",
    },

    "create_3d_asset": {
        "category": "3d",
        "file": SKILLS_ROOT / "3d" / "create_3d_asset.md",
        "workflow": pathlib.Path(
            forge_paths.WORKFLOWS_ROOT / "api" / "triposg_production_main_api.json"
        ),
        "runtime": "triposg",
        "port": 8190,
        "requires_image": True,
        "requires_asset_name": True,
        "executor": "triposg",
    },
}

ALLOWED_SKILLS = list(SKILL_REGISTRY.keys())


PROMPT_ENHANCEMENT_SKILLS = {
    "generate_image",
    "edit_image",
    "control_structure",
    "colorize_linework",
}


def read_text(path):
    return pathlib.Path(path).read_text(encoding="utf-8-sig")


def build_system_prompt():
    global_rules = read_text(
        SKILLS_ROOT / "system" / "global_rules.md"
    )

    router = read_text(
        SKILLS_ROOT / "system" / "skill_router.md"
    )

    return f"""
You are the routing controller for a local AI studio.

Follow these rules exactly.

===== GLOBAL RULES =====
{global_rules}

===== SKILL ROUTER =====
{router}

Your current task is ROUTING ONLY.
Do not execute workflows.
Do not claim anything was generated.

Return exactly one JSON object and no prose.

Schema:

{{
  "skill": "one allowed skill or NO_MATCH",
  "confidence": 0.0,
  "needs_image": false,
  "asset_name": null,
  "reason": "short routing reason"
}}

Allowed skills:
{json.dumps(ALLOWED_SKILLS)}

Rules:
- confidence must be between 0 and 1.
- needs_image is true when an existing image is required.
- asset_name should only be set if the user explicitly supplied a name or a very clear asset title.
- If the user did not explicitly provide a name, asset_name must be null.
- Do not create generic names such as "game_asset", "linework_colorization", "edited_image", or similar.
- Convert asset_name to lowercase snake_case when present.
- The reason must be short.
- Output valid JSON only.
"""


def call_ollama(user_request):
    payload = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "format": "json",
        "messages": [
            {
                "role": "system",
                "content": build_system_prompt(),
            },
            {
                "role": "user",
                "content": user_request,
            },
        ],
        "options": {
            "temperature": 0,
        },
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(
        request,
        timeout=180,
    ) as response:
        result = json.loads(
            response.read().decode("utf-8")
        )

    message = result.get("message", {})

    content = (
        message.get("content") or ""
    ).strip()

    if not content:
        content = (
            message.get("thinking") or ""
        ).strip()

    if not content:
        raise ValueError(
            "Ollama returned neither "
            "message.content nor message.thinking."
        )

    return json.loads(content)


def validate_image(image_path):
    if not image_path:
        return None

    path = pathlib.Path(image_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Input image does not exist: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Input image is not a file: {path}"
        )

    return str(path.resolve())


def load_skill(skill_name):
    if skill_name == "NO_MATCH":
        return None

    if skill_name not in SKILL_REGISTRY:
        raise ValueError(
            f"Unregistered skill: {skill_name}"
        )

    entry = SKILL_REGISTRY[skill_name]

    skill_file = entry["file"]
    workflow_file = entry["workflow"]

    if not skill_file.exists():
        raise FileNotFoundError(
            f"Skill file missing: {skill_file}"
        )

    if not workflow_file.exists():
        raise FileNotFoundError(
            f"Workflow file missing: {workflow_file}"
        )

    skill_text = read_text(skill_file)

    if not skill_text.strip():
        raise ValueError(
            f"Skill file is empty: {skill_file}"
        )

    return {
        "category": entry["category"],
        "skill_file": str(skill_file),
        "workflow_file": str(workflow_file),
        "runtime": entry["runtime"],
        "port": entry["port"],
        "requires_image": entry["requires_image"],
        "requires_asset_name": entry[
            "requires_asset_name"
        ],
        "executor": entry["executor"],
    }


def build_execution_plan(
    parsed,
    loaded_skill,
    image_path,
    user_request,
):
    missing_inputs = []

    if (
        loaded_skill["requires_image"]
        and not image_path
    ):
        missing_inputs.append("image")

    if (
        loaded_skill["requires_asset_name"]
        and not parsed.get("asset_name")
    ):
        missing_inputs.append("asset_name")

    inputs_complete = (
        len(missing_inputs) == 0
    )

    executor_available = (
        loaded_skill["executor"] is not None
    )

    return {
        "runtime": loaded_skill["runtime"],
        "port": loaded_skill["port"],
        "workflow_file": loaded_skill[
            "workflow_file"
        ],
        "requires_image": loaded_skill[
            "requires_image"
        ],
        "requires_asset_name": loaded_skill[
            "requires_asset_name"
        ],
        "image_path": image_path,
        "asset_name": parsed.get("asset_name"),
        "instruction": user_request,
        "missing_inputs": missing_inputs,
        "inputs_complete": inputs_complete,
        "executor": loaded_skill["executor"],
        "executor_available": executor_available,
    }


def execute_plan(
    skill_name,
    execution_plan,
):
    if not execution_plan[
        "inputs_complete"
    ]:
        raise RuntimeError(
            "Cannot execute: required inputs "
            f"are missing: "
            f"{execution_plan['missing_inputs']}"
        )

    if skill_name == "create_3d_asset":
        from executor_triposg import run

        return run(
            execution_plan["image_path"],
            execution_plan["asset_name"],
        )

    if skill_name == "remove_background":
        from executor_remove_background import run

        return run(
            execution_plan["image_path"],
        )

    if skill_name == "upscale_image":
        from executor_upscale_image import run

        return run(
            execution_plan["image_path"],
        )

    if skill_name == "decompose_layers":
        from executor_decompose_layers import run

        return run(
            execution_plan["image_path"],
        )

    if skill_name == "edit_image":
        from executor_edit_image import run

        return run(
            execution_plan["image_path"],
            execution_plan["instruction"],
        )

    if skill_name == "control_structure":
        from executor_control_structure import run

        return run(
            execution_plan["image_path"],
            execution_plan["instruction"],
        )

    if skill_name == "colorize_linework":
        from executor_colorize_linework import run

        return run(
            execution_plan["image_path"],
            execution_plan["instruction"],
        )

    if skill_name == "generate_image":
        from executor_generate_image import run

        return run(
            execution_plan["instruction"],
        )

    raise NotImplementedError(
        f"No executor implemented yet "
        f"for skill: {skill_name}"
    )


def enhance_execution_prompt(
    skill_name,
    user_request,
    image_path,
    execution_plan,
):
    original_instruction = execution_plan.get(
        "instruction",
        user_request,
    )

    execution_plan["original_instruction"] = (
        original_instruction
    )

    execution_plan["enhanced_prompt"] = None
    execution_plan["enhanced_negative_prompt"] = ""
    execution_plan["enhancement_reason"] = None

    if skill_name not in PROMPT_ENHANCEMENT_SKILLS:
        return None

    if execution_plan.get("missing_inputs"):
        return {
            "applied": False,
            "reason": (
                "Prompt enhancement skipped because "
                "required inputs are missing."
            ),
        }

    try:
        enhanced = enhance_prompt(
            skill_name,
            user_request,
            image_path=image_path,
        )

        positive_prompt = (
            enhanced.get("positive_prompt")
            or ""
        ).strip()

        if not positive_prompt:
            raise ValueError(
                "Prompt enhancer returned an empty "
                "positive_prompt."
            )

        negative_prompt = (
            enhanced.get("negative_prompt")
            or ""
        ).strip()

        reason = (
            enhanced.get("reason")
            or ""
        ).strip()

        execution_plan["instruction"] = (
            positive_prompt
        )

        execution_plan["enhanced_prompt"] = (
            positive_prompt
        )

        execution_plan[
            "enhanced_negative_prompt"
        ] = negative_prompt

        execution_plan["enhancement_reason"] = (
            reason
        )

        return {
            "applied": True,
            "positive_prompt": positive_prompt,
            "negative_prompt": negative_prompt,
            "reason": reason,
            "used_image_context": enhanced.get(
                "used_image_context",
                False,
            ),
        }

    except Exception as exc:
        # Fail-safe:
        # The original user instruction remains active.
        execution_plan["instruction"] = (
            original_instruction
        )

        return {
            "applied": False,
            "error": str(exc),
            "fallback": "original_user_instruction",
        }


def route_request(
    user_request,
    image_path=None,
    execute=False,
):
    parsed = call_ollama(user_request)

    skill = parsed.get("skill")

    if (
        skill != "NO_MATCH"
        and skill not in ALLOWED_SKILLS
    ):
        raise ValueError(
            f"Model returned unregistered skill: "
            f"{skill}"
        )

    if skill == "NO_MATCH":
        parsed["skill_file"] = None
        parsed["category"] = None
        parsed["skill_loaded"] = False
        parsed["execution_plan"] = None
        parsed["prompt_enhancement"] = None
        parsed["ready_for_execution"] = False
        parsed["executed"] = False
        parsed["execution_result"] = None
        return parsed

    loaded_skill = load_skill(skill)

    checked_image = validate_image(
        image_path
    )

    execution_plan = build_execution_plan(
        parsed,
        loaded_skill,
        checked_image,
        user_request,
    )

    prompt_enhancement = enhance_execution_prompt(
        skill,
        user_request,
        checked_image,
        execution_plan,
    )

    parsed["prompt_enhancement"] = (
        prompt_enhancement
    )

    ready = (
        execution_plan["inputs_complete"]
        and execution_plan[
            "executor_available"
        ]
    )

    parsed["skill_file"] = loaded_skill[
        "skill_file"
    ]

    parsed["category"] = loaded_skill[
        "category"
    ]

    parsed["skill_loaded"] = True

    parsed["execution_plan"] = (
        execution_plan
    )

    parsed["ready_for_execution"] = ready

    parsed["executed"] = False
    parsed["execution_result"] = None

    if execute:
        if not ready:
            raise RuntimeError(
                "Task is not ready for execution."
            )

        result = execute_plan(
            skill,
            execution_plan,
        )

        parsed["executed"] = True
        parsed["execution_result"] = result

    return parsed


def main():
    parser = argparse.ArgumentParser(
        description="Local Asset Forge controller"
    )

    parser.add_argument(
        "request",
        nargs="+",
        help="Natural-language user request",
    )

    parser.add_argument(
        "--image",
        dest="image_path",
        default=None,
        help="Optional path to an input image",
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually execute the selected skill",
    )

    args = parser.parse_args()

    user_request = " ".join(
        args.request
    ).strip()

    if not user_request:
        raise SystemExit(
            "No request provided."
        )

    try:
        result = route_request(
            user_request,
            image_path=args.image_path,
            execute=args.execute,
        )

        print(
            json.dumps(
                result,
                indent=2,
                ensure_ascii=False,
            )
        )

    except Exception as exc:
        print()
        print(
            f"CONTROLLER ERROR: {exc}"
        )
        raise


if __name__ == "__main__":
    main()













