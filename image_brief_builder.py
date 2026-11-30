import argparse
import json
import pathlib

from image_classifier import classify
import forge_paths


PRESET_ROOT = pathlib.Path(
    forge_paths.SPECIALIZATION_ROOT / "image" / "presets"
)


def read_json(path):
    return json.loads(
        pathlib.Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def load_preset(category, preset_id):
    if preset_id is None:
        return None

    path = (
        PRESET_ROOT
        / category
        / f"{preset_id}.json"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Preset not found: {path}"
        )

    return read_json(path)


def compact_preset(preset):
    if preset is None:
        return None

    return {
        "id": preset.get("id"),
        "name": preset.get("name"),
        "description": preset.get("description"),
        "positive_rules": preset.get(
            "positive_rules",
            []
        ),
        "negative_rules": preset.get(
            "negative_rules",
            []
        ),
        "common_elements": preset.get(
            "common_elements",
            []
        ),
        "color": preset.get(
            "color"
        ),
        "detail": preset.get(
            "detail"
        ),
    }


def build_image_brief(user_request):
    classification = classify(
        user_request
    )

    task_id = classification.get(
        "task"
    )

    asset_type_id = classification.get(
        "asset_type"
    )

    theme_id = classification.get(
        "theme"
    )

    style_id = classification.get(
        "style"
    )

    task = load_preset(
        "tasks",
        task_id,
    )

    asset_type = load_preset(
        "asset_types",
        asset_type_id,
    )

    theme = load_preset(
        "themes",
        theme_id,
    )

    style = load_preset(
        "styles",
        style_id,
    )

    brief = {
        "version": "1.1",

        "user_request":
            user_request,

        "classification": {
            "task":
                task_id,

            "asset_type":
                asset_type_id,

            "theme":
                theme_id,

            "style":
                style_id,

            "confidence":
                classification.get(
                    "confidence"
                ),

            "reason":
                classification.get(
                    "reason"
                ),
        },

        "presets": {
            "task":
                compact_preset(
                    task
                ),

            "asset_type":
                compact_preset(
                    asset_type
                ),

            "theme":
                compact_preset(
                    theme
                ),

            "style":
                compact_preset(
                    style
                ),
        },

        "routing": {
            "model":
                None,

            "workflow":
                None,

            "prompt_profile":
                None,
        },
    }

    return brief



def main():
    parser = argparse.ArgumentParser(
        description=(
            "Asset Forge image brief builder"
        )
    )

    parser.add_argument(
        "--prompt",
        required=True,
    )

    args = parser.parse_args()

    brief = build_image_brief(
        args.prompt
    )

    print(
        json.dumps(
            brief,
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
