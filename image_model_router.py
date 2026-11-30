import argparse
import json
import pathlib

from image_brief_builder import build_image_brief
from model_router import route_model
import forge_paths


MODEL_ROOT = pathlib.Path(
    forge_paths.SPECIALIZATION_ROOT / "image" / "models"
)

PROFILE_DIR = MODEL_ROOT / "profiles"
ROUTING_FILE = MODEL_ROOT / "routing" / "routing_rules.json"


def read_json(path):
    return json.loads(
        pathlib.Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def load_profiles():
    profiles = []

    for path in PROFILE_DIR.glob("*.json"):
        profiles.append(read_json(path))

    profiles.sort(
        key=lambda x: x.get("priority", 999)
    )

    return profiles


def supports_value(supported_values, value):
    if value is None:
        return True
    return value in supported_values


def score_profile(profile, task, theme, style):
    if not profile.get("enabled", True):
        return -1

    supports = profile.get("supports", {})

    tasks = supports.get("tasks", [])
    themes = supports.get("themes", [])
    styles = supports.get("styles", [])

    if task not in tasks:
        return -1

    score = 0

    if task in tasks:
        score += 100

    if theme is not None and theme in themes:
        score += 30

    if style is not None and style in styles:
        score += 30

    if theme is None:
        score += 5

    if style is None:
        score += 5

    score += max(
        0,
        10 - profile.get("priority", 999)
    )

    return score


def choose_model(brief):
    routing = read_json(ROUTING_FILE)
    default_model_id = routing.get(
        "default_model"
    )

    task = brief["classification"]["task"]
    theme = brief["classification"]["theme"]
    style = brief["classification"]["style"]

    profiles = load_profiles()

    best_profile = None
    best_score = -1

    for profile in profiles:
        score = score_profile(
            profile,
            task,
            theme,
            style
        )

        if score > best_score:
            best_score = score
            best_profile = profile

    if best_profile is None:
        for profile in profiles:
            if profile.get("id") == default_model_id:
                best_profile = profile
                break

    return best_profile


def build_routed_brief(user_request):
    brief = build_image_brief(
        user_request
    )

    classification = brief.get(
        "classification",
        {}
    )

    model_route = route_model(
        asset_type=classification.get(
            "asset_type"
        ),
        theme=classification.get(
            "theme"
        ),
        style=classification.get(
            "style"
        ),
        mode="plan"
    )

    brief["model_route"] = (
        model_route
    )

    brief["routing"] = {
        "model":
            model_route.get(
                "selected_model"
            ),

        "model_stack":
            model_route.get(
                "stack",
                []
            ),

        "model_score":
            model_route.get(
                "score"
            ),

        "model_reasons":
            model_route.get(
                "reasons",
                []
            ),

        "routing_mode":
            model_route.get(
                "mode"
            ),

        # Filled by image_prompt_context.py
        "prompt_profile":
            None,

        # Kept for downstream compatibility.
        # These will be populated when the real
        # generation executors/workflows are wired.
        "workflow":
            None,

        "executor":
            None,

        "runtime":
            None,

        "license_status":
            None,

        "commercial_use_allowed":
            None,
    }

    return brief



def main():
    parser = argparse.ArgumentParser(
        description="Asset Forge image model router"
    )

    parser.add_argument(
        "--prompt",
        required=True
    )

    args = parser.parse_args()

    result = build_routed_brief(
        args.prompt
    )

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
