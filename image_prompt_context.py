import argparse
import json
import pathlib

from image_model_router import build_routed_brief
from prompt_profile_router import route_prompt_profile
import forge_paths


PROFILE_ROOT = pathlib.Path(
    forge_paths.SPECIALIZATION_ROOT / "image" / "prompt_profiles"
)


def read_json(path):
    return json.loads(
        pathlib.Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def load_prompt_profile(profile_id):
    if not profile_id:
        return None

    path = PROFILE_ROOT / f"{profile_id}.json"

    if not path.exists():
        raise FileNotFoundError(
            f"Prompt profile not found: {path}"
        )

    return read_json(path)


def build_prompt_context(user_request):
    brief = build_routed_brief(
        user_request
    )

    model_route = brief.get(
        "model_route"
    )

    if not model_route:
        raise RuntimeError(
            "Model route missing from image brief."
        )

    profile_route = (
        route_prompt_profile(
            model_route
        )
    )

    profile = dict(
        profile_route.get(
            "profile",
            {}
        )
    )

    # Matching metadata belongs to routing,
    # not to prompt composition.
    profile.pop(
        "match",
        None
    )

    brief["routing"][
        "prompt_profile"
    ] = profile_route.get(
        "id"
    )

    brief["prompt_profile_route"] = {
        "id":
            profile_route.get(
                "id"
            ),

        "score":
            profile_route.get(
                "score"
            ),

        "reasons":
            profile_route.get(
                "reasons",
                []
            ),
    }

    brief["prompt_profile"] = (
        profile
    )

    return brief



def main():
    parser = argparse.ArgumentParser(
        description="Asset Forge image prompt context builder"
    )

    parser.add_argument(
        "--prompt",
        required=True
    )

    parser.add_argument(
        "--output-json",
        default=None
    )

    args = parser.parse_args()

    result = build_prompt_context(
        args.prompt
    )

    text = json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    )

    if args.output_json:
        pathlib.Path(
            args.output_json
        ).write_text(
            text,
            encoding="utf-8"
        )

    print(text)


if __name__ == "__main__":
    main()
