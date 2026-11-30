from __future__ import annotations

import json
from pathlib import Path

from model_router import route_model


BASE_DIR = Path(__file__).resolve().parent

PROFILE_PATH = (
    BASE_DIR
    / "config"
    / "prompt_profiles.json"
)


def load_profiles():
    return json.loads(
        PROFILE_PATH.read_text(
            encoding="utf-8-sig"
        )
    )


def score_profile(
    profile,
    model_route
):
    match = profile.get(
        "match",
        {}
    )

    request = model_route.get(
        "request",
        {}
    )

    selected_model = model_route.get(
        "selected_model"
    )

    score = 0
    reasons = []

    model_ids = set(
        match.get(
            "model_ids",
            []
        )
    )

    asset_types = set(
        match.get(
            "asset_types",
            []
        )
    )

    themes = set(
        match.get(
            "themes",
            []
        )
    )

    styles = set(
        match.get(
            "styles",
            []
        )
    )

    roles = set(
        match.get(
            "roles",
            []
        )
    )

    if selected_model in model_ids:
        score += 100
        reasons.append(
            f"model match: {selected_model}"
        )

    asset_type = request.get(
        "asset_type"
    )

    if (
        asset_type
        and asset_type in asset_types
    ):
        score += 50
        reasons.append(
            f"asset type match: {asset_type}"
        )

    theme = request.get(
        "theme"
    )

    if (
        theme
        and theme in themes
    ):
        score += 25
        reasons.append(
            f"theme match: {theme}"
        )

    style = request.get(
        "style"
    )

    if (
        style
        and style in styles
    ):
        score += 25
        reasons.append(
            f"style match: {style}"
        )

    role = request.get(
        "role"
    )

    if (
        role
        and role in roles
    ):
        score += 75
        reasons.append(
            f"role match: {role}"
        )

    return score, reasons



def route_prompt_profile(
    model_route
):
    data = load_profiles()

    candidates = []

    for profile in data[
        "profiles"
    ]:
        score, reasons = score_profile(
            profile,
            model_route
        )

        if score > 0:
            candidates.append(
                {
                    "profile": profile,
                    "score": score,
                    "reasons": reasons
                }
            )

    if not candidates:
        raise RuntimeError(
            "Kein passendes Prompt Profile gefunden."
        )

    candidates.sort(
        key=lambda entry: entry[
            "score"
        ],
        reverse=True
    )

    winner = candidates[0]

    return {
        "id": winner[
            "profile"
        ]["id"],
        "score": winner[
            "score"
        ],
        "reasons": winner[
            "reasons"
        ],
        "profile": winner[
            "profile"
        ]
    }




if __name__ == "__main__":

    tests = [
        {
            "name": "Dark Fantasy Inventory",
            "query": {
                "asset_type": "inventory_icon",
                "theme": "dark_fantasy"
            },
            "expected": "inventory_icon_dark_fantasy_v1"
        },

        {
            "name": "General Inventory",
            "query": {
                "asset_type": "inventory_icon"
            },
            "expected": "inventory_icon_v1"
        },

        {
            "name": "Flat UI",
            "query": {
                "asset_type": "ui_icon",
                "style": "flat"
            },
            "expected": "ui_flat_v1"
        },

        {
            "name": "Fantasy Environment",
            "query": {
                "asset_type": "environment",
                "theme": "fantasy"
            },
            "expected": "fantasy_environment_v1"
        },

        {
            "name": "Pixel Inventory",
            "query": {
                "asset_type": "inventory_icon",
                "style": "pixel_art"
            },
            "expected": "pixel_art_v1"
        },

        {
            "name": "Realistic Object",
            "query": {
                "asset_type": "object",
                "style": "realism"
            },
            "expected": "realistic_object_v1"
        },

        {
            "name": "Stylized Illustration",
            "query": {
                "asset_type": "illustration",
                "style": "stylized"
            },
            "expected": "stylized_illustration_v1"
        }
    ]

    passed = 0

    for test in tests:

        model_route = route_model(
            **test["query"],
            mode="plan"
        )

        profile_route = (
            route_prompt_profile(
                model_route
            )
        )

        selected = profile_route[
            "id"
        ]

        ok = (
            selected
            ==
            test["expected"]
        )

        if ok:
            passed += 1

        print("=" * 70)
        print(test["name"])
        print(
            "PASS"
            if ok
            else "FAIL"
        )

        print(
            "Model   :",
            model_route[
                "selected_model"
            ]
        )

        print(
            "Stack   :",
            " -> ".join(
                model_route[
                    "stack"
                ]
            )
        )

        print(
            "Profile :",
            selected
        )

        print(
            "Reason  :",
            "; ".join(
                profile_route[
                    "reasons"
                ]
            )
        )

    print()
    print("=" * 70)
    print(
        f"ERGEBNIS: "
        f"{passed}/{len(tests)} "
        "Theme/Style-Profile-Tests bestanden"
    )
