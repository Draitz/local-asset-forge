from __future__ import annotations

import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
REGISTRY_PATH = BASE_DIR / "config" / "model_registry.json"


def load_registry():
    if not REGISTRY_PATH.exists():
        raise FileNotFoundError(
            f"Model Registry nicht gefunden: {REGISTRY_PATH}"
        )

    data = json.loads(
        REGISTRY_PATH.read_text(encoding="utf-8")
    )

    models = data.get("models", [])

    if not models:
        raise RuntimeError(
            "Model Registry enthält keine Modelle."
        )

    return data


def model_index(registry):
    return {
        model["id"]: model
        for model in registry["models"]
    }


def is_eligible(model, mode):
    """
    mode:
      plan        -> auch geplante / ungetestete Modelle erlaubt
      runtime     -> Modell muss installiert sein
      production  -> installiert + Lizenz geprüft + Qualität freigegeben
    """

    if mode == "plan":
        return True

    if mode == "runtime":
        return (
            model.get("availability") == "installed"
        )

    if mode == "production":
        return (
            model.get("availability") == "installed"
            and
            model.get("commercial_status") == "reviewed"
            and
            model.get("quality_status") == "production_approved"
        )

    raise ValueError(
        f"Unbekannter Routing-Modus: {mode}"
    )


def score_model(
    model,
    *,
    role=None,
    asset_type=None,
    theme=None,
    style=None
):
    score = 0
    reasons = []

    roles = set(
        model.get("roles", [])
    )

    asset_types = set(
        model.get("asset_types", [])
    )

    themes = set(
        model.get("themes", [])
    )

    styles = set(
        model.get("styles", [])
    )

    # --------------------------------------------------------
    # ROLE
    # --------------------------------------------------------

    if role:
        if role in roles:
            score += 100
            reasons.append(
                f"exact role match: {role}"
            )
        else:
            score -= 20

    # --------------------------------------------------------
    # ASSET TYPE
    # --------------------------------------------------------

    if asset_type:
        if asset_type in asset_types:
            score += 60
            reasons.append(
                f"exact asset type: {asset_type}"
            )

        elif "general_image" in asset_types:
            score += 5
            reasons.append(
                "general-image fallback"
            )

        else:
            score -= 15

    # --------------------------------------------------------
    # THEME
    # --------------------------------------------------------

    if theme:
        if theme in themes:
            score += 30
            reasons.append(
                f"exact theme: {theme}"
            )

    # --------------------------------------------------------
    # STYLE
    # --------------------------------------------------------

    if style:
        if style in styles:
            score += 30
            reasons.append(
                f"exact style: {style}"
            )

        elif "general" in styles:
            score += 5
            reasons.append(
                "general-style fallback"
            )

        elif "neutral" in styles:
            score += 2

    # --------------------------------------------------------
    # SPECIALIST BONUS
    # --------------------------------------------------------

    if model.get("kind") == "lora":
        score += 15
        reasons.append(
            "specialist LoRA bonus"
        )

    if model.get("roles") == [
        "technical_backbone"
    ]:
        score -= 10

    return score, reasons



def resolve_dependencies(
    model,
    index,
    resolved=None,
    visiting=None
):
    if resolved is None:
        resolved = []

    if visiting is None:
        visiting = set()

    model_id = model["id"]

    if model_id in visiting:
        raise RuntimeError(
            f"Zirkuläre Model-Abhängigkeit erkannt: {model_id}"
        )

    visiting.add(model_id)

    for dependency_id in model.get(
        "requires",
        []
    ):
        if dependency_id not in index:
            raise RuntimeError(
                f"{model_id} benötigt unbekanntes Modell "
                f"{dependency_id}"
            )

        dependency = index[
            dependency_id
        ]

        resolve_dependencies(
            dependency,
            index,
            resolved,
            visiting
        )

    visiting.remove(model_id)

    if model_id not in [
        entry["id"]
        for entry in resolved
    ]:
        resolved.append(model)

    return resolved


def validate_stack(
    stack,
    mode
):
    if mode == "plan":
        return

    invalid = [
        model["id"]
        for model in stack
        if not is_eligible(
            model,
            mode
        )
    ]

    if invalid:
        raise RuntimeError(
            "Model-Stack ist für "
            f"{mode!r} nicht freigegeben: "
            + ", ".join(invalid)
        )


def matches_routing_requirements(
    model,
    *,
    role=None,
    asset_type=None,
    theme=None,
    style=None
):
    """
    Hard routing constraints.

    A specialist may only participate when all explicitly
    configured routing requirements are satisfied.

    Missing user information does NOT satisfy a requirement.
    """

    requirements = model.get(
        "routing_requirements",
        {}
    )

    if not requirements:
        return True, []

    request = {
        "role": role,
        "asset_type": asset_type,
        "theme": theme,
        "style": style
    }

    reasons = []

    for field, allowed_values in requirements.items():

        requested_value = request.get(
            field
        )

        if requested_value is None:
            return (
                False,
                [
                    f"requires explicit {field}: "
                    + ", ".join(
                        allowed_values
                    )
                ]
            )

        if requested_value not in allowed_values:
            return (
                False,
                [
                    f"{field} {requested_value!r} "
                    f"does not satisfy specialist requirement"
                ]
            )

        reasons.append(
            f"routing requirement satisfied: "
            f"{field}={requested_value}"
        )

    return True, reasons

def route_model(
    *,
    role=None,
    asset_type=None,
    theme=None,
    style=None,
    mode="plan"
):
    registry = load_registry()

    index = model_index(
        registry
    )

    candidates = []

    rejected = []

    for model in registry["models"]:

        if not is_eligible(
            model,
            mode
        ):
            continue

        allowed, guard_reasons = (
            matches_routing_requirements(
                model,
                role=role,
                asset_type=asset_type,
                theme=theme,
                style=style
            )
        )

        if not allowed:
            rejected.append(
                {
                    "id": model["id"],
                    "reasons": guard_reasons
                }
            )
            continue

        score, reasons = score_model(
            model,
            role=role,
            asset_type=asset_type,
            theme=theme,
            style=style
        )

        reasons.extend(
            guard_reasons
        )

        candidates.append(
            {
                "model": model,
                "score": score,
                "reasons": reasons
            }
        )

    candidates.sort(
        key=lambda entry: (
            entry["score"],
            entry["model"].get(
                "kind"
            ) == "lora"
        ),
        reverse=True
    )

    if not candidates:
        raise RuntimeError(
            "Keine verf?gbaren Modelle gefunden."
        )

    winner = candidates[0]

    if winner["score"] <= 0:
        raise RuntimeError(
            "Kein sinnvoller Model-Kandidat "
            "f?r diese Anfrage gefunden."
        )

    stack = resolve_dependencies(
        winner["model"],
        index
    )

    validate_stack(
        stack,
        mode
    )

    return {
        "mode": mode,

        "request": {
            "role": role,
            "asset_type": asset_type,
            "theme": theme,
            "style": style
        },

        "selected_model": winner[
            "model"
        ]["id"],

        "score": winner["score"],

        "reasons": winner[
            "reasons"
        ],

        "stack": [
            model["id"]
            for model in stack
        ],

        "top_candidates": [
            {
                "id": entry[
                    "model"
                ]["id"],
                "score": entry[
                    "score"
                ]
            }
            for entry in candidates[:5]
        ],

        "rejected_specialists": rejected
    }








if __name__ == "__main__":

    tests = [

        {
            "name": "Dark Fantasy Inventory",
            "query": {
                "asset_type": "inventory_icon",
                "theme": "dark_fantasy"
            },
            "expected": "muapi_diablo_game_icon"
        },

        {
            "name": "General Inventory",
            "query": {
                "asset_type": "inventory_icon"
            },
            "expected": "muapi_game_icon"
        },

        {
            "name": "Flat UI",
            "query": {
                "asset_type": "ui_icon",
                "style": "flat"
            },
            "expected": "muapi_minimalist_flat_icons"
        },

        {
            "name": "Fantasy Environment",
            "query": {
                "asset_type": "environment",
                "theme": "fantasy"
            },
            "expected": "dreamshaper_xl_lightning"
        },

        {
            "name": "Pixel Inventory",
            "query": {
                "asset_type": "inventory_icon",
                "style": "pixel_art"
            },
            "expected": "limbicnation_pixel_art"
        },

        {
            "name": "Realistic Object",
            "query": {
                "asset_type": "object",
                "style": "realism"
            },
            "expected": "realvisxl_v5_fp16"
        },

        {
            "name": "Stylized Illustration",
            "query": {
                "asset_type": "illustration",
                "style": "stylized"
            },
            "expected": "illustrious_xl_v2_stable"
        },

        {
            "name": "Generic Object",
            "query": {
                "asset_type": "object"
            },
            "expected": "z_image_turbo"
        }
    ]

    passed = 0

    for test in tests:

        result = route_model(
            **test["query"],
            mode="plan"
        )

        ok = (
            result["selected_model"]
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
            "Selected:",
            result["selected_model"]
        )

        print(
            "Stack   :",
            " -> ".join(
                result["stack"]
            )
        )

        print(
            "Score   :",
            result["score"]
        )

        print(
            "Reason  :",
            "; ".join(
                result["reasons"]
            )
        )

    print()
    print("=" * 70)

    print(
        f"ERGEBNIS: "
        f"{passed}/{len(tests)} "
        "Specialist-Guard-Tests bestanden"
    )
