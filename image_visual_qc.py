from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from prompt_enhancer import (
    MODEL,
    OLLAMA_URL,
    image_to_base64,
)
import base64
import io
from PIL import Image


ROOT = Path(__file__).resolve().parent

PROFILE_PATH = (
    ROOT
    / "config"
    / "visual_qc_profiles.json"
)


CRITERIA = [
    "subject_correctness",
    "requested_properties",
    "silhouette_readability",
    "composition",
    "artifact_quality",
    "background_cleanliness",
    "style_match",
]


PRODUCTION_CRITERIA = [
    "professional_finish",
    "shape_quality",
    "material_quality",
    "detail_control",
    "edge_quality",
    "visual_polish",
    "small_size_readability",
    "commercial_readiness",
]



ALLOWED_HARD_FLAGS = {
    "subject_mismatch",
    "major_artifact",
    "multiple_unrequested_subjects",
    "severe_crop",
    "severe_anatomy_error",
    "obvious_texture_seam",
}


def load_profiles():
    return json.loads(
        PROFILE_PATH.read_text(
            encoding="utf-8-sig"
        )
    )


def load_profile(asset_type):
    profiles = load_profiles().get(
        "profiles",
        {}
    )

    if asset_type not in profiles:
        raise ValueError(
            "Kein Visual-QC-Profil f?r "
            f"asset_type={asset_type!r}"
        )

    return profiles[asset_type]


def clamp_score(value):
    try:
        value = float(value)
    except (
        TypeError,
        ValueError
    ):
        return 0.0

    return max(
        0.0,
        min(
            100.0,
            value
        )
    )


def build_system_prompt(
    asset_type,
    profile
):
    return f"""
You are a strict visual-quality reviewer for commercial 2D game assets.

You are NOT a creative assistant.
You do NOT redesign or improve the asset.

Evaluate only what is actually visible.

ACTIVE ASSET TYPE:
{asset_type}

The image is being evaluated for possible inclusion in a PAID
Asset Forge asset pack.

Perform TWO separate evaluations:

1. CORRECTNESS
2. PRODUCTION QUALITY

A correct asset is NOT automatically commercially polished.

============================================================
CORRECTNESS
============================================================

Score 0-100:

subject_correctness
requested_properties
silhouette_readability
composition
artifact_quality
background_cleanliness
style_match

Judge requested properties only from the actual user request.
Do not demand decorations or details that were never requested.

============================================================
PRODUCTION QUALITY
============================================================

Score 0-100:

professional_finish:
Does it look like a deliberate final asset rather than a draft,
placeholder or first-pass generation?

shape_quality:
Are forms intentional, balanced and well resolved?

material_quality:
Do surfaces/materials have convincing intentional treatment
for the requested visual style?

detail_control:
Are details deliberate and appropriately distributed?

edge_quality:
Are contours, outlines and transitions clean and controlled?

visual_polish:
Does the image look like it received a proper final art pass?

small_size_readability:
Would an icon/UI asset remain clear at reduced size?
Use 100 when genuinely irrelevant.

commercial_readiness:
Would the CURRENT image plausibly belong in a paid,
professionally curated asset pack?

============================================================
FINISH LEVEL
============================================================

You MUST classify the visible production finish as exactly ONE:

placeholder
rough
usable
polished
exceptional

Definitions:

placeholder:
Clearly a test asset, primitive placeholder, construction sketch,
basic mockup, or intentionally unfinished stand-in.

rough:
Correct idea is visible, but proportions, shapes, materials,
details or finish still visibly need substantial refinement.

usable:
Competent and usable, but still noticeably below the level expected
for a polished paid asset pack.

polished:
Professional, coherent and finished enough to plausibly ship in
a paid curated asset pack.

exceptional:
Extremely refined final artwork with essentially no meaningful
visible quality weakness for its intended style.

IMPORTANT:

- "exceptional" must be RARE.
- Do not use "polished" merely because the image is clean.
- Clean background + correct subject does NOT equal professional finish.
- Primitive geometric construction should normally be placeholder or rough.
- Generic/default-looking shapes should not receive polished merely because
  they contain no obvious rendering errors.
- Simple or flat artwork CAN be polished, but only when simplicity clearly
  looks deliberate: excellent proportions, spacing, hierarchy, contour
  treatment and visual balance.
- Do not reward complexity for its own sake.

============================================================
HARD FAIL FLAGS
============================================================

Only use clearly visible serious failures:

subject_mismatch
major_artifact
multiple_unrequested_subjects
severe_crop
severe_anatomy_error
obvious_texture_seam

Do not invent other flag names.

Return exactly one JSON object:

{{
  "scores": {{
    "subject_correctness": 0,
    "requested_properties": 0,
    "silhouette_readability": 0,
    "composition": 0,
    "artifact_quality": 0,
    "background_cleanliness": 0,
    "style_match": 0
  }},

  "production_scores": {{
    "professional_finish": 0,
    "shape_quality": 0,
    "material_quality": 0,
    "detail_control": 0,
    "edge_quality": 0,
    "visual_polish": 0,
    "small_size_readability": 0,
    "commercial_readiness": 0
  }},

  "finish_level":
    "placeholder | rough | usable | polished | exceptional",

  "hard_fail_flags": [],

  "issues": [
    "short visible issue"
  ],

  "strengths": [
    "short visible strength"
  ],

  "confidence": 0.0,

  "summary":
    "brief factual distinction between correctness and production finish"
}}
"""




def encode_qc_image(
    image_path,
    asset_type
):
    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(
            f"QC image not found: {path}"
        )

    # Small isolated assets do not need huge vision input.
    if asset_type in {
        "inventory_icon",
        "ui_icon",
        "object",
    }:
        max_dimension = 384
    else:
        max_dimension = 512

    with Image.open(path) as image:

        image.load()

        bands = image.getbands()

        target_mode = (
            "RGBA"
            if "A" in bands
            else "RGB"
        )

        image = image.convert(
            target_mode
        )

        image.thumbnail(
            (
                max_dimension,
                max_dimension
            ),
            Image.Resampling.LANCZOS
        )

        buffer = io.BytesIO()

        image.save(
            buffer,
            format="PNG",
            optimize=True
        )

        return base64.b64encode(
            buffer.getvalue()
        ).decode("ascii")

def call_visual_reviewer(
    image_path,
    context
):
    classification = (
        context.get("classification")
        or {}
    )

    asset_type = classification.get(
        "asset_type"
    )

    if not asset_type:
        raise ValueError(
            "asset_type missing from context."
        )

    profile = load_profile(
        asset_type
    )

    encoded = encode_qc_image(
        image_path,
        asset_type
    )

    user_request = (
        context.get("user_request")
        or ""
    ).strip()

    prompt_profile = (
        context.get("prompt_profile")
        or {}
    )

    user_content = {
        "original_user_request":
            user_request,

        "classification":
            classification,

        "production_rules": {
            "composition_rules":
                prompt_profile.get(
                    "composition_rules",
                    []
                ),

            "quality_rules":
                prompt_profile.get(
                    "quality_rules",
                    []
                ),

            "avoid_unless_requested":
                prompt_profile.get(
                    "avoid_unless_requested",
                    []
                )
        }
    }

    return call_vision_json([
        {"role": "system", "content": build_system_prompt(asset_type, profile)},
        {"role": "user", "content": json.dumps(user_content, ensure_ascii=False), "images": [encoded]},
    ])


def call_vision_json(messages, *, model=MODEL, transport=None):
    """Shared local Ollama vision transport; injectable without loading a model."""
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "format": "json",

        "messages": messages,

        "options": {
            "temperature": 0.0
        }
    }

    data = json.dumps(
        payload
    ).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={
            "Content-Type":
                "application/json"
        },
        method="POST"
    )

    with (transport or urllib.request.urlopen)(
        request,
        timeout=180
    ) as response:
        result = json.loads(
            response.read().decode(
                "utf-8"
            )
        )

    message = result.get(
        "message",
        {}
    )

    content = (
        message.get("content")
        or message.get("thinking")
        or ""
    ).strip()

    if not content:
        raise RuntimeError(
            "Visual reviewer returned no content."
        )

    return json.loads(
        content
    )



def calculate_score(
    raw_result,
    profile
):
    raw_scores = (
        raw_result.get("scores")
        or {}
    )

    weights = profile.get(
        "weights",
        {}
    )

    normalized = {}

    total_weight = 0.0
    weighted_sum = 0.0

    for criterion in CRITERIA:

        score = clamp_score(
            raw_scores.get(
                criterion,
                0
            )
        )

        weight = float(
            weights.get(
                criterion,
                0
            )
        )

        normalized[
            criterion
        ] = score

        weighted_sum += (
            score * weight
        )

        total_weight += weight

    if total_weight <= 0:
        raise RuntimeError(
            "Visual QC profile has no valid weights."
        )

    final_score = (
        weighted_sum
        / total_weight
    )

    return (
        round(
            final_score,
            2
        ),
        normalized
    )


def calculate_production_score(
    raw_result,
    profile
):
    raw_scores = (
        raw_result.get(
            "production_scores"
        )
        or {}
    )

    weights = profile.get(
        "production_weights",
        {}
    )

    normalized = {}

    total_weight = 0.0
    weighted_sum = 0.0

    for criterion in PRODUCTION_CRITERIA:

        score = clamp_score(
            raw_scores.get(
                criterion,
                0
            )
        )

        weight = float(
            weights.get(
                criterion,
                0
            )
        )

        normalized[
            criterion
        ] = score

        weighted_sum += (
            score * weight
        )

        total_weight += weight

    if total_weight <= 0:
        raise RuntimeError(
            "Visual QC profile has no "
            "production-quality weights."
        )

    final_score = (
        weighted_sum
        / total_weight
    )

    return (
        round(
            final_score,
            2
        ),
        normalized
    )

def normalize_hard_flags(
    raw_result
):
    flags = raw_result.get(
        "hard_fail_flags",
        []
    )

    if not isinstance(
        flags,
        list
    ):
        flags = []

    return [
        flag
        for flag in flags
        if flag in ALLOWED_HARD_FLAGS
    ]


def determine_status(
    correctness_score,
    production_score,
    hard_flags,
    profile
):
    configured_hard_flags = set(
        profile.get(
            "hard_fail_flags",
            []
        )
    )

    triggered = [
        flag
        for flag in hard_flags
        if flag in configured_hard_flags
    ]

    if triggered:
        return "REJECT", triggered

    correctness_pass = float(
        profile.get(
            "pass_score",
            80
        )
    )

    correctness_review = float(
        profile.get(
            "review_score",
            60
        )
    )

    production_pass = float(
        profile.get(
            "production_pass_score",
            80
        )
    )

    production_review = float(
        profile.get(
            "production_review_score",
            60
        )
    )

    # Fundamentally incorrect or visibly too weak.
    if (
        correctness_score
        < correctness_review
        or
        production_score
        < production_review
    ):
        return "REJECT", []

    # Both correctness and finish must clear the full gate.
    if (
        correctness_score
        >= correctness_pass
        and
        production_score
        >= production_pass
    ):
        return "QC_PASS", []

    return "REVIEW", []



def normalize_finish_level(
    value
):
    allowed = {
        "placeholder",
        "rough",
        "usable",
        "polished",
        "exceptional",
    }

    if not isinstance(
        value,
        str
    ):
        return "placeholder"

    value = (
        value
        .strip()
        .casefold()
    )

    if value not in allowed:
        return "placeholder"

    return value


def apply_finish_cap(
    production_score,
    finish_level
):
    caps = {
        "placeholder": 45.0,
        "rough": 64.0,
        "usable": 79.0,
        "polished": 94.0,
        "exceptional": 100.0,
    }

    cap = caps[
        finish_level
    ]

    return (
        min(
            production_score,
            cap
        ),
        cap
    )

def visual_qc(
    image_path,
    context
):
    classification = (
        context.get("classification")
        or {}
    )

    asset_type = classification.get(
        "asset_type"
    )

    profile = load_profile(
        asset_type
    )

    raw = call_visual_reviewer(
        image_path,
        context
    )

    correctness_score, scores = (
        calculate_score(
            raw,
            profile
        )
    )

    (
        raw_production_score,
        production_scores
    ) = calculate_production_score(
        raw,
        profile
    )

    finish_level = (
        normalize_finish_level(
            raw.get(
                "finish_level"
            )
        )
    )

    (
        production_score,
        finish_cap
    ) = apply_finish_cap(
        raw_production_score,
        finish_level
    )

    production_score = round(
        production_score,
        2
    )

    hard_flags = (
        normalize_hard_flags(
            raw
        )
    )

    status, triggered = (
        determine_status(
            correctness_score,
            production_score,
            hard_flags,
            profile
        )
    )

    overall_score = round(
        (
            correctness_score
            * 0.55
        )
        +
        (
            production_score
            * 0.45
        ),
        2
    )

    raw_confidence = (
        raw.get(
            "confidence",
            0
        )
        or 0
    )

    confidence = clamp_score(
        (
            raw_confidence * 100
            if raw_confidence <= 1
            else raw_confidence
        )
    )

    return {
        "version": "1.2",

        "stage":
            "visual_qc",

        "status":
            status,

        "score":
            overall_score,

        "correctness_score":
            correctness_score,

        "production_score":
            production_score,

        "uncapped_production_score":
            raw_production_score,

        "finish_level":
            finish_level,

        "finish_cap":
            finish_cap,

        "confidence":
            confidence,

        "asset_type":
            asset_type,

        "scores":
            scores,

        "production_scores":
            production_scores,

        "hard_fail_flags":
            hard_flags,

        "triggered_hard_fails":
            triggered,

        "issues":
            raw.get(
                "issues",
                []
            ),

        "strengths":
            raw.get(
                "strengths",
                []
            ),

        "summary":
            (
                raw.get(
                    "summary"
                )
                or ""
            ).strip()
    }


