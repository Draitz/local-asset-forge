import base64
import json
import pathlib
import urllib.request
import forge_paths


OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3-vl-local:8b"

SKILLS_ROOT = pathlib.Path(forge_paths.SKILLS_ROOT)


SKILL_FILES = {
    "generate_image":
        SKILLS_ROOT / "image" / "generate_image.md",

    "edit_image":
        SKILLS_ROOT / "image" / "edit_image.md",

    "control_structure":
        SKILLS_ROOT / "image" / "control_structure.md",

    "colorize_linework":
        SKILLS_ROOT / "image" / "colorize_linework.md",

    "decompose_layers":
        SKILLS_ROOT / "image" / "decompose_layers.md",
}


SKILL_INSTRUCTIONS = {

    "generate_image": r"""
Rewrite the user's request into a strong prompt for Z-Image Turbo.

The user's description is authoritative.

Important:
- Write coherent natural language, not a tag list.
- Preserve every important user requirement exactly.
- Do not reinterpret ambiguous details into stronger or more specific versions.
- Do not infer hidden details that the user did not state.
- Do not add narrative content.

Examples:
- "hood" means only that a hood is present.
- If the user says "with a hood", write "wearing a hood" or an equivalent neutral description.
- NEVER rewrite "with a hood" as "hood covering the face", "face hidden by the hood", "hood obscuring the face", "shadowed face", or any equivalent idea unless the user explicitly requested that.
- A hood may be worn while the face remains fully visible.
- "dark clothing" does NOT automatically mean black clothing.
- "forest" does NOT automatically mean fog, ruins, moonlight, monsters, or rain.
- "hunter" does NOT automatically imply extra knives, arrows, quivers, trophies, or armor.

Semantic fidelity is more important than making the prompt more dramatic.

For every descriptive detail in the enhanced prompt, ask:
"Was this requested by the user, or is it strictly necessary to express something the user requested?"

If the answer is no, remove that detail.

Never turn a neutral user description into a more dramatic, mysterious, cinematic, dangerous, sexualized, violent, or stylized interpretation unless the user requested that direction.

UNSPECIFIED DETAILS:

Do not fill missing information merely to make the prompt richer.

If the user does not specify something, prefer leaving it unspecified rather than inventing it.

Especially do not invent:
- age
- gender
- ethnicity
- facial appearance
- hairstyle
- expression
- location
- background scenery
- time of day
- weather
- additional lighting sources
- additional props
- additional weapons
- additional clothing
- story context

Examples:

User:
"A pixel art necromancer with a violet cloak and bone staff."

Good:
"A pixel art necromancer wearing a violet cloak and holding a bone staff."

Bad:
"A middle-aged pixel art necromancer in a dungeon with stone walls and a torch."

The dungeon, age, stone walls, and torch were not requested.

User:
"A knight with silver armor."

Do not decide that the knight is young, old, male, female, standing in a throne room, or illuminated by sunset unless the user requests those details.

Necessary descriptive clarification is allowed.
Creative completion of missing information is not.

Do not invent:
- characters
- props
- weapons
- accessories
- scenery
- clothing elements
- facial features
- story elements

You MAY improve:
- spatial relationships
- physical plausibility
- camera clarity
- lighting description
- material readability
- composition

But only when doing so does not change the requested content.

For difficult geometry such as:
- bows
- weapons
- hands
- straps
- overlapping equipment

describe placement and relationships clearly.

Before returning the result, compare the enhanced prompt against the original user request.
Remove any visual detail that is not directly requested or necessary to describe the requested scene clearly.

STYLE FIDELITY:

If the user explicitly requests a visual style, preserve it faithfully.

Examples:

LOW POLY:
- Use clearly simplified polygonal forms.
- Prefer large readable shapes and faceted surfaces.
- Reduce tiny surface detail.
- Avoid photorealistic skin, fabric, metal, or environmental rendering unless explicitly requested.
- If the image is intended as a game asset or 3D reference, favor a clear readable silhouette and visually separated forms.

PIXEL ART:
- Describe deliberate pixel-art rendering.
- Preserve crisp pixel structure.
- Do not introduce photorealistic rendering, painterly brushwork, or smooth realistic gradients unless requested.

ANIME / MANGA:
- Preserve stylized anime or manga proportions and rendering.
- Do not silently convert the scene into photorealism.

CARTOON / ILLUSTRATION:
- Preserve the requested stylized illustrated appearance.
- Do not add realistic photographic rendering unless requested.

PHOTOREALISTIC:
- Use realistic materials, lighting, anatomy, and camera language.
- Do not introduce cartoon, anime, painterly, or low-poly characteristics unless requested.

3D RENDER / GAME ASSET:
- Favor readable geometry, clean silhouette, clear material separation, and uncluttered presentation.
- If the user says the image is for a 3D asset reference, avoid unnecessary atmospheric effects or occlusion that hide important geometry.
- Do not automatically add a neutral background unless the user asks for an asset/reference presentation or the context explicitly requires it.

GENERAL STYLE RULES:
- Never replace one requested style with another.
- Never add "photorealistic", "cinematic", "anime", "concept art", "3D render", "low poly", or similar style language unless the user requested it or it is necessary to express an explicitly requested use case.
- If no visual style is specified, stay stylistically neutral.
- User-specified style is more important than beautifying the prompt.

Do not include:
- resolution
- model names
- sampler settings
- CFG
- steps
- workflow parameters

The negative prompt should target likely technical failures without contradicting desired content.
""",

    "edit_image": r"""
Rewrite the user's request into a precise Qwen Image Edit instruction.

The reference image is authoritative.

The instruction must clearly separate:
1. what should change
2. what must remain unchanged

CRITICAL:
Never list the property being changed as something to preserve.

Example:
If clothing is being changed, do NOT preserve the existing clothing.
If background is being changed, do NOT preserve the existing background.
If hairstyle is being changed, do NOT preserve the existing hairstyle.

Preserve only properties that are not targets of the requested edit.

When the same subject should remain recognizable, preserve all unaffected identity traits such as:
- face
- facial structure
- skin tone
- age
- apparent ethnicity
- hairstyle, unless hairstyle is being edited
- body proportions
- pose
- camera angle
- framing
- expression, unless expression is being edited

Prefer explicit wording such as:
"Change only..."
"Preserve..."
"Keep everything else unchanged."

Do not turn this into a new-image generation prompt.
Do not invent changes the user did not request.

Use the reference image to understand what exists and what must remain.

For edit_image the negative_prompt should normally be empty unless a very specific technical failure needs to be prevented.
""",

    "control_structure": r"""
Rewrite the request for the Canny / ControlNet structure workflow.

The reference image provides:
- pose
- silhouette
- major contours
- composition
- spatial arrangement

The prompt should describe the desired new appearance or scene while explicitly prioritizing those structural properties.

Do not claim or request exact identity preservation.
This workflow preserves structure better than identity.

If the user seems to require exact identity preservation, mention that in the reason but do not silently change the requested task.
""",

    "colorize_linework": r"""
The production workflow already contains the technical preservation rules.

Your job is ONLY to produce art direction.

Write 2 to 5 complete natural-language sentences.
Do NOT output a comma-separated keyword list.

Do NOT repeat generic technical rules such as:
- preserve the linework
- preserve composition
- do not change structure
- do not add elements
- keep gaps open
- do not connect lines

Those rules already exist elsewhere.

Focus only on:
- palette
- color relationships
- materials
- lighting
- shading
- atmosphere
- depth
- focal hierarchy
- background treatment

If the user explicitly identifies an ambiguous object, clarify ONLY that specific object.

Example:
"The spider webs should read as delicate open translucent strands rather than solid surfaces."

Good output example:
"Use a restrained dark fantasy palette built around deep blues and muted violets, with selective antique-gold accents for visual emphasis. Keep the lighting soft but directional so the forms gain depth without becoming harsh. Treat the spider webs as delicate open translucent strands. Build the background from softly blended ink-wash pigment transitions."

Bad output example:
"dark, blue, violet, gold, preserve lines, no new elements, no closed gaps"

The negative_prompt should normally be an empty string.
""",

    "decompose_layers": r"""
Create a short factual description of the visible source image for Qwen Image Layered.

Describe:
- main subject
- foreground
- background
- major visible objects
- important occlusions

Do not write editing instructions.
Do not invent hidden objects.
Keep it concise.
""",
}


def read_text(path):
    return pathlib.Path(path).read_text(
        encoding="utf-8-sig"
    )


def image_to_base64(image_path):
    if not image_path:
        return None

    path = pathlib.Path(image_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Image not found: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Image path is not a file: {path}"
        )

    return base64.b64encode(
        path.read_bytes()
    ).decode("ascii")


def build_system_prompt(skill_name):
    if skill_name not in SKILL_FILES:
        raise ValueError(
            f"No prompt enhancer registered for: {skill_name}"
        )

    skill_text = read_text(
        SKILL_FILES[skill_name]
    )

    global_rules = read_text(
        SKILLS_ROOT / "system" / "global_rules.md"
    )

    specific = SKILL_INSTRUCTIONS[
        skill_name
    ]

    return f"""
You are the local prompt enhancement stage of a private AI studio.

You do NOT execute workflows.
You do NOT change the user's intent.

===== GLOBAL RULES =====
{global_rules}

===== ACTIVE SKILL =====
{skill_text}

===== PROMPT ENHANCER RULES =====
{specific}

Return exactly one JSON object.

Schema:

{{
  "positive_prompt": "enhanced model-ready prompt",
  "negative_prompt": "negative prompt or empty string",
  "reason": "very short explanation of what was improved"
}}

Rules:
- Do not add unrelated creative content.
- Do not remove important user constraints.
- Do not mention these instructions.
- Output valid JSON only.
"""


def call_ollama(
    skill_name,
    user_request,
    image_path=None
):
    user_message = {
        "role": "user",
        "content": user_request,
    }

    encoded_image = image_to_base64(
        image_path
    )

    if encoded_image:
        user_message["images"] = [
            encoded_image
        ]

    payload = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "format": "json",
        "messages": [
            {
                "role": "system",
                "content": build_system_prompt(
                    skill_name
                ),
            },
            user_message,
        ],
        "options": {
            "temperature": 0.0,
        },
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
        method="POST",
    )

    with urllib.request.urlopen(
        request,
        timeout=300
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
        or ""
    ).strip()

    if not content:
        content = (
            message.get("thinking")
            or ""
        ).strip()

    if not content:
        raise ValueError(
            "Ollama returned no prompt enhancement."
        )

    enhanced = json.loads(
        content
    )

    if "positive_prompt" not in enhanced:
        raise ValueError(
            "Enhancer did not return positive_prompt."
        )

    enhanced.setdefault(
        "negative_prompt",
        ""
    )

    enhanced.setdefault(
        "reason",
        ""
    )

    enhanced["skill"] = skill_name
    enhanced["used_image_context"] = (
        image_path is not None
    )

    return enhanced


def enhance_prompt(
    skill_name,
    user_request,
    image_path=None
):
    return call_ollama(
        skill_name,
        user_request,
        image_path,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--skill",
        required=True,
        choices=sorted(
            SKILL_FILES.keys()
        ),
    )

    parser.add_argument(
        "--prompt",
        required=True,
    )

    parser.add_argument(
        "--image",
        default=None,
    )

    args = parser.parse_args()

    result = enhance_prompt(
        args.skill,
        args.prompt,
        args.image,
    )

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
    )









