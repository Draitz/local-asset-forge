import argparse
import json
import pathlib
import urllib.request
import forge_paths


OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3-vl-local:8b"

PRESET_ROOT = pathlib.Path(
    forge_paths.SPECIALIZATION_ROOT / "image" / "presets"
)

REGISTRY_PATH = PRESET_ROOT / "registry.json"


def read_json(path):
    return json.loads(
        pathlib.Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def load_presets(category):
    folder = PRESET_ROOT / category

    presets = {}

    for file in folder.glob("*.json"):
        data = read_json(file)

        presets[data["id"]] = {
            "name": data.get("name"),
            "description": data.get("description"),
        }

    return presets


def build_system_prompt():
    registry = read_json(
        REGISTRY_PATH
    )

    tasks = load_presets(
        "tasks"
    )

    asset_types = load_presets(
        "asset_types"
    )

    themes = load_presets(
        "themes"
    )

    styles = load_presets(
        "styles"
    )

    return f"""
You are a classification stage for a local image-generation pipeline.

Your ONLY job is to classify the user's request into:

1. task
2. asset_type
3. theme
4. style

You do NOT generate prompts.
You do NOT execute workflows.
You do NOT creatively complete missing information.

===== ALLOWED TASKS =====
{json.dumps(tasks, indent=2, ensure_ascii=False)}

===== ALLOWED ASSET TYPES =====
{json.dumps(asset_types, indent=2, ensure_ascii=False)}

===== ALLOWED THEMES =====
{json.dumps(themes, indent=2, ensure_ascii=False)}

===== ALLOWED STYLES =====
{json.dumps(styles, indent=2, ensure_ascii=False)}

IMPORTANT RULES:

TASK describes WHAT the main depicted content is.

- environment = scenes, locations, landscapes, rooms, world spaces
- character = people, creatures, monsters, character concepts
- object_item = isolated objects, props, weapons, tools, items
- If none clearly apply, task may be null.

ASSET_TYPE describes WHAT KIND OF PRODUCT OR IMAGE ASSET is requested.

- environment = scene, location, background or world-space asset
- character = character-focused asset
- object = isolated object, prop or item
- inventory_icon = inventory, item, loot, equipment, consumable or crafting icon
- ui_icon = interface icon, HUD symbol, button icon or modular UI element
- illustration = illustration, key art, poster, story art or finished illustrative artwork
- texture = texture, surface, material, seamless or tileable material image

CRITICAL ASSET-TYPE RULES:

- "object_item" task does NOT automatically mean inventory_icon.
- Use inventory_icon only when inventory, item icon, game icon, loot icon, slot icon or equivalent use is explicit.
- Use ui_icon for interface-oriented symbols and UI elements.
- An ordinary isolated sword, potion, tool or prop is asset_type = object.
- A scene or landscape is normally asset_type = environment.
- A character-focused request is normally asset_type = character unless the user explicitly asks for an illustration or another product form.
- Use illustration when the requested PRODUCT is an illustration, key art, poster or similar finished artwork.
- Use texture when the requested PRODUCT is a texture, surface or material.
- Do not infer a special product type merely because it would be useful.

THEME:

- fantasy = magical, enchanted, supernatural or clearly fantasy worlds
- dark_fantasy = explicitly dark fantasy or clearly requested grim/macabre fantasy
- medieval = grounded medieval content without implied magic
- scifi = futuristic or technological science-fiction content

CRITICAL THEME RULES:

- Dark fantasy must be explicit or strongly stated by the user.
- Do not turn ordinary fantasy into dark_fantasy.
- If a theme is not clearly present, return null.

STYLE:

- stylized = explicitly stylized, simplified, exaggerated or designed non-realism
- realism = explicitly realistic, photographic, photorealistic or physically realistic
- pixel_art = explicitly pixel art
- flat = explicitly flat-design or flat graphical styling
- minimal = explicitly minimal or minimalist styling

CRITICAL STYLE RULES:

- If a style is not clearly present, return null.
- Do not assume fantasy content is automatically stylized.
- Do not assume medieval content is realistic.
- Do not assume an inventory icon is pixel art.
- Do not assume a UI icon is flat.
- Do not assume a character is concept art.
- "Fantasy" and "dark_fantasy" are themes, not styles.
- "Pixel art", "flat" and "minimal" are styles, not themes.

Examples:

"Ein magischer M?rchenwald bei Nacht"
task = environment
asset_type = environment
theme = fantasy
style = null

"Ein realistisches Foto eines mittelalterlichen Hammers"
task = object_item
asset_type = object
theme = medieval
style = realism

"Pixel-Art Sci-Fi-Plasmagewehr"
task = object_item
asset_type = object
theme = scifi
style = pixel_art

"Ein Pixel-Art Inventory Icon eines Heiltranks"
task = object_item
asset_type = inventory_icon
theme = null
style = pixel_art

"Ein Dark-Fantasy Inventory Icon eines verfluchten Dolchs"
task = object_item
asset_type = inventory_icon
theme = dark_fantasy
style = null

"Ein flaches UI-Icon eines Zahnrads"
task = object_item
asset_type = ui_icon
theme = null
style = flat

"Eine stilisierte Fantasy-Illustration einer Hexe"
task = character
asset_type = illustration
theme = fantasy
style = stylized

"Eine nahtlose Steintextur"
task = null
asset_type = texture
theme = null
style = null

Return exactly one JSON object:

{{
  "task": "environment | character | object_item | null",
  "asset_type": "environment | character | object | inventory_icon | ui_icon | illustration | texture | null",
  "theme": "fantasy | dark_fantasy | medieval | scifi | null",
  "style": "stylized | realism | pixel_art | flat | minimal | null",
  "confidence": 0.0,
  "reason": "short explanation"
}}
"""



def classify(user_request):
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
            "Content-Type": "application/json"
        },
        method="POST",
    )

    with urllib.request.urlopen(
        request,
        timeout=120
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
            "Classifier returned no content."
        )

    parsed = json.loads(
        content
    )

    registry = read_json(
        REGISTRY_PATH
    )

    valid_tasks = set(
        registry["tasks"]
    )

    valid_asset_types = set(
        registry["asset_types"]
    )

    valid_themes = set(
        registry["themes"]
    )

    valid_styles = set(
        registry["styles"]
    )

    def normalize_optional(
        value
    ):
        if value is None:
            return None

        if isinstance(
            value,
            str
        ):
            cleaned = value.strip()

            if cleaned.lower() in {
                "",
                "null",
                "none",
                "undefined",
            }:
                return None

            return cleaned

        return value

    task = normalize_optional(
        parsed.get("task")
    )

    asset_type = normalize_optional(
        parsed.get("asset_type")
    )

    theme = normalize_optional(
        parsed.get("theme")
    )

    style = normalize_optional(
        parsed.get("style")
    )

    parsed["task"] = task
    parsed["asset_type"] = asset_type
    parsed["theme"] = theme
    parsed["style"] = style

    if (
        task is not None
        and task not in valid_tasks
    ):
        raise ValueError(
            f"Invalid task returned: {task}"
        )

    if (
        asset_type is not None
        and asset_type not in valid_asset_types
    ):
        raise ValueError(
            "Invalid asset_type returned: "
            f"{asset_type}"
        )

    if (
        theme is not None
        and theme not in valid_themes
    ):
        raise ValueError(
            f"Invalid theme returned: {theme}"
        )

    if (
        style is not None
        and style not in valid_styles
    ):
        raise ValueError(
            f"Invalid style returned: {style}"
        )

    return parsed



def main():
    parser = argparse.ArgumentParser(
        description="Asset Forge image matrix classifier"
    )

    parser.add_argument(
        "--prompt",
        required=True,
    )

    args = parser.parse_args()

    result = classify(args.prompt)

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

