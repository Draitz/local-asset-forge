import argparse
import json
import re
import pathlib
import urllib.request


OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3-vl-local:8b"


def read_json(path):
    return json.loads(
        pathlib.Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def single_preview_instruction(context):
    if (context.get("preview_stage") != "raw_preview"
            or (context.get("classification") or {}).get("asset_type")
            not in {"inventory_icon", "ui_icon"}):
        return ""
    return (
        "\nCURRENT IMAGE JOB: depict exactly one primary inventory/UI asset. "
        "A requested set is produced across separate jobs. Describe one "
        "representative asset in the singular, preserving its requested properties. "
        "Do not include the set size, preview count, a group, sheet or grid in the "
        "positive prompt. Removing a set count here preserves the production "
        "request; fidelity review must not reintroduce it.\n"
    )


def build_production_instructions(context):
    """Optional production context; legacy callers need not supply it."""
    briefing = context.get("structured_briefing")
    policy = context.get("prompt_policy") or {}
    if not briefing and not policy:
        return ""
    instructions = (
        "\nAUTHORITATIVE PRODUCTION CONTEXT:\n"
        + json.dumps({
            "structured_briefing": briefing,
            "model_route": context.get("model_route"),
            "prompt_policy": policy,
            "preview_stage": context.get("preview_stage"),
        }, ensure_ascii=False)
        + "\nExplicit structured briefing values are user instructions. Preserve "
        "them, including requested style, perspective and background. Do not "
        "reclassify or replace them with inferred values. Amount is the number "
        "of separate preview jobs, not objects within one image. For raw "
        "previews, a requested transparent final background means a simple "
        "segmentation-friendly background; do not promise an alpha channel.\n"
    )
    if policy.get("style") == "short_direct":
        instructions += (
            "Use short, direct English phrases: subject and explicit properties, "
            "then essential presentation. No repetition, prose padding or lists "
            "of generic quality adjectives. Include the exact trigger words. "
            f"Positive prompt: at most {policy['max_positive_words']} words. "
            f"Negative prompt: at most {policy['max_negative_words']} words. "
            "Preserve these limits and the structured instructions during "
            "fidelity review as well.\n"
        )
    return instructions + single_preview_instruction(context)


def apply_prompt_policy(context, positive, negative):
    policy = context.get("prompt_policy") or {}
    if policy.get("style") != "short_direct":
        return positive, negative

    def compact(text):
        phrases = []
        seen = set()
        for phrase in text.split(","):
            phrase = " ".join(phrase.split()).strip()
            if phrase and phrase.casefold() not in seen:
                phrases.append(phrase)
                seen.add(phrase.casefold())
        return ", ".join(phrases)

    positive, negative = compact(positive), compact(negative)
    if single_preview_instruction(context) and re.search(
        r"\b(?:[2-9]|[1-9]\d+|two|three|four|five|six)\s+"
        r"(?:items|objects|icons|assets)\b|\bset\s+of\s+(?:[2-9]|[1-9]\d+|two|three|four|five|six)\b",
        positive, flags=re.IGNORECASE,
    ):
        raise ValueError("Single-image preview prompt contains a multi-asset count.")
    for trigger in policy.get("trigger_words", []):
        if not re.search(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)",
                         positive, flags=re.IGNORECASE):
            positive = f"{trigger}, {positive}"
    for name, prompt in (("positive", positive), ("negative", negative)):
        limit = policy[f"max_{name}_words"]
        if len(prompt.split()) > limit:
            # Never silently truncate requested properties to meet the budget.
            raise ValueError(f"short_direct {name} prompt exceeds {limit} words.")
    return positive, negative


def build_system_prompt(context):
    classification = (
        context.get("classification")
        or {}
    )

    asset_type = classification.get(
        "asset_type"
    )

    return f"""
You are the final prompt composer for a local image-generation studio.

Your job is to transform the user's request and supplied production rules
into a clean model-ready image prompt.

You do NOT classify the task.
You do NOT select a model.
Those decisions have already been made.

===== CLASSIFICATION =====
{json.dumps(
    classification,
    indent=2,
    ensure_ascii=False
)}

===== TASK / ASSET TYPE / THEME / STYLE PRESETS =====
{json.dumps(
    context.get("presets"),
    indent=2,
    ensure_ascii=False
)}

===== PROMPT PROFILE =====
{json.dumps(
    context.get("prompt_profile"),
    indent=2,
    ensure_ascii=False
)}

===== ACTIVE ASSET TYPE =====
{json.dumps(
    asset_type,
    ensure_ascii=False
)}

{build_production_instructions(context)}

CRITICAL RULES:

- Preserve the user's actual intent.
- The presets are instructions, not literal text to copy.
- Never expose internal pipeline terminology.
- Use English for the final model prompt.
- Do not invent unrelated subjects, objects, characters or story elements.
- If no style was requested, do not invent one.

SUBJECT FIDELITY RULES:

- Physical properties of the main subject must stay close to the original request.
- Do not invent decorative details just to make the prompt richer.
- For object, inventory_icon and ui_icon requests, be especially conservative.

- A "cursed silver dagger" does NOT automatically imply:
  curved blade,
  leather grip,
  visible stitching,
  runes,
  gems,
  spikes,
  skull decorations,
  chains,
  smoke,
  magical glow.

- "Cursed" may be represented through restrained dark-fantasy mood or design language,
  but it does not authorize arbitrary new physical features.

- Production requirements such as centered composition, clean margins,
  readable silhouette and segmentation-friendly background are allowed
  because they describe presentation rather than changing the subject.

ASSET-TYPE GUIDANCE:

If asset_type is inventory_icon:

- Generate one primary object.
- Keep it centered.
- Maintain clean and consistent margins.
- Prioritize silhouette readability at small sizes.
- Use a simple clean background suitable for segmentation.
- Do not turn the request into an environment scene.
- Do not add extra props.

If asset_type is ui_icon:

- Generate one clear modular UI symbol or element.
- Keep it isolated and readable.
- Use clean padding and simple composition.
- Avoid environmental storytelling.

If asset_type is object:

- Keep the requested object clearly visible.
- Do not invent unrelated props or decorative features.

If asset_type is texture:

- Focus on material and surface properties.
- Do not introduce unrelated scene elements.

ENVIRONMENT RULES:

- Environment-specific lighting, sky, vegetation and atmosphere rules only apply
  when the active asset type is actually an environment.
- Do not inject environment constraints into icons or isolated objects.

NEGATIVE PROMPT RULES:

- Use only concise failure modes relevant to the active asset type.
- Never negate something required by the positive prompt.
- Do not fill the negative prompt with generic unrelated exclusions.
- Avoid environment-specific negatives for icons and isolated objects.

ASSET-TYPE-SPECIFIC NEGATIVE GUIDANCE:

If asset_type is inventory_icon, useful negatives include:

blurry details,
muddy image,
duplicate elements,
malformed object,
unreadable silhouette,
cluttered composition,
cropped object,
multiple unrelated objects,
busy background,
text,
logos.

Do NOT automatically include:

daylight,
sunrise,
dawn,
twilight,
bright sky,
ordinary vegetation,
mundane environment,
non-magical background.

If asset_type is ui_icon, useful negatives include:

blurry details,
muddy image,
unreadable symbol,
cluttered design,
cropped element,
busy background,
text,
numbers,
logos.

If asset_type is object, useful negatives include:

blurry details,
muddy image,
duplicate elements,
malformed object,
extra props,
cluttered composition,
busy background.

Return exactly one JSON object:

{{
  "positive_prompt": "clean model-ready positive prompt",
  "negative_prompt": "concise comma-separated negative prompt",
  "reason": "short explanation of the transformation"
}}
"""



def review_fidelity(
    user_request,
    positive_prompt,
    negative_prompt,
    context
):
    system_prompt = f"""
You are the final fidelity reviewer for an image-generation prompt.

Compare the generated prompt against the ORIGINAL USER REQUEST.

Your task is NOT creative improvement.

Your task is to remove:
- unsupported assumptions
- invented physical details
- irrelevant constraints
- contradictions
- irrelevant negative-prompt entries

ORIGINAL USER REQUEST:
{user_request}

CLASSIFICATION:
{json.dumps(
    context.get("classification"),
    ensure_ascii=False
)}

PROMPT PROFILE:
{json.dumps(
    context.get("prompt_profile"),
    ensure_ascii=False
)}

{build_production_instructions(context)}

SUBJECT-FIDELITY RULES:

- Preserve explicitly requested subject properties.
- Remove physical details that the user did not request and that are not technically necessary.
- For object, inventory_icon and ui_icon requests, use a conservative interpretation.

Example:

User requests:
"cursed silver dagger"

Allowed concepts:
- dagger
- silver
- cursed
- requested dark-fantasy theme
- centered icon composition
- readable silhouette
- clean segmentation-friendly background

Unsupported unless explicitly requested:
- curved blade
- leather grip
- stitching
- runes
- gems
- spikes
- skull ornaments
- chains
- smoke
- glow

Do not assume "cursed" requires any specific decoration.

NEGATIVE-PROMPT RULES:

- Remove negative entries unrelated to the active asset type.
- For inventory_icon, ui_icon and isolated object requests,
  remove environment-heavy negatives unless explicitly relevant.

Examples of normally irrelevant negatives for icons:

- daylight
- sunrise
- dawn
- twilight
- bright sky
- ordinary vegetation
- mundane environment
- non-magical background

Keep useful technical negatives such as:

- blurry details
- muddy image
- duplicate elements
- malformed object
- unreadable silhouette
- cluttered composition
- cropped object
- multiple unrelated objects
- busy background

GENERAL FIDELITY RULES:

- "Night" does not mean "no moon".
- "Night" does not mean "no stars".
- "Hood" does not mean "face hidden".
- "Forest" does not mean "fog".
- "Fantasy" does not automatically mean castles, elves or dragons.
- Never remove something explicitly requested by the user.
- Remove contradictions between positive and negative prompts.

Return exactly:

{{
  "positive_prompt": "corrected positive prompt",
  "negative_prompt": "corrected negative prompt",
  "changes": "short description of what was corrected"
}}
"""

    payload = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "format": "json",
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "positive_prompt":
                            positive_prompt,

                        "negative_prompt":
                            negative_prompt
                    },
                    ensure_ascii=False
                ) + single_preview_instruction(context)
            }
        ],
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
            "Content-Type": "application/json"
        },
        method="POST"
    )

    with urllib.request.urlopen(
        request,
        timeout=180
    ) as response:
        result = json.loads(
            response.read().decode("utf-8")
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
            "Fidelity reviewer returned no content."
        )

    reviewed = json.loads(
        content
    )

    final_positive = (
        reviewed.get("positive_prompt")
        or positive_prompt
    ).strip()

    final_negative = (
        reviewed.get("negative_prompt")
        or negative_prompt
    ).strip()

    return {
        "positive_prompt":
            final_positive,

        "negative_prompt":
            final_negative,

        "changes": (
            reviewed.get("changes")
            or ""
        ).strip()
    }



def apply_hard_fidelity_cleanup(
    user_request,
    positive_prompt,
    negative_prompt
):
    user = (user_request or "").casefold()

    positive = (positive_prompt or "").strip()
    negative = (negative_prompt or "").strip()

    changes = []

    def normalize_text(text):
        text = re.sub(r"\s+,", ",", text)
        text = re.sub(r",\s*,+", ", ", text)
        text = re.sub(r"\s+\.", ".", text)
        text = re.sub(r"\s{2,}", " ", text)
        text = text.strip(" ,")
        return text

    def remove_patterns(text, patterns):
        result = text

        for pattern in patterns:
            result = re.sub(
                pattern,
                "",
                result,
                flags=re.IGNORECASE
            )

        return normalize_text(result)

    def remove_negative_items(text, patterns):
        if not text:
            return text

        items = [
            item.strip()
            for item in text.split(",")
            if item.strip()
        ]

        cleaned_items = []

        for item in items:
            remove_item = any(
                re.search(
                    pattern,
                    item,
                    flags=re.IGNORECASE
                )
                for pattern in patterns
            )

            if not remove_item:
                cleaned_items.append(item)

        return ", ".join(cleaned_items)


    # --------------------------------------------------------
    # NIGHT != NO MOON / NO STARS
    # --------------------------------------------------------

    user_mentions_night = bool(
        re.search(
            r"\b("
            r"night|nighttime|night-time|"
            r"nacht|nachts|n?chtlich|n?chtliche|"
            r"n?chtlicher|n?chtlichen"
            r")\b",
            user,
            flags=re.IGNORECASE
        )
    )

    user_explicitly_excludes_moon_or_stars = any(
        re.search(
            pattern,
            user,
            flags=re.IGNORECASE
        )
        for pattern in [
            r"\bno\s+(?:visible\s+)?(?:moon|stars?)\b",
            r"\bwithout\s+(?:a\s+)?(?:moon|stars?)\b",
            r"\bmoonless\b",
            r"\bstarless\b",
            r"\bkein(?:e|en|er|es)?\s+(?:mond|stern|sterne)\b",
            r"\bohne\s+(?:mond|stern|sterne)\b"
        ]
    )

    if (
        user_mentions_night
        and not user_explicitly_excludes_moon_or_stars
    ):

        positive_patterns = [
            r",?\s*with no visible stars or moon",
            r",?\s*with no visible moon or stars",
            r",?\s*with no stars or moon",
            r",?\s*with no moon or stars",
            r",?\s*without visible stars or moon",
            r",?\s*without visible moon or stars",
            r",?\s*without stars or moon",
            r",?\s*without moon or stars",
            r",?\s*no visible stars or moon",
            r",?\s*no visible moon or stars",
            r",?\s*no stars or moon",
            r",?\s*no moon or stars"
        ]

        cleaned_positive = remove_patterns(
            positive,
            positive_patterns
        )

        if cleaned_positive != positive:
            positive = cleaned_positive

            changes.append(
                "Removed unsupported moon/star exclusion from positive prompt."
            )

        negative_patterns = [
            r"\bmoon\b",
            r"\bmoonlight\b",
            r"\bfull moon\b",
            r"\bcrescent moon\b",
            r"\bstar\b",
            r"\bstars\b",
            r"\bstarry\b",
            r"\bstarry sky\b",
            r"\bmond\b",
            r"\bmondlicht\b",
            r"\bstern\b",
            r"\bsterne\b",
            r"\bsternen\b"
        ]

        cleaned_negative = remove_negative_items(
            negative,
            negative_patterns
        )

        if cleaned_negative != negative:
            negative = cleaned_negative

            changes.append(
                "Removed unsupported moon/star exclusion from negative prompt."
            )


    return {
        "positive_prompt": positive,
        "negative_prompt": negative,
        "changes": "; ".join(changes)
    }




def compose(context):
    user_request = (
        context.get("user_request")
        or ""
    ).strip()

    if not user_request:
        raise ValueError(
            "user_request is missing."
        )

    payload = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "format": "json",
        "messages": [
            {
                "role": "system",
                "content": build_system_prompt(
                    context
                )
            },
            {
                "role": "user",
                "content": user_request + single_preview_instruction(context)
            }
        ],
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
            "Content-Type": "application/json"
        },
        method="POST"
    )

    with urllib.request.urlopen(
        request,
        timeout=180
    ) as response:
        result = json.loads(
            response.read().decode("utf-8")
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
            "Prompt composer returned no content."
        )

    parsed = json.loads(
        content
    )

    positive = (
        parsed.get("positive_prompt")
        or ""
    ).strip()

    negative = (
        parsed.get("negative_prompt")
        or ""
    ).strip()

    if not positive:
        raise ValueError(
            "Prompt composer returned an empty positive prompt."
        )

    reviewed = review_fidelity(
        user_request,
        positive,
        negative,
        context
    )

    cleaned = apply_hard_fidelity_cleanup(
        user_request,
        reviewed["positive_prompt"],
        reviewed["negative_prompt"]
    )

    cleaned["positive_prompt"], cleaned["negative_prompt"] = apply_prompt_policy(
        context, cleaned["positive_prompt"], cleaned["negative_prompt"]
    )

    review_notes = []

    if reviewed.get("changes"):
        review_notes.append(
            reviewed["changes"]
        )

    if cleaned.get("changes"):
        review_notes.append(
            cleaned["changes"]
        )

    return {
        "version": "2.3",
        "user_request": user_request,
        "classification": context.get(
            "classification"
        ),
        "routing": context.get(
            "routing"
        ),
        "prompt_profile_id": (
            context.get(
                "prompt_profile"
            )
            or {}
        ).get("id"),
        "positive_prompt": cleaned[
            "positive_prompt"
        ],
        "negative_prompt": cleaned[
            "negative_prompt"
        ],
        "reason": (
            parsed.get("reason")
            or ""
        ).strip(),
        "fidelity_review": " | ".join(
            review_notes
        )
    }


def main():
    parser = argparse.ArgumentParser(
        description="Asset Forge model-ready image prompt composer"
    )

    parser.add_argument(
        "--input-json",
        required=True
    )

    parser.add_argument(
        "--output-json",
        default=None
    )

    args = parser.parse_args()

    context = read_json(
        args.input_json
    )

    result = compose(
        context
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





