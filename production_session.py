from __future__ import annotations

import copy
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from image_classifier import classify
from model_router import route_model
from prompt_profile_router import route_prompt_profile
import forge_paths


SESSION_ROOT = Path(
    forge_paths.PROJECT_ROOT / "sessions"
)

TYPE_ROOT = Path(
    forge_paths.PROJECT_ROOT / "asset_types"
)


SESSION_PHASES = {
    "BRIEFING",
    "PROPOSED",
    "PREVIEWING",
    "REFINING",
    "TYPE_APPROVED",
    "BATCH_READY",
    "CLOSED",
}


STYLE_MAP = {
    "pixel art": "pixel_art",
    "pixel_art": "pixel_art",

    "stylized": "stylized",
    "stylised": "stylized",

    "handpainted": "stylized",
    "hand painted": "stylized",

    "realistic": "realism",
    "realism": "realism",

    "flat": "flat",

    "minimal": "minimal",
    "minimalist": "minimal",

    # Kept as requested_style separately.
    # For the current 2D router this is the closest branch.
    "low poly": "stylized",
    "low_poly": "stylized",
}


THEME_MAP = {
    "fantasy": "fantasy",

    "dark fantasy": "dark_fantasy",
    "dark_fantasy": "dark_fantasy",

    "medieval": "medieval",

    "sci-fi": "scifi",
    "sci fi": "scifi",
    "scifi": "scifi",
}


def now_iso():
    return datetime.now(
        timezone.utc
    ).isoformat()


def slugify(value):
    value = (
        value
        .strip()
        .casefold()
    )

    value = re.sub(
        r"[^a-z0-9]+",
        "_",
        value
    )

    return value.strip("_")


def atomic_write_json(
    path,
    data
):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    temp.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temp.replace(
        path
    )


def normalize_theme(value):
    if not value:
        return None

    key = (
        str(value)
        .strip()
        .casefold()
    )

    return THEME_MAP.get(
        key,
        slugify(key)
    )


def normalize_style(value):
    if not value:
        return None

    key = (
        str(value)
        .strip()
        .casefold()
    )

    return STYLE_MAP.get(
        key,
        slugify(key)
    )


def derive_asset_type(
    briefing
):
    explicit = briefing.get(
        "asset_type"
    )

    if explicit:
        return explicit, "explicit"

    purpose = (
        briefing.get(
            "purpose"
        )
        or ""
    ).casefold()

    format_id = (
        briefing.get(
            "format"
        )
        or ""
    ).casefold()

    category = (
        briefing.get(
            "category"
        )
        or ""
    ).casefold()

    if (
        "inventory" in purpose
        and
        "icon" in format_id
    ):
        return (
            "inventory_icon",
            "structured_brief"
        )

    if (
        "ui" in purpose
        or
        "hud" in purpose
        or
        "ui" in format_id
    ):
        return (
            "ui_icon",
            "structured_brief"
        )

    if (
        "texture" in purpose
        or
        "texture" in format_id
        or
        "material" in category
    ):
        return (
            "texture",
            "structured_brief"
        )

    if (
        "illustration" in format_id
        or
        "promo" in purpose
    ):
        return (
            "illustration",
            "structured_brief"
        )

    if (
        "object" in format_id
        or
        "single" in format_id
    ):
        return (
            "object",
            "structured_brief"
        )

    return None, None


def choose_value(
    explicit_value,
    classified_value,
    *,
    normalizer=None
):
    if explicit_value not in {
        None,
        ""
    }:

        value = explicit_value

        if normalizer:
            value = normalizer(
                value
            )

        return value, "structured_brief"

    return (
        classified_value,
        "classifier"
    )


def suggest_workflow(
    model_route,
    classification,
    briefing
):
    stack = model_route.get(
        "stack",
        []
    )

    selected = model_route.get(
        "selected_model"
    )

    asset_type = classification.get(
        "asset_type"
    )

    if (
        "sdxl_base_1_0"
        in stack
        and len(stack) > 1
    ):
        workflow_family = (
            "sdxl_lora"
        )

    elif (
        "flux2_klein_4b_fp8"
        in stack
    ):
        workflow_family = (
            "flux2_lora"
        )

    elif selected == (
        "dreamshaper_xl_lightning"
    ):
        workflow_family = (
            "sdxl_lightning"
        )

    elif selected == (
        "z_image_turbo"
    ):
        workflow_family = (
            "z_image"
        )

    elif selected == (
        "sd35_medium_fp8"
    ):
        workflow_family = (
            "sd35"
        )

    else:
        workflow_family = (
            "sdxl_checkpoint"
        )

    requested_amount = int(
        briefing.get(
            "amount"
        )
        or 4
    )

    preview_count = max(
        1,
        min(
            6,
            requested_amount
        )
    )

    requested_size = int(
        briefing.get(
            "size"
        )
        or 1024
    )

    transparent = (
        (
            briefing.get(
                "background"
            )
            or ""
        ).casefold()
        ==
        "transparent"
    )

    if asset_type in {
        "inventory_icon",
        "ui_icon",
    }:
        transparent = True

    return {
        "workflow_family":
            workflow_family,

        "workflow_file":
            None,

        "workflow_status":
            "template_pending",

        "preview_count":
            preview_count,

        "generation_size":
            requested_size,

        "final_background":
            (
                "transparent"
                if transparent
                else briefing.get(
                    "background"
                )
            ),

        "background_removal":
            transparent,

        "upscale_preview":
            False,

        "inpaint_ready":
            True,

        "perspective":
            briefing.get(
                "perspective"
            ),

        "purpose":
            briefing.get(
                "purpose"
            ),
    }


def session_path(
    session_id
):
    return (
        SESSION_ROOT
        / session_id
        / "session.json"
    )


def create_session(
    *,
    session_id,
    user_request,
    category=None,
    theme=None,
    style=None,
    amount=4,
    format=None,
    size=1024,
    background=None,
    perspective=None,
    purpose=None,
    asset_type=None,
):
    session_id = slugify(
        session_id
    )

    path = session_path(
        session_id
    )

    if path.exists():
        raise FileExistsError(
            f"Session already exists: "
            f"{path}"
        )

    session_dir = (
        SESSION_ROOT
        / session_id
    )

    for folder in [
        "previews",
        "references",
        "refinements",
    ]:
        (
            session_dir
            / folder
        ).mkdir(
            parents=True,
            exist_ok=True
        )

    session = {
        "schema_version":
            "1.0",

        "id":
            session_id,

        "phase":
            "BRIEFING",

        "created_at":
            now_iso(),

        "updated_at":
            now_iso(),

        "briefing": {
            "user_request":
                user_request,

            "category":
                category,

            "theme":
                theme,

            "style":
                style,

            "amount":
                amount,

            "format":
                format,

            "size":
                size,

            "background":
                background,

            "perspective":
                perspective,

            "purpose":
                purpose,

            "asset_type":
                asset_type,
        },

        "classification":
            None,

        "classification_sources":
            None,

        "proposal":
            None,

        "candidates":
            [],

        "selected_candidate_ids":
            [],

        "reference_candidate_ids":
            [],

        "approved_type_id":
            None,

        "history": [
            {
                "timestamp":
                    now_iso(),

                "event":
                    "session_created"
            }
        ]
    }

    save_session(
        session
    )

    return session


def load_session(
    session_id
):
    path = session_path(
        session_id
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Session missing: "
            f"{path}"
        )

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def save_session(
    session
):
    session[
        "updated_at"
    ] = now_iso()

    atomic_write_json(
        session_path(
            session["id"]
        ),
        session
    )


def set_phase(
    session,
    phase
):
    if phase not in SESSION_PHASES:
        raise ValueError(
            f"Unknown session phase: "
            f"{phase}"
        )

    old = session[
        "phase"
    ]

    session[
        "phase"
    ] = phase

    session[
        "history"
    ].append(
        {
            "timestamp":
                now_iso(),

            "event":
                "phase_changed",

            "from":
                old,

            "to":
                phase,
        }
    )


def build_proposal(
    session
):
    briefing = session[
        "briefing"
    ]

    user_request = (
        briefing[
            "user_request"
        ]
    )

    classified = classify(
        user_request
    )

    derived_asset_type, asset_source = (
        derive_asset_type(
            briefing
        )
    )

    asset_type = (
        derived_asset_type
        or classified.get(
            "asset_type"
        )
    )

    if asset_source is None:
        asset_source = (
            "classifier"
        )

    theme, theme_source = choose_value(
        briefing.get(
            "theme"
        ),
        classified.get(
            "theme"
        ),
        normalizer=
            normalize_theme
    )

    requested_style = briefing.get(
        "style"
    )

    style, style_source = choose_value(
        requested_style,
        classified.get(
            "style"
        ),
        normalizer=
            normalize_style
    )

    effective = {
        "task":
            classified.get(
                "task"
            ),

        "asset_type":
            asset_type,

        "theme":
            theme,

        "style":
            style,

        "confidence":
            classified.get(
                "confidence"
            ),

        "reason":
            classified.get(
                "reason"
            ),
    }

    sources = {
        "task":
            "classifier",

        "asset_type":
            asset_source,

        "theme":
            theme_source,

        "style":
            style_source,
    }

    model_route = route_model(
        asset_type=
            effective[
                "asset_type"
            ],

        theme=
            effective[
                "theme"
            ],

        style=
            effective[
                "style"
            ],

        mode="runtime"
    )

    profile_route = (
        route_prompt_profile(
            model_route
        )
    )

    workflow = suggest_workflow(
        model_route,
        effective,
        briefing
    )

    proposal = {
        "classification":
            effective,

        "classification_sources":
            sources,

        "requested_style":
            requested_style,

        "routing_style":
            style,

        "model_route":
            model_route,

        "prompt_profile_id":
            profile_route[
                "id"
            ],

        "prompt_profile":
            profile_route[
                "profile"
            ],

        "workflow_suggestion":
            workflow,

        "created_at":
            now_iso(),
    }

    session[
        "classification"
    ] = effective

    session[
        "classification_sources"
    ] = sources

    session[
        "proposal"
    ] = proposal

    set_phase(
        session,
        "PROPOSED"
    )

    save_session(
        session
    )

    return proposal


def add_candidate(
    session,
    *,
    image_path,
    seed=None,
    settings=None,
    parent_candidate_id=None,
    action="initial",
    change_request=None,
    _preserve_approved_phase=False,
):
    if _preserve_approved_phase:
        from series_production import _validate_candidate_registration
        _validate_candidate_registration(session, settings, parent_candidate_id, image_path)
    candidate_number = (
        len(
            session[
                "candidates"
            ]
        )
        + 1
    )

    candidate_id = (
        f"{session['id']}_"
        f"c{candidate_number:03d}"
    )

    if parent_candidate_id:
        parent = get_candidate(
            session,
            parent_candidate_id
        )

        root_candidate_id = (
            parent.get(
                "root_candidate_id"
            )
            or parent[
                "id"
            ]
        )

    else:
        root_candidate_id = (
            candidate_id
        )

    candidate = {
        "id":
            candidate_id,

        "path":
            str(
                Path(
                    image_path
                )
            ),

        "seed":
            seed,

        "settings":
            settings or {},

        "parent_candidate_id":
            parent_candidate_id,

        "root_candidate_id":
            root_candidate_id,

        "action":
            action,

        "change_request":
            change_request,

        "decision":
            None,

        "favorite":
            False,

        "reference_locked":
            False,

        "created_at":
            now_iso(),
    }

    session[
        "candidates"
    ].append(
        candidate
    )

    if session[
        "phase"
    ] in {
        "PROPOSED",
        "BRIEFING",
    }:
        set_phase(
            session,
            "PREVIEWING"
        )

    elif (
        parent_candidate_id
        is not None
        and not _preserve_approved_phase
    ):
        set_phase(
            session,
            "REFINING"
        )

    save_session(
        session
    )

    return candidate


def get_candidate(
    session,
    candidate_id
):
    for candidate in session[
        "candidates"
    ]:

        if (
            candidate["id"]
            ==
            candidate_id
        ):
            return candidate

    raise KeyError(
        f"Unknown candidate: "
        f"{candidate_id}"
    )


def set_candidate_decision(
    session,
    candidate_id,
    decision
):
    allowed = {
        "selected",
        "rejected",
        "favorite",
        "reference",
    }

    if decision not in allowed:
        raise ValueError(
            f"Unknown decision: "
            f"{decision}"
        )

    candidate = get_candidate(
        session,
        candidate_id
    )

    candidate[
        "decision"
    ] = decision

    if decision == "favorite":
        candidate[
            "favorite"
        ] = True

    if decision == "selected":
        if candidate_id not in session[
            "selected_candidate_ids"
        ]:
            session[
                "selected_candidate_ids"
            ].append(
                candidate_id
            )

    if decision == "reference":
        candidate[
            "reference_locked"
        ] = True

        if candidate_id not in session[
            "reference_candidate_ids"
        ]:
            session[
                "reference_candidate_ids"
            ].append(
                candidate_id
            )

    save_session(
        session
    )


def candidate_lineage(session, candidate_id):
    """Return root-to-candidate IDs, rejecting missing ancestors, cycles and root drift."""
    chain = []
    current = candidate_id
    while current is not None:
        if current in chain:
            raise ValueError("Candidate lineage contains a cycle.")
        candidate = get_candidate(session, current)
        chain.append(current)
        current = candidate.get("parent_candidate_id")
    root = chain[-1]
    if any(get_candidate(session, item).get("root_candidate_id") != root for item in chain):
        raise ValueError("Candidate lineage has inconsistent root IDs.")
    return list(reversed(chain))


def _type_reference(session, candidate_id, directory, label=None):
    from precision_edit import _artifact, rgba
    from refine_runner import _parent_snapshot

    candidate = get_candidate(session, candidate_id)
    lineage = candidate_lineage(session, candidate_id)
    if candidate_id != slugify(candidate_id):
        raise ValueError("Reference candidate ID must be normalized.")
    image = rgba(candidate["path"])
    settings = candidate.get("settings") or {}
    if not settings.get("recipe_id") or not settings.get("workflow_id"):
        raise ValueError("Reference requires generation recipe/workflow provenance.")
    artifact = _artifact(candidate["path"], directory / f"{candidate_id}.png")
    entry = {
        "candidate_id": candidate_id, "path": artifact["path"], "original_path": artifact["original_path"],
        "sha256": artifact["sha256"], "width": image.width, "height": image.height,
        "seed": candidate.get("seed"), "label": label,
        "lineage": lineage, "parent_candidate_id": candidate.get("parent_candidate_id"),
        "root_candidate_id": lineage[0], "recipe_id": settings["recipe_id"], "workflow_id": settings["workflow_id"],
        "candidate_snapshot": _parent_snapshot(candidate), "generation_settings": copy.deepcopy(settings),
    }
    if settings.get("payload_snapshot_path"):
        entry["generation_payload"] = _artifact(settings["payload_snapshot_path"],
                                                 directory / f"{candidate_id}_payload.json")
    run = next((r for r in session.get("generation_runs", []) if r["run_id"] == settings.get("run_id")), None)
    if run:
        entry["recipe_snapshot"] = copy.deepcopy(run.get("plan", run).get("recipe_snapshot"))
    return entry


def approve_asset_type(
    session,
    *,
    type_id,
    display_name,
    locked,
    variables,
    preferences=None,
    reference_candidate_ids=None,
    primary_reference_candidate_id=None,
    root_candidate_id=None,
    human_approval=None,
    reference_labels=None,
    mask_bundle=None,
    validation_notes=None,
    validation_rules=None,
):
    proposal = session.get(
        "proposal"
    )

    if not proposal:
        raise ValueError(
            "Asset type cannot be approved before "
            "a production proposal exists. "
            "Run build_proposal(session) first."
        )

    classification = session.get(
        "classification"
    )

    if not classification:
        raise ValueError(
            "Asset type cannot be approved before "
            "classification is available."
        )

    type_id = slugify(
        type_id
    )
    if not type_id:
        raise ValueError("Asset type ID cannot be empty.")
    if (not isinstance(human_approval, dict) or human_approval.get("approved") is not True
            or any(not isinstance(human_approval.get(k), str) or not human_approval[k].strip()
                   for k in ("approved_by", "source", "scope", "note"))):
        raise ValueError("Explicit human_approval record is required; AI scores cannot approve a type.")
    path = TYPE_ROOT / f"{type_id}.json"
    if path.exists():
        raise FileExistsError(f"Approved type already exists: {path}")

    references = (
        reference_candidate_ids
        or session[
            "reference_candidate_ids"
        ]
    )

    if not references:
        raise ValueError(
            "At least one approved "
            "reference candidate is required."
        )

    if len(references) != len(set(references)):
        raise ValueError("Reference candidates must be distinct.")
    primary_reference_candidate_id = primary_reference_candidate_id or references[0]
    if primary_reference_candidate_id not in references:
        raise ValueError("Primary reference must be included in reference_candidate_ids.")
    primary_lineage = candidate_lineage(session, primary_reference_candidate_id)
    root_candidate_id = root_candidate_id or primary_lineage[0]
    if primary_lineage[0] != root_candidate_id:
        raise ValueError("Primary reference has a different root.")
    for candidate_id in references:
        if candidate_lineage(session, candidate_id)[0] != root_candidate_id:
            raise ValueError("Family references must share the declared root.")

    locked_keys, variable_keys, preference_keys = set(locked), set(variables), set(preferences or {})
    if (locked_keys & variable_keys or locked_keys & preference_keys or variable_keys & preference_keys):
        raise ValueError("LOCK, VARIABLE and PREFERENCE must remain disjoint.")
    if not locked_keys or not variable_keys:
        raise ValueError("Approved type requires explicit LOCK and VARIABLE properties.")

    provider_metadata = None
    if mask_bundle is not None:
        from mask_provider import validate_mask
        provider_metadata = validate_mask(mask_bundle, parent_candidate_id=primary_reference_candidate_id,
            parent_image_path=get_candidate(session, primary_reference_candidate_id)["path"])
        if provider_metadata["full_white_mask"]:
            raise ValueError("A type mask must retain protected pixels.")

    reference_entries = []

    for candidate_id in references:
        reference_entries.append(_type_reference(session, candidate_id, TYPE_ROOT / type_id / "references",
                                                 (reference_labels or {}).get(candidate_id)))

    approved_type = {
        "schema_version":
            "1.1",

        "id":
            type_id,

        "display_name":
            display_name,

        "version":
            1,

        "created_at":
            now_iso(),

        "source_session_id":
            session[
                "id"
            ],

        "classification":
            classification,

        "category":
            session[
                "briefing"
            ].get(
                "category"
            ),

        "model_route":
            proposal[
                "model_route"
            ],

        "prompt_profile_id":
            proposal[
                "prompt_profile_id"
            ],

        "references":
            reference_entries,

        "control": {
            "lock":
                locked,

            "variable":
                list(
                    variables
                ),

            "preference":
                preferences
                or {},
        },

        "human_approved":
            True,
    }

    approved_type.update(
        primary_reference_candidate_id=primary_reference_candidate_id,
        root_candidate_id=root_candidate_id,
        root_reference=_type_reference(session, root_candidate_id, TYPE_ROOT / type_id / "references", "root"),
        human_approval={**copy.deepcopy(human_approval), "approved_at": now_iso()},
        validation_notes=copy.deepcopy(validation_notes or {}),
    )
    if provider_metadata is not None:
        from mask_provider import relocate_manifest
        from precision_edit import _artifact
        artifact = _artifact(provider_metadata["durable_mask_path"], TYPE_ROOT / type_id / "allowed_liquid_reference.png")
        approved_type["mask_reference"] = relocate_manifest(mask_bundle, artifact["path"])
    from generation_job import payload_digest
    if validation_rules is not None:
        approved_type["validation_rules"] = copy.deepcopy(validation_rules)
    approved_type = copy.deepcopy(approved_type)
    approved_type["snapshot_sha256"] = payload_digest(approved_type)
    if validation_rules is not None:
        from asset_validation import requirements, resolve_rules
        requirements(approved_type, resolve_rules(approved_type))

    path = (
        TYPE_ROOT
        / f"{type_id}.json"
    )

    if path.exists():
        raise FileExistsError(
            f"Approved type already "
            f"exists: {path}"
        )

    atomic_write_json(
        path,
        approved_type
    )

    session[
        "approved_type_id"
    ] = type_id

    set_phase(
        session,
        "TYPE_APPROVED"
    )

    save_session(
        session
    )

    return approved_type



def load_approved_type(
    type_id
):
    path = (
        TYPE_ROOT
        / f"{slugify(type_id)}.json"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Approved type missing: "
            f"{path}"
        )

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )
