from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
import forge_paths


PACK_ROOT = Path(
    forge_paths.PROJECT_ROOT / "packs"
)


ASSET_STATES = {
    "PLANNED",
    "GENERATED",
    "TECHNICAL_PASS",
    "SEMANTIC_PASS",
    "RANKED",
    "PACK_CONSISTENT",
    "REVIEW",
    "REPAIR",
    "REGENERATE",
    "REJECTED",
    "HUMAN_APPROVED",
    "EXPORT_READY",
}


ALLOWED_TRANSITIONS = {
    "PLANNED": {
        "GENERATED",
        "REJECTED",
    },

    "GENERATED": {
        "TECHNICAL_PASS",
        "REPAIR",
        "REGENERATE",
        "REJECTED",
    },

    "TECHNICAL_PASS": {
        "SEMANTIC_PASS",
        "REPAIR",
        "REGENERATE",
        "REJECTED",
    },

    "SEMANTIC_PASS": {
        "RANKED",
        "REPAIR",
        "REGENERATE",
        "REJECTED",
    },

    "RANKED": {
        "PACK_CONSISTENT",
        "REVIEW",
        "REPAIR",
        "REGENERATE",
        "REJECTED",
    },

    "PACK_CONSISTENT": {
        "HUMAN_APPROVED",
        "REVIEW",
        "REPAIR",
        "REGENERATE",
        "REJECTED",
    },

    "REVIEW": {
        "PACK_CONSISTENT",
        "HUMAN_APPROVED",
        "REPAIR",
        "REGENERATE",
        "REJECTED",
    },

    "REPAIR": {
        "GENERATED",
        "REJECTED",
    },

    "REGENERATE": {
        "GENERATED",
        "REJECTED",
    },

    "REJECTED": {
        "REGENERATE",
    },

    "HUMAN_APPROVED": {
        "EXPORT_READY",
        "REPAIR",
    },

    "EXPORT_READY": set(),
}


def now_iso():
    return datetime.now(
        timezone.utc
    ).isoformat()


def slugify(value):
    value = value.strip().casefold()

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


def manifest_path(
    pack_id,
    root=None
):
    root = (
        Path(root)
        if root
        else PACK_ROOT
    )

    return (
        root
        / pack_id
        / "manifest.json"
    )


def create_pack(
    *,
    pack_id,
    display_name,
    asset_type,
    items,
    theme=None,
    style=None,
    candidates_per_asset=4,
    root=None
):
    root = (
        Path(root)
        if root
        else PACK_ROOT
    )

    pack_id = slugify(
        pack_id
    )

    pack_dir = (
        root
        / pack_id
    )

    path = (
        pack_dir
        / "manifest.json"
    )

    if path.exists():
        raise FileExistsError(
            f"Pack already exists: {path}"
        )

    normalized_items = []

    seen = set()

    for item in items:

        if isinstance(
            item,
            str
        ):
            item_id = slugify(
                item
            )

            name = item

        else:
            item_id = (
                item.get("id")
                or slugify(
                    item["name"]
                )
            )

            name = item[
                "name"
            ]

        if item_id in seen:
            raise ValueError(
                f"Duplicate asset id: "
                f"{item_id}"
            )

        seen.add(
            item_id
        )

        normalized_items.append(
            {
                "id":
                    item_id,

                "name":
                    name,

                "status":
                    "PLANNED",

                "selected_candidate_id":
                    None,

                "candidates":
                    [],

                "notes":
                    [],

                "history": [
                    {
                        "timestamp":
                            now_iso(),

                        "event":
                            "asset_created",

                        "to":
                            "PLANNED"
                    }
                ]
            }
        )

        asset_dir = (
            pack_dir
            / "assets"
            / item_id
        )

        for folder in [
            "candidates",
            "approved",
            "repair",
        ]:
            (
                asset_dir
                / folder
            ).mkdir(
                parents=True,
                exist_ok=True
            )

    for folder in [
        "anchors",
        "preview",
        "export",
    ]:
        (
            pack_dir
            / folder
        ).mkdir(
            parents=True,
            exist_ok=True
        )

    manifest = {
        "schema_version":
            "1.0",

        "pack": {
            "id":
                pack_id,

            "display_name":
                display_name,

            "asset_type":
                asset_type,

            "theme":
                theme,

            "style":
                style,

            "target_count":
                len(
                    normalized_items
                ),

            "created_at":
                now_iso(),

            "updated_at":
                now_iso(),
        },

        "production": {
            "status":
                "IN_PROGRESS",

            "candidates_per_asset":
                candidates_per_asset,
        },

        "anchors":
            [],

        "assets":
            normalized_items,

        "history": [
            {
                "timestamp":
                    now_iso(),

                "event":
                    "pack_created"
            }
        ]
    }

    atomic_write_json(
        path,
        manifest
    )

    return manifest


def load_pack(
    pack_id,
    root=None
):
    path = manifest_path(
        pack_id,
        root
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Pack manifest missing: "
            f"{path}"
        )

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def save_pack(
    manifest,
    root=None
):
    pack_id = manifest[
        "pack"
    ]["id"]

    manifest[
        "pack"
    ]["updated_at"] = (
        now_iso()
    )

    atomic_write_json(
        manifest_path(
            pack_id,
            root
        ),
        manifest
    )


def get_asset(
    manifest,
    asset_id
):
    for asset in manifest[
        "assets"
    ]:
        if (
            asset["id"]
            ==
            asset_id
        ):
            return asset

    raise KeyError(
        f"Unknown asset: {asset_id}"
    )


def set_asset_status(
    manifest,
    asset_id,
    new_status,
    *,
    reason=None
):
    if (
        new_status
        not in ASSET_STATES
    ):
        raise ValueError(
            f"Unknown state: "
            f"{new_status}"
        )

    asset = get_asset(
        manifest,
        asset_id
    )

    old_status = asset[
        "status"
    ]

    allowed = (
        ALLOWED_TRANSITIONS[
            old_status
        ]
    )

    if new_status not in allowed:
        raise ValueError(
            f"Illegal transition: "
            f"{old_status} "
            f"-> {new_status}"
        )

    asset[
        "status"
    ] = new_status

    asset[
        "history"
    ].append(
        {
            "timestamp":
                now_iso(),

            "event":
                "status_changed",

            "from":
                old_status,

            "to":
                new_status,

            "reason":
                reason,
        }
    )


def add_candidate(
    manifest,
    asset_id,
    image_path
):
    asset = get_asset(
        manifest,
        asset_id
    )

    candidate_number = (
        len(
            asset[
                "candidates"
            ]
        )
        + 1
    )

    candidate_id = (
        f"{asset_id}_"
        f"c{candidate_number:02d}"
    )

    candidate = {
        "id":
            candidate_id,

        "path":
            str(
                Path(image_path)
            ),

        "created_at":
            now_iso(),

        "technical_qc":
            None,

        "visual_qc":
            None,

        "image_reward":
            None,

        "pack_consistency":
            None,

        "selected":
            False,
    }

    asset[
        "candidates"
    ].append(
        candidate
    )

    if (
        asset["status"]
        ==
        "PLANNED"
    ):
        set_asset_status(
            manifest,
            asset_id,
            "GENERATED",
            reason=(
                "First candidate "
                "registered."
            )
        )

    return candidate


def get_candidate(
    manifest,
    asset_id,
    candidate_id
):
    asset = get_asset(
        manifest,
        asset_id
    )

    for candidate in asset[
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


def record_candidate_result(
    manifest,
    asset_id,
    candidate_id,
    stage,
    result
):
    allowed = {
        "technical_qc",
        "visual_qc",
        "image_reward",
        "pack_consistency",
    }

    if stage not in allowed:
        raise ValueError(
            f"Unknown candidate stage: "
            f"{stage}"
        )

    candidate = get_candidate(
        manifest,
        asset_id,
        candidate_id
    )

    candidate[
        stage
    ] = result


def select_candidate(
    manifest,
    asset_id,
    candidate_id
):
    asset = get_asset(
        manifest,
        asset_id
    )

    candidate = get_candidate(
        manifest,
        asset_id,
        candidate_id
    )

    for entry in asset[
        "candidates"
    ]:
        entry[
            "selected"
        ] = False

    candidate[
        "selected"
    ] = True

    asset[
        "selected_candidate_id"
    ] = candidate_id

    asset[
        "history"
    ].append(
        {
            "timestamp":
                now_iso(),

            "event":
                "candidate_selected",

            "candidate_id":
                candidate_id
        }
    )


def add_anchor(
    manifest,
    asset_id,
    candidate_id
):
    candidate = get_candidate(
        manifest,
        asset_id,
        candidate_id
    )

    anchor = {
        "asset_id":
            asset_id,

        "candidate_id":
            candidate_id,

        "path":
            candidate["path"],

        "added_at":
            now_iso(),
    }

    exists = any(
        (
            item[
                "candidate_id"
            ]
            ==
            candidate_id
        )
        for item in manifest[
            "anchors"
        ]
    )

    if not exists:
        manifest[
            "anchors"
        ].append(
            anchor
        )


def approve_asset(
    manifest,
    asset_id,
    candidate_id
):
    asset = get_asset(
        manifest,
        asset_id
    )

    if (
        asset["status"]
        not in {
            "PACK_CONSISTENT",
            "REVIEW",
        }
    ):
        raise ValueError(
            "Asset must reach "
            "PACK_CONSISTENT or REVIEW "
            "before human approval."
        )

    select_candidate(
        manifest,
        asset_id,
        candidate_id
    )

    set_asset_status(
        manifest,
        asset_id,
        "HUMAN_APPROVED",
        reason=(
            "Human final approval."
        )
    )


def mark_export_ready(
    manifest,
    asset_id
):
    set_asset_status(
        manifest,
        asset_id,
        "EXPORT_READY",
        reason=(
            "Approved asset prepared "
            "for export."
        )
    )


def pack_summary(
    manifest
):
    counts = {}

    for state in ASSET_STATES:
        counts[state] = 0

    for asset in manifest[
        "assets"
    ]:
        counts[
            asset["status"]
        ] += 1

    total = len(
        manifest["assets"]
    )

    export_ready = counts[
        "EXPORT_READY"
    ]

    return {
        "pack_id":
            manifest[
                "pack"
            ]["id"],

        "total_assets":
            total,

        "export_ready":
            export_ready,

        "completion_percent":
            round(
                (
                    export_ready
                    / total
                    * 100
                )
                if total
                else 0,
                2
            ),

        "states":
            {
                state:
                    count
                for state, count
                in counts.items()
                if count
            },

        "anchor_count":
            len(
                manifest[
                    "anchors"
                ]
            ),
    }


def update_pack_completion(
    manifest
):
    summary = pack_summary(
        manifest
    )

    if (
        summary["export_ready"]
        ==
        summary["total_assets"]
        and summary[
            "total_assets"
        ] > 0
    ):
        manifest[
            "production"
        ]["status"] = (
            "COMPLETE"
        )

    else:
        manifest[
            "production"
        ]["status"] = (
            "IN_PROGRESS"
        )

    return summary
