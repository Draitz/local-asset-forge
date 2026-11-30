from __future__ import annotations

from pack_consistency import (
    build_pack_reference,
    evaluate_pack_consistency,
)

from pack_style_consistency import (
    clip_style_consistency,
)


def evaluate_pack_consistency_v2(
    candidate_path,
    anchor_paths
):
    reference = build_pack_reference(
        anchor_paths
    )

    geometry = (
        evaluate_pack_consistency(
            candidate_path,
            reference
        )
    )

    style = clip_style_consistency(
        anchor_paths,
        candidate_path
    )

    # Geometry remains the hard gate.
    if geometry["status"] == "REJECT":
        final_status = "REJECT"

    elif (
        geometry["status"] == "REVIEW"
        or
        style["status"]
        != "STYLE_CONSISTENT"
    ):
        final_status = "REVIEW"

    else:
        final_status = "CONSISTENT"

    return {
        "version": "2.0",

        "stage":
            "pack_consistency",

        "status":
            final_status,

        "geometry":
            geometry,

        "visual_style":
            style,

        # CLIP alone is never allowed
        # to hard-reject an asset.
        "style_is_soft_gate":
            True
    }
