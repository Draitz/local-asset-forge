from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median

from PIL import Image


def extract_icon_features(image_path):
    path = Path(image_path)

    with Image.open(path) as image:
        image.load()

        if "A" not in image.getbands():
            raise ValueError(
                f"Alpha channel required: {path}"
            )

        width, height = image.size

        alpha = image.getchannel("A")

        mask = alpha.point(
            lambda value:
                255 if value > 8 else 0
        )

        bbox = mask.getbbox()

        if bbox is None:
            raise ValueError(
                f"No visible content: {path}"
            )

        left, top, right, bottom = bbox

        content_width = right - left
        content_height = bottom - top

        center_x = (
            (left + right) / 2
        ) / width

        center_y = (
            (top + bottom) / 2
        ) / height

        coverage_width = (
            content_width / width
        )

        coverage_height = (
            content_height / height
        )

        coverage_area = (
            content_width
            * content_height
        ) / (
            width * height
        )

        margins = {
            "left": left / width,
            "top": top / height,
            "right": (
                width - right
            ) / width,
            "bottom": (
                height - bottom
            ) / height
        }

        histogram = alpha.histogram()

        total = width * height

        transparent_fraction = (
            sum(histogram[:9])
            / total
        )

        return {
            "path":
                str(path),

            "width":
                width,

            "height":
                height,

            "aspect_ratio":
                width / height,

            "center_x":
                center_x,

            "center_y":
                center_y,

            "coverage_width":
                coverage_width,

            "coverage_height":
                coverage_height,

            "coverage_area":
                coverage_area,

            "margins":
                margins,

            "transparent_fraction":
                transparent_fraction
        }


def median_feature(
    features,
    key
):
    return median(
        feature[key]
        for feature in features
    )


def build_pack_reference(
    anchor_paths
):
    if len(anchor_paths) < 2:
        raise ValueError(
            "At least 2 anchors are required."
        )

    features = [
        extract_icon_features(path)
        for path in anchor_paths
    ]

    widths = {
        feature["width"]
        for feature in features
    }

    heights = {
        feature["height"]
        for feature in features
    }

    if len(widths) != 1 or len(heights) != 1:
        raise ValueError(
            "Anchor canvas sizes are inconsistent."
        )

    return {
        "anchor_count":
            len(features),

        "canvas": {
            "width":
                features[0]["width"],

            "height":
                features[0]["height"]
        },

        "median": {
            "center_x":
                median_feature(
                    features,
                    "center_x"
                ),

            "center_y":
                median_feature(
                    features,
                    "center_y"
                ),

            "coverage_width":
                median_feature(
                    features,
                    "coverage_width"
                ),

            "coverage_height":
                median_feature(
                    features,
                    "coverage_height"
                ),

            "coverage_area":
                median_feature(
                    features,
                    "coverage_area"
                ),

            "transparent_fraction":
                median_feature(
                    features,
                    "transparent_fraction"
                )
        },

        "anchors":
            features
    }


def relative_difference(
    value,
    reference
):
    if reference == 0:
        return (
            0.0
            if value == 0
            else 1.0
        )

    return abs(
        value - reference
    ) / abs(reference)


def evaluate_pack_consistency(
    candidate_path,
    reference
):
    candidate = extract_icon_features(
        candidate_path
    )

    med = reference["median"]

    checks = []


    def add(
        check_id,
        value,
        tolerance,
        passed
    ):
        checks.append(
            {
                "id": check_id,
                "value": value,
                "tolerance": tolerance,
                "passed": passed
            }
        )


    # --------------------------------------------------------
    # CANVAS
    # --------------------------------------------------------

    canvas_ok = (
        candidate["width"]
        ==
        reference["canvas"]["width"]
        and
        candidate["height"]
        ==
        reference["canvas"]["height"]
    )

    add(
        "canvas_size",
        [
            candidate["width"],
            candidate["height"]
        ],
        [
            reference["canvas"]["width"],
            reference["canvas"]["height"]
        ],
        canvas_ok
    )


    # --------------------------------------------------------
    # CENTERING
    # --------------------------------------------------------

    center_distance = math.sqrt(
        (
            candidate["center_x"]
            - med["center_x"]
        ) ** 2
        +
        (
            candidate["center_y"]
            - med["center_y"]
        ) ** 2
    )

    add(
        "subject_center",
        round(center_distance, 4),
        0.06,
        center_distance <= 0.06
    )


    # --------------------------------------------------------
    # SUBJECT SCALE
    # --------------------------------------------------------

    width_diff = relative_difference(
        candidate["coverage_width"],
        med["coverage_width"]
    )

    height_diff = relative_difference(
        candidate["coverage_height"],
        med["coverage_height"]
    )

    area_diff = relative_difference(
        candidate["coverage_area"],
        med["coverage_area"]
    )

    add(
        "coverage_width",
        round(width_diff, 4),
        0.20,
        width_diff <= 0.20
    )

    add(
        "coverage_height",
        round(height_diff, 4),
        0.20,
        height_diff <= 0.20
    )

    add(
        "coverage_area",
        round(area_diff, 4),
        0.30,
        area_diff <= 0.30
    )


    # --------------------------------------------------------
    # EDGE SAFETY
    # --------------------------------------------------------

    smallest_margin = min(
        candidate["margins"].values()
    )

    add(
        "minimum_margin",
        round(smallest_margin, 4),
        0.04,
        smallest_margin >= 0.04
    )


    failed = [
        check
        for check in checks
        if not check["passed"]
    ]

    if not failed:
        status = "CONSISTENT"

    elif len(failed) <= 2:
        status = "REVIEW"

    else:
        status = "REJECT"


    return {
        "version":
            "1.0",

        "stage":
            "pack_consistency",

        "status":
            status,

        "candidate":
            candidate,

        "reference_summary": {
            "anchor_count":
                reference[
                    "anchor_count"
                ],

            "median":
                reference[
                    "median"
                ]
        },

        "checks":
            checks,

        "failed_checks":
            [
                check["id"]
                for check in failed
            ]
    }
