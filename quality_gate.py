from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from image_qc import technical_qc
from image_visual_qc import visual_qc
import forge_paths


ROOT = Path(__file__).resolve().parent

REWARD_PYTHON = Path(
    forge_paths.QC_PYTHON
)

REWARD_SCRIPT = Path(
    forge_paths.QC_REWARD_ROOT / "reward_ranker.py"
)


SEMANTIC_THRESHOLDS = {
    "correctness_score": 65,
    "subject_correctness": 70,
    "requested_properties": 60,
    "artifact_quality": 60,
}


def semantic_gate(
    visual_result
):
    reasons = []

    scores = visual_result.get(
        "scores",
        {}
    )

    correctness = float(
        visual_result.get(
            "correctness_score",
            0
        )
    )

    if (
        correctness
        <
        SEMANTIC_THRESHOLDS[
            "correctness_score"
        ]
    ):
        reasons.append(
            "correctness_score"
        )

    for criterion in [
        "subject_correctness",
        "requested_properties",
        "artifact_quality",
    ]:

        value = float(
            scores.get(
                criterion,
                0
            )
        )

        minimum = (
            SEMANTIC_THRESHOLDS[
                criterion
            ]
        )

        if value < minimum:
            reasons.append(
                criterion
            )

    hard_fails = (
        visual_result.get(
            "triggered_hard_fails",
            []
        )
    )

    if hard_fails:
        reasons.extend(
            f"hard_fail:{flag}"
            for flag in hard_fails
        )

    return {
        "passed":
            not reasons,

        "reasons":
            reasons
    }


def reward_rank(
    prompt,
    image_paths
):

    if not REWARD_PYTHON.exists():
        raise FileNotFoundError(
            f"Reward Python missing: "
            f"{REWARD_PYTHON}"
        )

    if not REWARD_SCRIPT.exists():
        raise FileNotFoundError(
            f"Reward script missing: "
            f"{REWARD_SCRIPT}"
        )

    env = os.environ.copy()

    env[
        "HF_HUB_OFFLINE"
    ] = "1"

    env[
        "TRANSFORMERS_OFFLINE"
    ] = "1"

    command = [
        str(REWARD_PYTHON),
        str(REWARD_SCRIPT),
        "--prompt",
        prompt,
        "--images",
        *[
            str(path)
            for path in image_paths
        ]
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=env,
        timeout=600
    )

    if result.returncode != 0:
        raise RuntimeError(
            "ImageReward failed:\n"
            + result.stderr
        )

    content = result.stdout.strip()

    if not content:
        raise RuntimeError(
            "ImageReward returned no JSON."
        )

    return json.loads(
        content
    )


def evaluate_candidates(
    image_paths,
    context,
    reward_prompt=None
):

    classification = (
        context.get(
            "classification"
        )
        or {}
    )

    asset_type = (
        classification.get(
            "asset_type"
        )
    )

    if not asset_type:
        raise ValueError(
            "asset_type missing."
        )

    reward_prompt = (
        reward_prompt
        or context.get(
            "user_request"
        )
        or ""
    ).strip()

    reports = []

    reward_candidates = []

    # ========================================================
    # GATE 1 + 2
    # ========================================================

    for image_path in image_paths:

        technical = technical_qc(
            image_path,
            asset_type
        )

        report = {
            "path":
                str(image_path),

            "technical_qc":
                technical,

            "visual_qc":
                None,

            "semantic_gate":
                None,

            "candidate_status":
                None
        }

        if (
            technical["status"]
            != "PASS"
        ):

            report[
                "candidate_status"
            ] = "REJECT_TECHNICAL"

            reports.append(
                report
            )

            continue

        visual = visual_qc(
            image_path,
            context
        )

        semantic = semantic_gate(
            visual
        )

        report[
            "visual_qc"
        ] = visual

        report[
            "semantic_gate"
        ] = semantic

        if not semantic["passed"]:

            report[
                "candidate_status"
            ] = "REJECT_SEMANTIC"

            reports.append(
                report
            )

            continue

        report[
            "candidate_status"
        ] = "RANKING_ELIGIBLE"

        reward_candidates.append(
            str(image_path)
        )

        reports.append(
            report
        )

    # ========================================================
    # GATE 3 – RELATIVE REWARD RANKING
    # ========================================================

    reward_result = None

    if reward_candidates:

        reward_result = reward_rank(
            reward_prompt,
            reward_candidates
        )

        reward_by_path = {
            candidate["path"]:
                candidate
            for candidate in reward_result[
                "candidates"
            ]
        }

        for report in reports:

            ranked = reward_by_path.get(
                report["path"]
            )

            if ranked:
                report[
                    "image_reward"
                ] = ranked

                report[
                    "candidate_status"
                ] = (
                    "HUMAN_REVIEW_CANDIDATE"
                )

    survivors = [
        report
        for report in reports
        if report.get(
            "image_reward"
        )
    ]

    survivors.sort(
        key=lambda report:
            report[
                "image_reward"
            ]["rank"]
    )

    return {
        "version":
            "1.0",

        "stage":
            "asset-forge_quality_gate",

        "asset_type":
            asset_type,

        "reward_prompt":
            reward_prompt,

        "status":
            (
                "HUMAN_REVIEW_REQUIRED"
                if survivors
                else
                "NO_VALID_CANDIDATES"
            ),

        "candidate_count":
            len(image_paths),

        "survivor_count":
            len(survivors),

        "ranked_candidates":
            [
                {
                    "rank":
                        report[
                            "image_reward"
                        ]["rank"],

                    "path":
                        report["path"],

                    "reward_score":
                        report[
                            "image_reward"
                        ][
                            "reward_score"
                        ]
                }
                for report in survivors
            ],

        "reports":
            reports,

        "final_approval":
            False,

        "final_approval_source":
            "human_required"
    }
