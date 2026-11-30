from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
import forge_paths


QC_PYTHON = Path(
    forge_paths.QC_PYTHON
)

STYLE_SCRIPT = Path(
    forge_paths.QC_REWARD_ROOT / "clip_pack_consistency.py"
)


def clip_style_consistency(
    anchor_paths,
    candidate_path
):
    env = os.environ.copy()

    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    command = [
        str(QC_PYTHON),
        str(STYLE_SCRIPT),
        "--anchors",
        *[
            str(path)
            for path in anchor_paths
        ],
        "--candidate",
        str(candidate_path)
    ]

    process = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=env,
        timeout=300
    )

    if process.returncode != 0:
        raise RuntimeError(
            process.stderr
        )

    result = json.loads(
        process.stdout.strip()
    )

    gap = float(
        result["similarity_gap"]
    )

    # Soft gate only.
    if gap <= 0.06:
        status = "STYLE_CONSISTENT"

    elif gap <= 0.15:
        status = "STYLE_REVIEW"

    else:
        status = "STYLE_MISMATCH_REVIEW"

    result["status"] = status

    return result
