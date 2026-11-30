"""Central place for every filesystem location the pipeline uses.

Nothing is hard-coded to one machine. Each location can be overridden with an
environment variable; the defaults keep all generated data inside ./workspace.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


# Generated data, sessions, packs and ComfyUI API workflows live here.
WORKSPACE = _env_path("ASSET_FORGE_HOME", REPO_ROOT / "workspace")
PIPELINE_ROOT = WORKSPACE / "pipeline"
PROJECT_ROOT = WORKSPACE / "project"

# Skill instructions, ComfyUI API workflows and presets shipped with the repository.
WORKFLOWS_ROOT = REPO_ROOT / "workflows"
SPECIALIZATION_ROOT = REPO_ROOT / "specialization"
SKILLS_ROOT = REPO_ROOT / "skills"
CONFIG_ROOT = REPO_ROOT / "config"

# Input folders of the local ComfyUI and TripoSG installations.
COMFYUI_INPUT = _env_path("COMFYUI_INPUT_DIR", WORKSPACE / "comfyui-input")
TRIPOSG_INPUT = _env_path("TRIPOSG_INPUT_DIR", WORKSPACE / "triposg-input")

# Optional CLIP-based scoring helpers (separate Python environment).
QC_REWARD_ROOT = _env_path("QC_REWARD_DIR", REPO_ROOT / "qc_reward")
QC_PYTHON = _env_path("QC_REWARD_PYTHON", Path(sys.executable))
