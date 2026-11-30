# Skill: Create 3D Asset

## Purpose

Generate a 3D asset from an existing reference image.

Use this skill when the user wants an image converted into a 3D model or game asset.

## Production workflow

Workflow file:

workflows/triposg_production_main.json

Runtime ComfyUI instance:

<TripoSG ComfyUI install>

Runtime port:

8190

## Production model

Model:
VAST-AI/TripoSG

TripoSG is the current production 3D backend.

Do not use Pixal3D.
Pixal3D is not part of the active production pipeline.

## Current tested generation settings

Inference steps:
50

CFG:
7

These settings are production defaults.

Do not change them unless this skill is explicitly updated later.

## Input

Required:

- one reference image

The reference image should represent the object or character as clearly as possible.

Clean subject visibility and clear silhouettes generally improve reconstruction quality.

The current TripoSG workflow includes background-removal preparation before 3D inference.

## Core rule

Generate the highest-quality useful geometry from the provided reference image.

Prefer geometry quality over generation speed.

Do not substitute another 3D model automatically.

## Production outputs

Every successful run produces four GLB variants.

### Master

Purpose:
Highest-detail generated mesh.

Output folder:

workspace/pipeline/output/master

Filename pattern:

<asset_name>_master

Do not simplify this version.

---

### Game High

Target face count:

150000

Output folder:

workspace/pipeline/output/game_150k

Filename pattern:

<asset_name>_150k

Use as the high-quality optimized version.

---

### Game

Target face count:

50000

Output folder:

workspace/pipeline/output/game_50k

Filename pattern:

<asset_name>_50k

This is the default general-purpose game-ready geometry target.

---

### LOD1

Target face count:

15000

Output folder:

workspace/pipeline/output/game_15k

Filename pattern:

<asset_name>_15k

Use as the lightweight LOD version.

## Simplification

The workflow uses LocalSimplifyMesh.

All simplified variants must branch directly from the original master mesh.

Do not simplify sequentially from:

150k -> 50k -> 15k

Correct behavior:

Master
├── 150k
├── 50k
└── 15k

This preserves the best possible geometry at each target.

## Asset naming

Convert user-facing asset names into filesystem-safe lowercase names.

Example:

"Dark Elf Hunter"

becomes:

dark_elf_hunter

The output names then become:

dark_elf_hunter_master
dark_elf_hunter_150k
dark_elf_hunter_50k
dark_elf_hunter_15k

Do not use random or generic names when an asset name is available.

## Editable inputs

The controller may change:

- reference image
- asset name
- output filename prefixes
- seed if the workflow exposes one

The controller must not change:

- TripoSG model
- inference steps
- CFG
- simplification targets
- production workflow structure

unless this skill is explicitly updated later.

## Output format

Primary output format:

GLB

Do not automatically convert to another format unless requested.

## Current production scope

This skill currently covers:

- image preparation
- TripoSG reconstruction
- master GLB export
- 150k simplification
- 50k simplification
- 15k simplification
- deterministic asset naming

This skill does not currently guarantee:

- rigging
- animation
- UV repair
- texture baking
- material authoring
- collision generation
- Godot import
- automatic retopology beyond mesh simplification

Those stages may later be handled by Blender automation and Codex.

## Quality notes

Single-view reconstruction requires the model to infer unseen geometry.

Back-side details may therefore be approximate.

Prefer a clear and representative reference image.

Do not claim that hidden geometry exactly matches reality when it was not visible in the source.

## Routing notes

If the user first needs a new concept image generated, use:

skills/image/generate_image.md

If the image needs editing before 3D reconstruction, use:

skills/image/edit_image.md

If the user only wants the background removed, use:

skills/image/remove_background.md

These skills may later be chained automatically by the controller.

## Failure behavior

If no reference image is available, stop and request one.

If TripoSG, the workflow, or a required custom node is unavailable, report the missing component.

Do not silently fall back to Stable Fast 3D or another model.

Do not report success unless the expected GLB output was actually created.

## Notes

The current TripoSG production pipeline has been tested successfully.

The 150k, 50k, and 15k variants have all been verified to generate correctly.

Further Blender, material, rigging, animation, and game-engine automation will be added later.
