# Skill: Control Structure

## Purpose

Use a reference image to strongly guide the structure, pose, silhouette, contours, composition, and spatial arrangement of a newly generated image.

This skill uses Canny-based structural control.

## Production workflow

Workflow file:

workflows/api/image_control_structure.json

Runtime ComfyUI instance:

<ComfyUI install>

## Model stack

Diffusion model:
qwen_image_2512_fp8_e4m3fn.safetensors

Text encoder:
qwen_2.5_vl_7b_fp8_scaled.safetensors

VAE:
qwen_image_vae.safetensors

ControlNet:
Qwen-Image-2512-Fun-Controlnet-Union-2602.safetensors

## Current tested control mode

Canny edge / structure control.

Tested values:

- Canny low threshold: 0.33
- Canny high threshold: 0.35
- ControlNet strength: 1.0

## Use this skill when

Use control_structure when the user wants to preserve:

- pose
- silhouette
- major contours
- composition
- framing
- spatial arrangement
- relative object placement

Examples:

- "Nutze diese Pose als Referenz."
- "Behalte die Silhouette bei."
- "Erzeuge ein neues Bild mit derselben Komposition."
- "Nutze dieses Bild als Strukturvorlage."

## Do not use this skill when

Do not use control_structure when:

- the same person's identity must be preserved accurately
- facial identity must remain unchanged
- ethnicity, age, or individual facial traits must remain reliable
- the original image should only receive a targeted edit
- the user mainly wants to modify clothing, background, lighting, or another isolated property while preserving the person

In those cases, prefer:

skills/image/edit_image.md

## Known limitation: identity drift

This skill preserves structure better than identity.

During testing, the workflow successfully preserved the overall portrait structure, camera framing, silhouette, and pose, but significantly changed the person's facial identity and appearance.

Faces may change in:

- facial proportions
- individual facial traits
- apparent ethnicity
- age
- hair or beard details
- other identity-specific characteristics

Therefore:

control_structure must not be treated as an identity-preservation workflow.

## Core rule

Structure has priority over identity.

Do not promise that the same person will remain recognizable.

If the user requests both:

- strong pose / structure preservation
- and strong identity preservation

the current production workflow is not sufficient by itself.

A combined identity + structure workflow may be added later.

## Natural-language input

The user provides:

- one reference image
- one description of the desired result

The description may change:

- clothing
- material
- environment
- lighting
- colors
- visual style
- scene content

while the structural reference guides the image layout.

## Editable inputs

The controller may change:

- reference image
- positive instruction / prompt
- seed
- output filename prefix

The controller must not automatically change:

- Canny thresholds
- ControlNet strength
- diffusion model
- text encoder
- VAE
- ControlNet model
- production workflow structure

unless this skill is updated after further testing.

## Current limitations

This workflow is not currently registered as:

- OpenPose control
- depth control
- normal-map control
- facial landmark control
- segmentation control
- identity-reference control

Do not claim those capabilities.

## Routing summary

control_structure:
Structure / pose / composition preservation

edit_image:
Existing image / identity preservation and targeted edits

generate_image:
New image without a required structural reference

## Output

Save the generated image inside the configured Local AI Studio image output structure.

Do not overwrite the source image.

## Status

Technically tested successfully.

Integration approved.

Known limitation:
identity and facial appearance may drift substantially.

## Notes

The workflow is considered production-usable for structural guidance.

Identity-preserving structure control may be added later with additional models or reference mechanisms.
