# Skill: Edit Image

## Purpose

Edit an existing image according to a natural-language instruction.

Use this skill when the user provides an image and wants one or more visual aspects changed while preserving everything else as much as possible.

## Production workflow

Workflow file:

workflows/api/image_edit_reference.json

Runtime ComfyUI instance:

<ComfyUI install>

## Model stack

Diffusion model:
qwen_image_edit_2511_int8_convrot.safetensors

Text encoder:
qwen_2.5_vl_7b_fp8_scaled.safetensors

VAE:
qwen_image_vae.safetensors

Lightning LoRA:
Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors

## Core rule

Change only what the user requested.

Everything not requested for modification should be preserved as closely as possible.

## Preservation priority

When relevant, preserve:

- identity
- face
- hairstyle
- skin tone
- body proportions
- pose
- camera angle
- framing
- composition
- lighting direction
- object placement
- background
- clothing
- colors
- linework
- geometry
- visual style

Only modify preservation targets when the user explicitly requests a change to them.

## Natural-language input

The user may describe edits conversationally.

Examples:

"Ändere nur die Kleidung zu dunkler Lederrüstung."

"Mach aus dem Hintergrund einen Wald. Die Figur selbst darf sich nicht verändern."

"Keep the face, hairstyle and pose exactly the same but replace the shirt with medieval clothing."

The controller must separate:

1. what must change
2. what must remain unchanged

Both must be reflected clearly in the edit instruction.

## Prompt construction

The edit prompt should clearly state:

- what the source image contains
- what must be changed
- what must remain preserved
- any requested visual style or material
- any requested lighting or environment changes

Prefer explicit preservation language.

Example structure:

Preserve:
- identity
- face
- hairstyle
- body proportions
- pose
- camera angle

Change:
- clothing into realistic dark medieval leather armor

Keep everything else unchanged.

## Editable inputs

The controller may change:

- edit instruction / prompt
- input image
- seed
- output filename prefix

The controller must not change:

- diffusion model
- text encoder
- VAE
- Lightning LoRA
- production workflow structure

unless this skill is updated later.

## Reference behavior

The input image is the primary visual reference.

Do not reinterpret the entire image as a new generation task.

Do not replace the subject with a different person or character unless explicitly requested.

Do not introduce new objects, clothing, scenery, accessories, text, patterns, or characters unless requested.

## Identity-sensitive edits

If the user wants the same person or character preserved:

- explicitly preserve face
- explicitly preserve hairstyle
- explicitly preserve skin tone
- explicitly preserve body proportions
- explicitly preserve recognizable identity traits

Do not assume that identity preservation happens automatically.

## Structure-sensitive edits

If exact contours, linework, structure, or spatial arrangement are more important than ordinary image editing, route to:

skills/image/control_structure.md

If the source is line art and the task is coloring it, route to:

skills/image/colorize_linework.md

## Quality

Prefer preservation accuracy over creative reinterpretation.

Do not add extra refinement passes unless the workflow or controller explicitly requests them.

## Output

Save the edited image inside the configured Local AI Studio image output structure.

Do not overwrite the source image.

## Failure behavior

If the input image is missing, stop and request an image.

If the production workflow or required model is missing, report the missing component.

Do not silently fall back to text-to-image generation.

## Notes

This skill defines the stable image-editing production path.

Prompt wording and preservation strategies may be refined later without changing the workflow unless necessary.
