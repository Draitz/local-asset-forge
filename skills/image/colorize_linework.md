# Skill: Colorize Linework

## Purpose

Colorize black-and-white or mostly monochrome line art while preserving the original drawing exactly.

Use this skill when the user wants a line drawing, sketch, or similar artwork turned into a colored reference image.

## Production workflow

Workflow file:

workflows/api/image_linework_colorize.json

Runtime ComfyUI instance:

<ComfyUI install>

## Model stack

Edit model:
qwen_image_edit_2511_int8_convrot.safetensors

Text encoder:
qwen_2.5_vl_7b_fp8_scaled.safetensors

VAE:
qwen_image_vae.safetensors

Lightning LoRA:
Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors

## Current tested workflow behavior

The current production workflow:

1. loads the original linework
2. resizes it to the tested working size
3. sends the resized image to Qwen Image Edit
4. derives a mask from the original linework
5. inverts that mask
6. composites the original linework back over the colored result
7. saves the final image

This preserves the original linework even if the generative model slightly changes details internally.

## Current tested resolution

Input is currently normalized to:

880 x 1184

The original linework, mask, Qwen input, and composite source must use the same dimensions.

Do not change the production resolution automatically until other sizes have been tested.

## Core rule

The original linework is authoritative.

The final output must preserve:

- line placement
- proportions
- spacing
- composition
- open gaps
- negative space
- object boundaries
- overall drawing structure

Do not intentionally redraw, move, duplicate, replace, simplify, or remove original linework.

## Semantic understanding

The model should understand what the drawn elements represent before coloring them.

For example:

- spider webs should remain spider webs
- open web spaces should not become solid surfaces
- ornaments should remain ornaments
- wings should remain wings
- empty areas should not be filled merely because they are enclosed visually

The controller should describe important ambiguous elements explicitly when needed.

## Color and rendering

The user may request:

- natural colors
- fantasy colors
- specific palettes
- realistic light and shadow
- gradients
- ambient occlusion
- material variation
- soft glow
- stylized coloring

The final result should look like a professionally colored reference version of the original drawing.

## Background behavior

The background may be softly colored when requested.

A supported target style is a soft ink-wash look:

- blended pigment-like gradients
- soft atmospheric color washes
- subtle glow
- haze
- tonal variation
- soft transitions

Do not add new background objects, scenery, patterns, or linework unless the user explicitly requests them.

## Prompt behavior

The controller should explicitly instruct the model to:

- analyze and understand the line art before coloring
- preserve the original composition
- preserve open gaps and negative space
- avoid closing or connecting unrelated lines
- avoid inventing new geometry
- avoid duplicate motifs or repeated outlines
- color only the existing illustration

Prompt quality and semantic interpretation are still subject to later refinement.

## Editable inputs

The controller may change:

- input linework image
- coloring instruction / prompt
- seed
- output filename prefix

The controller must not change:

- production model stack
- workflow structure
- resize dimensions
- mask/composite logic

unless this skill is updated later.

## Output

Save the final colorized image inside the configured Local AI Studio image output structure.

Do not overwrite the original linework.

## Known limitations

The current workflow has been proven to preserve the linework technically.

However:

- color choice may require prompt refinement
- ambiguous line-art elements may still be misunderstood
- some structures such as spider webs may require explicit semantic descriptions
- specialized line-art coloring models or nodes may be evaluated later

These are quality-tuning issues, not blockers for the current production workflow.

## Routing notes

If the user wants ordinary editing of a normal image, use:

skills/image/edit_image.md

If exact structure preservation is needed for a non-line-art image, use:

skills/image/control_structure.md

If the user only wants higher resolution after coloring, use:

skills/image/upscale_image.md

## Failure behavior

If no input linework is available, stop and request one.

If the production workflow or model stack is missing, report the missing component.

Do not silently fall back to ordinary text-to-image generation.

## Notes

The current workflow is considered technically functional.

Prompt engineering, palette control, semantic interpretation, and possible specialized line-art tools will be refined later.

