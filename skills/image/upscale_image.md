# Skill: Upscale Image

## Purpose

Increase the resolution of an existing image while preserving the original visual content.

Use this skill when the user wants an image enlarged, sharpened, or prepared at a higher resolution.

## Production workflow

Workflow file:

workflows/api/image_upscale_general.json

Runtime ComfyUI instance:

<ComfyUI install>

## Model

Upscale model:
RealESRGAN_x4plus.pth

## Core rule

Upscale the image only.

Do not redesign, redraw, recolor, relight, restyle, or reinterpret the image.

Preserve the original composition and visual content.

## Natural-language input

Examples:

"Mach das Bild größer."

"Skaliere das Bild hoch."

"Mach daraus eine hochauflösende Version."

"Upscale this image."

## Editable inputs

The controller may change:

- input image
- output filename prefix

The controller must not change:

- upscale model
- workflow structure

unless this skill is updated later.

## Output behavior

The current production workflow uses a 4x upscale model.

The output resolution is therefore expected to be approximately four times the input dimensions in width and height.

Do not apply repeated upscaling passes automatically.

Do not chain multiple upscale models unless explicitly defined later.

## Preservation

Preserve:

- composition
- colors
- linework
- subject identity
- geometry
- object placement
- lighting
- visual style

Minor sharpening or restoration introduced by the upscale model is acceptable.

## Routing notes

If the user wants an image visually changed, use:

skills/image/edit_image.md

If the user wants line art colored before upscaling, use:

skills/image/colorize_linework.md

Upscaling may later be used as a final refinement stage in chained workflows.

## Output

Save the upscaled image inside the configured Local AI Studio image output structure.

Do not overwrite the original source image.

## Failure behavior

If no input image is available, stop and request one.

If RealESRGAN_x4plus.pth or the production workflow is missing, report the missing component.

Do not silently substitute another upscale model.

## Notes

This skill defines the current tested general-purpose upscale production path.

Additional upscale models may be added later for specialized tasks.
