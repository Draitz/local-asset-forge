# Skill: Remove Background

## Purpose

Remove the background from an existing image and return the foreground subject with transparency.

Use this skill when the user wants an object, person, character, or asset isolated from its background.

## Production workflow

Workflow file:

workflows/api/image_background_remove.json

Runtime ComfyUI instance:

<ComfyUI install>

## Model

Background removal model:
BiRefNet

## Core rule

Remove the background only.

Preserve the foreground subject as accurately as possible.

Do not redesign, redraw, recolor, relight, reshape, or reinterpret the subject.

## Preserve

Preserve:

- subject shape
- silhouette
- colors
- linework
- fine details
- clothing
- hair
- accessories
- object geometry
- transparency around the subject

## Edge handling

Prefer clean subject edges.

Preserve fine structures where possible, including:

- hair strands
- thin fabric
- small accessories
- narrow object parts
- line-art details

Do not intentionally cut away foreground details.

## Natural-language input

Examples:

"Entferne den Hintergrund."

"Stell die Figur frei."

"Mach den Hintergrund transparent."

"Remove the background and keep only the object."

## Editable inputs

The controller may change:

- input image
- output filename prefix

The controller must not change:

- production model
- workflow structure

unless this skill is updated later.

## Output

Return an image with transparent background.

Use PNG or another format that preserves alpha transparency.

Save the result inside the configured Local AI Studio image output structure.

Do not overwrite the original source image.

## Routing notes

If the user wants the background replaced with another environment rather than removed, use:

skills/image/edit_image.md

If background removal is only one stage of a later 3D asset workflow, this skill may later be chained before:

skills/3d/create_3d_asset.md

## Failure behavior

If no input image is available, stop and request one.

If the BiRefNet workflow or model is missing, report the missing component.

Do not silently replace BiRefNet with another background-removal model.

## Notes

This skill defines the current tested background-removal production path.

Quality improvements may be added later without changing the basic task definition.
