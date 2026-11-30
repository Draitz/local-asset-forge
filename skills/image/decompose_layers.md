# Skill: Decompose Layers

## Purpose

Decompose an existing image into separate visual layers or components.

Use this skill when the user wants foreground, background, objects, or visual parts separated for further editing or asset work.

## Production workflow

Workflow file:

workflows/api/image_layer_decompose.json

Runtime ComfyUI instance:

<ComfyUI install>

## Model stack

Diffusion model:
qwen_image_layered_fp8mixed.safetensors

Text encoder:
qwen_2.5_vl_7b_fp8_scaled.safetensors

VAE:
qwen_image_layered_vae.safetensors

## Production mode

Use the FP8mixed workflow path only.

Do not use the removed BF16 test branch.

## Core rule

Decompose the existing image.

Do not redesign or reinterpret the image unless explicitly requested.

Preserve the visual content of the source as closely as possible.

## Natural-language input

Examples:

"Zerlege das Bild in Ebenen."

"Trenne Vordergrund und Hintergrund."

"Trenne die Figur vom Hintergrund und den restlichen Elementen."

"Split this image into editable layers."

## Prompt behavior

The optional prompt should describe the overall content of the source image.

It may help the model understand:

- foreground subject
- background
- partially hidden elements
- major objects
- scene relationships

The prompt is not intended to micromanage the semantic content of every individual output layer.

Do not invent hidden objects or scene content unless explicitly requested.

## Editable inputs

The controller may change:

- input image
- descriptive prompt
- seed
- number of requested layers, if exposed by the production workflow
- output filename prefix

The controller must not change:

- diffusion model
- text encoder
- VAE
- workflow structure

unless this skill is updated later.

## Resolution

The production workflow currently scales the input to a maximum dimension appropriate for the model.

Do not increase resolution blindly.

Higher resolution may increase memory use and generation time significantly.

## Output

Save the decomposed image layers inside the configured Local AI Studio image output structure.

Do not overwrite the original source image.

Preserve alpha transparency where the workflow provides it.

## Routing notes

If the user only wants the background removed, use:

skills/image/remove_background.md

If the user wants the image edited rather than separated into layers, use:

skills/image/edit_image.md

## Quality

Prefer clean separation and source fidelity over creative reinterpretation.

Layer boundaries should correspond to meaningful parts of the source image whenever possible.

## Failure behavior

If no input image is available, stop and request one.

If the FP8mixed layered model or workflow is missing, report the missing component.

Do not silently switch to the BF16 model or another decomposition model.

## Notes

This skill defines the tested FP8mixed production path for Qwen Image Layered.

Layer quality and decomposition strategy may be refined later after practical testing.
