# Skill: Generate Image

## Purpose

Create a new image from a natural-language text description.

This skill is for text-to-image generation only.

Use this skill when the user wants a completely new image and no existing image must be edited.

## Production workflow

Workflow file:

workflows/api/image_generate_base.json

Runtime ComfyUI instance:

<ComfyUI install>

## Model stack

Diffusion model:
z_image_turbo_int8_convrot.safetensors

Text encoder:
qwen_3_4b.safetensors

VAE:
ae.safetensors

## Fixed production settings

Resolution:
1024 x 1024 by default

Sampler:
res_multistep

Scheduler:
simple

Steps:
8

CFG:
1

Model sampling:
AuraFlow shift 3

These settings are production defaults.

Do not change them unless the controller explicitly exposes a quality or format option that permits it.

## Editable inputs

The controller may change:

- positive prompt
- negative prompt
- seed
- width
- height
- output filename prefix

The controller must not change:

- diffusion model
- text encoder
- VAE
- sampler
- scheduler
- steps
- CFG
- model sampling mode

unless this skill is updated later.

## Natural-language input

The user may describe the desired image in normal conversational language.

Example:

"Ich will einen Jäger, Mitte 20, in dunklen Elfenklamotten, Kapuze im Gesicht, Bogen auf dem Rücken, auf einem Knie kniend, mit der Hand an einem Baum, im Hintergrund ein Wald."

The controller must preserve all important user constraints.

Extract and preserve:

- subject
- age or age range
- appearance
- clothing
- pose
- held or worn objects
- environment
- camera framing if specified
- lighting
- mood
- art style
- composition
- important exclusions

Do not simplify away important details.

## Prompt handling

The controller should transform the user's description into a clear model-ready prompt.

The prompt should describe:

- main subject first
- pose and body orientation
- clothing and equipment
- environment
- lighting
- mood
- visual style
- image quality details

Do not add unrelated objects, characters, scenery, props, or effects.

Do not change the user's requested gender, age range, clothing concept, pose, or environment.

## Negative prompt

Use a negative prompt when helpful.

The negative prompt should focus on technical and structural problems such as:

- bad anatomy
- malformed hands
- extra fingers
- duplicate limbs
- distorted face
- blurry image
- low detail
- unintended objects
- broken composition

Do not use negative prompts to contradict requested content.

## Output

Generate at least one image.

Default output should be stored inside the configured Local AI Studio image output structure.

The final GUI/controller may later support:

- multiple variants
- quick / standard / quality presets
- automatic refinement
- automatic upscaling

These features are not assumed unless explicitly implemented.

## Failure behavior

If the production workflow or required model is missing, stop and report the missing component.

Do not substitute another model automatically.

Do not invent unavailable workflow parameters.

## Notes

This skill defines the stable production path.

Prompt quality and style tuning may be refined later without changing the underlying workflow unless necessary.
