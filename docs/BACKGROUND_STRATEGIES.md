# Experimental background strategies

Generation Recipe -> Background Strategy Resolver -> explicit Finalization plan:

```text
Generation Recipe + Workflow capabilities + Asset Type policy + actual source
                                |
                  Background Strategy Resolver
                     |          |          |        |
                native_alpha  controlled  semantic   none
                              _solid      _removal
                                           BiRefNet
                                |
                         future Finalization
```

**BiRefNet is a specialized capability for semantic/complex removal, not a
universal default in the new resolver.** The existing production
`plan_finalization/run_finalization` remains unchanged and still executes its
frozen BiRefNet contract. No old session/run, approval or validation is migrated.

## Small optional capability contract

`background_strategy.capabilities(recipe, workflow)` inherits optional
`background_capabilities` from the workflow registry and overlays optional recipe
policy. No new model/type catalogue exists. Generation recipes themselves were
not edited. Legacy entries without these fields remain valid and unknown
capabilities are not treated as proven support.

Fields: `output_channels` (RGB/RGBA/unknown), `native_alpha_supported` and
`controlled_background_supported` (boolean/unknown),
`expected_generation_background` (controlled_solid/complex/transparent/unspecified),
`preferred_background_removal_method`, `fallback_method`, `transparency_risk`.
Only `semantic_removal` is an executable-method fallback proposal in v1;
null means no automatic fallback. No fallback executes a model.

The four registered generation/edit workflows now declare RGB, no native alpha,
and support for explicitly controlled-background work. Their expected background
remains **unspecified**: neither a workflow template nor a transparent-background
prompt guarantees a generated background. Controlled support is an eligibility
flag, not a universal success claim. The existing BiRefNet registry entry and all
workflow graphs remain byte-identical; payloads for all five registered workflows
remain identical with and without the new capability metadata.

Recipe overrides cannot invent native alpha against a known RGB-only workflow.
Asset Types may later provide optional `background_policy` fields:
`desired_background` (transparent/retain), `generation_background`,
`preferred_background_removal_method`, `transparency_risk`. No production Type
was edited. Explicit call arguments override policy; no anatomy or Potion rules.

## Resolver

`resolve_background_strategy(source_path, recipe=..., workflow=..., asset_type=...,
desired_background=..., background_context=..., transparency_risk=...)` is
read-only. Source metadata and SHA256 are derived from the same file bytes.

1. Requested background retention -> `none`.
2. Actual nonempty alpha with a substantially transparent border -> `native_alpha`
   (reuse existing alpha; never just trust the RGBA file mode).
3. Explicit controlled-background context, permitted capability and a suitable
   actual border -> `controlled_solid`. Flood/foreground suitability must still
   pass during execution; border homogeneity alone is not object recognition.
4. Declared complex background or explicit semantic preference ->
   `semantic_removal` if the registered method is available.
5. Unsuitable controlled input -> REVIEW, or the explicitly configured semantic
   fallback with a recorded reason. Glass alone never triggers a semantic switch.
6. Missing intent, unusable nonopaque alpha or unknown opaque legacy context ->
   unresolved REVIEW, not a silent BiRefNet default.

`native_alpha` names the no-removal/reuse strategy, not a declaration that the
generative model created alpha. `native_generation_verified` is true only with
matching declared native support and a usable actual artifact. Existing alpha
from postprocessing/unknown provenance can still be preserved, but its origin is
explicitly flagged and no native-generation capability is claimed. Empty alpha
and an all-255 channel are not usable transparency. These pixel checks do not
prove semantic segmentation correctness.

Availability here means the semantic workflow is registered, not that GPU,
server, weights and queue have passed a live preflight. Planning never loads a
model. Any future execution still needs normal gates and explicit authorization.

## Read-only Finalization planning

```python
from finalize_asset import plan_background_strategy

proposal = plan_background_strategy(
    session_id, candidate_id,
    desired_background="transparent",
    background_context="controlled_solid",
    transparency_risk="translucent_subject",
)
```

This applies the existing current-validation/Approved-Type/source-hash gate and
returns a proposal without writing a run, payload or session. Recorded generation
recipe identity is authoritative; it cannot be replaced by a caller override.
Recipe/workflow snapshot digests, source channels/format/hash and Type identity
are retained. **Do not pass this to `run_finalization` as a new execution plan.**
Dispatch, persistence and resume for alternate strategies are a later explicit
integration task. The existing BiRefNet run APIs are unchanged.

## Controlled matting

`controlled_background.matte_controlled(source, ControlledConfig(...),
transparency_risk=...)` returns a separate RGBA image, diagnostic metadata and
binary/soft-zone masks. Unsupported inputs return None/NOT_APPLICABLE. No I/O,
model, global color-key deletion or automatic pipeline activation occurs.

- Median RGB over four canvas-border strips; per-channel variance and per-side
  inlier fractions. Each side must pass. Homogeneous colored backgrounds work;
  heterogeneous borders or existing transparency are rejected.
- A color-distance foreground barrier gets a bounded one-pixel closing solely
  to seal small gaps. No global erosion of the object or invented stroke.
- Four-connected flood from the canvas exterior removes only reachable
  background. Enclosed white highlights/interior regions remain opaque.
- Soft alpha is restricted to a two-pixel exterior-facing foreground band.
  Mixed colors are projected onto a nearby secure-foreground/background color
  segment. Local anchor distance and residual checks limit uncertain fits.
  Unsupported edge fits retain source pixels and produce a review warning.
- Optional, bounded unmix only changes partially transparent pixels in that
  band. Opaque/safe foreground RGB is unchanged. It uses encoded RGB, not a
  physically exact, linear-light matting solution. All RGB changes are logged.
- No retained foreground pixel is made fully transparent by softening. Only the
  exterior flood may set alpha=0; an enclosed transparency check rejects errors.

Small-gap protection has finite scope. Wider/open outlines, fine hair, intentional
apertures, very low-contrast white subjects and complex backgrounds are not
universally solved. A uniform canvas border is necessary but not sufficient for
safe controlled matting without explicit generation intent and visual review.
Closing can retain a few background-like boundary pixels; these are visible
review evidence, not silently corrected with additional parameter sweeps.

`transparency_risk`: none / edge_only / translucent_subject / emissive_subject.
Translucent or emissive sources receive REVIEW warnings. Their interior RGB may
already contain the original background; exterior extraction does not recover
physical glass, smoke, glow or flame transparency. Do not automatically prefer
BiRefNet merely because such a material exists.

## Metadata / artifact responsibility

Resolver and result expose strategy ID/version, source channels/hash, capability
snapshot, estimated background, suitability/confidence (uncalibrated heuristic),
alpha method, transparency risk, diagnostic metrics and fallback reason.
The image function cannot know a saved PNG's hash: the caller must save separately,
reload, verify, and record `output_sha256`, alpha SHA256, masks/parameters and RGB
audit. Technical SUCCEEDED/PASS remains separate from REVIEW warnings and human
approval. No source overwrite and no implicit candidate registration.

## Read-only native-alpha audit, 2026-09-26

Scope: all current relevant 2D API graphs under `projects/asset_pipeline/workflows`
plus local node implementations. No graph edits or inference. SaveImage and
SaveImageAdvanced can preserve supplied RGB/RGBA, but cannot invent alpha.
LoadImage emits RGB plus a separate mask; merely loading a transparent PNG does
not preserve alpha through the RGB/VAE path.

| Workflow | Actual graph/channel contract | Alpha origin |
|---|---|---|
| Registered `sdxl_lora` | SDXL VAE -> SaveImage, RGB; existing c002 PNG confirms RGB | none |
| Registered `sdxl_img2img` | LoadImage RGB -> SDXL VAE -> SaveImage, RGB | none |
| Registered `qwen_image_edit_2511` | ordinary Qwen VAE, three output channels -> SaveImageAdvanced; c027 RGB | none |
| Registered `qwen_masked_edit_v1` | ordinary Qwen RGB raw + LoadImage RGB parent -> ImageCompositeMasked; c041 RGB | mask controls edit area, not transparency |
| Registered `image_background_remove` | RemoveBackground mask -> InvertMask -> JoinImageWithAlpha -> SaveImage, RGBA | BiRefNet postprocessing |
| `api/image_generate_base.json` | Z-Image / ae.safetensors -> RGB decoder -> SaveImage | none |
| `api/image_control_structure.json` | ordinary Qwen VAE -> RGB -> SaveImage | none |
| `api/image_linework_colorize.json` | Qwen RGB plus RGB linework/composite -> SaveImageAdvanced | no joined alpha |
| `api/image_upscale_general.json` | LoadImage RGB -> upscaler -> SaveImage | input alpha is not rejoined |
| `api/image_layer_decompose.json` | Qwen Image Layered + layered VAE with **four** input/output channels -> VAEDecode -> SaveImage | native model-decoded RGBA layers are structurally supported |

Important exception: the existing Layer-Decompose workflow is genuinely
four-channel-capable; it is **not** a registered Asset Forge generation recipe.
The audit does not certify layer quality, usable alpha, identity preservation or
runtime readiness, and does not enable that workflow in routing.

The channel distinction was verified using local `comfy/sd.py` and only bounded
safetensors JSON headers: layered VAE encoder input/decoder output = 4/4;
ordinary Qwen = 3/3; ae decoder output = 3. Only about 68 KB of metadata were read,
no tensor data loaded or weights hashed, and no model instantiated. Header
provenance is saved with the experiment. This is a structural capability audit,
not a live benchmark. A prompt saying "transparent background" proves none of it.

Local implementation evidence: `apps/comfyui/nodes.py` (LoadImage, VAEDecode,
SaveImage), `comfy_extras/nodes_images.py` (SaveImageAdvanced),
`nodes_compositing.py` (JoinImageWithAlpha), `nodes_mask.py` (ImageCompositeMasked),
`nodes_qwen.py` (layered latent), `comfy/sd.py` (VAE channel detection) and
`comfy/ldm/wan/vae.py` (configurable image channels).

## Offline c041 evidence

`workspace/pipeline/experiments/controlled_background_c041_20260926_113908_db11106b/REPORT.md`

Controlled output preserves 99.998% measured source-outline coverage, zero lost
outline pixels and the source median/p10/p90 of 6.50/5.50/7.00 px. Technical QC
passes. Interior glass remains an opaque rendering with baked-in illumination,
not recovered physical transparency. No production default or approval is set.
