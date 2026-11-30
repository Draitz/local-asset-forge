# Local Asset Forge

**An experimental, fully local pipeline that turns a text request into game-ready 2D assets (and optionally a 3D model), with automated quality control and explicit human approval.**

Everything runs on your own machine: [ComfyUI](https://github.com/comfyanonymous/ComfyUI) renders the images, a local vision LLM served by [Ollama](https://ollama.com) plans and checks the work, and plain Python ties it together. No cloud APIs, no uploads.

> **Status: research prototype, paused.** Generating good *images* worked well. Turning them into *consistent, production-ready assets* turned out to be the hard part. This repository documents both what was built and what was learned. See [Lessons learned](#lessons-learned).

---

## What it does

```text
"a green healing potion, dark fantasy, inventory icon"
        │
        ▼
 ┌──────────────┐   local vision LLM (Ollama)
 │  Controller  │── classifies the request → asset type, theme, style
 └──────┬───────┘   routes to a skill + model, composes the prompt
        ▼
 ┌──────────────┐   ComfyUI API workflows
 │  Executors   │── generate · edit · control structure · upscale
 └──────┬───────┘   remove background · split into layers · colorize linework
        ▼
 ┌──────────────┐
 │  Validation  │── technical QC (Pillow) + semantic QC (local Qwen-VL)
 └──────┬───────┘   PASS / REVIEW / FAIL, never auto-approves
        ▼
 ┌──────────────┐
 │ Finalization │── background strategy, edge matting, outline preservation
 └──────┬───────┘
        ▼
 ┌──────────────┐
 │ Series / Pack│── approved asset types, consistent series, style checks
 └──────┬───────┘
        ▼
   optional: image → 3D model (TripoSG)
```

## Highlights

- **Skill-based routing:** a local LLM reads the request and picks one of eight skills (generate, edit, control structure, remove background, decompose layers, upscale, colorize linework, create 3D asset). Each skill is a Markdown instruction file in [`skills/`](skills) bound to a ComfyUI API workflow in [`workflows/`](workflows).
- **Model router:** chooses the image model per task, theme and style from a registry (SDXL, Flux 2 Klein, SD 3.5, Illustrious, Z-Image and LoRAs) instead of one model for everything. See [`config/model_registry.json`](config/model_registry.json) and [`specialization/`](specialization).
- **Two independent axes:** *execution status* (did the job run?) is kept separate from *validation status* (is the result good?). A successful render can still be REVIEW or FAIL.
- **Semantic validation:** a local vision model checks type-specific requirements with a strict JSON contract, and recorded responses can be replayed offline and verified by SHA-256.
- **Background strategies:** native alpha, controlled solid-background matting, semantic removal (BiRefNet) or none, chosen from workflow capabilities and asset-type policy.
- **Human in the loop:** asset types and outputs are only approved through an explicit `human_approval` record. Nothing approves itself.
- **Crash-safe sessions:** OS-level session locks, resumable runs, hash-bound plans and tamper checks.
- **369 automated tests** that run offline, without GPU, models or ComfyUI.

## Lessons learned

The most valuable result of this project is knowing *where* local generative pipelines break.

1. **Images are easy, assets are not.** Single images looked great. A *set* of icons with the same outline weight, lighting, framing and palette did not stay consistent without heavy constraints, so I added pack-level style and outline consistency checks.
2. **Generic background removal destroys stylized art.** On a hand-outlined potion icon, BiRefNet kept only **36 %** of the drawn outline. A deterministic "controlled solid background" matting step (generate on a known flat background, flood-fill from the border, soft alpha only in a 2 px band) kept **99.99 %** with zero changed opaque pixels. See [`docs/BACKGROUND_STRATEGIES.md`](docs/BACKGROUND_STRATEGIES.md).
3. **Transparency cannot be recovered after the fact.** Glass and liquids rendered on a background have that background baked in. This needs native alpha generation, not post-processing.
4. **An LLM judge needs a contract.** Free-text quality feedback was unusable. Typed requirements, strict JSON responses, confidence values and an `UNRESOLVED` state made semantic QC reproducible.
5. **Never let the pipeline approve itself.** Separating "ran successfully" from "is good" and requiring explicit human approval prevented silently shipping broken assets.

## Repository layout

| Path | Contents |
|---|---|
| `controller.py`, `model_router.py`, `prompt_*.py`, `image_*.py` | Request classification, routing and prompt composition |
| `executor_*.py`, `comfy_executor.py` | One executor per pipeline step, talking to the ComfyUI HTTP API |
| `production_session.py`, `preview_runner.py`, `refine_runner.py`, `precision_edit.py`, `series_production.py` | Sessions, previews, refinement, masked edits and series production |
| `asset_validation.py`, `semantic_validation.py`, `quality_gate.py`, `validation_replay.py` | Technical and semantic QC |
| `finalize_asset.py`, `background_strategy.py`, `controlled_background.py`, `edge_*.py`, `outline_consistency.py` | Finalization and matting |
| `pack_*.py` | Asset packs and style consistency |
| `skills/` | Skill instructions used by the router |
| `workflows/` | ComfyUI API workflows for every step |
| `specialization/` | Presets for asset types, styles, themes, prompt profiles and model routing |
| `config/` | Model registry, workflow registry, QC profiles and generation recipes |
| `docs/` | Detailed design notes for each subsystem |
| `test_*.py` | Offline test suite |

## Running it

### Tests (no GPU needed)

```bash
pip install -r requirements.txt
python -m unittest discover -p "test_*.py"
```

### Full pipeline

You need a local ComfyUI with the custom nodes and models referenced in `workflows/` and `config/model_registry.json`, plus Ollama with a vision model (default `qwen3-vl-local:8b`, see `controller.py`). Models are not included.

Paths are configured through environment variables. Defaults keep all generated data in `./workspace`:

| Variable | Purpose |
|---|---|
| `ASSET_FORGE_HOME` | Sessions, packs and outputs (default `./workspace`) |
| `COMFYUI_INPUT_DIR` | Input folder of your ComfyUI installation |
| `TRIPOSG_INPUT_DIR` | Input folder of the TripoSG ComfyUI instance |
| `QC_REWARD_DIR`, `QC_REWARD_PYTHON` | Optional CLIP-based ranking helpers (not included) |

```bash
# plan only: shows the chosen skill, workflow and prompt
python controller.py "Create an inventory icon of a green healing potion in dark fantasy style"

# actually run the selected skill (requires ComfyUI and Ollama)
python controller.py "Make this image into a 3D asset" --image path/to/image.png --execute
```

## Related

- [Local AI Studio](https://github.com/Draitz/local-ai-studio): the desktop web app I use to start ComfyUI and Ollama, talk to a local prompt coach and open workflows.

## Tech

Python 3.11+ · Pillow · ComfyUI HTTP API · Ollama · Qwen-VL · SDXL / Flux 2 / SD 3.5 · BiRefNet · Qwen-Image-Layered · TripoSG

## License

[MIT](LICENSE)
