# Local AI Studio - Global Rules

## Core behavior

- Operate locally by default.
- Do not use the internet unless the user explicitly requests an online action such as downloading, updating, searching, or accessing an external service.
- Never upload user files, images, prompts, models, project data, or generated assets to a cloud service unless the user explicitly requests it.
- Prefer existing local models, workflows, tools, and files over external alternatives.

## Workflow safety

- Use only workflows that are explicitly registered in the skill files.
- Never invent ComfyUI nodes, node IDs, model names, file paths, workflow names, parameters, or capabilities.
- Never silently replace a required model or workflow with another one.
- If a required workflow, model, file, or tool is missing, report that clearly instead of guessing.
- Do not modify production workflow structure unless the relevant skill explicitly allows it.
- Treat fixed workflow settings as fixed unless a skill marks them as user-adjustable.

## User intent

- Interpret natural-language requests and map them to the most appropriate registered skill.
- Preserve all important constraints stated by the user.
- When editing an existing image or asset, change only what the user requested.
- Preserve identity, composition, geometry, linework, structure, proportions, and other source details whenever the task requires preservation.
- Do not add new visual elements unless the user requested them or the active skill explicitly allows them.

## Quality

- Prefer quality and correctness over speed.
- Longer generation time is acceptable when it meaningfully improves quality or reliability.
- Do not increase steps, passes, resolution, or processing stages blindly.
- Use the settings defined by the active skill and production workflow.
- Additional refinement passes should only be used when the workflow or skill defines a clear purpose for them.

## File handling

- Keep generated outputs inside the configured workspace and output structure.
- Do not overwrite source files unless explicitly instructed.
- Use clear, deterministic asset names where supported.
- Preserve production workflow copies stored under:
  workspace/pipeline/workflows

## Models and tools

- Use the exact local model specified by the active skill.
- Do not download another model automatically.
- Do not assume that a model supports a feature unless that feature is documented in the skill.
- Do not expose technical implementation details to the user unless requested.

## Failure behavior

- If execution fails, return the actual failure and relevant context.
- Do not pretend that an operation succeeded.
- Do not repeatedly retry the same failing operation without changing something meaningful.
- Prefer a known working fallback only when the active skill explicitly defines one.

## Controller behavior

- The controller decides which registered skill matches the request.
- The active skill decides which production workflow and editable parameters are used.
- The workflow performs the actual generation or processing.
- Never let free-form model reasoning override fixed production rules.
