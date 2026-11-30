# Recorded-evidence validation replay

`validation_replay.replay_validation` rechecks an existing candidate against its
original local Qwen response without calling a semantic provider, model, HTTP
transport or image generator. `publish=False` is the default.

It verifies the recorded response SHA256, live candidate/model metadata, original
request definitions, Approved Type snapshot and current image/reference/mask
hashes. The current controller rules must match the historical live request.
The original model's legacy `expected` is never authoritative: the shared
Semantic Contract v2 parser uses the controller requirements.

`semantic_validation.evaluate_saved_response` shares the existing normalization
and confidence/ID rules with live evaluation; it is a pure parsing entry point.
`asset_validation.validate_artifact(saved_semantic_evidence=...)` reruns the
existing deterministic checks and aggregates the parsed semantic evidence.
Saved evidence and a live provider are mutually exclusive.

Two complete replays must both PASS and match (apart from timestamps).
Deterministic results must also equal the historical live report. Otherwise
publication stops without changing the current pointer. No override exists.

Publishing creates a new file under `<session>/validations/replays/`, including
candidate/image binding, Type snapshot, rules version/hash, contract version,
original model/provider, references and SHA256 of all historical evidence,
previous Validation Report pointers, replay timestamp, implementation hashes,
both sets of results and unchanged human-approval state.

Only `candidate.current_validation`, `candidate.validation_history` and the
normal session `updated_at` are updated. Old files and all generation/series
objects remain unchanged. The shared session lock and atomic writes are used.
An unreferenced new report can remain after a failed session save; historical
files are never overwritten. Repeating an already-current identical replay is
idempotent.

Finalization reads CURRENT when present and checks its candidate/revision,
report digest, source image hash and Type contract. The previous generation-time
REVIEW stays visible as historical evidence, not the current result. The dry
entry point `finalize_asset._validated_source(session, candidate_id)` only reads
and checks; it does not plan a run or execute any finalization.

Tests use isolated session copies and existing recorded c041 evidence. Provider,
vision transport, HTTP, subprocess and ComfyUI submission paths are blocked.
Source images, c040 and real production state are read-only in those tests.
