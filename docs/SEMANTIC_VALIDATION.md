# Typed semantic validation (response contract v2, local runtime opt-in)

`asset_validation.validate_artifact(..., semantic_provider=provider)` evaluates
deterministic checks first, then submits one batch of relevant requirements.
`annotate_run(..., semantic_provider=provider)` persists evidence using the existing
external validation reports and compact job pointers. Normal Preview, Refine,
Precision and Series calls omit the provider and remain offline by default.
No generation, candidate registration, human decisions or technical execution
statuses are changed by this extension. There is no new QC gate or model download.

## Reused local infrastructure

`semantic_validation.LocalQwenSemanticProvider` uses the existing
`image_visual_qc.encode_qc_image()` and `call_vision_json()` helper. The latter is
extracted from the existing visual reviewer; that reviewer now calls the same
helper with its unchanged prompt, settings and result parsing. The configured model
is still `prompt_enhancer.MODEL` (`qwen3-vl-local:8b`) at its existing local Ollama
URL. Temperature 0, JSON format, no streaming/thinking and timeout 180 s are retained.
The provider accepts an injectable JSON caller; the transport accepts an injectable
opener. Creating/importing either module never contacts Ollama or starts a model.

The old `quality_gate.semantic_gate()`/production-quality scores are not reused as
structural truth: they serve a different evaluation contract. The semantic prompt
does not ask about professional finish, commercial readiness or beauty.
Existing `pack_style_consistency.clip_style_consistency()` remains the separate soft
style-consistency signal; it is neither duplicated nor automatically executed here.

## Provider contract

```python
provider.validate_semantic_locks(
    reference_image, candidate_image,
    lock_requirements, variable_requirements, context,
)
# -> {"requirements": [{"requirement_id": ..., "observed": ...,
#      "status": "PASS|REVIEW|FAIL|UNRESOLVED", "confidence": 0.94,
#      "evidence": "short visible evidence"}]}
```

Context includes the Approved Type ID/name/snapshot hash, deterministic findings
and any explicitly configured semantic preference requirements. The prompt contains
only the relevant portion of the type contract, not unrelated controls or generation
history. Image 1 is always the reference, image 2 the candidate. Expected values
are authoritative inputs from the Controller/Approved Type. The model returns only
the five fields above, never `expected` or LOCK definitions. After parsing, the
Controller joins observations to its requirements by exact `requirement_id` and
adds a copy of its original `expected` value. The local provider ID is now
`local_qwen_semantic_v2`; evidence carries `response_contract_version: 2`.

Stored legacy responses remain readable through their `id` alias. A legacy
`expected` field is ignored entirely, even when shortened or different. It is not
validated, used for count/presence checks, or copied to the new response snapshot.
Controller requirements and normalized evidence retain their `id` field for existing
consumers; normalized evidence also exposes `requirement_id`. Conflicting new/legacy
IDs are never resolved by guesswork. The legacy `ambiguous` flag still conservatively
causes REVIEW; new responses express ambiguity through REVIEW/UNRESOLVED status.

The existing encoder uses reduced images (384 px for icons/objects, 512 px otherwise).
Small parts may be indistinguishable: such cases must remain UNRESOLVED/REVIEW.
Semantic identity and broad style evidence cannot certify pixel equality, exact
geometry, subtle seams, professional finish or sellability. A function such as
`poison` must not be inferred solely from a color.

## Type rules

`config/asset_validation_rules.json` remains bound to the immutable Approved Type
snapshot SHA256. Inline rules for newly approved types are also supported by the
existing `requirements()` path. No second type registry is introduced.

The new maps are `semantic_lock_bindings`, `semantic_variable_bindings`, and
`semantic_preference_bindings`. Each entry can set `validator`, `id`, `expected`,
`min_confidence` (default 0.85), `hard_semantic_lock` (default false), and
`supplemental_to`. Confidence thresholds are policy, not calibrated Qwen accuracy.
Variable expectations always come from the requested value, not a fixed mapping.

Supported types:

- `semantic_count_lock`: integer object/component counts.
- `semantic_presence_lock`: boolean component presence.
- `semantic_shape_lock`: coarse shape identity.
- `semantic_perspective_lock`: relative perspective.
- `semantic_material_color_lock`: material, transparency and categorical color.
- `semantic_style_lock`: coarse style family, alongside existing Pack Consistency.
- `semantic_target_lock`: semantic identity/location of the edit target.
- `semantic_property_lock`: other explicit structural properties.
- `semantic_variable`: material=silver, stopper_material=cork, ornament=dragon,
  potion_function=poison, or other variables declared by the Approved Type.

Deterministic `lock_bindings` and the existing masked HSV variable check take
precedence. They are excluded from the model batch even if a semantic mapping also
exists. Thus the Bottle Type's composition, outer contour and body silhouette stay
deterministic; the configured semantic pear-shape mapping is dormant while the
silhouette binding is active. Neck, rings (2), stopper, base, perspective, glass,
style and object count (1) are typed semantic requirements.

The liquid-fill requirement requests only supplementary coarse target/region
evidence. Geometry and protected-mask findings remain authoritative. Neither those
global checks nor Qwen prove the exact internal fill-level contour; a future
region-specific geometry check or human review is still needed for that claim.
Supplementary semantic evidence never converts a deterministic failure to PASS.

Preferences are sent only when explicitly mapped and always remain non-blocking.
Unmapped locks/variables can use the generic semantic-property/variable interface;
without a provider they remain REVIEW. Existing trusted callback APIs remain
compatible; new model adapters must use this structured interface.

## Conservative aggregation and parsing

- Deterministic FAIL dominates; the boundary-seam REVIEW cannot be cleared by Qwen.
- High-confidence, unambiguous semantic PASS may satisfy its requirement.
- High-confidence semantic FAIL can block only with explicit `hard_semantic_lock`.
- Supplementary or non-hard FAIL, low confidence, ambiguity and UNRESOLVED -> REVIEW.
- Missing provider, timeout, malformed JSON, missing/duplicate/conflicting IDs,
  invalid fields or contradictory count/presence -> REVIEW, never a crash
  or a technical generation failure.
- Unknown response IDs and missing IDs/required responses are documented in bounded
  `protocol_issues`. The `semantic_response_contract` check becomes REVIEW; invented
  requirements never enter the type contract. Unknown extra fields are ignored.
  Provider output cannot change policy, provenance, expected values or human
  decisions. Size limits prevent huge evidence records.
- Preferences never alone cause FAIL or prevent an otherwise automatic PASS.
- Automatic PASS is not HUMAN_APPROVED and is not a commercial release decision.

## Evidence and persistence

Each semantic record includes validator/provider/model IDs, timestamp, reference
and candidate SHA256, requirement ID, expected, observed, provider status,
confidence, evidence, ambiguity, parsing errors and the aggregated validation status.
The external report includes one raw structured snapshot of original values of
known response fields for requested IDs, plus its hash. Legacy expected, unknown fields, images and
large payloads are omitted. Non-JSON responses have no structured snapshot and are
recorded as parse failures; raw prose is not accepted as primary evidence.

Existing job/session manifests contain only validation status/report path/report
hash. Image base64 is used in transient requests only. Explicit revalidation creates
a newly timestamped report; ordinary generation/resume does not activate the provider.

## Offline regressions and recorded live responses

`test_semantic_validation.py` blocks network and subprocess model calls, tests the
real transport with a fake opener, and tests both real images with explicitly
simulated semantic evidence. The real session, Approved Type, candidates and images
are read-only fixtures. Mock results are not written into the production session.

- c040: simulated semantic PASS still yields REVIEW from the existing seam check.
- c041: simulated semantic PASS permits automatic validation PASS; no human approval.

The first real local run returned eight accepted PASS results per candidate, but
shortened the fill-boundary `expected` text. The original strict v1 parser correctly
left that requirement unresolved. Those original live reports remain immutable.

The v2 regression additionally replays the exact stored Ollama answers offline.
The fill-boundary observation is now accepted by ID/status/confidence while its
full expected definition comes exclusively from the Controller. c040 remains REVIEW
because of its seam; c041 reaches automatic PASS in this offline replay. No live
Qwen inference or session/approval update occurs during replay. A future authorized
live run is needed to observe model compliance with the new five-field prompt;
no claim of calibrated confidence or human approval follows from this contract test.
