# Experimental edge matting

`edge_matting.matte_edges()` is an offline, explicit postprocessing helper. It is
not enabled in Finalization and does not run segmentation, ComfyUI or a semantic
provider. Existing generation, validation, approval and finalization APIs are unchanged.

Inputs: original opaque RGB/RGBA source, original BiRefNet L alpha, a validated
hard-recovery L alpha, the estimated light background RGB and `MattingConfig`.
Inputs must have identical dimensions. The caller must verify their saved hashes
and retain source/recovery provenance. Recovery must only raise alpha inside the
declared edge band; new disconnected recovery candidates are rejected.

Returns: separate RGBA image, parameter/measurement dictionary, and an exact list
of RGB changes (`x`, `y`, original/final alpha, RGB before/after). No files or
session fields are changed by the helper. Save the returned PNG separately,
reload it, verify boundaries/RGB permissions and run Technical QC before review.

## Soft alpha

The existing `edge_preserve.edge_band()` defines the hard limit (square radius
around the original alpha>=128 boundary). This is not a new grow operation.
Only existing recovery candidates with original alpha<240 are softened. Safe
alpha>=240 pixels retain their **original** alpha and RGB, even when the old hard
recovery had rounded them to 255. All opaque interior pixels remain unchanged.

Local Euclidean distances to secure foreground and recovered support's outside
give an inward-rising smoothstep coverage profile. A per-channel lower coverage
bound comes from source color distance to the estimated background, assuming a
nonnegative foreground. The original BiRefNet alpha is a lower bound and hard
recovery alpha is an upper bound. No new support can appear beyond hard recovery.
The existing background-connectivity / alpha-hole guard remains active.

The geometric profile rises inward on a uniform edge; it is not a promise of
strict monotonicity across unrelated source colors, corners or preexisting alpha
noise. This is a local matte estimate, not a recovery of an unknown ground truth.

## Optional decontamination

Off by default. Only recovered, nonsecure, partially transparent pixels in the
edge band are eligible. For each channel, estimate foreground as
`F = (observed - (1-alpha)*background)/alpha` in encoded source RGB values.
This is an approximation; no linear-light/color-management conversion is made.

Defaults: skip alpha<0.25, nonfinite/out-of-gamut estimates beyond a two-byte
tolerance, or estimates requiring more than 48 byte values of correction in any
channel. Clamp estimates to 0..255 and apply only 50% of an accepted correction
(at most 24 byte values per channel). Unstable cases retain source RGB. Alpha is
identical with the option enabled or disabled. Every actual RGB change is logged.

## Scope and review

Supported experiment: an opaque source with a light, nearly uniform background.
The supplied background must agree with the transparent canvas border. Dark or
textured backgrounds, existing source transparency and different dimensions are
rejected. No asset-family or Potion-specific rule exists in this module.

Only the saved c041 radius-2 recovery was used in the real offline A/B/C comparison.
No new recovery radius or model run was performed. B uses soft alpha; C adds
decontamination. There is no automatic winner, human approval or production default.
Optional use with visual review is appropriate; validation across additional
asset types remains necessary before a general default is considered.

The offline harness additionally verifies PNG reload, exact-zero and alpha<=8 hole
maps against the original, unchanged safe pixels, RGB audit completeness, no
growth beyond A, hashes, Technical QC and unchanged production session/type.

Run tests with controller Python:

```powershell
.\.venv\Scripts\python.exe -m unittest test_edge_matting test_edge_preserve test_finalize_asset test_asset_validation test_semantic_validation test_validation_replay
```
