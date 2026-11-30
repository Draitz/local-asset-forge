"""Experimental, opt-in matting of existing recovery candidates; no inference/I/O.

Inputs are an opaque source, BiRefNet alpha and an already validated hard-recovery
alpha. The support cannot expand beyond that recovery. Safe foreground and pixels
outside the configured band are immutable. RGB decontamination is optional.
"""
from dataclasses import asdict, dataclass
import math

from PIL import Image, ImageChops

import edge_preserve as recovery

VERSION = "1.0"


@dataclass(frozen=True)
class MattingConfig:
    radius: int = 2
    boundary_alpha: int = 128
    secure_alpha: int = 240
    background_tolerance: int = 16
    min_light_background: int = 230
    decontaminate: bool = False
    min_unmix_alpha: float = .25
    unmix_strength: float = .5
    max_unmix_channel_delta: int = 48
    unmix_clip_tolerance: int = 2


def _validate(source, original_alpha, recovered_alpha, background_rgb, config):
    if type(config.radius) is not int or not 1 <= config.radius <= 16:
        raise ValueError("Band radius must be an integer in 1..16")
    for name in ("boundary_alpha", "secure_alpha", "background_tolerance", "min_light_background",
                 "max_unmix_channel_delta", "unmix_clip_tolerance"):
        value = getattr(config, name)
        if type(value) is not int or not 0 <= value <= 255:
            raise ValueError("Byte-valued matting parameter required: " + name)
    if not 8 < config.boundary_alpha <= config.secure_alpha < 255:
        raise ValueError("Invalid alpha thresholds")
    if type(config.decontaminate) is not bool:
        raise ValueError("decontaminate must be boolean")
    for value in (config.min_unmix_alpha, config.unmix_strength):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError("Unmix controls must be finite numbers in (0, 1]")
    if config.max_unmix_channel_delta == 0:
        raise ValueError("Positive correction bound required")
    if (len(background_rgb) != 3 or any(type(v) is not int or not 0 <= v <= 255 for v in background_rgb)
            or min(background_rgb) < config.min_light_background):
        raise ValueError("An explicitly estimated light RGB background is required")
    if (source.mode not in ("RGB", "RGBA") or original_alpha.mode != "L" or recovered_alpha.mode != "L"
            or source.size != original_alpha.size or source.size != recovered_alpha.size):
        raise ValueError("Matching RGB/RGBA source and L alpha inputs required; no resizing")
    if source.mode == "RGBA" and source.getchannel("A").getextrema() != (255, 255):
        raise ValueError("Source must be opaque with its original background")
    alpha, hard = original_alpha.tobytes(), recovered_alpha.tobytes()
    band = recovery.edge_band(original_alpha, config.radius, config.boundary_alpha).tobytes()
    if any(b < a or (a != b and not band[i]) for i, (a, b) in enumerate(zip(alpha, hard))):
        raise ValueError("Recovery must only increase alpha inside the declared band")
    if not any(value >= config.secure_alpha for value in alpha):
        raise ValueError("No secure foreground")
    rgb = source.convert("RGB").tobytes()
    width, height = source.size
    border = set(range(width)) | set(range((height - 1) * width, height * width))
    border.update(y * width + x for y in range(height) for x in (0, width - 1))
    good = sum(alpha[i] <= 8 and max(abs(rgb[i * 3 + c] - background_rgb[c]) for c in range(3))
               <= config.background_tolerance for i in border)
    if good < len(border) * .98:
        raise ValueError("Supplied background is inconsistent with the transparent source border")
    return rgb, alpha, hard, band


def _distance_profile(index, alpha, support, width, height, config, offsets):
    """Euclidean sample distances, clipped to a small neighborhood of the band.

    Subtract half a pixel at the support boundary for center-to-boundary coverage.
    Missing nearby anchors mean uncertainty: leave the original alpha unchanged.
    """
    x, y = index % width, index // width
    inside = to_secure = None
    for distance, dx, dy in offsets:
        xx, yy = x + dx, y + dy
        if not (0 <= xx < width and 0 <= yy < height):
            if inside is None:
                inside = max(0, distance - .5)
            continue
        other = yy * width + xx
        if inside is None and not support[other]:
            inside = max(0, distance - .5)
        if to_secure is None and alpha[other] >= config.secure_alpha:
            to_secure = distance
        if inside is not None and to_secure is not None:
            t = inside / (inside + to_secure)
            return t * t * (3 - 2 * t)
    return None


def _unmix(pixel, background, alpha, config):
    """Conservative straight-alpha inversion in encoded RGB; skip unstable fits."""
    a = alpha / 255
    if a < config.min_unmix_alpha:
        return pixel, "low_alpha"
    foreground = [(v - (1 - a) * bg) / a for v, bg in zip(pixel, background)]
    if (not all(math.isfinite(v) for v in foreground)
            or min(foreground) < -config.unmix_clip_tolerance
            or max(foreground) > 255 + config.unmix_clip_tolerance):
        return pixel, "unstable_gamut"
    if max(abs(v - old) for v, old in zip(foreground, pixel)) > config.max_unmix_channel_delta:
        return pixel, "correction_too_large"
    clamped = [min(255, max(0, v)) for v in foreground]
    corrected = tuple(min(255, max(0, round(old + config.unmix_strength * (v - old))))
                      for old, v in zip(pixel, clamped))
    return corrected, "corrected" if corrected != pixel else "rounding_unchanged"


def matte_edges(source, original_alpha, recovered_alpha, *, background_rgb, config=MattingConfig()):
    """Return RGBA, diagnostics and a per-pixel RGB audit; never register an asset.

    Only recovered candidates are softened, with original alpha as a lower bound.
    Existing secure pixels retain their original alpha, not the hard recovery's 255.
    No unmix is attempted at opaque, safe, outside-band or unrecovered pixels.
    """
    rgb, alpha, hard, band = _validate(source, original_alpha, recovered_alpha, background_rgb, config)
    width, height = source.size
    candidates = bytearray(b > a and a < config.secure_alpha for a, b in zip(alpha, hard))
    # Candidate selection stays upstream. Reject disconnected or unsupported candidates.
    support = bytearray(b > 8 for b in hard)
    from collections import deque
    queue = deque(i for i, a in enumerate(alpha) if a >= config.secure_alpha)
    connected = bytearray(a >= config.secure_alpha for a in alpha)
    while queue:
        for other in recovery._neighbors(queue.popleft(), width, height):
            if not connected[other] and support[other]:
                connected[other] = 1
                queue.append(other)
    distance_limit = 2 * config.radius + 2
    offsets = sorted((math.hypot(dx, dy), dx, dy)
        for dy in range(-distance_limit, distance_limit + 1)
        for dx in range(-distance_limit, distance_limit + 1))
    corrected = bytearray(alpha)
    skipped = 0
    for i, candidate in enumerate(candidates):
        if not candidate:
            continue
        if not connected[i]:
            raise ValueError("Disconnected recovery candidate")
        geometry = _distance_profile(i, alpha, support, width, height, config, offsets)
        if geometry is None:
            skipped += 1
            continue
        pixel = rgb[i * 3:i * 3 + 3]
        # Minimum feasible coverage against this light background (nonnegative foreground).
        floor = max(0, max((bg - v) / max(bg, 1) for v, bg in zip(pixel, background_rgb)))
        estimate = floor + (1 - floor) * geometry
        ceiling = max(config.secure_alpha / 255, floor)
        corrected[i] = max(alpha[i], min(hard[i], round(255 * min(ceiling, estimate))))
    soft = Image.frombytes("L", source.size, bytes(corrected))
    # Same no-new-holes gate as hard recovery; it only undoes candidate alpha increases.
    soft, holes_prevented, reverted = recovery._preserve_background_connectivity(original_alpha, soft, config.radius)
    corrected = soft.tobytes()
    final_rgb, audit, unmix_counts = bytearray(rgb), [], {}
    if config.decontaminate:
        for i, a in enumerate(corrected):
            if not (band[i] and candidates[i] and alpha[i] < config.secure_alpha and 0 < a < 255):
                continue
            pixel = tuple(rgb[i * 3:i * 3 + 3])
            new, reason = _unmix(pixel, background_rgb, a, config)
            unmix_counts[reason] = unmix_counts.get(reason, 0) + 1
            if new != pixel:
                final_rgb[i * 3:i * 3 + 3] = bytes(new)
                audit.append({"x": i % width, "y": i // width, "alpha": a,
                              "original_alpha": alpha[i], "rgb_before": pixel, "rgb_after": new})
    final = Image.frombytes("RGB", source.size, bytes(final_rgb)).convert("RGBA")
    final.putalpha(soft)
    stats = {"version": VERSION, "parameters": asdict(config), "background_rgb": list(background_rgb),
        "radius_metric": "Chebyshev band; Euclidean local coverage distances", "rgb_space": "encoded source RGB",
        "soft_candidate_count": sum(candidates), "no_local_anchor_count": skipped,
        "alpha_changed_vs_birefnet": sum(a != b for a, b in zip(alpha, corrected)),
        "alpha_changed_vs_hard_recovery": sum(a != b for a, b in zip(hard, corrected)),
        "changed_rgb_pixels": len(audit), "unmix_outcomes": unmix_counts,
        "hole_pixels_prevented": holes_prevented, "hole_guard_reverted_pixels": reverted,
        "alpha_changed_outside_band": sum(a != b and not band[i] for i, (a, b) in enumerate(zip(alpha, corrected))),
        "secure_alpha_changed_pixels": sum(a >= config.secure_alpha and a != b for a, b in zip(alpha, corrected)),
        "soft_alpha_range": soft.getextrema(), "human_approval": False}
    return final, stats, audit
