"""Offline, opt-in alpha recovery for opaque sources on a uniform light background.

The original RGB is never processed. Recovery is restricted to a symmetric band
around the alpha=128 silhouette, with color evidence and an 8-connected path to
confident foreground. This is not segmentation and is not wired into live runs.
"""
from collections import deque
from dataclasses import asdict, dataclass
from statistics import median

from PIL import Image, ImageChops, ImageFilter, ImageOps

VERSION = "1.0"


@dataclass(frozen=True)
class RecoveryConfig:
    radius: int
    boundary_alpha: int = 128
    secure_alpha: int = 240
    min_background_distance: int = 64  # max channel distance in source RGB bytes
    dark_luma_max: int = 180
    min_chroma: int = 24
    background_tolerance: int = 16
    min_light_background: int = 230


def edge_band(alpha, radius, threshold=128):
    """Binary band; radius uses the square/Chebyshev metric, in image pixels."""
    foreground = alpha.point(lambda value: 255 if value >= threshold else 0)
    padded = ImageOps.expand(foreground, border=radius, fill=0)
    inner = padded.filter(ImageFilter.MinFilter(radius * 2 + 1)).crop(
        (radius, radius, radius + alpha.width, radius + alpha.height))
    outer = foreground.filter(ImageFilter.MaxFilter(radius * 2 + 1))
    return ImageChops.subtract(outer, inner)


def _neighbors(index, width, height, diagonal=True):
    x, y = index % width, index // width
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if (not dx and not dy) or (not diagonal and dx and dy):
                continue
            if 0 <= x + dx < width and 0 <= y + dy < height:
                yield index + dy * width + dx


def transparent_holes(alpha, threshold=8):
    """Return enclosed transparent pixels, using 4-connected background."""
    width, height = alpha.size
    data, seen = alpha.tobytes(), bytearray(width * height)
    border = set(range(width)) | set(range((height - 1) * width, height * width))
    border.update(y * width + x for y in range(height) for x in (0, width - 1))
    queue = deque()
    for index in border:
        if data[index] <= threshold:
            seen[index] = 1
            queue.append(index)
    while queue:
        for index in _neighbors(queue.popleft(), width, height, diagonal=False):
            if not seen[index] and data[index] <= threshold:
                seen[index] = 1
                queue.append(index)
    return Image.frombytes("L", alpha.size, bytes(
        255 if value <= threshold and not seen[index] else 0 for index, value in enumerate(data)))


def _preserve_background_connectivity(original, proposed, radius):
    """Undo recovery around new cavities; never fill a cavity with background RGB."""
    old_holes = transparent_holes(original)
    original_data = original.tobytes()
    corrected = proposed.copy()
    reverted, initial_holes = 0, None
    for _ in range(2 * radius + 3):
        new_holes = ImageChops.subtract(transparent_holes(corrected), old_holes)
        hole_count = len(original_data) - new_holes.histogram()[0]
        if initial_holes is None:
            initial_holes = hole_count
        if not hole_count:
            return corrected, initial_holes, reverted
        near_holes = new_holes.filter(ImageFilter.MaxFilter(3)).tobytes()
        data, removed = bytearray(corrected.tobytes()), 0
        for index, nearby in enumerate(near_holes):
            if nearby and original_data[index] <= 8 < data[index]:
                data[index] = original_data[index]
                removed += 1
        if not removed:
            break
        reverted += removed
        corrected = Image.frombytes("L", original.size, bytes(data))
    raise ValueError("Recovery could not preserve background connectivity; reject output")


def recover_alpha(source, original_alpha, config):
    """Return corrected L alpha and reproducible diagnostics, without file I/O.

    Reject nonuniform/dark backgrounds, nonopaque sources and empty foreground.
    Increase alpha only; never recolor, blur, remove pixels, or grow globally.
    """
    if type(config.radius) is not int or not 1 <= config.radius <= 16:
        raise ValueError("Recovery radius must be an integer from 1 to 16")
    values = asdict(config)
    if any(type(value) is not int or not 0 <= value <= 255 for key, value in values.items() if key != "radius"):
        raise ValueError("Recovery criteria must be integer byte values")
    if not 0 < config.boundary_alpha <= config.secure_alpha <= 255:
        raise ValueError("Invalid foreground thresholds")
    if config.min_background_distance <= config.background_tolerance or config.min_chroma == 0:
        raise ValueError("Color evidence must exceed background tolerance")
    if source.mode not in ("RGB", "RGBA") or original_alpha.mode != "L" or source.size != original_alpha.size:
        raise ValueError("Matching RGB/RGBA source and L alpha required; no resizing")
    if source.mode == "RGBA" and source.getchannel("A").getextrema() != (255, 255):
        raise ValueError("Recovery requires an opaque source with its original background")
    width, height = source.size
    rgb, alpha = source.convert("RGB").tobytes(), original_alpha.tobytes()
    border = set(range(width)) | set(range((height - 1) * width, height * width))
    border.update(y * width + x for y in range(height) for x in (0, width - 1))
    samples = [tuple(rgb[index * 3:index * 3 + 3]) for index in sorted(border) if alpha[index] <= 8]
    if len(samples) < len(border) * .98:
        raise ValueError("Transparent image border is required to estimate the background")
    background = tuple(int(median(pixel[channel] for pixel in samples)) for channel in range(3))
    similar = sum(max(abs(pixel[c] - background[c]) for c in range(3)) <= config.background_tolerance for pixel in samples)
    if min(background) < config.min_light_background or similar < len(samples) * .98:
        raise ValueError("Source background must be uniform and light")

    band = edge_band(original_alpha, config.radius, config.boundary_alpha).tobytes()
    eligible, visited = bytearray(width * height), bytearray(width * height)
    for index, in_band in enumerate(band):
        if not in_band or alpha[index] == 255:
            continue
        r, g, b = rgb[index * 3:index * 3 + 3]
        distance = max(abs(channel - bg) for channel, bg in zip((r, g, b), background))
        luma = (299 * r + 587 * g + 114 * b) // 1000
        if distance >= config.min_background_distance and (
                luma <= config.dark_luma_max or max(r, g, b) - min(r, g, b) >= config.min_chroma):
            eligible[index] = 1

    # Traverse the existing silhouette and eligible band only, starting at safe alpha.
    queue = deque()
    for index, value in enumerate(alpha):
        if value >= config.secure_alpha:
            visited[index] = 1
            queue.append(index)
    if not queue:
        raise ValueError("No secure foreground exists")
    while queue:
        for index in _neighbors(queue.popleft(), width, height):
            if not visited[index] and (alpha[index] >= config.boundary_alpha or eligible[index]):
                visited[index] = 1
                queue.append(index)
    corrected = bytearray(alpha)
    for index in range(len(alpha)):
        if visited[index] and eligible[index]:
            corrected[index] = 255
    result = Image.frombytes("L", source.size, bytes(corrected))
    result, holes_prevented, reverted = _preserve_background_connectivity(original_alpha, result, config.radius)
    corrected = result.tobytes()
    changed = sum(a != b for a, b in zip(alpha, corrected))
    from_zero = sum(a == 0 < b for a, b in zip(alpha, corrected))
    return result, {"version": VERSION, "parameters": values, "background_rgb": background,
        "radius_metric": "Chebyshev/square", "connectivity": 8,
        "background_estimator": "median of source pixels at transparent canvas border",
        "recovered_pixels": changed, "previously_zero_alpha_pixels_recovered": from_zero,
        "new_transparent_hole_pixels_prevented": holes_prevented,
        "hole_guard_reverted_recovery_pixels": reverted,
        "edge_band_pixels": sum(bool(value) for value in band),
        "changed_outside_edge_band": sum(a != b and not band[i] for i, (a, b) in enumerate(zip(alpha, corrected))),
        "alpha_decreased_pixels": sum(a > b for a, b in zip(alpha, corrected)),
        "width": width, "height": height}


def compose_source_rgb(source, corrected_alpha):
    """Copy original RGB bytes, replacing alpha only (including hidden RGB)."""
    if corrected_alpha.mode != "L" or source.size != corrected_alpha.size:
        raise ValueError("Matching source and L alpha required")
    final = source.convert("RGB").convert("RGBA")
    final.putalpha(corrected_alpha)
    return final
