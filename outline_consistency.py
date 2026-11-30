"""Experimental source-relative outer-outline analysis; Pillow only, no model/I/O.

Widths are alpha/contrast-weighted normal-profile integrals in pixels, not an
absolute stroke-width oracle. Reference detection requires a light uniform opaque
background or existing transparency. No anatomical or asset-family rules exist.
"""
from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import math
from statistics import median

from PIL import Image, ImageChops, ImageFilter

import edge_preserve as edge

VERSION = "0.1-experimental"


@dataclass(frozen=True)
class OutlineConfig:
    background_tolerance: int = 24
    min_background_distance: int = 48
    dark_luma_max: int = 180
    min_inner_contrast: int = 20
    max_width: int = 12
    interior_probe: int = 8
    normal_smoothing: int = 3
    min_component_pixels: int = 24
    min_outline_pixels: int = 48
    min_contour_fraction: float = .35


@dataclass(frozen=True)
class OutlineTolerance:
    # Experimental diagnostic thresholds, NOT production-calibrated tolerances.
    width_drop_ratio: float = .65
    review_drop_fraction: float = .10
    lost_visibility_ratio: float = .50
    interrupted_width_ratio: float = .20
    min_segment_samples: int = 8
    review_coverage: float = .85


def _validate(config):
    for name, value in asdict(config).items():
        if name == "min_contour_fraction":
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError("Invalid contour fraction")
        elif type(value) is not int or value <= 0:
            raise ValueError("Positive integer required: " + name)
    if not (config.background_tolerance < config.min_background_distance <= 255
            and config.dark_luma_max <= 255 and config.min_inner_contrast <= 255
            and config.max_width <= 32 and config.interior_probe <= 32 and config.normal_smoothing <= 8):
        raise ValueError("Invalid detection limits")


def _validate_tolerance(tolerance):
    for name, value in asdict(tolerance).items():
        if name == "min_segment_samples":
            if type(value) is not int or value < 1:
                raise ValueError("Invalid segment length")
        elif type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError("Invalid tolerance: " + name)
    if tolerance.interrupted_width_ratio >= tolerance.width_drop_ratio:
        raise ValueError("Interruption threshold must be below width-drop threshold")


def _components(points, width, height):
    remaining, groups = set(points), []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        group, queue = [start], deque([start])
        while queue:
            for other in edge._neighbors(queue.popleft(), width, height):
                if other in remaining:
                    remaining.remove(other)
                    group.append(other)
                    queue.append(other)
        groups.append(sorted(group))
    return groups


def _mask(size, points):
    data = bytearray(size[0] * size[1])
    for i in points:
        data[i] = 255
    return Image.frombytes("L", size, bytes(data))


def _quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * q
    low, high = math.floor(index), math.ceil(index)
    return round(values[low] + (values[high] - values[low]) * (index - low), 4)


def width_summary(values):
    return {"sample_count": len(values), "median": _quantile(values, .5),
            "p10": _quantile(values, .1), "p90": _quantile(values, .9),
            "min_informative": min(values) if values else None,
            "max_informative": max(values) if values else None}


def _luma(rgb):
    return (299 * rgb[0] + 587 * rgb[1] + 114 * rgb[2]) / 1000


def detect_outline(source, config=OutlineConfig()):
    """Return masks and reproducible local normal profiles; NOT_APPLICABLE if unsure.

    All detected pixels must be in an initial dark run close to the exterior,
    darker than the neighboring interior and part of a connected contour trace.
    Enclosed holes/internal details are not considered exterior boundaries.
    """
    _validate(config)
    if source.mode not in ("RGB", "RGBA") or min(source.size) < 8:
        raise ValueError("RGB/RGBA reference of at least 8x8 required")
    source = source.convert("RGBA")
    width, height = source.size
    rgb, alpha = source.convert("RGB"), source.getchannel("A")
    pixels, av = rgb.load(), alpha.tobytes()
    border = sorted(set(range(width)) | set(range((height - 1)*width, height*width)) |
                    {y*width+x for y in range(height) for x in (0, width-1)})
    empty = Image.new("L", source.size)
    reference = {"status": "NOT_APPLICABLE", "version": VERSION, "parameters": asdict(config),
                 "source_rgba_sha256": hashlib.sha256(source.tobytes()).hexdigest(),
                 "mask": empty, "silhouette": empty, "profiles": [], "outline_pixel_count": 0}
    if alpha.getextrema()[0] == 255:
        background = tuple(int(median(pixels[i % width, i // width][c] for i in border)) for c in range(3))
        good = sum(max(abs(pixels[i % width, i // width][c]-background[c]) for c in range(3))
                   <= config.background_tolerance for i in border)
        if min(background) < 230 or good < .98 * len(border):
            reference["reason"] = "No supported uniform light background or transparent reference"
            return reference
        bands = ImageChops.difference(rgb, Image.new("RGB", source.size, background)).split()
        distance = ImageChops.lighter(ImageChops.lighter(bands[0], bands[1]), bands[2])
        foreground = distance.point(lambda v: 255 if v > config.background_tolerance else 0)
    else:
        if sum(av[i] <= 8 for i in border) < .98*len(border):
            reference["reason"] = "Reference touches canvas edge; exterior is ambiguous"
            return reference
        background = (255, 255, 255)  # Diagnostic display background; source alpha controls support.
        foreground = alpha.point(lambda v: 255 if v > 8 else 0)
    reference["background_rgb"] = background
    groups = _components((i for i, v in enumerate(foreground.tobytes()) if v), width, height)
    if not groups:
        reference["reason"] = "No foreground"
        return reference
    # Discard tiny isolated specks; retain multiple substantial objects without a symmetry assumption.
    minimum = max(config.min_component_pixels, len(max(groups, key=len)) * .01)
    silhouette = _mask(source.size, (i for g in groups if len(g) >= minimum for i in g))
    silhouette = ImageChops.lighter(silhouette, edge.transparent_holes(silhouette))
    boundary = ImageChops.subtract(silhouette, silhouette.filter(ImageFilter.MinFilter(3)))
    smoothed = silhouette.filter(ImageFilter.GaussianBlur(config.normal_smoothing)).load()
    sp = silhouette.load()
    contour = [i for i, v in enumerate(boundary.tobytes()) if v]
    provisional, profiles = set(), []
    for index in contour:
        x, y = index % width, index // width
        if x < 1 or y < 1 or x >= width-1 or y >= height-1:
            continue
        dx = smoothed[x+1, y] - smoothed[x-1, y]
        dy = smoothed[x, y+1] - smoothed[x, y-1]
        length = math.hypot(dx, dy)
        if not length:
            continue
        nx, ny = dx/length, dy/length
        def point(depth):
            xx, yy = round(x+nx*depth), round(y+ny*depth)
            return (xx, yy) if 0 <= xx < width and 0 <= yy < height and sp[xx, yy] else None
        inner = [pixels[p] for d in range(config.max_width, config.max_width+config.interior_probe)
                 if (p := point(d)) is not None]
        if len(inner) < config.interior_probe//2:
            continue
        interior = median(_luma(p) for p in inner)
        points, started = [], False
        for step in range(config.max_width*2):
            p = point(step*.5)
            if p is None:
                break
            value = pixels[p]
            dark = (_luma(value) <= config.dark_luma_max and interior-_luma(value) >= config.min_inner_contrast
                    and max(abs(v-b) for v, b in zip(value, background)) >= config.min_background_distance)
            if dark:
                started = True
                points.append(p[1]*width+p[0])
            elif started or step > 4:
                break
        if points:
            provisional.update(points)
            profiles.append({"x": x, "y": y, "normal": [nx, ny], "points": points,
                             "interior_luma": interior})
    connected = {i for g in _components(provisional, width, height)
                 if len(g) >= config.min_component_pixels for i in g}
    for profile in profiles:
        profile["points"] = [p for p in profile["points"] if p in connected]
    profiles = [p for p in profiles if p["points"]]
    coverage = len(profiles)/len(contour) if contour else 0
    reference.update(silhouette=silhouette, mask=_mask(source.size, connected), profiles=profiles,
                     outline_pixel_count=len(connected), contour_sample_count=len(contour),
                     detected_contour_fraction=coverage,
                     width=width_summary([len(p["points"])*.5 for p in profiles]))
    if len(connected) < config.min_outline_pixels or coverage < config.min_contour_fraction:
        reference["reason"] = "Insufficient connected, contrast-supported exterior outline"
        return reference
    reference.update(status="APPLICABLE", reason=None)
    return reference


def _segments(profiles, flags, size, minimum):
    width, height = size
    points = {p["y"]*width+p["x"] for p, flag in zip(profiles, flags) if flag}
    groups = [g for g in _components(points, width, height) if len(g) >= minimum]
    return [{"samples": len(g), "bbox": [min(i % width for i in g), min(i // width for i in g),
                max(i % width for i in g)+1, max(i // width for i in g)+1]} for g in groups]


def analyze_outline(source, candidate, reference=None, tolerance=OutlineTolerance()):
    """Source-fixed measurement coordinates, no registration or forced symmetry.

    Visibility = alpha * remaining source-relative contrast on the source background.
    Unchanged source has unit relative visibility; color edits on the outline can
    also lower visibility. The measure does not claim perceptual truth on all backdrops.
    """
    _validate_tolerance(tolerance)
    source, candidate = source.convert("RGBA"), candidate.convert("RGBA")
    if source.size != candidate.size:
        raise ValueError("Matching canvases required; no automatic resampling")
    ref = reference if reference is not None else detect_outline(source)
    if ref["source_rgba_sha256"] != hashlib.sha256(source.tobytes()).hexdigest():
        raise ValueError("Outline reference belongs to a different source")
    if ref["status"] != "APPLICABLE":
        return {"status": "NOT_APPLICABLE", "reason": ref["reason"], "version": VERSION}
    bg = _luma(ref["background_rgb"])
    before, after = source.tobytes(), candidate.tobytes()
    indices = [i for i, v in enumerate(ref["mask"].tobytes()) if v]
    visibility = {}
    for i in indices:
        original, changed = before[i*4:i*4+4], after[i*4:i*4+4]
        original_signal = max(1, bg-_luma(original[:3]))*original[3]/255
        signal = max(0, bg-_luma(changed[:3]))*changed[3]/255
        visibility[i] = min(1.0, signal/max(original_signal, .001))
    profiles = ref["profiles"]
    widths = [sum(visibility[i] for i in p["points"])*.5 for p in profiles]
    ratios = [w/(len(p["points"])*.5) for w, p in zip(widths, profiles)]
    thin = [r < tolerance.width_drop_ratio for r in ratios]
    broken = [r < tolerance.interrupted_width_ratio for r in ratios]
    segments = _segments(profiles, thin, source.size, tolerance.min_segment_samples)
    interruptions = _segments(profiles, broken, source.size, tolerance.min_segment_samples)
    # Horizontal bands compare retention ratios, only when baseline widths are comparable.
    bbox = ref["silhouette"].getbbox()
    comparisons = []
    for band in range(8):
        y0, y1 = bbox[1]+(bbox[3]-bbox[1])*band/8, bbox[1]+(bbox[3]-bbox[1])*(band+1)/8
        sides = [[(len(p["points"])*.5, r) for p, r in zip(profiles, ratios)
                  if y0 <= p["y"] < y1 and (p["x"] < (bbox[0]+bbox[2])/2) == left] for left in (True, False)]
        if min(map(len, sides)) < tolerance.min_segment_samples:
            continue
        medians = [median(v[0] for v in side) for side in sides]
        if min(medians)/max(medians) < .75:
            continue
        left, right = (median(v[1] for v in side) for side in sides)
        comparisons.append({"y_range": [y0, y1], "left_retention": left, "right_retention": right,
                            "difference": abs(left-right)})
    coverage = sum(visibility.values())/len(indices)
    status = "REVIEW" if coverage < tolerance.review_coverage or (
        sum(thin)/len(thin) > tolerance.review_drop_fraction) or interruptions else "PASS"
    return {"version": VERSION, "status": status, "tolerances": asdict(tolerance),
            "tolerances_calibrated_for_production": False,
            "reference_outline_pixels": len(indices), "reference_outline_coverage": coverage,
            "lost_outline_pixels": sum(v < tolerance.lost_visibility_ratio for v in visibility.values()),
            "lost_outline_equivalent_pixels": sum(1-v for v in visibility.values()),
            "width": width_summary(widths), "width_drop_fraction": sum(thin)/len(thin),
            "thin_segments": segments, "interrupted_segments": interruptions,
            "left_right_comparisons": comparisons,
            "profile_measurements": [{"x": p["x"], "y": p["y"], "width": w, "retention": r}
                                     for p, w, r in zip(profiles, widths, ratios)]}


def preserve_outline(source, base, original_alpha, reference, *, radius=2):
    """One conservative alpha-only preservation, constrained to the EXISTING edge band.

    Source RGB must already be authoritative in base (e.g. B, not decontaminated C).
    Estimate AA coverage from the source vs its local dark core/background. Only
    increase lost reference pixels; cannot recover missing outline beyond this band.
    """
    if type(radius) is not int or not 1 <= radius <= 16:
        raise ValueError("Invalid fixed edge-band radius")
    if source.size != base.size or source.size != original_alpha.size or original_alpha.mode != "L":
        raise ValueError("Matching canvases and L alpha required")
    source, base = source.convert("RGBA"), base.convert("RGBA")
    if source.convert("RGB").tobytes() != base.convert("RGB").tobytes():
        raise ValueError("Preservation requires source-authoritative RGB; no implicit RGB restoration")
    if reference["source_rgba_sha256"] != hashlib.sha256(source.tobytes()).hexdigest():
        raise ValueError("Source reference hash mismatch")
    if reference["status"] != "APPLICABLE":
        return base.copy(), {"status": "NOT_APPLICABLE", "reason": reference["reason"]}
    width, height = source.size
    band = edge.edge_band(original_alpha, radius).tobytes()
    outline, silhouette = reference["mask"].tobytes(), reference["silhouette"].tobytes()
    rgb, old = source.convert("RGB").load(), base.getchannel("A").tobytes()
    source_alpha = source.getchannel("A").tobytes()
    original = original_alpha.tobytes()
    proposed = bytearray(old)
    bg = reference["background_rgb"]
    for i, selected in enumerate(outline):
        if not (selected and silhouette[i] and band[i] and old[i] < 255 and original[i] < 240):
            continue
        x, y = i % width, i // width
        neighbors = [rgb[xx, yy] for yy in range(max(0, y-2), min(height, y+3))
                     for xx in range(max(0, x-2), min(width, x+3)) if outline[yy*width+xx]]
        core = min(neighbors, key=_luma)
        coverage = max((b-v)/max(1, b-f) for v, b, f in zip(rgb[x, y], bg, core))
        # The color floor excludes impossible near-transparent dark source pixels;
        # a subopaque ceiling preserves uncertainty instead of forcing every pixel to 255.
        floor = max((b-v)/max(b, 1) for v, b in zip(rgb[x, y], bg))
        estimate = min(254, max(0, round(255 * max(floor, .95*min(1, coverage)))))
        proposed[i] = max(old[i], min(source_alpha[i], estimate))
    alpha, holes, reverted = edge._preserve_background_connectivity(
        base.getchannel("A"), Image.frombytes("L", source.size, bytes(proposed)), radius)
    data = alpha.tobytes()
    final = base.copy(); final.putalpha(alpha)
    return final, {"status": "EXPERIMENTAL", "version": VERSION, "radius": radius,
        "coverage_scale": .95, "alpha_ceiling": 254,
        "method": "local source/core color coverage with physical lower bound",
        "changed_alpha_pixels": sum(a != b for a, b in zip(old, data)), "changed_rgb_pixels": 0,
        "changed_outside_edge_band": sum(a != b and not band[i] for i, (a, b) in enumerate(zip(old, data))),
        "changed_outside_source_silhouette": sum(a != b and not silhouette[i] for i, (a, b) in enumerate(zip(old, data))),
        "changed_outside_outline": sum(a != b and not outline[i] for i, (a, b) in enumerate(zip(old, data))),
        "safe_alpha_changes": sum(a != b and original[i] >= 240 for i, (a, b) in enumerate(zip(old, data))),
        "hole_pixels_prevented": holes, "hole_guard_reverted_pixels": reverted,
        "human_approval": False}


def outline_consistency_lock(source, candidate, rule):
    """Optional validation adapter; uncertainty/errors never become sole FAIL."""
    try:
        unknown = set(rule) - {"required", "reference", "consistency", "detector", "tolerance"}
        if unknown or type(rule.get("required", False)) is not bool:
            raise ValueError("Invalid outline rule")
        if rule.get("reference", "primary_reference") != "primary_reference" or rule.get("consistency", "preserve") != "preserve":
            raise ValueError("Only source-relative preservation is supported")
        if source is None:
            raise ValueError("Outline reference unavailable")
        ref = detect_outline(source, OutlineConfig(**rule.get("detector", {})))
        report = analyze_outline(source, candidate, ref, OutlineTolerance(**rule.get("tolerance", {})))
        # Persist scalar metrics, not large pixel profiles, in routine validation reports.
        report.pop("profile_measurements", None)
        return report
    except Exception as exc:
        return {"status": "REVIEW", "reason": str(exc), "version": VERSION}
