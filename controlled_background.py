"""Experimental deterministic exterior-connected matting. No inference or file I/O."""
from collections import deque
from dataclasses import asdict, dataclass
import math
from statistics import median

from PIL import Image, ImageChops, ImageFilter, ImageOps

import edge_preserve as edge

VERSION = "0.1-experimental"
RISKS = {"none", "edge_only", "translucent_subject", "emissive_subject"}


@dataclass(frozen=True)
class ControlledConfig:
    border_width: int = 4
    background_tolerance: int = 16
    minimum_border_inliers: float = .98
    gap_radius: int = 1
    soft_band: int = 2
    secure_color_distance: int = 96
    anchor_radius: int = 4
    projection_residual: int = 12
    decontaminate_edges: bool = True
    minimum_unmix_alpha: float = .10
    maximum_rgb_correction: int = 128


def _validate(config):
    for name, value in asdict(config).items():
        if name == "decontaminate_edges":
            if type(value) is not bool:
                raise ValueError("decontaminate_edges must be boolean")
        elif name in {"minimum_border_inliers", "minimum_unmix_alpha"}:
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError("Invalid fraction: " + name)
        elif type(value) is not int or not 1 <= value <= 255:
            raise ValueError("Positive bounded integer required: " + name)
    if (config.border_width > 16 or config.gap_radius > 2 or config.soft_band > 4
            or config.anchor_radius > 8 or config.background_tolerance >= config.secure_color_distance):
        raise ValueError("Invalid controlled-matting limits")


def probe_background(source, config=ControlledConfig()):
    """Robust border statistics; suitability is a heuristic, not semantic confidence."""
    _validate(config)
    result = {"strategy_id": "controlled_solid", "strategy_version": VERSION,
              "applicability": "NOT_APPLICABLE", "parameters": asdict(config)}
    if source.mode not in {"RGB", "RGBA"} or min(source.size) < 2*config.border_width+4:
        return {**result, "reason": "RGB/RGBA source and sufficient border area required"}
    if source.mode == "RGBA" and source.getchannel("A").getextrema() != (255, 255):
        return {**result, "reason": "Existing transparency must be preserved, not re-matted"}
    w,h = source.size
    rgb=source.convert("RGB").load(); b=config.border_width
    sides = [[rgb[x,y] for y in range(b) for x in range(w)],
             [rgb[x,y] for y in range(h-b,h) for x in range(w)],
             [rgb[x,y] for x in range(b) for y in range(b,h-b)],
             [rgb[x,y] for x in range(w-b,w) for y in range(b,h-b)]]
    samples=[p for side in sides for p in side]
    color=tuple(int(median(p[c] for p in samples)) for c in range(3))
    inliers=[sum(max(abs(v-k) for v,k in zip(p,color))<=config.background_tolerance for p in side)/len(side)
             for side in sides]
    variance=[sum((p[c]-color[c])**2 for p in samples)/len(samples) for c in range(3)]
    result.update(estimated_background=list(color), border_variance_about_median=variance,
                  border_sample_count=len(samples), border_inlier_fraction_by_side=inliers,
                  suitability_confidence=min(inliers), confidence_kind="border-agreement heuristic, not calibrated probability",
                  tolerance=config.background_tolerance)
    if min(inliers) < config.minimum_border_inliers:
        return {**result,"reason":"Heterogeneous/complex border or subject touches canvas edge"}
    return {**result,"applicability":"APPLICABLE","reason":None}


def _flood_outside(barrier):
    """4-connected exterior; 8-connected foreground barriers seal diagonal cracks."""
    w,h=barrier.size; data=barrier.tobytes(); seen=bytearray(w*h)
    border=set(range(w))|set(range((h-1)*w,h*w))|{y*w+x for y in range(h) for x in (0,w-1)}
    queue=deque()
    for i in sorted(border):
        if not data[i]: seen[i]=255; queue.append(i)
    while queue:
        for i in edge._neighbors(queue.popleft(),w,h,diagonal=False):
            if not seen[i] and not data[i]: seen[i]=255; queue.append(i)
    return Image.frombytes("L",barrier.size,bytes(seen))


def matte_controlled(source, config=ControlledConfig(), *, transparency_risk="edge_only"):
    """Return separate RGBA + diagnostics + masks, or None/NOT_APPLICABLE.

    Closing creates a bounded flood barrier, NOT an expansion of a semantic mask.
    Interior background-like pixels remain opaque. Only exterior-facing mixed
    colors in a small band can receive soft alpha and optional bounded unmix.
    """
    if transparency_risk not in RISKS:
        raise ValueError("Unknown transparency risk")
    meta=probe_background(source,config)
    meta.update(transparency_risk=transparency_risk, automatic_human_approval=False)
    if meta["applicability"] != "APPLICABLE":
        return None,{**meta,"status":"NOT_APPLICABLE"},{}
    rgb=source.convert("RGB"); pixels=rgb.load(); w,h=source.size
    bg=tuple(meta["estimated_background"])
    bands=ImageChops.difference(rgb,Image.new("RGB",source.size,bg)).split()
    distance=ImageChops.lighter(ImageChops.lighter(bands[0],bands[1]),bands[2])
    barrier=distance.point(lambda v:255 if v>config.background_tolerance else 0)
    r=config.gap_radius
    padded=ImageOps.expand(barrier,border=2*r,fill=0)
    closed=padded.filter(ImageFilter.MaxFilter(2*r+1)).filter(ImageFilter.MinFilter(2*r+1)).crop(
        (2*r,2*r,w+2*r,h+2*r))
    # Preserve all color-supported foreground evidence, even at image boundaries.
    closed=ImageChops.lighter(closed,barrier)
    bridges=ImageChops.subtract(closed,barrier)
    outside=_flood_outside(closed)
    foreground=ImageChops.invert(outside)
    count=foreground.histogram()[255]; bbox=foreground.getbbox()
    meta.update(border_connected_background_fraction=outside.histogram()[255]/(w*h),
                foreground_pixel_count=count, gap_barrier_pixels=bridges.histogram()[255],
                flood_connectivity=4, foreground_connectivity=8)
    if count<16 or not bbox or bbox[0]==0 or bbox[1]==0 or bbox[2]==w or bbox[3]==h:
        return None,{**meta,"applicability":"NOT_APPLICABLE","status":"NOT_APPLICABLE",
                     "reason":"No bounded foreground established"},{}
    zone=ImageChops.multiply(foreground,outside.filter(ImageFilter.MaxFilter(config.soft_band*2+1)))
    zv,fv,bv,dv=zone.tobytes(),foreground.tobytes(),bridges.tobytes(),distance.tobytes()
    alpha=bytearray(fv); colors=bytearray(rgb.tobytes()); audit=[]
    offsets=sorted((math.hypot(dx,dy),dx,dy) for dy in range(-config.anchor_radius,config.anchor_radius+1)
                   for dx in range(-config.anchor_radius,config.anchor_radius+1) if dx or dy)
    ambiguous=0
    for i,in_zone in enumerate(zv):
        if not (in_zone and not bv[i] and config.background_tolerance<dv[i]<config.secure_color_distance):
            continue
        x,y=i%w,i//w; observed=pixels[x,y]
        anchor=None
        for _,dx,dy in offsets:
            xx,yy=x+dx,y+dy
            if 0<=xx<w and 0<=yy<h and fv[yy*w+xx] and dv[yy*w+xx]>=config.secure_color_distance:
                anchor=pixels[xx,yy]; break
        if anchor is None:
            ambiguous+=1; continue
        direction=[f-b for f,b in zip(anchor,bg)]
        denom=sum(v*v for v in direction)
        a=min(1,max(0,sum((v-b)*d for v,b,d in zip(observed,bg,direction))/max(denom,1)))
        residual=max(abs(v-(b+a*d)) for v,b,d in zip(observed,bg,direction))
        if residual>config.projection_residual:
            ambiguous+=1; continue
        # Keep retained foreground strictly >0; only the exterior flood may remove a pixel.
        alpha[i]=max(1,min(255,round(a*255)))
        if not config.decontaminate_edges or not 0<alpha[i]<255 or alpha[i]/255<config.minimum_unmix_alpha:
            continue
        a=alpha[i]/255
        estimate=[(v-(1-a)*b)/a for v,b in zip(observed,bg)]
        if (min(estimate)<-2 or max(estimate)>257 or
                max(abs(v-old) for v,old in zip(estimate,observed))>config.maximum_rgb_correction):
            continue
        corrected=tuple(round(min(255,max(0,v))) for v in estimate)
        if corrected!=observed:
            colors[i*3:i*3+3]=bytes(corrected)
            audit.append({"x":x,"y":y,"alpha":alpha[i],"rgb_before":list(observed),"rgb_after":list(corrected)})
    final=Image.frombytes("RGB",source.size,bytes(colors)).convert("RGBA")
    final.putalpha(Image.frombytes("L",source.size,bytes(alpha)))
    holes=edge.transparent_holes(final.getchannel("A"),threshold=0)
    if holes.getbbox():
        return None,{**meta,"status":"NOT_APPLICABLE","applicability":"NOT_APPLICABLE",
                     "reason":"Unexpected enclosed transparency; reject instead of filling it"},{}
    warnings=[]
    if transparency_risk in {"translucent_subject","emissive_subject"}:
        warnings.append("Exterior cutout only: source background may be baked into translucent/emissive subject RGB")
    if bridges.histogram()[255]:
        warnings.append("Small gaps sealed for flood safety; inspect retained bridge pixels and true apertures")
    if ambiguous: warnings.append("Some edge colors could not be unmixed reliably; source pixels retained")
    meta.update(status="REVIEW" if warnings else "PASS", execution_status="SUCCEEDED",
        alpha_method="exterior_flood_with_gap_barrier_and_local_color_projection_v1", warnings=warnings,
        soft_alpha_pixels=sum(0<a<255 for a in alpha), alpha_holes=0,
        changed_rgb_pixels=len(audit), rgb_changes=audit, uncertain_edge_pixels=ambiguous,
        retained_background_like_interior_pixels=sum(bool(f) and d<=config.background_tolerance for f,d in zip(fv,dv)),
        source_rgb_preserved_outside_soft_zone=True, foreground_bbox=list(bbox),
        margins={"left":bbox[0],"top":bbox[1],"right":w-bbox[2],"bottom":h-bbox[3]})
    return final,meta,{"foreground":foreground,"removed_background":outside,"gap_barrier":bridges,"soft_zone":zone}
