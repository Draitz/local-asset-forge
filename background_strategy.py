"""Read-only background planning. Selection is not execution or human approval."""
import copy
import hashlib
import io
from pathlib import Path

from PIL import Image

from controlled_background import ControlledConfig, RISKS, probe_background

VERSION = "0.1-experimental"
STRATEGIES = {"native_alpha", "controlled_solid", "semantic_removal", "none"}
CAPABILITY_DEFAULTS = {
    "output_channels": "unknown", "native_alpha_supported": None,
    "controlled_background_supported": None, "expected_generation_background": "unspecified",
    "preferred_background_removal_method": None, "fallback_method": None,
    "transparency_risk": "edge_only",
}


def capabilities(recipe=None, workflow=None):
    """Optional workflow facts, overridden by a recipe's optional policy block.

    Unknown legacy capability is not silently promoted to verified support.
    Native support cannot contradict a workflow's explicit RGB-only facts.
    """
    merged=copy.deepcopy(CAPABILITY_DEFAULTS)
    for source in (workflow or {}, recipe or {}):
        block=source.get("background_capabilities",{})
        if not isinstance(block,dict) or set(block)-set(merged):
            raise ValueError("Invalid background capability fields")
        merged.update(copy.deepcopy(block))
    if merged["output_channels"] not in {"RGB","RGBA","unknown"}:
        raise ValueError("Unknown output channels")
    for field in ("native_alpha_supported","controlled_background_supported"):
        if merged[field] is not None and type(merged[field]) is not bool:
            raise ValueError("Capability flag must be boolean or unknown")
    if merged["expected_generation_background"] not in {"controlled_solid","complex","unspecified","transparent"}:
        raise ValueError("Unknown generation-background contract")
    for field in ("preferred_background_removal_method","fallback_method"):
        if merged[field] is not None and merged[field] not in STRATEGIES:
            raise ValueError("Unknown background method")
    if merged["fallback_method"] not in {None, "semantic_removal"}:
        raise ValueError("Only an explicit semantic_removal fallback is supported in this version")
    if merged["transparency_risk"] not in RISKS:
        raise ValueError("Unknown transparency risk")
    known=(workflow or {}).get("background_capabilities",{})
    if merged["native_alpha_supported"] is True and (
            merged["output_channels"]=="RGB" or known.get("native_alpha_supported") is False):
        raise ValueError("Recipe native-alpha claim contradicts workflow/channel facts")
    return merged


def inspect_source(source_path):
    """Bind metadata and decoded image to the very same bytes, without model calls."""
    raw=Path(source_path).read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        if getattr(image,"n_frames",1)!=1:
            raise ValueError("Single-frame source required")
        original_mode=image.mode; fmt=image.format
        alpha_present="A" in image.getbands() or "transparency" in image.info
        rgba=image.convert("RGBA")
    alpha=rgba.getchannel("A"); w,h=rgba.size; data=alpha.tobytes()
    border=set(range(w))|set(range((h-1)*w,h*w))|{y*w+x for y in range(h) for x in (0,w-1)}
    exterior=sum(data[i]<=8 for i in border)/len(border)
    content=sum(a>8 for a in data)
    usable=alpha_present and exterior>=.98 and 16<=content<w*h and max(data)>8
    return rgba,{"source_path":str(Path(source_path).resolve()),"source_sha256":hashlib.sha256(raw).hexdigest(),
        "source_channels":original_mode,"source_format":fmt,"dimensions":[w,h],
        "alpha_present":alpha_present,"alpha_extrema":list(alpha.getextrema()),
        "transparent_border_fraction":exterior,"usable_existing_alpha":usable,
        "alpha_validation_scope":"nonempty alpha support and transparent border, not semantic correctness"}


def resolve_background_strategy(source_path, *, recipe=None, workflow=None, asset_type=None,
                                desired_background=None, background_context=None, transparency_risk=None,
                                semantic_available=True, controlled_config=ControlledConfig()):
    """Resolve a proposal only; never run BiRefNet or overwrite any input.

    Priority: explicit delivery intent, usable existing alpha, declared context
    with verified border, then an explicitly chosen semantic method/fallback.
    Unknown opaque legacy inputs remain REVIEW rather than defaulting to BiRefNet.
    """
    cap=capabilities(recipe,workflow)
    policy=(asset_type or {}).get("background_policy",{})
    desired=desired_background if desired_background is not None else policy.get("desired_background")
    context=background_context if background_context is not None else policy.get(
        "generation_background",cap["expected_generation_background"])
    risk=transparency_risk if transparency_risk is not None else policy.get("transparency_risk",cap["transparency_risk"])
    if desired not in {None,"transparent","retain"} or context not in {"controlled_solid","complex","unspecified","transparent"}:
        raise ValueError("Invalid requested background behavior/context")
    if risk not in RISKS or type(semantic_available) is not bool:
        raise ValueError("Invalid risk or semantic availability")
    source,metadata=inspect_source(source_path)
    report={**metadata,"strategy_id":None,"strategy_version":VERSION,"status":"REVIEW",
        "asset_type_id":(asset_type or {}).get("id"),"asset_type_snapshot_sha256":(asset_type or {}).get("snapshot_sha256"),
        "asset_category":(asset_type or {}).get("classification",{}).get("asset_type"),
        "recipe_id":(recipe or {}).get("recipe_id"),"workflow_id":(workflow or {}).get("id"),
        "capability_snapshot":cap,"desired_background":desired,"generation_background":context,
        "transparency_risk":risk,"estimated_background":None,"suitability":None,
        "alpha_method":None,"output_sha256":None,"fallback_reason":None,
        "warnings":[],"execution_supported_by_legacy_finalizer":False,"automatic_human_approval":False}
    def choose(strategy,reason):
        report.update(strategy_id=strategy,reason=reason,status="RESOLVED",
            alpha_method={"none":"preserve_source", "native_alpha":"preserve_existing_alpha",
                "controlled_solid":"exterior_flood_with_gap_barrier_and_local_color_projection_v1",
                "semantic_removal":"BiRefNet"}[strategy],
            execution_supported_by_legacy_finalizer=strategy=="semantic_removal")
        if risk in {"translucent_subject","emissive_subject"} and strategy not in {"native_alpha","none"}:
            report["warnings"].append("RGB may contain baked-in background; exterior extraction does not recover physical transparency")
        report["validation_recommendation"]="REVIEW" if report["warnings"] else "PENDING"
        return report
    if desired=="retain":
        return choose("none","Asset/delivery intent explicitly retains the background")
    if desired is None:
        return {**report,"reason":"Explicit delivery intent or Asset Type background policy required"}
    if metadata["usable_existing_alpha"]:
        report["native_generation_verified"]=cap["native_alpha_supported"] is True
        if cap["native_alpha_supported"] is not True:
            report["warnings"].append("Existing usable alpha will be reused; no native-generation capability is claimed")
        return choose("native_alpha","Actual usable alpha takes precedence; no new removal needed")
    report["native_generation_verified"]=False
    if cap["native_alpha_supported"] is True:
        report["warnings"].append("Declared native-alpha capability did not produce usable alpha in this source")
    if metadata["alpha_present"] and metadata["alpha_extrema"]!=[255,255]:
        return {**report,"reason":"Existing nonopaque alpha failed usability checks; do not overwrite it automatically"}
    preferred=policy.get("preferred_background_removal_method",cap["preferred_background_removal_method"])
    if preferred is not None and preferred not in STRATEGIES:
        raise ValueError("Unknown preferred strategy")
    if context=="controlled_solid" and cap["controlled_background_supported"] is not False:
        suitability=probe_background(source,controlled_config)
        report.update(estimated_background=suitability.get("estimated_background"),suitability=suitability)
        if suitability["applicability"]=="APPLICABLE":
            return choose("controlled_solid","Explicit controlled background plus suitable actual border; subject topology checked during matting")
        report["fallback_reason"]=suitability["reason"]
    elif context=="controlled_solid":
        report["fallback_reason"]="Recipe explicitly excludes controlled-background support"
    elif context=="complex" or preferred=="semantic_removal":
        if semantic_available:
            return choose("semantic_removal","Complex background or explicit semantic-removal preference")
        report["fallback_reason"]="Configured semantic-removal workflow unavailable"
    fallback=cap["fallback_method"]
    if report["fallback_reason"] and fallback=="semantic_removal" and semantic_available:
        report["warnings"].append("Explicit semantic fallback proposed; model execution still requires authorization")
        return choose("semantic_removal","Configured fallback after controlled-background rejection")
    return {**report,"reason":report["fallback_reason"] or "No verified applicable strategy; no universal semantic default"}
