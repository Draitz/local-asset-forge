"""Offline detector, preservation and optional validation contract regressions."""
import copy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops, ImageDraw

import asset_validation as validation
import edge_preserve as edge
import image_qc
import outline_consistency as outline
from generation_job import payload_digest


def fixture(size=128):
    source = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(source)
    low, high = size//5, size-size//5-1
    d.rectangle((low, low, high, high), fill=(65, 55, 50))
    d.rectangle((low+5, low+5, high-5, high-5), fill=(150, 225, 220))
    # Dark inner details cannot be mistaken for the exterior contour.
    d.rectangle((size//2-6, size//2-6, size//2+6, size//2+6), fill=(15, 10, 10))
    alpha = Image.new("L", source.size)
    ImageDraw.Draw(alpha).rectangle((low+2, low+2, high-2, high-2), fill=255)
    return source, alpha


class OutlineTests(unittest.TestCase):
    def setUp(self):
        self.guards = []
        for name in ("urllib.request.urlopen", "subprocess.run", "comfy_executor.queue_prompt",
                     "comfy_executor.provision_image", "image_visual_qc.call_vision_json",
                     "semantic_validation.LocalQwenSemanticProvider.validate_semantic_locks"):
            guard = patch(name, side_effect=AssertionError("No model/transport allowed"))
            self.guards.append(guard.start()); self.addCleanup(guard.stop)
        self.source, self.alpha = fixture()
        self.ref = outline.detect_outline(self.source)

    def tearDown(self):
        for guard in self.guards:
            guard.assert_not_called()

    def test_only_exterior_and_no_inner_dark_details(self):
        self.assertEqual(self.ref["status"], "APPLICABLE")
        self.assertIsNone(self.ref["mask"].crop((45, 45, 83, 83)).getbbox())
        self.assertIsNone(ImageChops.subtract(self.ref["mask"], self.ref["silhouette"]).getbbox())
        self.assertTrue(self.ref["mask"].getpixel((27, 64)))

    def test_plain_assets_and_unsupported_background_not_applicable(self):
        for color in ((80, 80, 80), (150, 225, 220)):
            plain = Image.new("RGB", (128,128), "white")
            ImageDraw.Draw(plain).rectangle((25,25,102,102), fill=color)
            ref = outline.detect_outline(plain)
            self.assertEqual(ref["status"], "NOT_APPLICABLE")
            self.assertEqual(outline.analyze_outline(plain, plain, ref)["status"], "NOT_APPLICABLE")
        self.assertEqual(outline.detect_outline(Image.new("RGB", (128,128), "black"))["status"], "NOT_APPLICABLE")

    def test_unchanged_reference_pass_and_reproducible_width(self):
        a = outline.analyze_outline(self.source, self.source, self.ref)
        b = outline.analyze_outline(self.source, self.source, outline.detect_outline(self.source))
        self.assertEqual(a, b)
        self.assertEqual(a["status"], "PASS")
        self.assertEqual(a["reference_outline_coverage"], 1)
        self.assertEqual(a["width"]["median"], 5)
        self.assertEqual(a["lost_outline_pixels"], 0)

    def test_local_thinning_review_breaks_and_coordinates(self):
        final = self.source.convert("RGBA")
        # Remove most of one side; interior and other three sides remain intact.
        ImageDraw.Draw(final).rectangle((25,35,28,90), fill=(65,55,50,0))
        report = outline.analyze_outline(self.source, final, self.ref)
        self.assertEqual(report["status"], "REVIEW")
        self.assertGreater(report["width_drop_fraction"], .1)
        self.assertGreater(len(report["thin_segments"]), 0)
        ImageDraw.Draw(final).rectangle((25,35,30,90), fill=(65,55,50,0))
        report = outline.analyze_outline(self.source, final, self.ref)
        self.assertGreater(len(report["interrupted_segments"]), 0)
        self.assertTrue(any(row["difference"] > .5 for row in report["left_right_comparisons"]))

    def test_rgb_only_erasure_is_detected_not_only_alpha_loss(self):
        final = self.source.copy()
        final.paste("white", (25,35,31,91))
        self.assertEqual(outline.analyze_outline(self.source, final, self.ref)["status"], "REVIEW")

    def test_preservation_rgb_band_safe_pixels_silhouette_and_soft_alpha(self):
        base = edge.compose_source_rgb(self.source, self.alpha)
        before = [im.tobytes() for im in (self.source, base, self.alpha)]
        final, stats = outline.preserve_outline(self.source, base, self.alpha, self.ref)
        self.assertGreater(stats["changed_alpha_pixels"], 0)
        for key in ("changed_rgb_pixels", "changed_outside_edge_band", "changed_outside_source_silhouette",
                    "changed_outside_outline", "safe_alpha_changes"):
            self.assertEqual(stats[key], 0)
        self.assertEqual(final.convert("RGB").tobytes(), self.source.tobytes())
        self.assertTrue(any(0 < v < 255 for v in final.getchannel("A").tobytes()))
        self.assertIsNone(edge.transparent_holes(final.getchannel("A")).getbbox())
        self.assertEqual(before, [im.tobytes() for im in (self.source, base, self.alpha)])
        support = final.getchannel("A").point(lambda v: 255 if v else 0)
        self.assertIsNone(ImageChops.subtract(support, self.ref["silhouette"]).getbbox())

    def test_preservation_rejects_rgb_changes_mismatched_reference_and_size(self):
        base = edge.compose_source_rgb(self.source, self.alpha)
        bad = base.copy(); bad.putpixel((64,64), (1,2,3,255))
        with self.assertRaises(ValueError):
            outline.preserve_outline(self.source, bad, self.alpha, self.ref)
        changed = self.source.copy(); changed.putpixel((64,64), (1,2,3))
        with self.assertRaises(ValueError):
            outline.analyze_outline(changed, base, self.ref)
        with self.assertRaises(ValueError):
            outline.analyze_outline(self.source, base.resize((16,16)), self.ref)

    def test_transparent_source_antialias_is_an_upper_bound(self):
        source=self.source.convert("RGBA"); source.putalpha(self.ref["silhouette"])
        source.putpixel((25,64),(*self.source.getpixel((25,64)),100))
        ref=outline.detect_outline(source)
        base=edge.compose_source_rgb(source,self.alpha)
        final,_=outline.preserve_outline(source,base,self.alpha,ref)
        self.assertTrue(0 < final.getpixel((25,64))[3] <= 100)

    def test_transparent_reference_and_insufficient_line_evidence(self):
        source = self.source.convert("RGBA"); source.putalpha(self.ref["silhouette"])
        self.assertEqual(outline.detect_outline(source)["status"], "APPLICABLE")
        plain = Image.new("RGB", (128,128), "white")
        draw = ImageDraw.Draw(plain)
        draw.rectangle((25,25,102,102), fill=(150,225,220))
        draw.line((25,40,25,45), fill="black", width=2)
        self.assertEqual(outline.detect_outline(plain)["status"], "NOT_APPLICABLE")

    def test_config_validation_and_adapter_errors_are_review_never_fail(self):
        for changes in ({"max_width": True}, {"min_contour_fraction": float("nan")}, {"normal_smoothing": 100}):
            with self.assertRaises(ValueError):
                outline.detect_outline(self.source, replace(outline.OutlineConfig(), **changes))
        for rule in ({"unknown": 2}, {"tolerance": {"width_drop_ratio": float("nan")}}, {"required": "yes"}):
            self.assertEqual(outline.outline_consistency_lock(self.source,self.source,rule)["status"], "REVIEW")

    def test_png_reload_technical_qc_and_hash_reproducibility(self):
        source, alpha = fixture(512)
        ref = outline.detect_outline(source)
        final, stats = outline.preserve_outline(source, edge.compose_source_rgb(source, alpha), alpha, ref)
        again, stats2 = outline.preserve_outline(source, edge.compose_source_rgb(source, alpha), alpha, ref)
        self.assertEqual((final.tobytes(),stats), (again.tobytes(),stats2))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"final.png"; final.save(path)
            with Image.open(path) as decoded:
                self.assertEqual(decoded.tobytes(), final.tobytes())
            self.assertEqual(image_qc.technical_qc(path,"inventory_icon")["status"], "PASS")


class ValidationIntegrationTests(unittest.TestCase):
    def test_opt_in_disabled_and_required_not_applicable_handling(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"source.png"
            source, _ = fixture(); source.save(path)
            asset = {"id":"generic_outline_test", "human_approved":True,"human_approval":{"approved":True},
                     "control":{"lock":{"outline":"preserve contour"},"variable":[],"preference":{}}}
            asset["snapshot_sha256"] = payload_digest(asset)
            old = copy.deepcopy(asset)
            rules = validation.resolve_rules(None)
            rules.update(foreground={"mode":"background","rgb":[255,255,255],"distance":24},
                         lock_bindings={"outline":"outline_consistency_lock"}, outline={"required":True})
            report = validation.validate_artifact(path,asset_type=asset,rules=rules,reference_path=path)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["requirements"]["semantic_requirements"], [])
            self.assertEqual(old,asset); self.assertFalse(report["automatic_human_approval"])
            plain=Image.new("RGB",source.size,"white"); ImageDraw.Draw(plain).rectangle((25,25,102,102),fill="gray")
            plain.save(path)
            report = validation.validate_artifact(path,asset_type=asset,rules=rules,reference_path=path)
            self.assertEqual(report["status"], "REVIEW")
            check = next(c for c in report["checks"] if c["check"]=="outline_consistency_lock")
            self.assertEqual(check["status"], "NOT_APPLICABLE")
            self.assertFalse(check["blocking"])
            rules.pop("outline"); rules["lock_bindings"]={"outline":"canvas"}
            with patch("asset_validation._outline_check",side_effect=AssertionError("Must remain opt-in")):
                report=validation.validate_artifact(path,asset_type=asset,rules=rules,reference_path=path)
            self.assertFalse(any(c["check"]=="outline_consistency_lock" for c in report["checks"]))

    def test_outline_review_cannot_override_protected_pixel_fail(self):
        source, _ = fixture()
        with tempfile.TemporaryDirectory() as temp:
            parent=Path(temp)/"parent.png"; final=Path(temp)/"final.png"; mask=Path(temp)/"mask.png"
            source.save(parent); source.putpixel((0,0),(0,0,0)); source.save(final)
            allowed=Image.new("L",source.size); allowed.paste(255,(60,60,70,70)); allowed.save(mask)
            rules=validation.resolve_rules(None); rules["outline"]={"required":True}
            report=validation.validate_artifact(final,reference_path=parent,allowed_mask_path=mask,rules=rules)
            self.assertEqual(report["status"],"FAIL")
            self.assertEqual(next(c for c in report["checks"] if c["check"]=="protected_pixel_lock")["status"],"FAIL")

    def test_bad_primary_reference_hash_only_outline_review(self):
        source, _ = fixture()
        check=validation._outline_check(source,source,{}, {"path":"absent.png","sha256":"bad"})
        self.assertEqual(check["status"],"REVIEW")

    def test_approved_primary_overrides_execution_parent_with_provenance(self):
        import hashlib
        source,_=fixture()
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"primary.png"; source.save(path)
            primary={"candidate_id":"primary", "path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
            check=validation._outline_check(Image.new("RGB",source.size,"white"),source,{},primary)
            self.assertEqual(check["status"],"PASS")
            self.assertEqual(check["metrics"]["approved_reference"],primary)

    def test_not_applicable_cannot_bypass_legacy_semantic_provider_contract(self):
        with self.assertRaises(validation.NeedsReview):
            validation._provider_check("semantic_lock",{"check":"lock:detail"},{},
                {"semantic_lock":lambda *a:{"status":"NOT_APPLICABLE","evidence":"unsupported"}})
        with self.assertRaises(ValueError):
            validation.result("lock:detail","NOT_APPLICABLE")

    def test_unbound_optional_not_applicable_does_not_create_false_fail(self):
        source=Image.new("RGB",(128,128),"white")
        ImageDraw.Draw(source).rectangle((25,25,102,102),fill="gray")
        check=validation._outline_check(source,source,{"required":False},None)
        self.assertEqual(check["status"],"NOT_APPLICABLE")
        self.assertEqual(validation.aggregate([check,validation.result("canvas","PASS")]),"PASS")
        missing=validation._outline_check(source,source,None,None)
        self.assertEqual(missing["status"],"REVIEW")


if __name__ == "__main__":
    unittest.main()
