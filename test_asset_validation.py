"""Offline rules, state separation, synthetic boundary cases and real image regressions."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageChops, ImageDraw
import asset_validation as validation
import precision_edit as precision
import production_session as sessions
from generation_job import payload_digest


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="af-validation-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.parent = self.root / "parent.png"
        self.final = self.root / "final.png"
        self.mask = self.root / "mask.png"
        image = Image.new("RGB", (48,48), "white")
        ImageDraw.Draw(image).rectangle((8,6,39,43), fill=(130,40,60))
        image.save(self.parent); image.save(self.final)
        mask = Image.new("L", (48,48)); mask.paste(255,(14,20,34,38)); mask.save(self.mask)
        self.rules = validation.resolve_rules(None)
        self.rules.update(foreground={"mode":"background","rgb":[255,255,255],"distance":24},
                          lock_bindings={"outline":"silhouette","position":"geometry"},
                          variable_bindings={"accent":{"validator":"masked_hsv_color","target":"panel",
                              "values":{"green":{"hue_degrees":[90,170]},"blue":{"hue_degrees":[200,250]}}}})
        self.asset = {"id":"generic_armor_widget", "human_approved":True, "human_approval":{"approved":True},
                      "control":{"lock":{"outline":"same outline","position":"same center"},
                                 "variable":["accent"],"preference":{"specular_variation":"may vary"}}}
        self.seal()

    def seal(self):
        self.asset["snapshot_sha256"] = payload_digest({k:v for k,v in self.asset.items() if k!="snapshot_sha256"})

    def evaluate(self, **kw):
        return validation.validate_artifact(self.final, **{
            "reference_path":self.parent,"allowed_mask_path":self.mask,"asset_type":self.asset,"rules":self.rules,**kw})

    def checks(self, report):
        return {r["check"]:r for r in report["checks"]}

    def test_requirements_keep_controls_separate_and_pass_does_not_approve(self):
        old = copy.deepcopy(self.asset); result = self.evaluate()
        self.assertEqual(result["status"],"PASS")
        self.assertEqual(result["requirements"]["control"],self.asset["control"])
        self.assertEqual(self.asset,old)
        self.assertFalse(result["automatic_human_approval"])
        self.assertFalse(self.checks(result)["preference:specular_variation"]["blocking"])

    def test_one_protected_alpha_pixel_fails(self):
        image=precision.rgba(self.final); image.putpixel((0,0),(255,255,255,254)); image.save(self.final)
        report=self.evaluate()
        self.assertEqual(report["status"],"FAIL")
        self.assertEqual(self.checks(report)["protected_pixel_lock"]["metrics"]["changed_protected_pixel_count"],1)

    def test_canvas_size_mismatch_fails(self):
        Image.new("RGB",(24,24),"white").save(self.final)
        self.assertEqual(self.checks(self.evaluate())["canvas"]["status"],"FAIL")

    def test_approved_type_canvas_takes_precedence_over_generation_dimensions(self):
        self.asset.update(primary_reference_candidate_id="ref",references=[{"candidate_id":"ref","width":48,"height":48}])
        self.seal()
        Image.new("RGB",(24,24),"white").save(self.final)
        self.assertEqual(self.checks(self.evaluate(dimensions=[24,24],allowed_mask_path=None))["canvas"]["status"],"FAIL")

    def test_center_and_silhouette_locks_fail_for_shifted_shape(self):
        im=Image.new("RGB",(48,48),"white"); ImageDraw.Draw(im).rectangle((16,6,47,43),fill=(130,40,60)); im.save(self.final)
        report=self.evaluate(allowed_mask_path=None)
        self.assertEqual(self.checks(report)["geometry"]["status"],"FAIL")
        self.assertEqual(self.checks(report)["silhouette"]["status"],"FAIL")

    def test_geometry_diagnostics_do_not_block_when_not_locked(self):
        self.asset["control"]["lock"]={"canvas":"same size"}; self.seal()
        self.rules["lock_bindings"]={"canvas":"canvas"}
        im=Image.new("RGB",(48,48),"white"); ImageDraw.Draw(im).rectangle((16,6,47,43),fill=(130,40,60)); im.save(self.final)
        report=self.evaluate(allowed_mask_path=None)
        self.assertEqual(report["status"],"PASS")
        self.assertFalse(self.checks(report)["geometry"]["blocking"])

    def test_semantic_provider_missing_and_failure_are_review_not_false_pass(self):
        self.asset["control"]["lock"]["detail_count"]="three fasteners"; self.seal()
        self.assertEqual(self.evaluate()["status"],"REVIEW")
        def unavailable(*args): raise RuntimeError("local model unavailable")
        self.assertEqual(self.evaluate(providers={"semantic_lock":unavailable})["status"],"REVIEW")
        for state in ("PASS","FAIL"):
            report=self.evaluate(providers={"semantic_lock":lambda *args,s=state:{"status":s,"evidence":"explicit test evidence"}})
            self.assertEqual(report["status"],state)

    def test_preference_deviation_is_nonblocking_even_provider_fail(self):
        report=self.evaluate(providers={"preference":lambda *args:{"status":"FAIL","evidence":"reflection moved"}})
        self.assertEqual(report["status"],"PASS")
        advisory=self.checks(report)["preference:specular_variation"]
        self.assertEqual(advisory["status"],"REVIEW"); self.assertFalse(advisory["blocking"])

    def test_color_verification_uses_configured_property_and_region(self):
        image=Image.open(self.final).copy(); image.paste((0,180,70),(14,20,34,38)); image.save(self.final)
        for value,status in (("green","PASS"),("blue","FAIL"),("unknown","REVIEW")):
            r=self.evaluate(requested_variable="accent",requested_value=value)
            self.assertEqual(self.checks(r)["requested_variable"]["status"],status)
        self.assertEqual(self.checks(self.evaluate(requested_variable="shape",requested_value="round"))["requested_variable"]["status"],"FAIL")

    def test_hash_tampering_and_missing_required_mask_fail(self):
        for kwargs in ({"expected_hashes":{"image":"wrong"}},
                       {"expected_hashes":{"allowed_mask":"known"},"allowed_mask_path":None}):
            self.assertEqual(self.evaluate(**kwargs)["status"],"FAIL")

    def test_blend_outside_allowed_is_rejected(self):
        blend=Image.open(self.mask).copy(); blend.putpixel((0,0),1); path=self.root/'blend.png'; blend.save(path)
        self.assertEqual(self.evaluate(blend_mask_path=path)["status"],"FAIL")
        self.assertEqual(self.evaluate(blend_mask_path=path,allowed_mask_path=None)["status"],"FAIL")

    def test_missing_approved_type_never_claims_full_validation(self):
        rules=validation.resolve_rules(None)
        self.assertEqual(self.evaluate(asset_type=None,rules=rules)["status"],"REVIEW")

    def test_invalid_type_hash_or_rule_binding_rejected(self):
        self.asset["control"]["lock"]["position"]="tampered"
        with self.assertRaises(ValueError): self.evaluate()
        self.seal(); self.rules["lock_bindings"]["not_declared"]="canvas"
        with self.assertRaises(ValueError): self.evaluate()

    def test_boundary_jump_is_review_never_fail_and_natural_edge_passes(self):
        mask=Image.open(self.mask).copy(); parent=Image.new("RGBA",(48,48),(80,80,80,255))
        final=parent.copy(); final.paste((240,240,240,255),(14,20,34,38))
        self.assertEqual(validation.boundary_seam(parent,final,mask)["status"],"REVIEW")
        self.assertEqual(validation.boundary_seam(final,final,mask)["status"],"PASS")

    def test_inward_halo_detected_beyond_exact_boundary(self):
        mask=Image.open(self.mask).copy(); parent=Image.new("RGBA",(48,48),(80,80,80,255)); final=parent.copy()
        ring=ImageChops.subtract(precision._erode_mask(mask,1),precision._erode_mask(mask,2))
        final.paste((250,250,250,255),(0,0),ring)
        report=validation.boundary_seam(parent,final,mask)
        self.assertEqual(report["status"],"REVIEW")
        self.assertGreater(report["metrics"]["contours"][0]["halo_fraction"],.1)

    def test_internal_reflection_away_from_boundary_is_not_a_seam(self):
        mask=Image.open(self.mask).copy(); parent=Image.new("RGBA",(48,48),(80,80,80,255)); final=parent.copy()
        ImageDraw.Draw(final).rectangle((21,27,25,30),fill=(250,250,250,255))
        self.assertEqual(validation.boundary_seam(parent,final,mask)["status"],"PASS")

    def test_changed_brightness_layout_is_an_advisory_only(self):
        mask=Image.open(self.mask).copy()
        parent=Image.new("RGBA",(48,48),(80,80,80,255)); final=parent.copy()
        ImageDraw.Draw(parent).rectangle((17,23,20,33),fill=(250,250,250,255))
        ImageDraw.Draw(final).rectangle((27,23,30,33),fill=(250,250,250,255))
        signal=validation._appearance_signal(parent,final,mask)
        self.assertEqual(signal["status"],"REVIEW"); self.assertFalse(signal["blocking"])
        self.assertEqual(validation.aggregate([validation.result("lock","PASS"),signal]),"PASS")

    def test_soft_blend_contours_are_checked(self):
        path=self.root/'blend.png'
        precision.build_blend_mask(self.mask,path,erosion=2,feather=3,expected_allowed_sha256=precision.sha256(self.mask))
        parent=precision.rgba(self.parent); mask=Image.open(self.mask).copy(); blend=Image.open(path).copy()
        final=Image.composite(Image.new("RGBA",parent.size,(160,60,80,255)),parent,blend)
        report=validation.boundary_seam(parent,final,mask,blend)
        self.assertEqual(report["status"],"PASS")
        self.assertTrue(any(c["contour"].startswith("blend_") for c in report["metrics"]["contours"]))


class RunnerValidationTests(unittest.TestCase):
    def setUp(self):
        import test_series_execution as fixtures
        self.fixture=fixtures.SeriesExecutionTests(); self.addCleanup(self.fixture.doCleanups); self.fixture.setUp()

    def test_all_runner_kinds_have_separate_validation_and_resume_is_stable(self):
        f=self.fixture; completed=f.execute(allow_generation=True)
        self.assertEqual(completed["status"],"SUCCEEDED")
        self.assertIn(completed["validation"]["status"],validation.STATES)
        for run in f.f.load()["generation_runs"]:
            self.assertEqual(run["status"],"SUCCEEDED")
            self.assertIn(run["validation"]["status"],validation.STATES)
            self.assertTrue(all("validation" in j for j in run["jobs"]))
        self.assertEqual(f.resume()["validation"],completed["validation"])

    def test_validator_exception_does_not_turn_execution_into_failure(self):
        with patch.object(validation,"validate_artifact",side_effect=RuntimeError("validator unavailable")):
            run=self.fixture.execute(allow_generation=True)
        self.assertEqual(run["status"],"SUCCEEDED")
        self.assertEqual(run["validation"]["status"],"REVIEW")
        self.assertEqual(len(self.fixture.f.load()["candidates"]),len(self.fixture.before["candidates"])+2)


class RealRegressionTests(unittest.TestCase):
    def test_c040_seam_review_c041_reflection_does_not_hard_fail(self):
        sid="e2e_fantasy_potions_20260922_105427_d044e8fb"
        if not sessions.session_path(sid).exists(): self.skipTest("Local real-image regression fixtures unavailable")
        session=sessions.load_session(sid)
        for suffix,seam in (("c040","REVIEW"),("c041","PASS")):
            candidate=sessions.get_candidate(session,sid+"_"+suffix)
            run=next(r for r in session["generation_runs"] if r["run_id"]==candidate["settings"]["run_id"])
            report=validation.validate_artifact(candidate["path"],**validation._artifact_context(session,candidate,run))
            checks={c["check"]:c for c in report["checks"]}
            self.assertEqual(checks["boundary_seam"]["status"],seam)
            self.assertEqual(checks["protected_pixel_lock"]["metrics"]["changed_protected_pixel_count"],0)
            self.assertEqual(checks["requested_variable"]["status"],"PASS")
            self.assertEqual(report["status"],"REVIEW")  # unresolved semantic LOCKs
            self.assertFalse(any(c["blocking"] for c in report["checks"] if c["check"].startswith("preference:")))


if __name__=="__main__": unittest.main()
