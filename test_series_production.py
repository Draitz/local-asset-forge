"""Offline approved-type and singleton-series planning, with live HTTP blocked."""

import copy
import json
import unittest
from pathlib import Path

from PIL import Image

import comfy_executor as comfy
import mask_provider as masks
import precision_edit as precision
import production_session as sessions
import series_production as series
import test_precision_edit as fixtures


class SeriesTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.PrecisionSessionTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.f = self.fixture.f
        self.f.patch(sessions, "TYPE_ROOT", self.f.root / "asset_types")
        self.parent = sessions.get_candidate(self.f.load(), self.fixture.parent_id)
        self.type_id = "test_bottle_type"
        self.locked = {"bottle_body": "pear-shaped", "neck": "slender", "fill_level": "exactly as reference"}
        self.preferences = {"highlight_placement": "similar", "reflection_shape": "similar"}
        self.variables = ["liquid_color", "potion_function", "potion_variant"]
        self.approval = {"approved": True, "approved_by": "test human", "source": "explicit_test_instruction",
                         "scope": "test_asset_type", "note": "Approve this type only, not future candidates."}
        self.bundle = masks.provide_mask("manual", parent_candidate_id=self.parent["id"],
            parent_image_path=self.parent["path"], parent_image_sha256=precision.sha256(self.parent["path"]),
            output_directory=self.f.root / "mask_provider", mask_origin="test manual gold",
            options={"path": str(self.fixture.mask), "sha256": precision.sha256(self.fixture.mask)})

    def approve(self, **kwargs):
        return sessions.approve_asset_type(self.f.load(), **{
            "type_id": self.type_id, "display_name": "Test Bottle Type", "locked": self.locked,
            "variables": self.variables, "preferences": self.preferences,
            "reference_candidate_ids": [self.parent["id"], self.fixture.source_id],
            "primary_reference_candidate_id": self.parent["id"], "root_candidate_id": self.f.parent_id,
            "human_approval": self.approval, "mask_bundle": self.bundle, **kwargs})

    def plan(self, **kwargs):
        return series.plan_series(self.f.session_id, **{
            "asset_type_id": self.type_id, "variable": "liquid_color", "values": ["red", "green", "violet"],
            "seeds": [101, 102, 103], "mask_bundle": self.bundle, **kwargs})

    def outputs(self, plan):
        raw, final = self.f.root / "series_raw.png", self.f.root / "series_final.png"
        Image.new("RGB", (1024, 1024), "purple").save(raw)
        p = plan["plan"]
        precision.compose_png(p["reference"]["path"], raw, p["allowed_mask"]["path"], final)
        return raw, final

    def review(self, **checks):
        return {"source": "human", "reviewer": "test reviewer",
                "checks": {**{key: True for key in self.locked}, **checks}}

    def verify(self, plan, **kwargs):
        raw, final = self.outputs(plan)
        return series.verify_series_output(self.f.session_id, **{
            "series_id": plan["series_id"], "job_index": 1, "raw_path": raw, "final_path": final, **kwargs})

    def test_type_saved_with_explicit_approval_references_hashes_and_provenance(self):
        before = self.f.load(); result = self.approve(); after = self.f.load()
        self.assertEqual(sessions.load_approved_type(self.type_id), result)
        self.assertEqual(after["phase"], "TYPE_APPROVED")
        self.assertEqual(after["approved_type_id"], self.type_id)
        self.assertEqual(result["control"], {"lock": self.locked, "variable": self.variables, "preference": self.preferences})
        self.assertEqual(result["human_approval"]["scope"], "test_asset_type")
        self.assertEqual(after["candidates"], before["candidates"])
        self.assertEqual(after["selected_candidate_ids"], before["selected_candidate_ids"])
        self.assertEqual(after["reference_candidate_ids"], before["reference_candidate_ids"])
        for reference in result["references"] + [result["root_reference"]]:
            self.assertEqual(precision.sha256(reference["path"]), reference["sha256"])
            self.assertEqual(reference["lineage"][0], self.f.parent_id)
            self.assertTrue(reference["recipe_id"]); self.assertTrue(reference["workflow_id"])
            self.assertTrue(Path(reference["generation_payload"]["path"]).is_file())
        series._validate_type(result)

    def test_type_requires_explicit_human_approval(self):
        for record in (None, {**self.approval, "approved": False}, {"approved": True}):
            with self.assertRaisesRegex(ValueError, "human_approval"):
                self.approve(human_approval=record)
        self.assertFalse((sessions.TYPE_ROOT / (self.type_id + ".json")).exists())

    def test_lock_variable_preference_conflicts_rejected_before_type_saved(self):
        for kwargs in ({"variables": ["neck"]}, {"preferences": {"neck": "similar"}},
                       {"preferences": {"liquid_color": "blue"}}):
            with self.assertRaisesRegex(ValueError, "disjoint"):
                self.approve(**kwargs)
        self.assertFalse((sessions.TYPE_ROOT / (self.type_id + ".json")).exists())

    def test_references_and_lineage_must_exist_and_agree(self):
        with self.assertRaises(KeyError):
            self.approve(reference_candidate_ids=[self.parent["id"], "missing"])
        with self.assertRaisesRegex(ValueError, "root"):
            self.approve(root_candidate_id="other_root")
        self.f.change(lambda s: sessions.get_candidate(s, self.parent["id"]).update(parent_candidate_id=self.parent["id"]))
        with self.assertRaisesRegex(ValueError, "cycle"):
            self.approve()

    def test_reference_image_missing_and_type_overwrite_rejected(self):
        path = Path(self.parent["path"]); original = path.read_bytes(); path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.approve()
        path.write_bytes(original)
        self.approve()
        with self.assertRaises(FileExistsError):
            self.approve()

    def test_series_all_start_from_primary_with_precision_route_and_metadata(self):
        self.approve(); before = self.f.load(); plan = self.plan()
        self.assertEqual(plan["status"], "PLANNED")
        self.assertEqual(len(plan["jobs"]), 3)
        for job, color in zip(plan["jobs"], ("red", "green", "violet")):
            self.assertEqual(job["asset_type_id"], self.type_id)
            self.assertEqual(job["parent_candidate_id"], self.parent["id"])
            self.assertEqual(job["reference_candidate_id"], self.parent["id"])
            self.assertEqual(job["lineage"], [self.f.parent_id, self.parent["id"]])
            self.assertNotEqual(job["parent_candidate_id"], self.fixture.source_id)
            self.assertEqual(job["root_candidate_id"], self.f.parent_id)
            self.assertEqual(job["requested_variable"], "liquid_color")
            self.assertEqual(job["variable_value"], color)
            self.assertEqual(job["recipe_id"], "qwen_masked_edit_v1")
            self.assertEqual(job["mask_provider"], "manual")
            self.assertEqual(job["mask_sha256"], self.bundle["metadata"]["mask_sha256"])
            self.assertEqual(job["batch_size"], 1)
            self.assertIn(f"to {color}.", job["edit_instruction"])
            self.assertEqual(job["output_status"], "PLANNED")
            self.assertIsNone(job["candidate_id"]); self.assertIsNone(job["prompt_id"])
            self.assertTrue(Path(job["payload_snapshot_path"]).is_file())
        after = self.f.load()
        self.assertEqual(after["candidates"], before["candidates"])
        self.assertEqual(after["generation_runs"], before["generation_runs"])
        self.assertEqual(after["phase"], "TYPE_APPROVED")
        self.assertEqual(series.load_series_plan(self.f.session_id, plan["series_id"]), plan)
        self.f.queue.assert_not_called(); self.f.upload.assert_not_called(); self.f.download.assert_not_called()

    def test_other_variables_and_invalid_seeds_rejected(self):
        self.approve()
        for variable in ("neck", "potion_function", "potion_variant", "unknown"):
            with self.assertRaises(series.SeriesError):
                self.plan(variable=variable)
        for seeds in ([1, 1, 1], [1], [1, 2, True], [-1, 2, 3]):
            with self.assertRaises(series.SeriesError):
                self.plan(seeds=seeds)
        self.assertEqual(self.f.load().get("series_plans", []), [])

    def test_mask_sources_configurable_without_changing_series_routing(self):
        self.approve()
        for source in ("manual", "color_seed", "sam_points"):
            # Synthetic provider proposals; provider algorithms have their own offline tests.
            bundle = copy.deepcopy(self.bundle)
            bundle["metadata"]["mask_source"] = source
            bundle["manifest_sha256"] = masks.payload_digest(bundle["metadata"])
            plan = self.plan(mask_bundle=bundle, values=["green"], seeds=[100])
            self.assertEqual(plan["jobs"][0]["mask_provider"], source)
            self.assertEqual(plan["jobs"][0]["recipe_id"], precision.RECIPE_ID)

    def test_mask_cannot_expose_glass_outside_type_boundary(self):
        self.approve()
        image = Image.open(self.fixture.mask).copy(); image.putpixel((299, 600), 255)
        path = self.f.root / "bad_mask.png"; image.save(path)
        bundle = masks.provide_mask("manual", parent_candidate_id=self.parent["id"], parent_image_path=self.parent["path"],
            parent_image_sha256=precision.sha256(self.parent["path"]), output_directory=self.f.root / "bad_provider",
            mask_origin="test expanded mask", options={"path": str(path), "sha256": precision.sha256(path)})
        with self.assertRaisesRegex(series.SeriesError, "LOCK violation"):
            self.plan(mask_bundle=bundle)

    def test_missing_lock_review_does_not_pass_and_preferences_are_not_hard_locks(self):
        self.approve(); plan = self.plan(); before = self.f.load()
        pending = self.verify(plan)
        self.assertEqual(pending["jobs"][0]["output_status"], "PLANNED")
        self.assertEqual(pending["jobs"][0]["validation"]["status"], "REVIEW")
        passed = self.verify(plan, lock_review=self.review())
        self.assertEqual(passed["jobs"][0]["output_status"], "PLANNED")
        self.assertEqual(passed["jobs"][0]["manual_validation"]["status"], "PASS")
        self.assertNotIn("highlight_placement", passed["jobs"][0]["lock_review"]["checks"])
        self.assertIsNone(passed["jobs"][0]["candidate_id"])
        self.assertEqual(self.f.load(), before)

    def test_semantic_lock_violation_fails_job_without_human_approval(self):
        self.approve(); plan = self.plan(); before = self.f.load()
        result = self.verify(plan, lock_review=self.review(fill_level=False))
        self.assertEqual(result["jobs"][0]["output_status"], "PLANNED")
        self.assertEqual(result["jobs"][0]["validation"]["status"], "FAIL")
        self.assertEqual(result["status"], "PLANNED")
        self.assertEqual(result["validation"]["status"], "FAIL")
        self.assertEqual(self.f.load(), before)

    def test_one_protected_rgba_change_fails_despite_positive_human_checks(self):
        self.approve(); plan = self.plan(); raw, final = self.outputs(plan)
        image = precision.rgba(final); image.putpixel((0, 0), (255, 255, 255, 254)); image.save(final)
        result = series.verify_series_output(self.f.session_id, series_id=plan["series_id"], job_index=1,
                                             raw_path=raw, final_path=final, lock_review=self.review())
        self.assertEqual(result["jobs"][0]["output_status"], "PLANNED")
        self.assertEqual(result["jobs"][0]["validation"]["status"], "FAIL")
        self.assertEqual(result["jobs"][0]["pixel_proof"]["changed_protected_pixel_count"], 1)

    def test_aliased_raw_final_and_incomplete_review_fail(self):
        self.approve(); plan = self.plan(); raw, final = self.outputs(plan)
        result = series.verify_series_output(self.f.session_id, series_id=plan["series_id"], job_index=1,
                                             raw_path=final, final_path=final)
        self.assertEqual(result["jobs"][0]["output_status"], "PLANNED")
        self.assertEqual(result["jobs"][0]["validation"]["status"], "FAIL")
        result = series.verify_series_output(self.f.session_id, series_id=plan["series_id"], job_index=2,
                                             raw_path=raw, final_path=final, lock_review={"source": "AI", "checks": {}})
        self.assertEqual(result["jobs"][1]["output_status"], "PLANNED")
        self.assertEqual(result["jobs"][1]["validation"]["status"], "FAIL")

    def test_plan_payload_and_type_reference_tampering_rejected(self):
        self.approve(); plan = self.plan()
        payload_path = Path(plan["jobs"][0]["payload_snapshot_path"])
        original = payload_path.read_bytes(); payload_path.write_text('{}')
        with self.assertRaisesRegex(series.SeriesError, "payload SHA256"):
            series.load_series_plan(self.f.session_id, plan["series_id"])
        payload_path.write_bytes(original)
        path = sessions.TYPE_ROOT / (self.type_id + ".json")
        original_type = path.read_bytes(); asset_type = json.loads(original_type)
        asset_type["control"]["lock"]["neck"] = "changed"; sessions.atomic_write_json(path, asset_type)
        with self.assertRaisesRegex(series.SeriesError, "type changed"):
            series.load_series_plan(self.f.session_id, plan["series_id"])
        path.write_bytes(original_type)
        reference = Path(asset_type["references"][0]["path"]); reference.write_bytes(reference.read_bytes() + b"tampered")
        with self.assertRaisesRegex(precision.PrecisionError, "SHA256"):
            series.load_series_plan(self.f.session_id, plan["series_id"])

    def test_variant_chain_tampering_rejected(self):
        self.approve(); plan = self.plan()
        path = Path(self.f.load()["series_plans"][0]["path"])
        plan["jobs"][1]["parent_candidate_id"] = self.fixture.source_id
        sessions.atomic_write_json(path, plan)
        with self.assertRaisesRegex(series.SeriesError, "primary lineage"):
            series.load_series_plan(self.f.session_id, plan["series_id"])


if __name__ == "__main__":
    unittest.main()
