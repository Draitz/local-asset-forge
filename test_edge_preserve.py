"""Offline alpha invariants and strict typed replay; no inference paths allowed."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageChops, ImageDraw

import edge_preserve as edge
import finalization_semantic_qc as semantic_qc
import image_qc
import image_visual_qc as vision
import semantic_validation as semantic
import forge_paths


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.guards = []
        for name in ("urllib.request.urlopen", "subprocess.run", "semantic_validation.evaluate",
                     "semantic_validation.LocalQwenSemanticProvider.validate_semantic_locks",
                     "image_visual_qc.call_vision_json", "comfy_executor.queue_prompt"):
            guard = patch(name, side_effect=AssertionError("No inference or transport"))
            self.guards.append(guard.start())
            self.addCleanup(guard.stop)

    def tearDown(self):
        for guard in self.guards:
            guard.assert_not_called()


class CountNormalizationTests(OfflineTests):
    def parse(self, observed, expected=2, validator="semantic_count_lock", legacy_expected=None, **overrides):
        requirement = {"id": "count", "check": "count", "group": "lock", "property": "count",
                       "expected": expected, "validator": validator, "min_confidence": .85,
                       "hard_semantic_lock": True, "supplemental_to": []}
        row = {"requirement_id": "count", "observed": observed, "status": "PASS",
               "confidence": .98, "evidence": "Recorded evidence", **overrides}
        if legacy_expected is not None:
            row["expected"] = legacy_expected
        raw = {"requirements": [row]}
        original = copy.deepcopy(raw)
        report = semantic_qc.replay(raw, requirements=[requirement], hashes={"reference": "a", "image": "b"},
            recorded_hashes={"reference": "a", "image": "b"}, model_id="recorded-model", provider_id="recorded-provider")
        self.assertEqual(raw, original)
        self.assertFalse(report["automatic_human_approval"])
        return report

    def test_strict_integer_strings_and_raw_snapshot(self):
        for value in ("0", "1", "2", "123"):
            with self.subTest(value=value):
                report = self.parse(value, expected=int(value))
                row = report["requirements"][0]
                self.assertEqual(report["status"], "PASS")
                self.assertIs(type(row["observed"]), int)
                self.assertEqual(row["observed"], int(value))
                self.assertEqual(row["normalization"]["original_observed"], value)
                self.assertEqual(report["raw_structured_response_snapshot"]["requirements"][0]["observed"], value)

    def test_invalid_integer_values_do_not_pass(self):
        for value in ("two", "2 rings", "1.0", "2.0", " 2", "2 ", "+2", "02", "2e0", "２", "٢", True, False, 2.0, [], {}, None):
            with self.subTest(value=value):
                self.assertEqual(self.parse(value)["status"], "REVIEW")

    def test_controller_expected_is_the_only_authority(self):
        report = self.parse("2", expected=2)
        self.assertIs(type(report["requirements"][0]["expected"]), int)
        report = self.parse("2", expected=1)
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(report["requirements"][0]["expected"], 1)
        # Legacy model 'expected' may not authorize a different count or type.
        report = self.parse("2", expected=2, legacy_expected="100 wrong model expectation")
        self.assertEqual(report["requirements"][0]["expected"], 2)

    def test_noninteger_expectations_never_coerce(self):
        for value in ("1", "true", 1):
            self.assertEqual(self.parse(value, expected=True, validator="semantic_presence_lock")["status"], "REVIEW")
        row = self.parse("2", expected="2", validator="semantic_property_lock")["requirements"][0]
        self.assertIs(type(row["observed"]), str)
        self.assertNotIn("normalization", row)

    def test_mismatch_negative_confidence_and_status_stay_strict(self):
        self.assertEqual(self.parse("3", status="FAIL")["status"], "FAIL")
        for observed, extras in (("-1", {"status": "FAIL"}), ("2", {"confidence": "0.98"}),
                                 ("2", {"confidence": .2}), ("2", {"status": "FAIL"})):
            self.assertEqual(self.parse(observed, **extras)["status"], "REVIEW")


class AlphaRecoveryTests(OfflineTests):
    def setUp(self):
        super().setUp()
        self.source = Image.new("RGB", (512, 512), "white")
        draw = ImageDraw.Draw(self.source)
        draw.rectangle((80, 80, 432, 432), fill=(70, 50, 40))
        draw.rectangle((88, 88, 424, 424), fill=(70, 170, 190))
        self.alpha = Image.new("L", self.source.size)
        ImageDraw.Draw(self.alpha).rectangle((88, 88, 424, 424), fill=255)

    def test_all_radii_rgb_png_roundtrip_band_background_holes_and_qc(self):
        original = self.alpha.tobytes()
        with tempfile.TemporaryDirectory() as temp:
            for radius in (1, 2, 3):
                with self.subTest(radius=radius):
                    corrected, stats = edge.recover_alpha(self.source, self.alpha, edge.RecoveryConfig(radius))
                    self.assertGreater(stats["recovered_pixels"], 0)
                    self.assertEqual(stats["changed_outside_edge_band"], 0)
                    self.assertEqual(stats["alpha_decreased_pixels"], 0)
                    band = edge.edge_band(self.alpha, radius)
                    delta = ImageChops.difference(corrected, self.alpha)
                    self.assertIsNone(ImageChops.multiply(delta, ImageChops.invert(band)).getbbox())
                    for rgb, value in zip(self.source.get_flattened_data(), corrected.get_flattened_data()):
                        if rgb == (255, 255, 255):
                            self.assertEqual(value, 0)
                    self.assertIsNone(edge.transparent_holes(corrected).getbbox())
                    path = Path(temp) / f"r{radius}.png"
                    edge.compose_source_rgb(self.source, corrected).save(path)
                    with Image.open(path) as reloaded:
                        self.assertEqual(reloaded.mode, "RGBA")
                        self.assertEqual(reloaded.convert("RGB").tobytes(), self.source.tobytes())
                        self.assertEqual(reloaded.getchannel("A").tobytes(), corrected.tobytes())
                    self.assertEqual(image_qc.technical_qc(path, "inventory_icon")["status"], "PASS")
                    second, repeated = edge.recover_alpha(self.source, self.alpha, edge.RecoveryConfig(radius))
                    self.assertEqual(corrected.tobytes(), second.tobytes())
                    self.assertEqual(stats, repeated)
        self.assertEqual(self.alpha.tobytes(), original)

    def test_disconnected_dark_pixel_not_recovered(self):
        source = Image.new("RGB", (512, 512), "white")
        ImageDraw.Draw(source).rectangle((100, 100, 300, 300), fill="blue")
        source.putpixel((302, 200), (30, 30, 30))
        alpha = Image.new("L", source.size)
        ImageDraw.Draw(alpha).rectangle((100, 100, 300, 300), fill=255)
        result, _ = edge.recover_alpha(source, alpha, edge.RecoveryConfig(3))
        self.assertEqual(result.getpixel((302, 200)), 0)

    def test_recovery_cannot_close_transparent_gap_into_hole(self):
        source = Image.new("RGB", (32, 32), "white")
        alpha = Image.new("L", source.size)
        for image, ink in ((source, (70, 50, 40)), (alpha, 255)):
            draw = ImageDraw.Draw(image)
            draw.rectangle((8, 8, 24, 24), fill=ink)
            draw.rectangle((11, 11, 21, 21), fill="white" if image is source else 0)
        # One dark source bridge is absent from alpha; adding it would close a cavity.
        ImageDraw.Draw(alpha).rectangle((15, 8, 16, 12), fill=0)
        corrected, stats = edge.recover_alpha(source, alpha, edge.RecoveryConfig(3))
        self.assertGreater(stats["new_transparent_hole_pixels_prevented"], 0)
        self.assertGreater(stats["hole_guard_reverted_recovery_pixels"], 0)
        self.assertIsNone(edge.transparent_holes(corrected).getbbox())
        self.assertEqual(stats["changed_outside_edge_band"], 0)

    def test_bad_inputs_rejected(self):
        for source, alpha, config in (
            (self.source, self.alpha, edge.RecoveryConfig(True)),
            (self.source, self.alpha, edge.RecoveryConfig(0)),
            (self.source, self.alpha, edge.RecoveryConfig(2, min_background_distance=0)),
            (self.source, Image.new("L", (10, 10)), edge.RecoveryConfig(2)),
            (self.source, Image.new("L", self.source.size), edge.RecoveryConfig(2)),
            (Image.new("RGB", self.source.size, "black"), self.alpha, edge.RecoveryConfig(2)),
            (Image.new("RGBA", self.source.size, (255, 255, 255, 0)), self.alpha, edge.RecoveryConfig(2))):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    edge.recover_alpha(source, alpha, config)


class RecordedFinalizationReplayTests(OfflineTests):
    def test_real_c041_response_and_hash_binding_no_model_or_session_mutation(self):
        session_path = Path(forge_paths.PROJECT_ROOT / "sessions" / "e2e_fantasy_potions_20260922_105427_d044e8fb" / "session.json")
        if not session_path.is_file():
            self.skipTest("Local c041 fixture unavailable")
        before = session_path.read_bytes()
        session = json.loads(before)
        run = next(r for r in session["finalization_runs"] if r["run_id"] == "finalize_51c1f4c7e47740e8aa44f88baf25392f")
        plan, old = run["plan"], run["semantic_qc"]
        response_path = Path(run["final_image"]["path"]).parent / "live_test" / "qwen_response.json"
        response_bytes = response_path.read_bytes()
        response = json.loads(response_bytes)
        message = response["message"]
        raw = message.get("content") or message["thinking"]
        requirements = semantic_qc.build_requirements(plan["validation_requirements"],
            vision.load_profile(plan["qc_asset_type"]), plan["subject"])
        hashes = {"reference": image_qc.file_sha256(plan["source"]["path"]),
                  "image": image_qc.file_sha256(run["final_image"]["path"])}
        recorded = {"reference": old["reference_sha256"], "image": old["candidate_sha256"]}
        result = semantic_qc.replay(raw, requirements=requirements, hashes=hashes, recorded_hashes=recorded,
                                   model_id=response["model"], provider_id=old["provider_id"])
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(len(result["requirements"]), 13)
        self.assertTrue(all(r["validation_status"] == "PASS" for r in result["requirements"]))
        normalized = {r["id"]: r["observed"] for r in result["requirements"] if "normalization" in r}
        self.assertEqual(normalized, {"neck_ring_count": 2, "lock:object_count": 1})
        wrong = semantic_qc.replay(raw, requirements=requirements, hashes={**hashes, "image": "new-alpha-image"},
            recorded_hashes=recorded, model_id=response["model"], provider_id=old["provider_id"])
        self.assertEqual(wrong["status"], "REVIEW")
        self.assertFalse(result["automatic_human_approval"])
        self.assertEqual(session_path.read_bytes(), before)
        self.assertEqual(response_path.read_bytes(), response_bytes)


if __name__ == "__main__":
    unittest.main()
