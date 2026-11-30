"""Offline mask-source contract and Precision integration checks."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

import mask_provider as masks
import precision_edit as precision
import production_session as sessions
import test_precision_edit as fixtures


class ProviderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="af-mask-provider-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.parent, self.input = self.root / "parent.png", self.root / "input.png"
        image = Image.new("RGB", (16, 16), (30, 180, 210))
        image.paste((190, 25, 50), (4, 4, 12, 12)); image.save(self.parent)
        mask = Image.new("L", image.size); mask.paste(255, (4, 4, 12, 12)); mask.save(self.input)
        self.block = patch("urllib.request.urlopen", side_effect=AssertionError("No network"))
        self.block.start(); self.addCleanup(self.block.stop)

    def provide(self, source="manual", **kwargs):
        return masks.provide_mask(source, **{
            "parent_candidate_id": "c027", "parent_image_path": self.parent,
            "parent_image_sha256": precision.sha256(self.parent), "output_directory": self.root / source,
            "mask_origin": "test mask", "options": {"path": str(self.input), "sha256": precision.sha256(self.input)}, **kwargs})

    def validate(self, bundle, **kwargs):
        return masks.validate_mask(bundle, **{"parent_candidate_id": "c027", "parent_image_path": self.parent, **kwargs})

    def test_all_providers_produce_identical_binary_png_contract(self):
        manual = self.provide()
        color = self.provide("color_seed", options={"seed": [8, 8], "roi": [0, 0, 15, 15]})
        executable, checkpoint = self.root / "python.exe", self.root / "sam.pth"
        executable.write_bytes(b"stub"); checkpoint.write_bytes(b"stub")
        def fake_worker(command, **kwargs):
            request = Path(command[-1]); output = request.parent / "sam_mask.png"
            output.write_bytes(self.input.read_bytes())
            masks._json_once(request.parent / "sam_response.json", {
                "request_sha256": precision.sha256(request), "mask_sha256": precision.sha256(output),
                "checkpoint_sha256": precision.sha256(checkpoint), "predicted_iou": 0.99,
            })
            return SimpleNamespace(returncode=0)
        sam_options = {"python_executable": str(executable), "checkpoint": str(checkpoint),
                       "positive_points": [[8, 8]], "negative_points": [[0, 0]]}
        with patch.object(masks.subprocess, "run", side_effect=fake_worker) as worker:
            sam = self.provide("sam_points", options=sam_options)
            self.assertEqual(sam, self.provide("sam_points", options=sam_options))
        worker.assert_called_once()
        for bundle in (manual, color, sam):
            meta = self.validate(bundle)
            self.assertEqual(meta["allowed_pixel_count"], 64)
            self.assertEqual(meta["convention"], "white_edit")
            self.assertEqual(meta["semantic_validation"], "REQUIRES_HUMAN_REVIEW")
            self.assertEqual(meta["mask_sha256"], manual["metadata"]["mask_sha256"])
            self.assertEqual((meta["grow"], meta["erosion"], meta["feather"]), (0, 0, 0))
            with Image.open(meta["durable_mask_path"]) as image:
                self.assertEqual((image.format, image.mode, image.size), ("PNG", "L", (16, 16)))
                self.assertEqual(sum(image.histogram()[1:255]), 0)
        checkpoint.write_bytes(b"changed checkpoint")
        with patch.object(masks.subprocess, "run", side_effect=AssertionError("No rerun")):
            with self.assertRaisesRegex(precision.PrecisionError, "checkpoint SHA256"):
                self.provide("sam_points", options=sam_options)

    def test_parent_id_and_hash_are_enforced(self):
        bundle = self.provide()
        with self.assertRaisesRegex(precision.PrecisionError, "binding"):
            self.validate(bundle, parent_candidate_id="other")
        Image.new("RGB", (16, 16), "white").save(self.parent)
        with self.assertRaisesRegex(precision.PrecisionError, "SHA256"):
            self.validate(bundle)
        with self.assertRaisesRegex(precision.PrecisionError, "SHA256"):
            self.provide(parent_image_sha256="bad")

    def test_wrong_size_and_empty_mask_fail_without_allowed_output(self):
        for size, color in (((15, 16), 255), ((16, 16), 0)):
            Image.new("L", size, color).save(self.input)
            with self.assertRaises(precision.PrecisionError):
                self.provide()
            self.assertFalse((self.root / "manual" / "allowed_edit_mask.png").exists())
            # Separate requests must use separate artifact directories.
            if (self.root / "manual" / "manual_input.png").exists():
                (self.root / "manual" / "manual_input.png").unlink()

    def test_mutated_mask_and_manifest_are_rejected(self):
        bundle = self.provide()
        bad = copy.deepcopy(bundle); bad["metadata"]["mask_origin"] = "changed"
        with self.assertRaisesRegex(precision.PrecisionError, "manifest SHA256"):
            self.validate(bad)
        Path(bundle["metadata"]["durable_mask_path"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(precision.PrecisionError, "SHA256"):
            self.validate(bundle)

    def test_explicit_invert_and_threshold_are_recorded(self):
        image = Image.new("L", (16, 16), 200); image.putpixel((8, 8), 50); image.save(self.input)
        bundle = self.provide(invert=True, threshold=128)
        meta = self.validate(bundle)
        self.assertEqual(meta["allowed_pixel_count"], 1)
        self.assertTrue(meta["invert"])
        self.assertEqual(meta["threshold"], 128)

    def test_manual_rgb_and_16bit_input_rejected(self):
        for mode in ("RGB", "I;16"):
            Image.new(mode, (16, 16)).save(self.input)
            with self.assertRaisesRegex(precision.PrecisionError, "8-bit PNG"):
                self.provide()

    def test_color_seed_selects_only_connected_target_not_remote_red_outline(self):
        parent = precision.rgba(self.parent); parent.putpixel((0, 0), (220, 10, 10, 255))
        parent.save(self.parent)
        bundle = self.provide("color_seed", options={"seed": [8, 8], "roi": [0, 0, 15, 15]})
        self.assertEqual(bundle["metadata"]["allowed_pixel_count"], 64)
        with self.assertRaisesRegex(precision.PrecisionError, "outside"):
            self.provide("color_seed", options={"seed": [1, 1], "roi": [0, 0, 15, 15]}, output_directory=self.root / "bad_seed")

    def test_repeat_has_stable_hash_and_does_not_rewrite(self):
        a = self.provide(); b = self.provide()
        self.assertEqual(a, b)
        self.input.unlink()  # The normalized mask is independent of the original upload.
        self.validate(b)

    def test_local_sam_missing_runtime_fails_without_download(self):
        with patch.object(masks.subprocess, "run", side_effect=AssertionError("Must not run")):
            with self.assertRaisesRegex(precision.PrecisionError, "missing"):
                self.provide("sam_points", options={"python_executable": "missing.exe", "checkpoint": "missing.pth",
                                                    "positive_points": [[8, 8]], "negative_points": []})

    def test_invalid_points_and_unknown_sources_fail(self):
        for point in ([float("nan"), 1], [-1, 1], [16, 1], [1]):
            with self.assertRaises(precision.PrecisionError):
                masks._point(point, (16, 16))
        with self.assertRaisesRegex(precision.PrecisionError, "Unsupported"):
            self.provide("unknown")


class ProviderIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.PrecisionSessionTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.f = self.fixture.f
        self.parent = sessions.get_candidate(self.f.load(), self.fixture.parent_id)
        self.bundle = masks.provide_mask("manual", parent_candidate_id=self.parent["id"],
            parent_image_path=self.parent["path"], parent_image_sha256=precision.sha256(self.parent["path"]),
            output_directory=self.f.root / "provider", mask_origin="synthetic manual reference",
            options={"path": str(self.fixture.mask), "sha256": precision.sha256(self.fixture.mask)})

    def plan(self, **kwargs):
        return precision.plan_precision(self.f.session_id, **{
            "parent_candidate_id": self.parent["id"], "source_candidate_id": self.fixture.source_id,
            "target": "liquid", "target_color": "violet", "mask_bundle": self.bundle, **kwargs})

    def test_provider_candidate_final_raw_parent_metadata_and_human_fields(self):
        self.f.change(lambda s: s.update(human_approved=False, selected_candidate_ids=[self.parent["id"]]))
        before = self.f.load()
        plan = self.plan(); run = self.fixture.execute(plan)
        self.assertEqual(run["status"], "SUCCEEDED")
        after = self.f.load(); candidate = after["candidates"][-1]; settings = candidate["settings"]
        self.assertEqual(after["candidates"][:-1], before["candidates"])
        self.assertEqual(after["selected_candidate_ids"], before["selected_candidate_ids"])
        self.assertFalse(after["human_approved"])
        self.assertIsNone(candidate["decision"])
        self.assertEqual(candidate["path"], settings["final_composite_path"])
        self.assertNotEqual(candidate["path"], settings["raw_qwen_output_path"])
        self.assertEqual(settings["changed_protected_pixel_count"], 0)
        self.assertEqual(settings["mask_metadata"]["parent_candidate_id"], self.parent["id"])
        self.assertEqual(settings["mask_metadata"]["source_metadata"], self.bundle["metadata"]["source_metadata"])
        self.assertEqual(settings["mask_metadata"]["durable_mask_path"], settings["allowed_mask_path"])
        # Durable run snapshot, not the provider's original path, is the resume input.
        Path(self.bundle["metadata"]["durable_mask_path"]).unlink()
        self.fixture.mask.unlink()
        self.assertEqual(self.fixture.execute(plan)["jobs"][0]["candidate_id"], candidate["id"])
        self.assertEqual(len(self.f.load()["candidates"]), len(after["candidates"]))
        self.f.queue.assert_not_called()

    def test_wrong_binding_and_mixed_legacy_arguments_fail_before_run_saved(self):
        before = len(self.f.load()["generation_runs"])
        with self.assertRaisesRegex(precision.PrecisionError, "not both"):
            self.plan(mask_path=self.fixture.mask)
        bad = copy.deepcopy(self.bundle)
        bad["metadata"]["parent_candidate_id"] = "other"
        bad["manifest_sha256"] = masks.payload_digest(bad["metadata"])
        with self.assertRaisesRegex(precision.PrecisionError, "binding"):
            self.plan(mask_bundle=bad)
        self.assertEqual(len(self.f.load()["generation_runs"]), before)

    def test_durable_provider_mask_tampering_prevents_candidate(self):
        plan = self.plan(); count = len(self.f.load()["candidates"])
        Path(plan["plan"]["allowed_mask"]["path"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(precision.PrecisionError, "SHA256"):
            self.fixture.execute(plan)
        self.assertEqual(len(self.f.load()["candidates"]), count)


if __name__ == "__main__":
    unittest.main()
