"""CPU-only Phase 3C tests. HTTP is blocked by the existing session fixture."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageChops

import comfy_executor as comfy
import precision_edit as precision
import production_session as sessions
import refine_runner as refine
import test_refine_pipeline as fixtures
from session_lock import session_lock


def png_bytes(color, size=(1024, 1024)):
    stream = io.BytesIO()
    Image.new("RGB", size, color).save(stream, format="PNG")
    return stream.getvalue()


class PixelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="af-precision-pixels-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.parent, self.source, self.mask, self.final = [self.root / (s + ".png")
                                                          for s in ("parent", "source", "mask", "final")]
        Image.new("RGBA", (8, 8), (40, 90, 200, 73)).save(self.parent)
        Image.new("RGBA", (8, 8), (220, 20, 60, 211)).save(self.source)
        mask = Image.new("L", (8, 8)); mask.paste(255, (2, 2, 6, 6)); mask.save(self.mask)

    def compose(self, **kwargs):
        return precision.compose_png(self.parent, self.source, self.mask, self.final, **kwargs)

    def test_valid_mask_and_exact_inside_outside_rgba_after_reload(self):
        result = self.compose()
        self.assertEqual(result["protected_pixel_count"], 48)
        self.assertEqual(result["changed_protected_pixel_count"], 0)
        self.assertEqual(result["changed_allowed_pixel_count"], 16)
        self.assertEqual(result["protected_pixel_check"], "PASSED")
        image = precision.rgba(self.final)
        self.assertEqual(image.getpixel((0, 0)), (40, 90, 200, 73))
        self.assertEqual(image.getpixel((3, 3)), (220, 20, 60, 211))

    def test_wrong_mask_size_rejected(self):
        Image.new("L", (7, 8), 255).save(self.mask)
        with self.assertRaisesRegex(precision.PrecisionError, "Mask size"):
            self.compose()

    def test_empty_mask_rejected(self):
        Image.new("L", (8, 8), 0).save(self.mask)
        with self.assertRaisesRegex(precision.PrecisionError, "Empty"):
            self.compose()

    def test_full_white_mask_explicitly_flagged(self):
        Image.new("L", (8, 8), 255).save(self.mask)
        result = self.compose()
        self.assertTrue(result["full_white_mask"])
        self.assertEqual(result["protected_pixel_count"], 0)

    def test_nonbinary_allowed_mask_rejected(self):
        Image.new("L", (8, 8), 128).save(self.mask)
        with self.assertRaisesRegex(precision.PrecisionError, "binary"):
            self.compose()

    def test_source_dimension_mismatch_no_silent_resize(self):
        Image.new("RGBA", (16, 16)).save(self.source)
        with self.assertRaisesRegex(precision.PrecisionError, "Source size"):
            self.compose()
        self.assertFalse(self.final.exists())

    def test_one_changed_protected_rgb_pixel_fails(self):
        self.compose()
        image = precision.rgba(self.final); image.putpixel((0, 0), (41, 90, 200, 73)); image.save(self.final)
        result = precision.pixel_check(self.parent, self.final, self.mask)
        self.assertEqual(result["protected_pixel_check"], "FAILED")
        self.assertEqual(result["changed_protected_pixel_count"], 1)

    def test_one_changed_protected_alpha_pixel_fails(self):
        self.compose()
        image = precision.rgba(self.final); image.putpixel((0, 0), (40, 90, 200, 74)); image.save(self.final)
        result = precision.pixel_check(self.parent, self.final, self.mask)
        self.assertEqual(result["changed_protected_pixel_count"], 1)

    def test_rgb_is_compared_with_opaque_alpha(self):
        Image.new("RGB", (8, 8), (40, 90, 200)).save(self.parent)
        self.assertEqual(self.compose()["changed_protected_pixel_count"], 0)
        self.assertEqual(precision.rgba(self.final).getpixel((0, 0))[3], 255)

    def test_png_bytes_can_differ_while_decoded_pixels_match(self):
        image = precision.rgba(self.parent)
        image.save(self.final, compress_level=0)
        self.assertNotEqual(self.parent.read_bytes(), self.final.read_bytes())
        self.assertEqual(precision.pixel_check(self.parent, self.final, self.mask)["changed_protected_pixel_count"], 0)

    def test_soft_blend_stays_within_separate_allowed_mask(self):
        blend = self.root / "blend.png"
        with Image.open(self.mask) as allowed:
            allowed.point(lambda v: 128 if v else 0).save(blend)
        result = self.compose(blend_path=blend)
        self.assertEqual(result["changed_protected_pixel_count"], 0)
        self.assertNotEqual(precision.rgba(self.final).getpixel((3, 3)), (220, 20, 60, 211))
        image = Image.open(blend).copy(); image.putpixel((0, 0), 1); image.save(blend)
        with self.assertRaisesRegex(precision.PrecisionError, "outside"):
            precision.read_masks(self.mask, (8, 8), blend)

    def test_never_overwrite_parent_or_a_different_existing_artifact(self):
        before = self.parent.read_bytes()
        with self.assertRaisesRegex(precision.PrecisionError, "separate"):
            precision.compose_png(self.parent, self.source, self.mask, self.parent)
        self.assertEqual(self.parent.read_bytes(), before)
        self.final.write_bytes(b"existing unrelated artifact")
        with self.assertRaisesRegex(precision.PrecisionError, "overwrite"):
            self.compose()

    def test_16_bit_or_rgb_masks_not_silently_converted(self):
        for mode in ("I;16", "RGB"):
            Image.new(mode, (8, 8)).save(self.mask)
            with self.assertRaisesRegex(precision.PrecisionError, "8-bit PNG"):
                self.compose()


class BlendMaskTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="af-precision-blend-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.allowed = self.root / "allowed.png"
        mask = Image.new("L", (96, 96)); mask.paste(255, (12, 12, 84, 84)); mask.save(self.allowed)
        self.allowed_bytes = self.allowed.read_bytes()
        self.allowed_hash = precision.sha256(self.allowed)

    def build(self, radius=2, destination=None, **kwargs):
        path = destination or self.root / f"blend_{radius}.png"
        result = precision.build_blend_mask(self.allowed, path, **{
            "erosion": radius, "feather": radius, "expected_allowed_sha256": self.allowed_hash, **kwargs})
        return path, result

    def test_all_variants_zero_outside_and_at_boundary_soft_inside_full_at_center(self):
        for radius in (2, 4, 6):
            with self.subTest(radius=radius):
                path, metadata = self.build(radius)
                allowed, blend, _ = precision.read_masks(self.allowed, (96, 96), path)
                self.assertIsNone(ImageChops.multiply(blend, ImageChops.invert(allowed)).getbbox())
                boundary = ImageChops.subtract(allowed, precision._erode_mask(allowed, 1))
                self.assertIsNone(ImageChops.multiply(blend, boundary).getbbox())
                self.assertGreater(sum(blend.histogram()[1:255]), 0)
                self.assertEqual(blend.getpixel((48, 48)), 255)
                self.assertLess(metadata["blend_positive_pixel_count"], metadata["allowed_pixel_count"])
                self.assertEqual(metadata["erosion"], radius)
                self.assertEqual(metadata["grow"], -radius)
                self.assertEqual(metadata["blur"], radius)
                self.assertEqual(metadata["feather"], radius)
                self.assertEqual(self.allowed.read_bytes(), self.allowed_bytes)

    def test_monotone_ramp_at_straight_boundary(self):
        path, _ = self.build(4)
        blend = precision._png(path, ("L",))
        ramp = [blend.getpixel((x, 48)) for x in range(12, 40)]
        self.assertEqual(ramp[0], 0)
        self.assertEqual(ramp[-1], 255)
        self.assertEqual(ramp, sorted(ramp))

    def test_hashes_and_repeated_generation_are_stable(self):
        path, first = self.build()
        _, second = self.build()
        duplicate, third = self.build(destination=self.root / "duplicate.png")
        self.assertEqual(first, second)
        self.assertEqual(first, third)
        self.assertEqual(path.read_bytes(), duplicate.read_bytes())
        self.assertEqual(first["allowed_mask_sha256"], self.allowed_hash)
        self.assertEqual(first["blend_mask_sha256"], precision.sha256(path))

    def test_modified_allowed_mask_and_invalid_parameters_fail_before_output(self):
        for kwargs in ({"expected_allowed_sha256": "wrong"}, {"erosion": -1},
                       {"erosion": True}, {"feather": 0}, {"feather": 2.5}, {"erosion": 40}):
            with self.subTest(kwargs=kwargs), self.assertRaises(precision.PrecisionError):
                self.build(**kwargs)
        self.assertFalse((self.root / "blend_2.png").exists())

    def test_allowed_mask_cannot_be_overwritten(self):
        with self.assertRaisesRegex(precision.PrecisionError, "separate"):
            self.build(destination=self.allowed)
        self.assertEqual(self.allowed.read_bytes(), self.allowed_bytes)

    def test_holes_and_canvas_edges_remain_hard_boundaries(self):
        allowed = Image.new("L", (96, 96), 255); allowed.paste(0, (36, 36, 60, 60)); allowed.save(self.allowed)
        self.allowed_hash = precision.sha256(self.allowed)
        path, _ = self.build()
        a, b, _ = precision.read_masks(self.allowed, allowed.size, path)
        self.assertIsNone(ImageChops.multiply(b, ImageChops.invert(a)).getbbox())
        self.assertEqual(b.getpixel((0, 48)), 0)
        self.assertEqual(b.getpixel((35, 48)), 0)
        self.assertEqual(b.getpixel((48, 48)), 0)

    def test_soft_rgba_composite_preserves_protected_alpha_and_blends_inside(self):
        blend_path, _ = self.build()
        parent, raw, final = [self.root / (name + ".png") for name in ("parent", "raw", "final")]
        Image.new("RGBA", (96, 96), (200, 50, 80, 70)).save(parent)
        Image.new("RGBA", (96, 96), (20, 80, 200, 210)).save(raw)
        report = precision.compose_png(parent, raw, self.allowed, final, blend_path=blend_path)
        self.assertEqual(report["changed_protected_pixel_count"], 0)
        result = precision.rgba(final)
        self.assertEqual(result.getpixel((0, 0)), (200, 50, 80, 70))
        self.assertEqual(result.getpixel((48, 48)), (20, 80, 200, 210))
        self.assertGreater(result.getpixel((14, 48))[3], 70)
        self.assertLess(result.getpixel((14, 48))[3], 210)
        result.putpixel((0, 0), (200, 50, 80, 71)); result.save(final)
        failed = precision.pixel_check(parent, final, self.allowed)
        self.assertEqual(failed["protected_pixel_check"], "FAILED")
        self.assertEqual(failed["changed_protected_pixel_count"], 1)


class PrecisionSessionTests(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.RefineTests()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()
        parent_run = refine.plan_refine(
            self.f.session_id, parent_candidate_id=self.f.parent_id, action="change_color",
            recipe_id="qwen_image_edit_2511_refine_v1", denoise=1.0,
            target="liquid", target_color="red", edit_instruction="Only change the liquid to red.", seeds=[11])
        parent_run = self.f.run_plan(parent_run, action="change_color")
        self.parent_id = parent_run["jobs"][0]["candidate_id"]
        self.f.download.return_value = png_bytes("purple")
        source_run = refine.plan_refine(
            self.f.session_id, parent_candidate_id=self.parent_id, action="change_color",
            recipe_id="qwen_image_edit_2511_refine_v1", denoise=1.0,
            target="liquid", target_color="violet", edit_instruction="Only change the liquid to violet.", seeds=[22])
        source_run = self.f.run_plan(source_run, action="change_color")
        self.source_id = source_run["jobs"][0]["candidate_id"]
        self.mask = self.f.root / "liquid.png"
        mask = Image.new("L", (1024, 1024)); mask.paste(255, (300, 600, 700, 850)); mask.save(self.mask)
        self.f.queue.reset_mock(); self.f.upload.reset_mock(); self.f.wait.reset_mock()
        self.f.download.reset_mock()

    def plan(self, **kwargs):
        return precision.plan_precision(self.f.session_id, **{
            "parent_candidate_id": self.parent_id, "source_candidate_id": self.source_id,
            "target": "liquid", "target_color": "violet", "mask_path": self.mask,
            "mask_origin": "synthetic rectangle for offline tests", "mask_source": "manual", **kwargs})

    def execute(self, plan, **kwargs):
        return precision.run_precision(self.f.session_id, run_id=plan["run_id"],
                                       parent_candidate_id=self.parent_id, **kwargs)

    def gpu_plan(self, **kwargs):
        return self.plan(source_candidate_id=None, edit_instruction="Only change the liquid to violet.",
                         seeds=[33], **kwargs)

    def mock_gpu(self, plan, *, corrupt=False, extra=False):
        p = plan["plan"]
        raw_bytes = png_bytes("purple")
        temp_raw = self.f.root / "mock_raw.png"; temp_raw.write_bytes(raw_bytes)
        temp_final = self.f.root / "mock_final.png"
        precision.compose_png(p["reference"]["path"], temp_raw, p["allowed_mask"]["path"], temp_final)
        if corrupt:
            image = precision.rgba(temp_final); image.putpixel((0, 0), (254, 255, 255, 255)); image.save(temp_final)
        self.f.upload.side_effect = lambda source_path, **k: {"input_name": k["input_name"]}
        outputs = {node: {"images": [{"filename": role + ".png", "subfolder": "", "type": "output"}]}
                   for role, node in p["output_roles"].items()}
        if extra:
            outputs["debug"] = {"images": [{"filename": "debug.png", "type": "output"}]}
        self.f.wait.side_effect = lambda *a, **k: {"status": {"completed": True}, "outputs": outputs}
        self.f.download.side_effect = lambda item: raw_bytes if item["filename"] == "raw.png" else temp_final.read_bytes()

    def test_offline_candidate_lineage_artifacts_metadata_and_human_decisions(self):
        self.f.change(lambda s: s.update(human_approved=False, selected_candidate_ids=[self.parent_id]))
        self.f.change(lambda s: sessions.get_candidate(s, self.parent_id).update(decision="reference", reference_locked=True))
        before = self.f.load()
        result = self.execute(self.plan())
        self.assertEqual(result["status"], "SUCCEEDED")
        after = self.f.load(); candidate = after["candidates"][-1]; settings = candidate["settings"]
        self.assertEqual(candidate["parent_candidate_id"], self.parent_id)
        self.assertEqual(candidate["root_candidate_id"], self.f.parent_id)
        self.assertEqual(after["candidates"][:-1], before["candidates"])
        self.assertEqual(after["selected_candidate_ids"], before["selected_candidate_ids"])
        self.assertFalse(after["human_approved"]); self.assertIsNone(candidate["decision"])
        self.assertFalse(candidate["reference_locked"])
        self.assertEqual(candidate["path"], settings["final_composite_path"])
        self.assertNotEqual(candidate["path"], settings["raw_qwen_output_path"])
        for stem in ("allowed_mask", "raw_qwen_output"):
            self.assertEqual(precision.sha256(settings[stem + "_path"]), settings[stem + "_sha256"])
        self.assertEqual(settings["mask_metadata"]["mask_sha256"], precision.sha256(self.mask))
        self.assertEqual(settings["mask_metadata"]["convention"], "white_edit")
        self.assertEqual(settings["payload_kind"], "offline_composite")
        self.assertEqual(settings["execution_mode"], "offline_composite")
        self.assertEqual(settings["seed"], 22)
        self.assertEqual(settings["target"], "liquid")
        self.assertEqual(settings["target_color"], "violet")
        self.assertEqual(settings["changed_protected_pixel_count"], 0)
        self.assertEqual(settings["changed_allowed_pixel_count"], 100000)
        self.f.queue.assert_not_called(); self.f.upload.assert_not_called(); self.f.download.assert_not_called()

    def test_offline_resume_has_no_duplicates_and_uses_durable_inputs(self):
        plan = self.plan(); first = self.execute(plan)
        before = self.f.load()["candidates"]
        self.mask.unlink()
        for candidate_id in (self.parent_id, self.source_id):
            Path(sessions.get_candidate(self.f.load(), candidate_id)["path"]).unlink()
        with patch.object(comfy, "load_workflow_definition", side_effect=AssertionError("saved workflow")), \
                patch.object(comfy, "build_workflow_payload", side_effect=AssertionError("saved payload")):
            second = self.execute(plan)
        self.assertEqual(first["jobs"][0]["candidate_id"], second["jobs"][0]["candidate_id"])
        self.assertEqual(self.f.load()["candidates"], before)
        self.f.queue.assert_not_called()

    def test_mask_parent_raw_and_payload_tampering_detected_before_registration(self):
        plan = self.plan(); p = plan["plan"]
        paths = [p["allowed_mask"]["path"], p["reference"]["path"], p["raw_source"]["path"],
                 p["jobs"][0]["payload_snapshot_path"]]
        before = len(self.f.load()["candidates"])
        for path in paths:
            path = Path(path); original = path.read_bytes()
            path.write_bytes(original + b" ")
            # JSON whitespace does not alter the canonical payload digest; mutate data instead.
            if path.suffix == ".json":
                payload = comfy.read_json(path); payload["source_seed"] = 99; sessions.atomic_write_json(path, payload)
            with self.subTest(path=path), self.assertRaises((precision.PrecisionError, ValueError)):
                self.execute(plan)
            path.write_bytes(original)
        self.assertEqual(len(self.f.load()["candidates"]), before)
        self.f.queue.assert_not_called()

    def test_original_parent_modification_is_detected(self):
        plan = self.plan()
        parent_path = sessions.get_candidate(self.f.load(), self.parent_id)["path"]
        Path(parent_path).write_bytes(png_bytes("black"))
        with self.assertRaisesRegex(precision.PrecisionError, "original parent SHA256"):
            self.execute(plan)

    def test_source_must_be_direct_child_with_matching_semantics(self):
        before = len(self.f.load()["generation_runs"])
        with self.assertRaisesRegex(precision.PrecisionError, "exact parent"):
            self.plan(source_candidate_id=self.parent_id)
        with self.assertRaisesRegex(precision.PrecisionError, "exact parent"):
            self.plan(target_color="green")
        self.assertEqual(len(self.f.load()["generation_runs"]), before)

    def test_gpu_plan_is_offline_and_execution_requires_explicit_opt_in(self):
        plan = self.gpu_plan()
        self.assertTrue(plan["plan"]["recipe_snapshot"]["experimental"])
        self.assertFalse(plan["plan"]["recipe_snapshot"]["production_approved"])
        with self.assertRaisesRegex(precision.PrecisionError, "allow_generation"):
            self.execute(plan)
        self.f.queue.assert_not_called(); self.f.upload.assert_not_called()

    def test_gpu_payload_uses_registered_mask_and_untouched_parent_destination(self):
        plan = self.gpu_plan(); p = plan["plan"]
        payload = comfy.read_json(plan["jobs"][0]["payload_snapshot_path"])
        config = comfy.load_workflow_definition(p["workflow_id"])["config"]
        roles, mapping = config["output_roles"], config["node_map"]
        final_save = payload[roles["final"]]
        composite = payload[final_save["inputs"]["images"][0]]
        self.assertEqual(composite["class_type"], "ImageCompositeMasked")
        self.assertEqual(composite["inputs"]["destination"], [mapping["image.reference"][0], 0])
        self.assertFalse(composite["inputs"]["resize_source"])
        self.assertEqual((composite["inputs"]["x"], composite["inputs"]["y"]), (0, 0))
        mask_node = payload[mapping["image.mask"][0]]
        self.assertEqual(mask_node["class_type"], "LoadImageMask")
        self.assertEqual(mask_node["inputs"]["channel"], "red")
        self.assertEqual(mask_node["inputs"]["image"], p["allowed_mask"]["input_name"])
        raw_save = payload[roles["raw"]]
        self.assertEqual(raw_save["inputs"]["images"], composite["inputs"]["source"])
        baseline = comfy.read_json(refine.RECIPE_PATH)["recipes"]["qwen_image_edit_2511_refine_v1"]
        self.assertEqual(p["effective_settings"], baseline["settings"])
        for key, path in mapping.items():
            value = payload
            for part in path: value = value[part]
            if comfy.PARAMETER_MAP[key] in p["effective_settings"]:
                self.assertEqual(value, p["effective_settings"][comfy.PARAMETER_MAP[key]])

    def test_gpu_mock_two_output_roles_register_only_final_and_resume_without_queue(self):
        plan = self.gpu_plan(); self.mock_gpu(plan)
        run = self.execute(plan, allow_generation=True)
        self.assertEqual(run["status"], "SUCCEEDED")
        settings = self.f.load()["candidates"][-1]["settings"]
        self.assertEqual(settings["output_descriptor"]["filename"], "final.png")
        self.assertEqual(settings["raw_output_descriptor"]["filename"], "raw.png")
        self.assertEqual(settings["protected_pixel_check"], "PASSED")
        self.assertEqual(self.f.queue.call_count, 1)
        self.assertEqual(self.f.download.call_count, 2)
        self.f.queue.reset_mock(); self.f.download.reset_mock()
        self.assertEqual(self.execute(plan)["status"], "SUCCEEDED")
        self.f.queue.assert_not_called(); self.f.download.assert_not_called()

    def test_gpu_pixel_gate_rejects_single_changed_protected_pixel_without_candidate(self):
        plan = self.gpu_plan(); self.mock_gpu(plan, corrupt=True)
        count = len(self.f.load()["candidates"])
        run = self.execute(plan, allow_generation=True)
        self.assertEqual(run["status"], "FAILED")
        self.assertEqual(run["jobs"][0]["pixel_proof"]["changed_protected_pixel_count"], 1)
        self.assertEqual(len(self.f.load()["candidates"]), count)
        self.assertTrue(Path(run["jobs"][0]["protected_pixel_check_path"]).exists())

    def test_unexpected_debug_output_is_rejected(self):
        plan = self.gpu_plan(); self.mock_gpu(plan, extra=True)
        count = len(self.f.load()["candidates"])
        run = self.execute(plan, allow_generation=True)
        self.assertEqual(run["status"], "FAILED")
        self.assertEqual(run["jobs"][0]["error"]["stage"], "outputs")
        self.assertEqual(len(self.f.load()["candidates"]), count)

    def test_auxiliary_download_failure_resumes_without_duplicate_gpu_submission(self):
        plan = self.gpu_plan(); self.mock_gpu(plan)
        good_download = self.f.download.side_effect
        self.f.download.side_effect = lambda item: (_ for _ in ()).throw(OSError("offline raw download")) \
            if item["filename"] == "raw.png" else good_download(item)
        first = self.execute(plan, allow_generation=True)
        self.assertEqual(first["status"], "FAILED")
        self.assertTrue(first["jobs"][0]["retryable"])
        self.f.download.side_effect = good_download; self.f.queue.reset_mock()
        resumed = self.execute(plan, allow_generation=True)
        self.assertEqual(resumed["status"], "SUCCEEDED")
        self.f.queue.assert_not_called()

    def test_uncertain_submission_never_requeues(self):
        plan = self.gpu_plan(); self.mock_gpu(plan)
        self.f.queue.side_effect = TimeoutError("lost POST response")
        first = self.execute(plan, allow_generation=True)
        self.assertEqual(first["jobs"][0]["status"], "SUBMISSION_UNKNOWN")
        self.f.queue.reset_mock()
        self.execute(plan, allow_generation=True)
        self.f.queue.assert_not_called()

    def test_plan_metadata_tamper_and_lock_are_enforced(self):
        plan = self.plan()
        with session_lock(self.f.session_id), self.assertRaises(RuntimeError):
            self.execute(plan)
        self.f.change(lambda s: s["generation_runs"][-1]["plan"].update(target_color="green"))
        with self.assertRaisesRegex(precision.PrecisionError, "snapshot"):
            self.execute(plan)

    def test_lost_candidate_link_recovers_without_duplicate(self):
        plan = self.plan(); result = self.execute(plan)
        candidate_id = result["jobs"][0]["candidate_id"]
        self.f.change(lambda s: s["generation_runs"][-1]["jobs"][0].update(
            candidate_id=None, status="DOWNLOADED"))
        count = len(self.f.load()["candidates"])
        resumed = self.execute(plan)
        self.assertEqual(resumed["jobs"][0]["candidate_id"], candidate_id)
        self.assertEqual(len(self.f.load()["candidates"]), count)

    def test_completed_final_tampering_records_exact_failed_pixel_count(self):
        plan = self.plan(); result = self.execute(plan)
        path = result["jobs"][0]["local_image_path"]
        image = precision.rgba(path); image.putpixel((0, 0), (255, 255, 255, 254)); image.save(path)
        with self.assertRaisesRegex(precision.PrecisionError, "1 pixels differ"):
            self.execute(plan)
        failed = self.f.load()["generation_runs"][-1]
        self.assertEqual(failed["status"], "FAILED")
        self.assertEqual(failed["jobs"][0]["status"], "FAILED")
        self.assertEqual(failed["jobs"][0]["pixel_proof"]["changed_protected_pixel_count"], 1)

    def test_offline_prompt_id_cannot_be_replaced(self):
        plan = self.plan()
        self.f.change(lambda s: s["generation_runs"][-1]["jobs"][0].update(prompt_id="invented"))
        with self.assertRaisesRegex(precision.PrecisionError, "actual source generation"):
            self.execute(plan)

    def test_initial_gpu_workflow_rejects_alpha_instead_of_silently_losing_it(self):
        path = sessions.get_candidate(self.f.load(), self.parent_id)["path"]
        Image.new("RGBA", (1024, 1024), (255, 255, 255, 73)).save(path)
        with self.assertRaisesRegex(precision.PrecisionError, "opaque RGB"):
            self.gpu_plan()
        self.f.queue.assert_not_called()

    def make_blend(self):
        path = self.f.root / "generated_blend.png"
        metadata = precision.build_blend_mask(self.mask, path, erosion=2, feather=2,
                                              expected_allowed_sha256=precision.sha256(self.mask))
        return path, metadata

    def test_generated_blend_metadata_survives_offline_candidate_and_resume(self):
        path, metadata = self.make_blend()
        plan = self.plan(blend_path=path, blend_metadata=metadata)
        before = self.f.load()["candidates"]
        first = self.execute(plan)
        self.assertEqual(first["status"], "SUCCEEDED")
        candidate = self.f.load()["candidates"][-1]
        self.assertEqual(candidate["settings"]["blend_metadata"], metadata)
        self.assertEqual(candidate["settings"]["blend_mask_sha256"], metadata["blend_mask_sha256"])
        self.assertEqual(candidate["settings"]["allowed_mask_sha256"], precision.sha256(self.mask))
        self.assertEqual(candidate["settings"]["changed_protected_pixel_count"], 0)
        path.unlink()
        self.assertEqual(self.execute(plan)["status"], "SUCCEEDED")
        self.assertEqual(self.f.load()["candidates"], before + [candidate])
        self.f.queue.assert_not_called(); self.f.upload.assert_not_called()

    def test_generated_blend_tamper_and_metadata_tamper_fail_closed(self):
        path, metadata = self.make_blend()
        bad = {**metadata, "blend_mask_sha256": "wrong"}
        with self.assertRaisesRegex(precision.PrecisionError, "hashes/counts"):
            self.plan(blend_path=path, blend_metadata=bad)
        plan = self.plan(blend_path=path, blend_metadata=metadata)
        durable = Path(plan["plan"]["blend_mask"]["path"])
        original = durable.read_bytes(); durable.write_bytes(original + b"changed")
        with self.assertRaisesRegex(precision.PrecisionError, "blend_mask SHA256"):
            self.execute(plan)
        durable.write_bytes(original)
        self.f.change(lambda s: s["generation_runs"][-1]["plan"]["blend_metadata"].update(erosion=6))
        with self.assertRaisesRegex(precision.PrecisionError, "snapshot"):
            self.execute(plan)
        self.f.queue.assert_not_called()

    def test_precision_raw_reblend_is_offline_and_keeps_original_parent_and_seed(self):
        gpu_plan = self.gpu_plan(); self.mock_gpu(gpu_plan)
        generated = self.execute(gpu_plan, allow_generation=True)
        source_id = generated["jobs"][0]["candidate_id"]
        source = sessions.get_candidate(self.f.load(), source_id)
        path, metadata = self.make_blend()
        self.f.queue.reset_mock(); self.f.upload.reset_mock(); self.f.download.reset_mock()
        plan = self.plan(source_candidate_id=source_id, blend_path=path, blend_metadata=metadata)
        self.assertEqual(plan["plan"]["raw_source"]["sha256"], source["settings"]["raw_qwen_output_sha256"])
        self.assertNotEqual(plan["plan"]["raw_source"]["sha256"], source["settings"]["final_sha256"])
        result = self.execute(plan)
        child = self.f.load()["candidates"][-1]
        self.assertEqual(result["status"], "SUCCEEDED")
        self.assertEqual(child["parent_candidate_id"], self.parent_id)
        self.assertEqual(child["root_candidate_id"], self.f.parent_id)
        self.assertEqual(child["settings"]["source_candidate_id"], source_id)
        self.assertEqual(child["seed"], source["seed"])
        self.assertEqual(child["settings"]["prompt_id"], source["settings"]["prompt_id"])
        self.assertEqual(child["settings"]["execution_mode"], "offline_composite")
        self.assertEqual(child["settings"]["changed_protected_pixel_count"], 0)
        count = len(self.f.load()["candidates"])
        self.execute(plan)
        self.assertEqual(len(self.f.load()["candidates"]), count)
        self.f.queue.assert_not_called(); self.f.upload.assert_not_called(); self.f.download.assert_not_called()

    def test_precision_raw_reblend_rejects_modified_raw(self):
        gpu_plan = self.gpu_plan(); self.mock_gpu(gpu_plan)
        generated = self.execute(gpu_plan, allow_generation=True)
        source_id = generated["jobs"][0]["candidate_id"]
        raw_path = Path(generated["jobs"][0]["raw_qwen_output_path"])
        raw_path.write_bytes(raw_path.read_bytes() + b"modified")
        self.f.queue.reset_mock()
        with self.assertRaisesRegex(precision.PrecisionError, "raw source SHA256"):
            self.plan(source_candidate_id=source_id)
        self.f.queue.assert_not_called()

    def test_future_payload_uses_blend_but_permission_mask_remains_separate(self):
        path, metadata = self.make_blend()
        plan = self.gpu_plan(blend_path=path, blend_metadata=metadata)
        config = comfy.load_workflow_definition(plan["plan"]["workflow_id"])["config"]
        payload = comfy.read_json(plan["jobs"][0]["payload_snapshot_path"])
        value = payload
        for part in config["node_map"]["image.mask"]: value = value[part]
        self.assertEqual(value, plan["plan"]["blend_mask"]["input_name"])
        self.assertNotEqual(value, plan["plan"]["allowed_mask"]["input_name"])
        self.assertEqual(plan["plan"]["allowed_mask"]["sha256"], precision.sha256(self.mask))
        self.f.queue.assert_not_called()


if __name__ == "__main__":
    unittest.main()
