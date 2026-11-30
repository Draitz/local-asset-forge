"""Offline Qwen recipe/graph integration using the existing synthetic SDXL fixture."""
import copy
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import comfy_executor as comfy
import preview_runner as preview
import production_session as sessions
import refine_runner as refine
import test_refine_pipeline as fixtures
from generation_job import payload_digest
from session_lock import session_lock


RECIPE = "qwen_image_edit_2511_refine_v1"
INSTRUCTION = (
    "Change the bottle color from blue to red.\n"
    "Preserve the exact bottle shape, proportions, neck, stopper, base,\n"
    "perspective, composition and game-icon style.\n"
    "Keep a single isolated bottle.\n"
    "Change only the color."
)


class QwenRefineTests(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.RefineTests()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()

    def plan(self, **kwargs):
        return self.f.color_plan(**{
            "recipe_id": RECIPE, "denoise": 1.0, "edit_instruction": INSTRUCTION, **kwargs,
        })

    def execute(self, plan):
        return self.f.run_plan(plan, action="change_color")

    def test_recipe_selection_is_explicit_and_existing_routes_remain_unique(self):
        self.assertEqual(preview.resolve_recipe(self.f.load()["proposal"])["recipe_id"], "sdxl_game_icon_v1")
        for action in ("more_like_this", "change_color"):
            self.assertEqual(refine.resolve_recipe(self.f.parent, action=action)["recipe_id"], "sdxl_game_icon_refine_v1")
        recipe = refine.resolve_recipe(self.f.parent, action="change_color", recipe_id=RECIPE)
        self.assertTrue(recipe["requires_explicit_selection"])
        self.assertEqual(recipe["recipe_id"], RECIPE)
        self.assertTrue(recipe["experimental"])
        self.assertFalse(recipe["qualitatively_validated"])
        self.assertIsNone(recipe["denoise_policy"]["tested_default_denoise"])
        with self.assertRaises(ValueError):
            preview.resolve_recipe(self.f.load()["proposal"], RECIPE)
        for action in ("more_like_this", "change_shape", "change_material"):
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.plan(action=action, target=None, target_color=None)
        self.f.queue.assert_not_called()

    def test_instruction_required_and_never_silently_applied_to_sdxl(self):
        before = self.f.load()
        for value in (None, "", "  ", 1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "edit_instruction"):
                self.plan(edit_instruction=value)
        with self.assertRaisesRegex(ValueError, "edit_instruction"):
            self.f.color_plan(edit_instruction=INSTRUCTION)
        with self.assertRaisesRegex(ValueError, "edit_instruction"):
            self.f.plan(edit_instruction=INSTRUCTION)
        for value in (0.30, 0.99, True):
            with self.assertRaisesRegex(ValueError, "denoise"):
                self.plan(denoise=value)
        with self.assertRaises(ValueError):
            self.plan(count=3)
        self.assertEqual(self.f.load(), before)
        self.f.queue.assert_not_called()

    def test_payload_uses_real_baseline_and_references_in_both_conditioning_and_latents(self):
        before = self.f.load()
        run = self.plan(count=2, seeds=[101, 202])
        self.assertEqual(run["positive_prompt"], INSTRUCTION)
        self.assertEqual(run["negative_prompt"], "")
        self.assertNotEqual(run["negative_prompt"], self.f.parent["settings"]["negative_prompt"])
        self.assertEqual(run["action_snapshot"]["parent_positive_prompt"], self.f.parent["settings"]["positive_prompt"])
        self.assertEqual(run["action_snapshot"]["parent_negative_prompt"], self.f.parent["settings"]["negative_prompt"])
        self.assertEqual(run["edit_instruction"], INSTRUCTION)
        self.assertEqual(run["refine_method"], "qwen_image_edit")
        definition = comfy.load_workflow_definition(run["workflow_id"])
        mapping = definition["config"]["node_map"]
        self.assertNotIn("image.batch_size", mapping)
        self.assertNotIn("image.width", mapping)
        self.assertNotIn("image.height", mapping)
        self.assertEqual(run["image_contract_snapshot"]["batch_size"], 1)
        for job in run["jobs"]:
            payload = comfy.read_json(job["payload_snapshot_path"])
            self.assertEqual(payload_digest(payload), job["payload_sha256"])
            expected = {**run["effective_settings"], "seed": job["seed"], "filename_prefix": job["filename_prefix"]}
            for key, path in mapping.items():
                value = payload
                for part in path:
                    value = value[part]
                self.assertEqual(value, expected[comfy.PARAMETER_MAP[key]])
            sampler = next(n for n in payload.values() if n["class_type"] == "KSampler")
            for parameter, expected_value in (("steps", 40), ("cfg", 4)):
                switch = payload[sampler["inputs"][parameter][0]]
                enabled = payload[switch["inputs"]["switch"][0]]["inputs"]["value"]
                self.assertIs(enabled, False)
                self.assertEqual(payload[switch["inputs"]["on_false"][0]]["inputs"]["value"], expected_value)
            self.assertEqual(sampler["inputs"]["sampler_name"], "euler")
            self.assertEqual(sampler["inputs"]["scheduler"], "simple")
            self.assertEqual(sampler["inputs"]["denoise"], 1.0)
            model_switch = payload[sampler["inputs"]["model"][0]]
            cfg_norm = payload[model_switch["inputs"]["on_false"][0]]
            self.assertEqual(cfg_norm["class_type"], "CFGNorm")
            self.assertEqual(cfg_norm["inputs"]["strength"], 1)
            self.assertFalse(cfg_norm["inputs"]["pre_cfg"])
            shift = payload[cfg_norm["inputs"]["model"][0]]
            self.assertEqual(shift["inputs"]["shift"], 3.1)
            model = payload[shift["inputs"]["model"][0]]
            self.assertEqual(model["inputs"]["unet_name"], "qwen_image_edit_2511_int8_convrot.safetensors")
            vae_encode = payload[sampler["inputs"]["latent_image"][0]]
            self.assertEqual(vae_encode["class_type"], "VAEEncode")
            scaled_id = vae_encode["inputs"]["pixels"][0]
            scale = payload[scaled_id]
            self.assertEqual(scale["class_type"], "FluxKontextImageScale")
            source = payload[scale["inputs"]["image"][0]]
            self.assertEqual(source["class_type"], "LoadImage")
            self.assertEqual(source["inputs"]["image"], run["reference"]["input_name"])
            for polarity, text in (("positive", INSTRUCTION), ("negative", "")):
                ref_method = payload[sampler["inputs"][polarity][0]]
                self.assertEqual(ref_method["inputs"]["reference_latents_method"], "index_timestep_zero")
                encoder = payload[ref_method["inputs"]["conditioning"][0]]
                self.assertEqual(encoder["class_type"], "TextEncodeQwenImageEditPlus")
                self.assertEqual(encoder["inputs"]["image1"], [scaled_id, 0])
                self.assertEqual(encoder["inputs"]["prompt"], text)
                clip = payload[encoder["inputs"]["clip"][0]]
                self.assertEqual(clip["inputs"]["clip_name"], "qwen_2.5_vl_7b_fp8_scaled.safetensors")
                vae = payload[encoder["inputs"]["vae"][0]]
                self.assertEqual(vae["inputs"]["vae_name"], "qwen_image_vae.safetensors")
        self.assertEqual(self.f.load()["candidates"], before["candidates"])
        self.f.compose.assert_not_called()
        self.f.upload.assert_not_called()
        self.f.queue.assert_not_called()

    def test_sdxl_parent_contract_stays_strict_for_explicit_qwen(self):
        original = copy.deepcopy(self.f.parent["settings"])
        for key, value in (("strength_clip", 0.8), ("width", 512), ("base_model_id", "other")):
            self.f.change(lambda s: s["candidates"][0].update(settings={**original, key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.plan()
        self.f.upload.assert_not_called()
        self.f.queue.assert_not_called()

    def test_qwen_candidates_preserve_lineage_decisions_and_all_execution_metadata(self):
        self.f.change(lambda s: s.update(selected_candidate_ids=[self.f.parent_id], human_approved=False))
        before = self.f.load()
        run = self.execute(self.plan(count=2))
        self.assertEqual(run["status"], "SUCCEEDED")
        self.assertEqual(len({j["seed"] for j in run["jobs"]}), 2)
        for job in run["jobs"]:
            child = sessions.get_candidate(self.f.load(), job["candidate_id"])
            settings = child["settings"]
            self.assertEqual(child["parent_candidate_id"], self.f.parent_id)
            self.assertEqual(child["root_candidate_id"], self.f.parent_id)
            self.assertEqual(child["action"], "change_color")
            self.assertEqual(settings["recipe_id"], RECIPE)
            self.assertEqual(settings["refine_method"], "qwen_image_edit")
            self.assertIsNone(settings["adapter_id"])
            self.assertNotIn("lora_name", settings)
            self.assertEqual(settings["edit_instruction"], INSTRUCTION)
            self.assertEqual(settings["model_ids"], run["model_ids"])
            self.assertEqual(settings["negative_prompt"], "")
            self.assertEqual(settings["batch_size"], 1)
            self.assertEqual((settings["width"], settings["height"]), (1024, 1024))
            self.assertEqual(settings["local_image_path"], child["path"])
            self.assertEqual(settings["seed"], job["seed"])
            self.assertEqual(settings["prompt_id"], job["prompt_id"])
            self.assertEqual(settings["reference_sha256"], run["reference"]["sha256"])
            self.assertTrue(Path(settings["reference_image_path"]).is_file())
            self.assertEqual(settings["action_snapshot"], run["action_snapshot"])
            self.assertIsNone(child["decision"])
            self.assertFalse(child["favorite"])
            self.assertFalse(child["reference_locked"])
        after = self.f.load()
        self.assertEqual(after["candidates"][0], before["candidates"][0])
        self.assertEqual(after["human_approved"], before["human_approved"])
        self.assertEqual(after["selected_candidate_ids"], before["selected_candidate_ids"])

    def test_sdxl_refine_parent_retains_original_root_when_editing_with_qwen(self):
        similar = self.f.run_plan(self.f.plan())
        parent_id = similar["jobs"][0]["candidate_id"]
        run = self.execute(self.plan(parent_candidate_id=parent_id))
        child = sessions.get_candidate(self.f.load(), run["jobs"][0]["candidate_id"])
        self.assertEqual(child["parent_candidate_id"], parent_id)
        self.assertEqual(child["root_candidate_id"], self.f.parent_id)

    def test_resume_uses_only_saved_qwen_payload_and_does_not_requeue(self):
        plan = self.plan()
        self.f.wait.side_effect = TimeoutError("offline fixture")
        first = self.execute(plan)
        self.f.wait.side_effect = self.f.fake_wait
        self.f.queue.reset_mock()
        Path(self.f.parent["path"]).unlink()
        with patch.object(refine, "resolve_recipe", side_effect=AssertionError("saved recipe")), \
                patch.object(refine, "_color_action_snapshot", side_effect=AssertionError("saved instruction")), \
                patch.object(comfy, "build_workflow_payload", side_effect=AssertionError("saved payload")):
            result = self.execute(plan)
        self.assertEqual(result["status"], "SUCCEEDED")
        self.assertEqual(result["jobs"][0]["prompt_id"], first["jobs"][0]["prompt_id"])
        self.f.upload.reset_mock()
        self.execute(plan)
        self.assertEqual(len(self.f.load()["candidates"]), 2)
        self.f.upload.assert_not_called()
        self.f.queue.assert_not_called()

    def test_qwen_parent_color_runs_keep_root_and_use_the_child_image(self):
        image = io.BytesIO()
        fixtures.Image.new("RGB", (1024, 1024), "cyan").save(image, format="PNG")
        self.f.download.return_value = image.getvalue()
        source = self.execute(self.plan(target="liquid", target_color="red"))
        parent_id = source["jobs"][0]["candidate_id"]
        session = self.f.load()
        sessions.set_candidate_decision(session, parent_id, "reference")
        parent = copy.deepcopy(sessions.get_candidate(self.f.load(), parent_id))
        for color, seeds in (("green", [301, 302]), ("violet", [401, 402])):
            instruction = f"Change only the liquid to {color}. Keep the cyan glass unchanged."
            plan = self.plan(parent_candidate_id=parent_id, target="liquid", target_color=color,
                             count=2, seeds=seeds, edit_instruction=instruction)
            self.assertEqual(Path(plan["reference"]["path"]).read_bytes(), image.getvalue())
            self.assertNotEqual(Path(plan["reference"]["path"]).read_bytes(), fixtures.PNG)
            self.assertEqual(plan["parent_candidate_id"], parent_id)
            self.assertEqual(plan["root_candidate_id"], self.f.parent_id)
            self.assertEqual(plan["action_snapshot"]["parent_positive_prompt"], INSTRUCTION)
            result = self.execute(plan)
            for job in result["jobs"]:
                child = sessions.get_candidate(self.f.load(), job["candidate_id"])
                self.assertEqual(child["parent_candidate_id"], parent_id)
                self.assertEqual(child["root_candidate_id"], self.f.parent_id)
                self.assertEqual(child["settings"]["action_snapshot"]["target"], "liquid")
                self.assertEqual(child["settings"]["action_snapshot"]["target_color"], color)
                self.assertEqual(child["settings"]["source_recipe_id"], RECIPE)
                self.assertEqual(child["settings"]["positive_prompt"], instruction)
                self.assertEqual(child["settings"]["model_ids"], parent["settings"]["model_ids"])
                self.assertIsNone(child["decision"])
            self.f.queue.reset_mock()
            self.f.upload.reset_mock()
            self.execute(plan)
            self.f.queue.assert_not_called()
            self.f.upload.assert_not_called()
        after = self.f.load()
        self.assertEqual(sessions.get_candidate(after, parent_id), parent)
        self.assertEqual(after["reference_candidate_ids"], [parent_id])
        self.assertEqual(len(after["candidates"]), 6)

    def test_qwen_parent_still_requires_explicit_recipe_and_color_action(self):
        source = self.execute(self.plan())
        parent_id = source["jobs"][0]["candidate_id"]
        parent = sessions.get_candidate(self.f.load(), parent_id)
        self.assertEqual(refine.resolve_recipe(parent, action="change_color", recipe_id=RECIPE)["recipe_id"], RECIPE)
        self.f.queue.reset_mock()
        for recipe, action in ((None, "change_color"), ("sdxl_game_icon_refine_v1", "change_color"),
                               (RECIPE, "more_like_this")):
            with self.subTest(recipe=recipe, action=action), self.assertRaises(ValueError):
                refine.resolve_recipe(parent, action=action, recipe_id=recipe)
        self.f.queue.assert_not_called()

    def test_qwen_parent_rejects_inconsistent_settings_and_snapshot(self):
        source = self.execute(self.plan())
        parent_id = source["jobs"][0]["candidate_id"]
        original = copy.deepcopy(sessions.get_candidate(self.f.load(), parent_id)["settings"])
        self.f.queue.reset_mock()
        self.f.upload.reset_mock()
        for key, value in (("steps", 30), ("cfg", True), ("lightning_enabled", 0),
                           ("cfg_norm_pre_cfg", None), ("width", 512), ("batch_size", 2),
                           ("unet_name", "other"), ("model_ids", {}), ("refine_method", "img2img"),
                           ("image_contract_snapshot", {}), ("edit_instruction", "changed"),
                           ("action_snapshot_sha256", "wrong"), ("seed", 999)):
            self.f.change(lambda s: sessions.get_candidate(s, parent_id).update(settings={**original, key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.plan(parent_candidate_id=parent_id)
        self.f.queue.assert_not_called()
        self.f.upload.assert_not_called()

    def test_qwen_parent_rejects_payload_settings_drift_and_broken_lineage(self):
        source = self.execute(self.plan())
        parent_id = source["jobs"][0]["candidate_id"]
        parent = copy.deepcopy(sessions.get_candidate(self.f.load(), parent_id))
        self.f.queue.reset_mock()
        payload_path = Path(parent["settings"]["payload_snapshot_path"])
        payload = comfy.read_json(payload_path)
        original_payload = copy.deepcopy(payload)
        node_path = comfy.load_workflow_definition(parent["settings"]["workflow_id"])["config"]["node_map"]["prompt.positive"]
        node = payload
        for part in node_path[:-1]:
            node = node[part]
        node[node_path[-1]] = "wrong instruction"
        sessions.atomic_write_json(payload_path, payload)
        self.f.change(lambda s: sessions.get_candidate(s, parent_id)["settings"].update(payload_sha256=payload_digest(payload)))
        with self.assertRaisesRegex(ValueError, "payload differs"):
            self.plan(parent_candidate_id=parent_id)
        sessions.atomic_write_json(payload_path, original_payload)
        self.f.change(lambda s: sessions.get_candidate(s, parent_id).update(copy.deepcopy(parent)))
        self.f.change(lambda s: sessions.get_candidate(s, parent_id).update(parent_candidate_id=parent_id))
        with self.assertRaisesRegex(ValueError, "lineage"):
            self.plan(parent_candidate_id=parent_id)
        self.f.queue.assert_not_called()

    def test_qwen_snapshot_metadata_reference_and_lock_guards(self):
        for key, value in (("edit_instruction", "changed"), ("model_ids", {}), ("image_contract_snapshot", {})):
            plan = self.plan()
            self.f.change(lambda s: s["generation_runs"][-1].update({key: value}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Qwen execution metadata"):
                self.execute(plan)
        plan = self.plan()
        with session_lock(self.f.session_id):
            with self.assertRaises((RuntimeError, BlockingIOError)):
                self.plan()
            with self.assertRaises((RuntimeError, BlockingIOError)):
                self.execute(plan)
        Path(plan["reference"]["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Reference SHA256"):
            self.execute(plan)
        self.f.queue.assert_not_called()
        self.f.upload.assert_not_called()

    def test_registry_maps_only_real_inputs_and_preserves_strict_mapping(self):
        recipe = refine.resolve_recipe(self.f.parent, action="change_color", recipe_id=RECIPE)
        definition = comfy.load_workflow_definition(recipe["workflow_id"])
        for path in definition["config"]["node_map"].values():
            value = definition["template"]
            for part in path:
                value = value[part]
        with self.assertRaisesRegex(ValueError, "batch_size"):
            comfy.build_workflow_payload(recipe["workflow_id"], {"batch_size": 1}, strict=True)
        del definition["config"]["node_map"]["sampling.shift"]
        with patch.object(comfy, "load_workflow_definition", return_value=definition):
            with self.assertRaisesRegex(ValueError, "sampling_shift"):
                self.plan()
        self.f.queue.assert_not_called()

    def test_cli_requires_explicit_recipe_instruction_and_rejects_resume_overrides(self):
        args = ["refine_runner.py", self.f.session_id, "--parent", self.f.parent_id, "--action", "change_color"]
        with patch("sys.argv", args + ["--plan-only", "--recipe", RECIPE, "--denoise", "1.0",
                                       "--target", "bottle/liquid color", "--target-color", "red",
                                       "--edit-instruction", INSTRUCTION]), redirect_stdout(io.StringIO()):
            self.assertEqual(refine.main(), 0)
        plan = self.f.load()["generation_runs"][-1]
        self.assertEqual(plan["recipe_id"], RECIPE)
        with patch("sys.argv", args + ["--run-id", plan["run_id"], "--edit-instruction", "changed"]), \
                redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            refine.main()
        self.f.queue.assert_not_called()


if __name__ == "__main__":
    unittest.main()
