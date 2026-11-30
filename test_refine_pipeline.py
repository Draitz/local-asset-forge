"""Offline Phase 3A tests: temporary sessions and images, no live HTTP or GPU."""

import copy
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from email import policy
from email.parser import BytesParser
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from PIL import Image

import comfy_executor as comfy
import generation_job
import image_prompt_composer as composer
import preview_runner as preview
import production_session as sessions
import refine_runner as refine
from session_lock import session_lock
from test_preview_pipeline import completed_history


buffer = io.BytesIO()
Image.new("RGB", (1024, 1024), "white").save(buffer, format="PNG")
PNG = buffer.getvalue()


class RefineTests(unittest.TestCase):
    def patch(self, obj, name, *args, **kwargs):
        p = patch.object(obj, name, *args, **kwargs)
        result = p.start()
        self.addCleanup(p.stop)
        return result

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="asset-forge-refine-tests-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.patch(sessions, "SESSION_ROOT", self.root)
        self.patch(comfy.urllib.request, "urlopen", side_effect=AssertionError("No live HTTP allowed"))
        session = sessions.create_session(
            session_id="test_refine", user_request="A single fantasy potion bottle",
            category="bottles", theme="fantasy", style="stylized", amount=1,
            asset_type="inventory_icon", size=1024,
        )
        self.session_id = session["id"]
        with patch.object(sessions, "classify", return_value={
            "task": "generate_image", "asset_type": "inventory_icon", "style": "stylized",
        }):
            sessions.build_proposal(session)
        self.serial = 0
        self.sent = []
        self.queue = self.patch(comfy, "queue_prompt", side_effect=self.fake_queue)
        self.wait = self.patch(comfy, "wait_for_prompt", side_effect=self.fake_wait)
        self.download = self.patch(comfy, "get_image_bytes", return_value=PNG)
        self.upload = self.patch(comfy, "provision_image", side_effect=self.fake_upload)
        with patch.object(composer, "compose", return_value={
            "positive_prompt": "icon,  single potion bottle, white background ",
            "negative_prompt": " text, duplicate objects  ",
        }):
            parent_run = preview.run_preview(self.session_id)
        self.parent_id = parent_run["jobs"][0]["candidate_id"]
        self.parent = copy.deepcopy(sessions.get_candidate(self.load(), self.parent_id))
        self.queue.reset_mock()
        self.wait.reset_mock()
        self.download.reset_mock()
        self.sent.clear()
        self.patch(sessions, "classify", side_effect=AssertionError("Must not reclassify"))
        self.patch(sessions, "route_model", side_effect=AssertionError("Must not reroute"))
        self.compose = self.patch(composer, "compose", side_effect=AssertionError("Must inherit prompts"))

    def load(self):
        return sessions.load_session(self.session_id)

    def change(self, fn):
        session = self.load()
        fn(session)
        sessions.save_session(session)

    def fake_upload(self, source_path, *, input_name, expected_sha256):
        self.assertEqual(hashlib.sha256(Path(source_path).read_bytes()).hexdigest(), expected_sha256)
        self.assertEqual(self.load()["generation_runs"][-1]["reference"]["input_name"], input_name)
        name = Path(input_name)
        return {"filename": name.name, "subfolder": name.parent.as_posix(),
                "type": "input", "input_name": input_name}

    def fake_queue(self, payload):
        run = self.load()["generation_runs"][-1]
        self.assertTrue(all(Path(j["payload_snapshot_path"]).is_file() for j in run["jobs"]))
        if run["kind"] == "refine":
            self.assertTrue(run["reference"]["upload_descriptor"])
            self.assertEqual(len(set(j["seed"] for j in run["jobs"])), len(run["jobs"]))
            self.assertTrue(any(j["status"] == "SUBMITTING" for j in run["jobs"]))
        self.sent.append(copy.deepcopy(payload))
        self.serial += 1
        return {"prompt_id": f"fake-{self.serial}", "node_errors": {}}

    def fake_wait(self, prompt_id, **kwargs):
        run = self.load()["generation_runs"][-1]
        self.assertTrue(any(j["prompt_id"] == prompt_id for j in run["jobs"]))
        return completed_history(run["output_node_id"])

    def plan(self, **kwargs):
        return refine.plan_refine(self.session_id, **{
            "parent_candidate_id": self.parent_id, "denoise": 0.3, **kwargs,
        })

    def run_plan(self, plan, **kwargs):
        return refine.run_refine(self.session_id, **{
            "run_id": plan["run_id"], "parent_candidate_id": plan["parent_candidate_id"], **kwargs,
        })

    def test_recipe_kinds_are_unambiguous_and_cannot_cross(self):
        proposal = self.load()["proposal"]
        self.assertEqual(preview.resolve_recipe(proposal)["recipe_id"], "sdxl_game_icon_v1")
        self.assertEqual(refine.resolve_recipe(self.parent)["recipe_id"], "sdxl_game_icon_refine_v1")
        with self.assertRaises(ValueError):
            preview.resolve_recipe(proposal, "sdxl_game_icon_refine_v1")
        with self.assertRaises(ValueError):
            self.plan(recipe_id="sdxl_game_icon_v1")
        self.queue.assert_not_called()

    def test_legacy_preview_snapshot_without_kind_resumes(self):
        self.change(lambda s: s["generation_runs"][0]["recipe_snapshot"].pop("kind"))
        result = preview.run_preview(self.session_id)
        self.assertEqual(result["status"], "SUCCEEDED")
        self.queue.assert_not_called()

    def test_other_actions_are_rejected_for_plan_and_resume(self):
        plan = self.plan()
        for action in ("change_material", "change_shape", "remove_element",
                       "increase_detail", "custom_change", "", None):
            with self.subTest(action=action):
                with self.assertRaisesRegex(ValueError, "only action"):
                    self.plan(action=action)
                with self.assertRaisesRegex(ValueError, "only action"):
                    self.run_plan(plan, action=action)
        self.queue.assert_not_called()
        self.upload.assert_not_called()

    def test_explicit_existing_parent_required(self):
        for parent in (None, "", "nonexistent"):
            with self.subTest(parent=parent), self.assertRaises((ValueError, KeyError)):
                self.plan(parent_candidate_id=parent)
        with self.assertRaises(TypeError):
            refine.plan_refine(self.session_id, denoise=0.3)
        self.queue.assert_not_called()

    def test_missing_or_relative_parent_path_rejected(self):
        for path in (str(self.root / "missing.png"), "relative.png", ""):
            self.change(lambda s: s["candidates"][0].update(path=path))
            with self.assertRaises(FileNotFoundError):
                self.plan()
        self.queue.assert_not_called()

    def test_invalid_parent_image_or_size_rejected(self):
        path = Path(self.parent["path"])
        path.write_bytes(b"not an image")
        with self.assertRaises(OSError):
            self.plan()
        Image.new("RGB", (512, 512)).save(path)
        with self.assertRaisesRegex(ValueError, "1024"):
            self.plan()
        self.queue.assert_not_called()

    def test_incompatible_or_incomplete_parent_rejected(self):
        original = self.parent["settings"]
        changes = {"base_model_id": "qwen", "adapter_id": "different", "recipe_id": "unknown",
                   "workflow_id": "qwen_edit", "workflow_family": "other", "checkpoint": "other",
                   "lora_name": "other", "strength_model": 0.9, "strength_clip": 0.8,
                   "steps": 20, "cfg": 7, "width": 512, "height": 512, "batch_size": 2,
                   "sampler_name": "euler", "scheduler": "normal", "denoise": 0.5,
                   "seed": None, "positive_prompt": None, "negative_prompt": None,
                   "payload_snapshot_path": None, "prompt_id": None}
        for key, value in changes.items():
            with self.subTest(key=key):
                self.change(lambda s: s["candidates"][0].update(settings={**original, key: value}))
                with self.assertRaises(ValueError):
                    self.plan()
        self.queue.assert_not_called()
        self.upload.assert_not_called()

    def test_explicit_experimental_denoise_and_count_bounds(self):
        for value in (None, True, 0, -0.1, 1.0, float("nan"), float("inf"), "0.3"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "denoise"):
                self.plan(denoise=value)
        for count in (0, 7, True, 1.5):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "count"):
                self.plan(count=count)
        for value in (0.01, 0.3, 0.99):
            self.assertEqual(self.plan(denoise=value)["jobs"][0]["denoise"], value)
        with self.assertRaises(TypeError):
            refine.plan_refine(self.session_id, parent_candidate_id=self.parent_id)
        self.queue.assert_not_called()

    def test_plan_copies_reference_preserves_prompts_stack_and_six_jobs(self):
        before = self.load()
        run = self.plan(count=6, change_request="Compare variants; annotation only")
        ref = run["reference"]
        self.assertEqual(Path(ref["path"]).read_bytes(), PNG)
        self.assertEqual(ref["sha256"], hashlib.sha256(PNG).hexdigest())
        self.assertNotEqual(ref["path"], self.parent["path"])
        self.assertEqual(ref["parent_image_path"], self.parent["path"])
        self.assertEqual(ref["candidate_id"], self.parent_id)
        self.assertEqual(len({j["seed"] for j in run["jobs"]}), 6)
        self.assertNotIn(self.parent["seed"], [j["seed"] for j in run["jobs"]])
        for key, value in run["effective_settings"].items():
            if key not in {"denoise", "reference_image"}:
                self.assertEqual(value, self.parent["settings"][key])
        node_map = comfy.load_workflow_definition(run["workflow_id"])["config"]["node_map"]
        for job in run["jobs"]:
            payload = comfy.read_json(job["payload_snapshot_path"])
            self.assertEqual(payload_digest(payload), job["payload_sha256"])
            expected = {**run["effective_settings"], "seed": job["seed"], "filename_prefix": job["filename_prefix"]}
            for key, path in node_map.items():
                current = payload
                for part in path:
                    current = current[part]
                self.assertEqual(current, expected[comfy.PARAMETER_MAP[key]])
            self.assertEqual(expected["batch_size"], 1)
        self.assertEqual(self.load()["phase"], before["phase"])
        self.assertEqual(self.load()["candidates"], before["candidates"])
        self.upload.assert_not_called()
        self.queue.assert_not_called()
        self.compose.assert_not_called()

    def test_payload_has_real_reference_to_sampler_path(self):
        run = self.plan()
        payload = comfy.read_json(run["jobs"][0]["payload_snapshot_path"])
        sampler = next(n for n in payload.values() if n["class_type"] == "KSampler")
        vae = payload[sampler["inputs"]["latent_image"][0]]
        self.assertEqual(vae["class_type"], "VAEEncode")
        scale = payload[vae["inputs"]["pixels"][0]]
        self.assertEqual(scale["class_type"], "ImageScale")
        singleton = payload[scale["inputs"]["image"][0]]
        self.assertEqual(singleton["class_type"], "ImageFromBatch")
        self.assertEqual(singleton["inputs"]["length"], 1)
        source = payload[singleton["inputs"]["image"][0]]
        self.assertEqual(source["class_type"], "LoadImage")
        self.assertEqual(source["inputs"]["image"], run["reference"]["input_name"])
        self.assertFalse(any(n["class_type"] == "EmptyLatentImage" for n in payload.values()))

    def test_six_children_persist_complete_generation_metadata(self):
        plan = self.plan(count=6, change_request="Variation study")
        run = self.run_plan(plan)
        self.assertEqual(run["status"], "SUCCEEDED")
        self.assertEqual(run["success_count"], 6)
        self.assertEqual(self.load()["phase"], "REFINING")
        self.assertEqual(len(set(j["prompt_id"] for j in run["jobs"])), 6)
        self.assertEqual(self.queue.call_count, 6)
        required = {"run_id", "job_index", "recipe_id", "workflow_id", "prompt_id", "seed",
                    "positive_prompt", "negative_prompt", "base_model_id", "adapter_id", "checkpoint",
                    "lora_name", "strength_model", "strength_clip", "reference_candidate_id",
                    "reference_image_path", "reference_sha256", "comfy_input_name", "width", "height",
                    "batch_size", "steps", "cfg", "sampler_name", "scheduler", "denoise",
                    "payload_snapshot_path", "payload_sha256", "output_descriptor"}
        for job, candidate in zip(run["jobs"], self.load()["candidates"][1:]):
            settings = candidate["settings"]
            self.assertTrue(required <= settings.keys())
            self.assertEqual(candidate["parent_candidate_id"], self.parent_id)
            self.assertEqual(candidate["root_candidate_id"], self.parent_id)
            self.assertEqual(candidate["action"], "more_like_this")
            self.assertEqual(candidate["change_request"], "Variation study")
            self.assertEqual(candidate["seed"], job["seed"])
            self.assertEqual(settings["prompt_id"], job["prompt_id"])
            self.assertEqual(Path(candidate["path"]).read_bytes(), PNG)
            self.assertEqual(comfy.read_json(settings["payload_snapshot_path"]),
                             self.sent[job["job_index"] - 1])

    def test_preview_a_refine_b_refine_c_lineage(self):
        b = self.run_plan(self.plan())["jobs"][0]["candidate_id"]
        c_run = self.run_plan(self.plan(parent_candidate_id=b, denoise=0.2))
        c = sessions.get_candidate(self.load(), c_run["jobs"][0]["candidate_id"])
        self.assertEqual(c["parent_candidate_id"], b)
        self.assertEqual(c["root_candidate_id"], self.parent_id)
        self.assertEqual(c_run["root_candidate_id"], self.parent_id)
        self.assertEqual(c["settings"]["origin_recipe_id"], "sdxl_game_icon_v1")
        self.assertEqual(c["settings"]["positive_prompt"], self.parent["settings"]["positive_prompt"])

    def test_queued_prompt_resume_does_not_requeue(self):
        plan = self.plan()
        self.change(lambda s: s["generation_runs"][-1]["jobs"][0].update(prompt_id="queued", status="QUEUED"))
        result = self.run_plan(plan)
        self.assertEqual(result["status"], "SUCCEEDED")
        self.assertEqual(result["jobs"][0]["prompt_id"], "queued")
        self.queue.assert_not_called()

    def test_repeat_and_interrupted_registration_do_not_duplicate(self):
        plan = self.plan(count=2)
        first = self.run_plan(plan)
        self.change(lambda s: s["generation_runs"][-1]["jobs"][0].update(candidate_id=None, status="DOWNLOADED"))
        self.queue.reset_mock()
        self.upload.reset_mock()
        result = self.run_plan(plan)
        self.assertEqual(first["jobs"][0]["candidate_id"], result["jobs"][0]["candidate_id"])
        self.assertEqual(len(self.load()["candidates"]), 3)
        self.queue.assert_not_called()
        self.upload.assert_not_called()

    def test_reference_tamper_detected_before_initial_or_resumed_queue(self):
        plan = self.plan()
        Path(plan["reference"]["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Reference SHA256"):
            self.run_plan(plan)
        self.assertEqual(self.load()["generation_runs"][-1]["error"]["stage"], "integrity")
        self.queue.assert_not_called()
        self.upload.assert_not_called()

    def test_payload_tamper_detected_even_after_queue(self):
        plan = self.plan(count=2)
        self.change(lambda s: s["generation_runs"][-1]["jobs"][0].update(prompt_id="queued", status="QUEUED"))
        Path(plan["jobs"][0]["payload_snapshot_path"]).write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Payload snapshot"):
            self.run_plan(plan)
        self.queue.assert_not_called()
        self.wait.assert_not_called()

    def test_resume_uses_durable_copy_and_saved_payloads(self):
        plan = self.plan()
        Path(self.parent["path"]).unlink()
        with patch.object(comfy, "build_workflow_payload", side_effect=AssertionError("Use snapshot")), \
                patch.object(refine, "resolve_recipe", side_effect=AssertionError("Use snapshot")):
            result = self.run_plan(plan)
        self.assertEqual(result["status"], "SUCCEEDED")
        self.assertEqual(self.sent[0], comfy.read_json(plan["jobs"][0]["payload_snapshot_path"]))

    def test_partial_failure_retains_successful_children(self):
        plan = self.plan(count=6)
        self.wait.side_effect = [completed_history(plan["output_node_id"])] * 5 + [comfy.ComfyExecutionError("fake")]
        result = self.run_plan(plan)
        self.assertEqual(result["status"], "PARTIAL_FAILED")
        self.assertEqual(result["success_count"], 5)
        self.assertEqual(len(self.load()["candidates"]), 6)
        self.assertEqual(result["jobs"][-1]["error"]["type"], "ComfyExecutionError")
        self.queue.reset_mock()
        self.assertEqual(self.run_plan(plan)["status"], "PARTIAL_FAILED")
        self.queue.assert_not_called()

    def test_timeout_resumes_same_job(self):
        plan = self.plan()
        self.wait.side_effect = TimeoutError("fake")
        failed = self.run_plan(plan)
        self.assertTrue(failed["jobs"][0]["retryable"])
        self.wait.side_effect = self.fake_wait
        self.queue.reset_mock()
        result = self.run_plan(plan)
        self.assertEqual(result["status"], "SUCCEEDED")
        self.assertEqual(result["jobs"][0]["prompt_id"], failed["jobs"][0]["prompt_id"])
        self.queue.assert_not_called()

    def test_download_failure_resumes_without_gpu_or_upload(self):
        plan = self.plan()
        self.download.side_effect = OSError("disk or network failure")
        failed = self.run_plan(plan)
        self.assertEqual(failed["jobs"][0]["error"]["stage"], "download")
        self.download.side_effect = None
        self.queue.reset_mock()
        self.upload.reset_mock()
        self.wait.reset_mock()
        self.assertEqual(self.run_plan(plan)["status"], "SUCCEEDED")
        self.queue.assert_not_called()
        self.wait.assert_not_called()
        self.upload.assert_not_called()

    def test_unknown_submission_is_never_requeued(self):
        plan = self.plan()
        self.queue.side_effect = URLError("lost response")
        failed = self.run_plan(plan)
        self.assertEqual(failed["jobs"][0]["status"], "SUBMISSION_UNKNOWN")
        self.queue.reset_mock()
        self.run_plan(plan)
        self.queue.assert_not_called()

    def test_submission_crash_is_not_requeued(self):
        plan = self.plan()
        self.change(lambda s: s["generation_runs"][-1]["jobs"][0].update(status="SUBMITTING"))
        result = self.run_plan(plan)
        self.assertEqual(result["jobs"][0]["status"], "SUBMISSION_UNKNOWN")
        self.queue.assert_not_called()

    def test_input_provision_failure_is_durable_and_retryable_without_queue(self):
        plan = self.plan()
        self.upload.side_effect = URLError("offline")
        with self.assertRaises(URLError):
            self.run_plan(plan)
        self.queue.assert_not_called()
        self.assertEqual(self.load()["generation_runs"][-1]["error"]["stage"], "provision_reference")
        self.upload.side_effect = self.fake_upload
        self.assertEqual(self.run_plan(plan)["status"], "SUCCEEDED")

    def test_missing_mapping_fails_plan_without_gpu(self):
        definition = comfy.load_workflow_definition("sdxl_img2img")
        del definition["config"]["node_map"]["image.reference"]
        with patch.object(comfy, "load_workflow_definition", return_value=definition):
            with self.assertRaisesRegex(ValueError, "reference_image"):
                self.plan()
        self.assertEqual(self.load()["generation_runs"][-1]["status"], "FAILED")
        self.queue.assert_not_called()

    def test_incomplete_plan_is_not_executed(self):
        plan = self.plan()
        self.change(lambda s: s["generation_runs"][-1].pop("plan_complete"))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.run_plan(plan)
        self.queue.assert_not_called()

    def test_reference_missing_is_rejected_before_queue(self):
        plan = self.plan()
        Path(plan["reference"]["path"]).unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_plan(plan)
        self.assertEqual(self.load()["generation_runs"][-1]["status"], "FAILED")
        self.queue.assert_not_called()

    def test_parent_payload_tampering_is_rejected_before_plan(self):
        Path(self.parent["settings"]["payload_snapshot_path"]).write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Parent payload"):
            self.plan()
        self.queue.assert_not_called()

    def test_reconciled_submission_restores_input_without_requeue(self):
        plan = self.plan()
        self.change(lambda s: s["generation_runs"][-1]["jobs"][0].update(
            status="SUBMISSION_UNKNOWN", prompt_id="reconciled-id",
        ))
        result = self.run_plan(plan)
        self.assertEqual(result["status"], "SUCCEEDED")
        self.upload.assert_called_once()
        self.queue.assert_not_called()

    def test_unknown_and_preview_run_ids_cannot_execute_as_refine(self):
        for run_id in ("missing", self.load()["generation_runs"][0]["run_id"]):
            with self.subTest(run_id=run_id), self.assertRaisesRegex(ValueError, "Unknown refine run"):
                refine.run_refine(self.session_id, run_id=run_id, parent_candidate_id=self.parent_id)
        self.queue.assert_not_called()

    def test_plan_persistence_failure_does_not_provision_or_queue(self):
        with patch.object(sessions, "save_session", side_effect=OSError("disk full")):
            with self.assertRaises(generation_job.SessionPersistenceError):
                self.plan()
        self.queue.assert_not_called()
        self.upload.assert_not_called()

    def test_saved_prompt_id_failure_stops_before_wait_or_next_job(self):
        plan = self.plan(count=2)
        original_save = sessions.save_session

        def fail_after_queue(session):
            if any(j["prompt_id"] for j in session["generation_runs"][-1]["jobs"]):
                raise OSError("disk full")
            original_save(session)

        with patch.object(sessions, "save_session", side_effect=fail_after_queue):
            with self.assertRaises(generation_job.SessionPersistenceError):
                self.run_plan(plan)
        self.assertEqual(self.queue.call_count, 1)
        self.wait.assert_not_called()
        self.assertEqual(self.load()["generation_runs"][-1]["jobs"][0]["status"], "SUBMITTING")

    def test_preview_and_refine_share_session_lock(self):
        self.assertIs(preview._session_lock, refine.session_lock)
        with session_lock(self.session_id):
            with self.assertRaises((RuntimeError, BlockingIOError)):
                self.plan()
            with self.assertRaises((RuntimeError, BlockingIOError)):
                preview.plan_preview(self.session_id)
        self.queue.assert_not_called()

    def test_human_decisions_and_parent_remain_unchanged(self):
        def decisions(session):
            session["candidates"][0].update(decision="reference", favorite=True, reference_locked=True)
            session.update(selected_candidate_ids=[self.parent_id], reference_candidate_ids=[self.parent_id],
                           human_approved=True, approved_type_id="human-owned")
        self.change(decisions)
        before = self.load()
        self.run_plan(self.plan())
        self.wait.side_effect = TimeoutError("fake")
        self.run_plan(self.plan())
        after = self.load()
        for key in ("selected_candidate_ids", "reference_candidate_ids", "human_approved", "approved_type_id"):
            self.assertEqual(after[key], before[key])
        self.assertEqual(after["candidates"][0], before["candidates"][0])
        child = after["candidates"][1]
        self.assertIsNone(child["decision"])
        self.assertFalse(child["favorite"])
        self.assertFalse(child["reference_locked"])

    def test_protected_phases_not_regressed(self):
        plan = self.plan()
        for phase in ("BRIEFING", "PROPOSED", "TYPE_APPROVED", "BATCH_READY", "CLOSED"):
            self.change(lambda s: s.update(phase=phase))
            with self.assertRaisesRegex(ValueError, "phase"):
                self.plan()
            with self.assertRaisesRegex(ValueError, "phase"):
                self.run_plan(plan)
            self.assertEqual(self.load()["phase"], phase)
        self.queue.assert_not_called()

    def test_parent_generation_changes_and_wrong_resume_parent_rejected(self):
        plan = self.plan()
        with self.assertRaisesRegex(ValueError, "parent"):
            self.run_plan(plan, parent_candidate_id="wrong")
        self.change(lambda s: s["candidates"][0]["settings"].update(positive_prompt="changed"))
        with self.assertRaisesRegex(ValueError, "changed since planning"):
            self.run_plan(plan)
        self.queue.assert_not_called()

    def test_independent_plans_keep_same_parent_and_different_denoise(self):
        a, b = self.plan(denoise=0.2), self.plan(denoise=0.6)
        self.assertNotEqual(a["run_id"], b["run_id"])
        self.assertEqual(a["reference"]["sha256"], b["reference"]["sha256"])
        self.assertNotEqual(a["jobs"][0]["seed"], b["jobs"][0]["seed"])
        self.assertEqual(a["jobs"][0]["denoise"], 0.2)
        self.assertEqual(b["jobs"][0]["denoise"], 0.6)

    def color_plan(self, **kwargs):
        return self.plan(**{
            "action": "change_color", "target": "bottle/liquid color", "target_color": "red",
            **kwargs,
        })

    def test_explicit_seeds_pair_denoise_stages_in_saved_payloads(self):
        seeds = [123456789, 987654321]
        with patch.object(refine.secrets, "randbits", side_effect=AssertionError("Use explicit seeds")):
            plans = [self.color_plan(count=2, seeds=seeds, denoise=value) for value in (0.30, 0.45, 0.60)]
        seeds[0] = 0
        for plan in plans:
            self.assertEqual(plan["requested_seeds"], [123456789, 987654321])
            self.assertEqual([j["seed"] for j in plan["jobs"]], [123456789, 987654321])
            for job in plan["jobs"]:
                payload = comfy.read_json(job["payload_snapshot_path"])
                sampler = next(n for n in payload.values() if n["class_type"] == "KSampler")
                self.assertEqual(sampler["inputs"]["seed"], job["seed"])
                self.assertEqual(sampler["inputs"]["denoise"], job["denoise"])
        self.assertEqual(len({p["run_id"] for p in plans}), 3)
        self.assertEqual(len({p["parent_candidate_id"] for p in plans}), 1)
        self.upload.assert_not_called()
        self.queue.assert_not_called()

    def test_explicit_seeds_invalid_input_does_not_create_a_run(self):
        before = self.load()
        for seeds in ([], [1], [1, 2, 3], [1, 1], [True, 2], [-1, 2], [2**64, 2],
                      [1.0, 2], [None, 2], "1 2", {1, 2}):
            with self.subTest(seeds=seeds), self.assertRaisesRegex(ValueError, "seeds"):
                self.color_plan(count=2, seeds=seeds)
        self.assertEqual(self.load(), before)
        self.upload.assert_not_called()
        self.queue.assert_not_called()

    def test_explicit_seed_bounds_and_resume_keep_candidate_seed(self):
        plan = self.color_plan(count=2, seeds=(0, 2**64 - 1))
        with patch.object(refine.secrets, "randbits", side_effect=AssertionError("Use saved seeds")):
            result = self.run_plan(plan, action="change_color")
            self.queue.reset_mock()
            self.run_plan(plan, action="change_color")
        self.assertEqual(result["status"], "SUCCEEDED")
        for job in result["jobs"]:
            child = sessions.get_candidate(self.load(), job["candidate_id"])
            self.assertEqual(child["seed"], job["seed"])
            self.assertEqual(child["settings"]["seed"], job["seed"])
        self.queue.assert_not_called()

    def test_change_color_requires_both_short_text_parameters_without_mutation(self):
        before = self.load()
        for field in ("target", "target_color"):
            for value in (None, "", "   ", 3, True, [], "red\nblue", "red\t", "x" * 81):
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    self.color_plan(**{field: value})
        self.assertEqual(self.load(), before)
        self.upload.assert_not_called()
        self.queue.assert_not_called()

    def test_color_parameters_are_rejected_for_more_like_this(self):
        before = self.load()
        for parameters in ({"target": "bottle"}, {"target_color": "red"}):
            with self.assertRaisesRegex(ValueError, "only allowed for change_color"):
                self.plan(**parameters)
        self.assertEqual(self.load(), before)

    def test_change_color_offline_plan_preserves_parent_and_actual_payload_settings(self):
        before = self.load()
        run = self.color_plan(count=2, denoise=0.45)
        snapshot = run["action_snapshot"]
        self.assertEqual(snapshot["action"], "change_color")
        self.assertEqual(snapshot["target"], "bottle/liquid color")
        self.assertEqual(snapshot["target_color"], "red")
        self.assertEqual(run["change_request"], "Change only bottle/liquid color to red.")
        self.assertEqual(snapshot["change_request"], run["change_request"])
        self.assertTrue(run["positive_prompt"].startswith(run["change_request"] + " "))
        self.assertIn(self.parent["settings"]["positive_prompt"], run["positive_prompt"])
        self.assertEqual(snapshot["parent_positive_prompt"], self.parent["settings"]["positive_prompt"])
        self.assertEqual(snapshot["parent_negative_prompt"], self.parent["settings"]["negative_prompt"])
        self.assertEqual(run["negative_prompt"], self.parent["settings"]["negative_prompt"])
        self.assertEqual(snapshot["positive_prompt"], run["positive_prompt"])
        self.assertEqual(snapshot["negative_prompt"], run["negative_prompt"])
        self.assertEqual(snapshot["constraints_snapshot"], {
            "LOCK": ["basic silhouette", "proportions", "neck shape", "stopper", "base",
                     "perspective", "game-icon style", "single object"],
            "VARIABLE": ["primary color"], "PREFERENCE": ["reflections", "highlights"],
        })
        self.assertIn("Prefer similar reflections, highlights.", run["positive_prompt"])
        self.assertNotIn("reflections", snapshot["constraints_snapshot"]["LOCK"])
        self.assertTrue(snapshot["experimental"])
        self.assertFalse(snapshot["qualitatively_validated"])
        self.assertEqual(run["action_snapshot_sha256"], payload_digest(snapshot))
        self.assertEqual(run["workflow_id"], "sdxl_img2img")
        for key, value in run["recipe_snapshot"]["settings"].items():
            self.assertEqual(run["effective_settings"][key], self.parent["settings"][key])
            self.assertEqual(run["effective_settings"][key], value)
        node_map = comfy.load_workflow_definition(run["workflow_id"])["config"]["node_map"]
        for job in run["jobs"]:
            payload = comfy.read_json(job["payload_snapshot_path"])
            for key in ("prompt.positive", "prompt.negative", "sampler.denoise", "image.batch_size"):
                value = payload
                for part in node_map[key]:
                    value = value[part]
                self.assertEqual(value, run["effective_settings"][comfy.PARAMETER_MAP[key]])
            self.assertEqual(job["denoise"], 0.45)
            self.assertEqual(payload_digest(payload), job["payload_sha256"])
        self.assertEqual(len({job["seed"] for job in run["jobs"]}), 2)
        self.assertEqual(self.load()["candidates"], before["candidates"])
        self.assertEqual(self.load()["phase"], before["phase"])
        self.assertEqual(self.load()["generation_runs"][-1]["action_snapshot"], snapshot)
        self.upload.assert_not_called()
        self.queue.assert_not_called()
        self.compose.assert_not_called()

    def test_change_color_annotation_does_not_override_structured_edit(self):
        annotation = "Review red variant; do not automatically approve"
        run = self.color_plan(target="  bottle/liquid color  ", target_color=" red ",
                              change_request=annotation)
        self.assertEqual(run["change_request"], annotation)
        self.assertEqual(run["action_snapshot"]["change_request"], annotation)
        self.assertEqual(run["action_snapshot"]["target_color"], "red")
        self.assertNotIn(annotation, run["positive_prompt"])
        other = self.color_plan(target_color="green")
        self.assertEqual(run["positive_prompt"].replace("to red.", "to green.", 1),
                         other["positive_prompt"])
        self.assertEqual(run["action_snapshot"]["parent_positive_prompt"],
                         other["action_snapshot"]["parent_positive_prompt"])

    def test_change_color_has_no_inherited_tested_default_and_requires_denoise(self):
        with self.assertRaises(TypeError):
            refine.plan_refine(self.session_id, parent_candidate_id=self.parent_id,
                               action="change_color", target="bottle", target_color="red")
        for value in (None, 0, 1.0, True, float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "denoise"):
                self.color_plan(denoise=value)
        run = self.color_plan()
        policy = run["recipe_snapshot"]["denoise_policy"]["actions"]
        self.assertIsNone(policy["change_color"]["tested_default_preset"])
        self.assertIsNone(policy["change_color"]["tested_default_denoise"])
        self.assertFalse(policy["change_color"]["qualitatively_validated"])
        self.assertEqual(policy["more_like_this"]["tested_default_preset"], "balanced")
        self.assertEqual(policy["more_like_this"]["tested_default_denoise"], 0.60)
        for value in (0.01, 0.99):
            self.assertEqual(self.color_plan(denoise=value)["jobs"][0]["denoise"], value)

    def test_change_color_children_store_action_metadata_without_human_approval(self):
        self.change(lambda s: s.update(selected_candidate_ids=[self.parent_id],
                                     reference_candidate_ids=[self.parent_id], human_approved=False))
        before = self.load()
        plan = self.color_plan(count=2)
        result = self.run_plan(plan, action="change_color")
        self.assertEqual(result["status"], "SUCCEEDED")
        for job in result["jobs"]:
            child = sessions.get_candidate(self.load(), job["candidate_id"])
            self.assertEqual(child["action"], "change_color")
            self.assertEqual(child["change_request"], plan["change_request"])
            self.assertEqual(child["parent_candidate_id"], self.parent_id)
            self.assertEqual(child["root_candidate_id"], self.parent_id)
            self.assertEqual(child["settings"]["action_snapshot"], plan["action_snapshot"])
            self.assertEqual(child["settings"]["action_snapshot_sha256"], plan["action_snapshot_sha256"])
            self.assertEqual(child["settings"]["positive_prompt"], plan["positive_prompt"])
            self.assertEqual(child["settings"]["negative_prompt"], plan["negative_prompt"])
            self.assertEqual(child["settings"]["prompt_id"], job["prompt_id"])
            self.assertEqual(child["settings"]["seed"], job["seed"])
            self.assertIsNone(child["decision"])
            self.assertFalse(child["favorite"])
            self.assertFalse(child["reference_locked"])
            self.assertEqual(comfy.read_json(child["settings"]["payload_snapshot_path"]),
                             self.sent[job["job_index"] - 1])
        after = self.load()
        for key in ("selected_candidate_ids", "reference_candidate_ids", "human_approved"):
            self.assertEqual(after[key], before[key])
        self.assertEqual(after["candidates"][0], before["candidates"][0])

    def test_change_color_partial_resume_uses_snapshots_and_never_duplicates(self):
        plan = self.color_plan(count=2)
        self.wait.side_effect = [completed_history(plan["output_node_id"]), TimeoutError("offline fixture")]
        failed = self.run_plan(plan, action="change_color")
        self.assertEqual(failed["status"], "PARTIAL_FAILED")
        self.queue.reset_mock()
        self.wait.side_effect = self.fake_wait
        with patch.object(refine, "_color_action_snapshot", side_effect=AssertionError("Use snapshot")), \
                patch.object(refine, "resolve_recipe", side_effect=AssertionError("Use snapshot")), \
                patch.object(comfy, "build_workflow_payload", side_effect=AssertionError("Use snapshot")):
            result = self.run_plan(plan, action="change_color")
        self.assertEqual(result["status"], "SUCCEEDED")
        self.assertEqual(result["action_snapshot"], plan["action_snapshot"])
        self.assertEqual([j["prompt_id"] for j in result["jobs"]], [j["prompt_id"] for j in failed["jobs"]])
        self.queue.assert_not_called()
        self.change(lambda s: s["generation_runs"][-1]["jobs"][0].update(candidate_id=None, status="DOWNLOADED"))
        self.upload.reset_mock()
        self.wait.reset_mock()
        again = self.run_plan(plan, action="change_color")
        self.assertEqual(again["jobs"][0]["candidate_id"], result["jobs"][0]["candidate_id"])
        self.assertEqual(len(self.load()["candidates"]), 3)
        self.queue.assert_not_called()
        self.upload.assert_not_called()
        self.wait.assert_not_called()

    def test_supported_refine_actions_can_alternate_with_same_root(self):
        similar = self.run_plan(self.plan())["jobs"][0]["candidate_id"]
        red_run = self.run_plan(self.color_plan(parent_candidate_id=similar), action="change_color")
        red = sessions.get_candidate(self.load(), red_run["jobs"][0]["candidate_id"])
        final_run = self.run_plan(self.plan(parent_candidate_id=red["id"]))
        final = sessions.get_candidate(self.load(), final_run["jobs"][0]["candidate_id"])
        self.assertEqual(red["parent_candidate_id"], similar)
        self.assertEqual(final["parent_candidate_id"], red["id"])
        self.assertEqual(final["root_candidate_id"], self.parent_id)
        self.assertEqual(red["root_candidate_id"], self.parent_id)
        self.assertEqual(final["settings"]["positive_prompt"], red["settings"]["positive_prompt"])
        self.assertEqual(final["settings"]["origin_recipe_id"], "sdxl_game_icon_v1")
        self.change(lambda s: sessions.get_candidate(s, red["id"]).update(action="change_shape"))
        with self.assertRaisesRegex(ValueError, "origin"):
            self.color_plan(parent_candidate_id=red["id"])

    def test_change_color_action_and_saved_metadata_cannot_change_on_resume(self):
        color = self.color_plan()
        similar = self.plan()
        with self.assertRaisesRegex(ValueError, "Action differs"):
            self.run_plan(color)
        with self.assertRaisesRegex(ValueError, "Action differs"):
            self.run_plan(similar, action="change_color")
        with self.assertRaises(TypeError):
            self.run_plan(color, action="change_color", target_color="green")
        for key in ("target", "target_color", "parent_positive_prompt", "constraints_snapshot"):
            plan = self.color_plan()
            self.change(lambda s: s["generation_runs"][-1]["action_snapshot"].update({key: "tampered"}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Color action snapshot"):
                self.run_plan(plan, action="change_color")
        plan = self.color_plan()
        self.change(lambda s: s["generation_runs"][-1].pop("action_snapshot"))
        with self.assertRaisesRegex(ValueError, "Color action snapshot"):
            self.run_plan(plan, action="change_color")
        self.queue.assert_not_called()
        self.upload.assert_not_called()

    def test_change_color_keeps_lock_phase_and_payload_guards(self):
        plan = self.color_plan()
        with session_lock(self.session_id):
            with self.assertRaises((RuntimeError, BlockingIOError)):
                self.color_plan()
            with self.assertRaises((RuntimeError, BlockingIOError)):
                self.run_plan(plan, action="change_color")
        for phase in ("TYPE_APPROVED", "BATCH_READY", "CLOSED"):
            self.change(lambda s: s.update(phase=phase))
            with self.assertRaisesRegex(ValueError, "phase"):
                self.color_plan()
            with self.assertRaisesRegex(ValueError, "phase"):
                self.run_plan(plan, action="change_color")
        self.change(lambda s: s.update(phase="PREVIEWING"))
        Path(plan["jobs"][0]["payload_snapshot_path"]).write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Payload snapshot"):
            self.run_plan(plan, action="change_color")
        self.queue.assert_not_called()
        self.upload.assert_not_called()

    def test_legacy_more_like_this_plan_without_action_snapshot_still_resumes(self):
        plan = self.plan()
        self.assertNotIn("action_snapshot", plan)
        self.change(lambda s: s["generation_runs"][-1]["recipe_snapshot"]["prompt_policy"].pop("actions"))
        self.assertEqual(self.run_plan(plan)["status"], "SUCCEEDED")

    def test_change_color_cli_plans_offline_and_rejects_resume_overrides(self):
        arguments = ["refine_runner.py", self.session_id, "--parent", self.parent_id,
                     "--action", "change_color"]
        output = io.StringIO()
        with patch("sys.argv", arguments + ["--plan-only", "--denoise", "0.45", "--count", "2",
                                             "--seeds", "123", "456",
                                             "--target", "bottle/liquid color", "--target-color", "red"]), \
                redirect_stdout(output):
            self.assertEqual(refine.main(), 0)
        summary = json.loads(output.getvalue())
        self.assertEqual(summary["action"], "change_color")
        self.assertEqual(summary["status"], "PLANNED")
        plan = self.load()["generation_runs"][-1]
        self.assertEqual(len(plan["jobs"]), 2)
        self.assertEqual([j["seed"] for j in plan["jobs"]], [123, 456])
        for option in ("--target", "--target-color"):
            with patch("sys.argv", arguments + ["--run-id", plan["run_id"], option, "red"]), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                refine.main()
            self.assertEqual(exc.exception.code, 2)
        with patch("sys.argv", arguments + ["--run-id", plan["run_id"], "--seeds", "123", "456"]), \
                redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            refine.main()
        self.assertEqual(exc.exception.code, 2)
        self.queue.assert_not_called()
        self.upload.assert_not_called()


def payload_digest(payload):
    return generation_job.payload_digest(payload)


class ProvisionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="asset-forge-upload-tests-")
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "source.png"
        self.path.write_bytes(PNG)
        self.sha = hashlib.sha256(PNG).hexdigest()
        self.input_name = "asset-forge/test/run/reference.png"

    def test_actual_multipart_api_contract_and_verified_view(self):
        calls = []

        def respond(request, **kwargs):
            calls.append(request)
            if isinstance(request, str):
                self.assertIn("/view?", request)
                self.assertIn("type=input", request)
                return io.BytesIO(PNG)
            self.assertEqual(request.full_url, comfy.COMFYUI_URL + "/upload/image")
            message = BytesParser(policy=policy.default).parsebytes(
                ("Content-Type: " + request.get_header("Content-type") + "\r\n\r\n").encode() + request.data
            )
            parts = {p.get_param("name", header="content-disposition"): p for p in message.iter_parts()}
            self.assertEqual(parts["image"].get_filename(), "reference.png")
            self.assertEqual(parts["image"].get_payload(decode=True), PNG)
            self.assertEqual(parts["overwrite"].get_payload(decode=True), b"false")
            self.assertEqual(parts["type"].get_payload(decode=True), b"input")
            self.assertEqual(parts["subfolder"].get_payload(decode=True), b"asset-forge/test/run")
            return io.BytesIO(json.dumps({"name": "reference.png", "subfolder": "asset-forge/test/run", "type": "input"}).encode())

        with patch.object(comfy.urllib.request, "urlopen", side_effect=respond):
            result = comfy.provision_image(self.path, input_name=self.input_name, expected_sha256=self.sha)
        self.assertEqual(result["input_name"], self.input_name)
        self.assertEqual(len(calls), 2)

    def test_unsafe_identifier_and_modified_source_rejected_without_http(self):
        with patch.object(comfy.urllib.request, "urlopen") as http:
            for name in ("../x.png", "/absolute.png", "C:/x.png", "x\\y.png", 'x".png', "a//b.png"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    comfy.provision_image(self.path, input_name=name, expected_sha256=self.sha)
            self.path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                comfy.provision_image(self.path, input_name=self.input_name, expected_sha256=self.sha)
            http.assert_not_called()

    def test_renamed_input_rejected(self):
        response = {"name": "reference (1).png", "subfolder": "asset-forge/test/run", "type": "input"}
        with patch.object(comfy.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(response).encode())):
            with self.assertRaisesRegex(ValueError, "changed the planned"):
                comfy.provision_image(self.path, input_name=self.input_name, expected_sha256=self.sha)

    def test_uploaded_bytes_must_match(self):
        response = {"name": "reference.png", "subfolder": "asset-forge/test/run", "type": "input"}
        with patch.object(comfy.urllib.request, "urlopen", side_effect=[
            io.BytesIO(json.dumps(response).encode()), io.BytesIO(b"different bytes")
        ]):
            with self.assertRaisesRegex(ValueError, "Uploaded reference SHA256"):
                comfy.provision_image(self.path, input_name=self.input_name, expected_sha256=self.sha)


if __name__ == "__main__":
    unittest.main()
