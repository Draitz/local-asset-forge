"""Offline integration tests. All image generation and HTTP calls are fake."""

import base64
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import comfy_executor as comfy
import image_prompt_composer as composer
import preview_runner as runner
import production_session as sessions


PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII="
)


def completed_history(node_id, count=1):
    return {
        "status": {"completed": True, "status_str": "success"},
        "outputs": {node_id: {"images": [
            {"filename": f"result_{i}.png", "subfolder": "fake", "type": "output"}
            for i in range(count)
        ]}},
    }


class PreviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="asset-forge-preview-tests-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.patch(sessions, "SESSION_ROOT", self.root)
        self.patch(comfy.urllib.request, "urlopen", side_effect=AssertionError("No live HTTP allowed"))
        session = sessions.create_session(
            session_id="test_preview", user_request="A single brass key",
            asset_type="inventory_icon", theme="fantasy", style="handpainted",
            perspective="front view", background="white", amount=6,
        )
        # The classifier deliberately disagrees with explicit user fields.
        with patch.object(sessions, "classify", return_value={
            "task": "generate_image", "asset_type": "environment",
            "theme": "scifi", "style": "realism", "confidence": 0.9,
        }):
            sessions.build_proposal(session)
        self.session_id = session["id"]
        self.patch(sessions, "classify", side_effect=AssertionError("Must not reclassify"))
        self.compose = self.patch(composer, "compose", return_value={
            "positive_prompt": "icon, single brass key, front view, white background",
            "negative_prompt": "text, duplicate objects",
            "version": "2.3", "fidelity_review": "preserved",
        })
        self.queue = self.patch(comfy, "queue_prompt", side_effect=self.fake_queue)
        self.wait = self.patch(comfy, "wait_for_prompt", side_effect=self.fake_wait)
        self.download = self.patch(comfy, "get_image_bytes", return_value=PNG)
        self.sent = []
        self.node_id = comfy.load_workflow_definition("sdxl_lora")["config"]["node_map"]["output.filename_prefix"][0]

    def patch(self, obj, name, *args, **kwargs):
        patcher = patch.object(obj, name, *args, **kwargs)
        result = patcher.start()
        self.addCleanup(patcher.stop)
        return result

    def load(self):
        return sessions.load_session(self.session_id)

    def change(self, fn):
        session = self.load()
        fn(session)
        sessions.save_session(session)

    def fake_queue(self, payload):
        persisted = self.load()["generation_runs"][-1]
        self.assertEqual(len({job["seed"] for job in persisted["jobs"]}), len(persisted["jobs"]))
        self.assertTrue(all(Path(job["payload_snapshot_path"]).is_file() for job in persisted["jobs"]))
        self.sent.append(copy.deepcopy(payload))
        return {"prompt_id": f"prompt-{len(self.sent)}", "node_errors": {}}

    def fake_wait(self, prompt_id, **kwargs):
        jobs = self.load()["generation_runs"][-1]["jobs"]
        self.assertTrue(any(job["prompt_id"] == prompt_id for job in jobs))
        return completed_history(self.node_id)

    def run_preview(self, **kwargs):
        return runner.run_preview(self.session_id, **kwargs)

    def plan(self):
        return runner.plan_preview(self.session_id)

    def test_recipe_exact_match_and_unknown_recipe(self):
        recipe = runner.resolve_recipe(self.load()["proposal"])
        self.assertEqual(recipe["recipe_id"], "sdxl_game_icon_v1")
        with self.assertRaisesRegex(ValueError, "Unknown generation recipe"):
            self.run_preview(recipe_id="unknown")
        self.queue.assert_not_called()

    def test_unsupported_stacks_are_rejected_before_composition_or_queue(self):
        for selected, stack in [
            ("muapi_diablo_game_icon", ["sdxl_base_1_0", "muapi_diablo_game_icon"]),
            ("muapi_game_icon", ["different_base", "muapi_game_icon"]),
            ("muapi_game_icon", ["sdxl_base_1_0", "muapi_game_icon", "extra_lora"]),
        ]:
            with self.subTest(stack=stack):
                self.change(lambda s: s["proposal"].update(model_route={
                    "selected_model": selected, "stack": stack,
                }))
                with self.assertRaisesRegex(ValueError, "Unsupported"):
                    self.run_preview()
        self.queue.assert_not_called()
        self.compose.assert_not_called()

    def test_structured_briefing_and_proposal_are_preserved(self):
        before = self.load()
        self.plan()
        context = self.compose.call_args.args[0]
        self.assertEqual(context["structured_briefing"], before["briefing"])
        self.assertEqual(context["classification"], before["proposal"]["classification"])
        self.assertEqual(context["classification"]["asset_type"], "inventory_icon")
        self.assertEqual(context["classification"]["theme"], "fantasy")
        self.assertEqual(context["classification"]["style"], "stylized")
        self.assertEqual(context["structured_briefing"]["style"], "handpainted")
        self.assertEqual(context["structured_briefing"]["background"], "white")
        self.assertEqual(context["routing"]["routing_mode"], "runtime")
        self.assertNotIn("match", context["prompt_profile"])
        self.assertEqual(self.load()["proposal"], before["proposal"])

    def test_plan_persists_six_seeds_and_snapshots_without_queue(self):
        run = self.plan()
        self.queue.assert_not_called()
        self.wait.assert_not_called()
        jobs = self.load()["generation_runs"][0]["jobs"]
        self.assertEqual(len(jobs), 6)
        self.assertEqual(len({job["seed"] for job in jobs}), 6)
        node_map = comfy.load_workflow_definition(run["workflow_id"])["config"]["node_map"]
        for job in jobs:
            payload = comfy.read_json(job["payload_snapshot_path"])
            for key, value in (("sampler.seed", job["seed"]), ("image.batch_size", 1)):
                current = payload
                for part in node_map[key]:
                    current = current[part]
                self.assertEqual(current, value)
            self.assertEqual(runner._payload_digest(payload), job["payload_sha256"])

    def test_six_jobs_files_candidates_and_complete_reproducibility(self):
        run = self.run_preview()
        self.assertEqual(run["status"], "SUCCEEDED")
        self.assertEqual(self.queue.call_count, 6)
        self.assertEqual(self.download.call_count, 6)
        session = self.load()
        self.assertEqual(session["phase"], "PREVIEWING")
        self.assertEqual(len(session["candidates"]), 6)
        self.assertEqual(len(list((self.root / self.session_id / "previews" / run["run_id"]).glob("*.png"))), 6)
        required = {
            "run_id", "job_index", "recipe_id", "workflow_id", "prompt_id", "seed",
            "positive_prompt", "negative_prompt", "base_model_id", "adapter_id",
            "checkpoint", "lora_name", "strength_model", "strength_clip", "width",
            "height", "batch_size", "steps", "cfg", "sampler_name", "scheduler",
            "denoise", "payload_snapshot_path", "output_descriptor",
        }
        node_map = comfy.load_workflow_definition(run["workflow_id"])["config"]["node_map"]
        for index, (job, candidate) in enumerate(zip(run["jobs"], session["candidates"]), 1):
            settings = candidate["settings"]
            self.assertTrue(required <= settings.keys())
            self.assertEqual(settings["job_index"], index)
            self.assertEqual(settings["seed"], candidate["seed"])
            self.assertEqual(candidate["seed"], job["seed"])
            self.assertEqual(settings["prompt_id"], f"prompt-{index}")
            self.assertEqual(settings["batch_size"], 1)
            self.assertEqual(settings["strength_clip"], 0.95)
            self.assertEqual(settings["checkpoint"], "sd_xl_base_1.0.safetensors")
            self.assertEqual(settings["lora_name"], "sdxl\\game_icon\\game-icon.safetensors")
            self.assertIsNone(candidate["parent_candidate_id"])
            self.assertEqual(candidate["root_candidate_id"], candidate["id"])
            self.assertEqual(candidate["action"], "initial")
            self.assertIsNone(candidate["decision"])
            self.assertEqual(Path(candidate["path"]).read_bytes(), PNG)
            self.assertEqual(comfy.read_json(settings["payload_snapshot_path"]), self.sent[index - 1])
            for key in node_map:
                parameter = comfy.PARAMETER_MAP[key]
                current = self.sent[index - 1]
                for part in node_map[key]:
                    current = current[part]
                self.assertEqual(current, settings[parameter], parameter)

    def test_preview_count_from_proposal_and_maximum_six(self):
        for count, expected in ((2, 2), (10, 6)):
            self.change(lambda s: s["proposal"]["workflow_suggestion"].update(preview_count=count))
            self.assertEqual(len(self.plan()["jobs"]), expected)
        self.queue.assert_not_called()

    def test_bad_count_and_size_rejected(self):
        self.change(lambda s: s["proposal"]["workflow_suggestion"].update(preview_count=0))
        with self.assertRaisesRegex(ValueError, "preview_count"):
            self.plan()
        self.change(lambda s: s["proposal"]["workflow_suggestion"].update(preview_count=6, generation_size=512))
        with self.assertRaisesRegex(ValueError, "1024"):
            self.plan()
        self.queue.assert_not_called()

    def test_missing_proposal_is_not_rebuilt(self):
        self.change(lambda s: s.update(proposal=None))
        with self.assertRaisesRegex(ValueError, "existing proposal"):
            self.run_preview()
        self.queue.assert_not_called()

    def test_zero_images(self):
        self.wait.side_effect = None
        self.wait.return_value = completed_history(self.node_id, 0)
        run = self.run_preview()
        self.assertEqual(run["status"], "FAILED")
        self.assertIn("got 0", run["jobs"][0]["error"]["message"])
        self.assertEqual(self.load()["candidates"], [])
        self.download.assert_not_called()

    def test_multiple_images(self):
        self.wait.side_effect = None
        self.wait.return_value = completed_history(self.node_id, 2)
        run = self.run_preview()
        self.assertEqual(run["status"], "FAILED")
        self.assertIn("got 2", run["jobs"][0]["error"]["message"])
        self.download.assert_not_called()

    def test_wrong_output_node_or_type_is_rejected(self):
        self.wait.side_effect = None
        self.wait.return_value = completed_history("unexpected-node")
        self.assertIn("Unexpected preview", self.run_preview()["jobs"][0]["error"]["message"])
        self.download.assert_not_called()

    def test_resume_queued_prompt_without_requeue(self):
        run = self.plan()
        self.change(lambda s: s["generation_runs"][0]["jobs"][0].update(
            prompt_id="already-queued", status="QUEUED",
        ))
        result = self.run_preview(run_id=run["run_id"])
        self.assertEqual(self.queue.call_count, 5)
        self.assertEqual(result["jobs"][0]["prompt_id"], "already-queued")
        self.assertEqual(result["status"], "SUCCEEDED")

    def test_repeated_run_is_idempotent_without_explicit_run_id(self):
        original = self.run_preview()
        self.queue.reset_mock()
        self.wait.reset_mock()
        self.download.reset_mock()
        resumed = self.run_preview()
        self.assertEqual(resumed["run_id"], original["run_id"])
        self.assertEqual(len(self.load()["candidates"]), 6)
        self.queue.assert_not_called()
        self.wait.assert_not_called()
        self.download.assert_not_called()
        self.assertEqual(self.compose.call_count, 1)

    def test_candidate_saved_before_job_link_is_recovered(self):
        run = self.run_preview()
        self.change(lambda s: s["generation_runs"][0]["jobs"][0].update(
            candidate_id=None, status="DOWNLOADED",
        ))
        self.queue.reset_mock()
        resumed = self.run_preview(run_id=run["run_id"])
        self.assertEqual(resumed["jobs"][0]["candidate_id"], run["jobs"][0]["candidate_id"])
        self.assertEqual(len(self.load()["candidates"]), 6)
        self.queue.assert_not_called()

    def test_partial_failure_preserves_five_candidates(self):
        self.wait.side_effect = [
            completed_history(self.node_id) for _ in range(5)
        ] + [comfy.ComfyExecutionError("fake execution_error")]
        run = self.run_preview()
        self.assertEqual(run["status"], "PARTIAL_FAILED")
        self.assertEqual(run["success_count"], 5)
        self.assertEqual(len(self.load()["candidates"]), 5)
        self.assertEqual(run["jobs"][5]["error"]["type"], "ComfyExecutionError")
        self.assertEqual(self.load()["phase"], "PREVIEWING")
        self.queue.reset_mock()
        self.run_preview()
        self.queue.assert_not_called()

    def test_timeout_can_resume_same_prompt_id(self):
        self.wait.side_effect = TimeoutError("fake timeout")
        failed = self.run_preview()
        self.assertEqual(failed["status"], "FAILED")
        self.assertTrue(all(job["retryable"] for job in failed["jobs"]))
        self.wait.side_effect = self.fake_wait
        self.queue.reset_mock()
        self.assertEqual(self.run_preview()["status"], "SUCCEEDED")
        self.queue.assert_not_called()

    def test_empty_history_is_recorded(self):
        self.wait.side_effect = None
        self.wait.return_value = None
        run = self.run_preview()
        self.assertIn("empty history", run["jobs"][0]["error"]["message"])
        self.assertEqual(self.load()["candidates"], [])

    def test_missing_prompt_id_is_unknown_and_never_resubmitted(self):
        self.queue.side_effect = None
        self.queue.return_value = {"node_errors": {"node": "error"}}
        run = self.run_preview()
        self.assertEqual(run["jobs"][0]["status"], "SUBMISSION_UNKNOWN")
        self.assertIn("no prompt_id", run["jobs"][0]["error"]["message"])
        self.queue.reset_mock()
        self.run_preview()
        self.queue.assert_not_called()
        self.wait.assert_not_called()

    def test_crash_during_submission_does_not_duplicate_gpu_job(self):
        self.plan()
        self.change(lambda s: s["generation_runs"][0]["jobs"][0].update(status="SUBMITTING"))
        run = self.run_preview()
        self.assertEqual(run["status"], "PARTIAL_FAILED")
        self.assertEqual(self.queue.call_count, 5)
        self.assertEqual(run["jobs"][0]["status"], "SUBMISSION_UNKNOWN")

    def test_http_queue_rejection_is_recorded(self):
        self.queue.side_effect = HTTPError("http://local/prompt", 400, "bad workflow", {}, None)
        run = self.run_preview()
        self.assertEqual(run["jobs"][0]["status"], "FAILED")
        self.assertEqual(run["jobs"][0]["error"]["type"], "HTTPError")
        self.wait.assert_not_called()

    def test_lost_queue_response_requires_reconciliation(self):
        self.queue.side_effect = URLError("connection reset")
        run = self.run_preview()
        self.assertEqual(run["jobs"][0]["status"], "SUBMISSION_UNKNOWN")
        self.assertEqual(self.load()["candidates"], [])

    def test_local_save_failure_resumes_download_without_gpu_work(self):
        with patch.object(Path, "write_bytes", side_effect=OSError("disk full")):
            run = self.run_preview()
        self.assertEqual(run["status"], "FAILED")
        self.assertEqual(run["jobs"][0]["error"]["stage"], "download")
        self.assertEqual(self.load()["candidates"], [])
        self.queue.reset_mock()
        self.wait.reset_mock()
        self.assertEqual(self.run_preview()["status"], "SUCCEEDED")
        self.queue.assert_not_called()
        self.wait.assert_not_called()

    def test_session_save_failure_stops_before_queue(self):
        self.plan()
        with patch.object(sessions, "save_session", side_effect=OSError("manifest unavailable")):
            with self.assertRaises(runner.SessionPersistenceError):
                self.run_preview()
        self.queue.assert_not_called()

    def test_prompt_id_persistence_failure_stops_before_wait(self):
        self.plan()
        original_save = sessions.save_session

        def fail_after_queue(session):
            if any(job["prompt_id"] for job in session["generation_runs"][0]["jobs"]):
                raise OSError("disk full after queue")
            original_save(session)

        with patch.object(sessions, "save_session", side_effect=fail_after_queue):
            with self.assertRaises(runner.SessionPersistenceError):
                self.run_preview()
        self.assertEqual(self.queue.call_count, 1)
        self.wait.assert_not_called()
        self.assertEqual(self.load()["generation_runs"][0]["jobs"][0]["status"], "SUBMITTING")

    def test_human_decisions_preserved_on_success_and_failure(self):
        session = self.load()
        old = sessions.add_candidate(session, image_path="human-reference.png", seed=77)
        old.update(decision="reference", favorite=True, reference_locked=True)
        session["selected_candidate_ids"] = [old["id"]]
        session["reference_candidate_ids"] = [old["id"]]
        session["human_approved"] = True
        session["approved_type_id"] = "existing-type"
        sessions.save_session(session)
        before = copy.deepcopy(session)
        self.run_preview()
        self.plan()
        self.wait.side_effect = TimeoutError("fake")
        self.run_preview()
        after = self.load()
        for key in ("selected_candidate_ids", "reference_candidate_ids", "human_approved", "approved_type_id"):
            self.assertEqual(after[key], before[key])
        self.assertEqual(after["candidates"][0], before["candidates"][0])
        self.assertTrue(all(c["decision"] is None for c in after["candidates"][1:]))

    def test_approved_and_closed_session_phases_are_not_regressed(self):
        for phase in ("TYPE_APPROVED", "BATCH_READY", "CLOSED"):
            self.change(lambda s: s.update(phase=phase))
            with self.assertRaisesRegex(ValueError, "phase"):
                self.run_preview()
            self.assertEqual(self.load()["phase"], phase)
        self.queue.assert_not_called()

    def test_snapshot_tampering_is_not_submitted(self):
        run = self.plan()
        Path(run["jobs"][0]["payload_snapshot_path"]).write_text("{}", encoding="utf-8")
        result = self.run_preview()
        self.assertEqual(result["status"], "PARTIAL_FAILED")
        self.assertEqual(self.queue.call_count, 5)
        self.assertIn("modified", result["jobs"][0]["error"]["message"])

    def test_changed_briefing_requires_new_plan(self):
        self.plan()
        self.change(lambda s: s["briefing"].update(perspective="side view"))
        with self.assertRaisesRegex(ValueError, "changed since planning"):
            self.run_preview()
        self.queue.assert_not_called()

    def test_missing_seed_mapping_fails_plan_before_queue(self):
        definition = comfy.load_workflow_definition("sdxl_lora")
        del definition["config"]["node_map"]["sampler.seed"]
        with patch.object(comfy, "load_workflow_definition", return_value=definition):
            with self.assertRaisesRegex(ValueError, "required parameter: seed"):
                self.run_preview()
        self.queue.assert_not_called()
        self.assertEqual(self.load()["generation_runs"][0]["status"], "FAILED")

    def test_plan_survives_registry_defaults_changing_before_resume(self):
        run = self.plan()
        with patch.object(comfy, "build_workflow_payload", side_effect=AssertionError("Must use snapshot")):
            resumed = self.run_preview(run_id=run["run_id"])
        self.assertEqual(resumed["status"], "SUCCEEDED")

    def test_second_runner_cannot_acquire_same_session(self):
        with runner._session_lock(self.session_id):
            with self.assertRaises((RuntimeError, BlockingIOError)):
                self.plan()
        self.queue.assert_not_called()


class ExecutorTests(unittest.TestCase):
    def test_execution_error_and_interrupt_are_terminal(self):
        for event in ("execution_error", "execution_interrupted"):
            history = {"status": {"completed": False, "messages": [[event, {"reason": "fake"}]]}}
            with self.subTest(event=event), patch.object(comfy, "get_prompt_history", return_value=history):
                with self.assertRaisesRegex(comfy.ComfyExecutionError, event):
                    comfy.wait_for_prompt("fake")

    def test_status_error_without_messages_is_terminal(self):
        with patch.object(comfy, "get_prompt_history", return_value={"status": {"status_str": "error"}}):
            with self.assertRaises(comfy.ComfyExecutionError):
                comfy.wait_for_prompt("fake")

    def test_empty_history_times_out(self):
        with patch.object(comfy, "get_prompt_history", return_value=None), \
                patch.object(comfy.time, "monotonic", side_effect=[0, 2]):
            with self.assertRaisesRegex(TimeoutError, "fake"):
                comfy.wait_for_prompt("fake", timeout=1)

    def test_http_history_error_propagates(self):
        with patch.object(comfy.urllib.request, "urlopen", side_effect=HTTPError("local", 503, "offline", {}, None)):
            with self.assertRaises(HTTPError):
                comfy.wait_for_prompt("fake")

    def test_download_uses_local_descriptor_url(self):
        with patch.object(comfy.urllib.request, "urlopen", return_value=io.BytesIO(PNG)) as request:
            data = comfy.get_image_bytes({
                "filename": "a b.png", "subfolder": "raw", "type": "output",
                "view_url": "https://must-not-be-used.example/file",
            })
        self.assertEqual(data, PNG)
        self.assertTrue(request.call_args.args[0].startswith(comfy.COMFYUI_URL + "/view?"))
        self.assertIn("filename=a+b.png", request.call_args.args[0])

    def test_empty_download_fails(self):
        with patch.object(comfy.urllib.request, "urlopen", return_value=io.BytesIO(b"")):
            with self.assertRaisesRegex(RuntimeError, "empty image"):
                comfy.get_image_bytes({"filename": "empty.png"})


class ComposerTests(unittest.TestCase):
    def context(self):
        return {
            "user_request": "A brass key at night",
            "classification": {"asset_type": "inventory_icon"},
            "structured_briefing": {"perspective": "front view", "background": "white"},
            "prompt_profile": {"id": "inventory_icon_v1"},
            "model_route": {"selected_model": "muapi_game_icon"},
            "prompt_policy": {
                "style": "short_direct", "trigger_words": ["icon"],
                "max_positive_words": 60, "max_negative_words": 40,
            },
            "preview_stage": "raw_preview",
        }

    def test_composer_keeps_fidelity_and_applies_policy_in_both_llm_calls(self):
        responses = [
            {"positive_prompt": "brass key", "negative_prompt": "moon, text", "reason": "fake"},
            {"positive_prompt": "brass key, brass key, front view, white background",
             "negative_prompt": "moon, text", "changes": "kept explicit properties"},
        ]
        requests = []

        def respond(request, **kwargs):
            requests.append(json.loads(request.data))
            return io.BytesIO(json.dumps({"message": {"content": json.dumps(responses.pop(0))}}).encode())

        with patch.object(composer.urllib.request, "urlopen", side_effect=respond):
            result = composer.compose(self.context())
        self.assertEqual(len(requests), 2)
        for request in requests:
            system = request["messages"][0]["content"]
            self.assertIn("short_direct", system)
            self.assertIn("front view", system)
            self.assertIn("muapi_game_icon", system)
            self.assertIn("exactly one primary", request["messages"][1]["content"])
        self.assertEqual(result["positive_prompt"], "icon, brass key, front view, white background")
        self.assertEqual(result["negative_prompt"], "text")
        self.assertIn("moon/star", result["fidelity_review"])

    def test_overlong_prompt_fails_without_silent_truncation(self):
        with self.assertRaisesRegex(ValueError, "exceeds"):
            composer.apply_prompt_policy(self.context(), " ".join(["detail"] * 80), "text")

    def test_observed_live_set_count_is_rejected_before_generation(self):
        prompt = (
            "Fantasy potion bottles, stylized, 3/4 perspective, centered, "
            "clean background, inventory icon, 6 items"
        )
        with self.assertRaisesRegex(ValueError, "multi-asset count"):
            composer.apply_prompt_policy(self.context(), prompt, "multiple objects")
        self.assertEqual(composer.apply_prompt_policy({}, prompt, ""), (prompt, ""))

    def test_legacy_context_without_policy_is_unchanged(self):
        self.assertEqual(composer.build_production_instructions({}), "")
        self.assertEqual(composer.apply_prompt_policy({}, "a, a", "x, x"), ("a, a", "x, x"))


if __name__ == "__main__":
    unittest.main()
