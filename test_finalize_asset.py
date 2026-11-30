"""Offline finalization integration: real PNG/QC, fake ComfyUI and semantic provider."""
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw
import asset_validation as validation
import comfy_executor as comfy
import finalize_asset as finalizer
import finalization_semantic_qc as semantic_qc
import image_qc
import image_visual_qc
import production_session as sessions
import quality_gate
import semantic_validation
from generation_job import payload_digest, SessionPersistenceError
from test_preview_pipeline import completed_history


class FakeSemantic:
    provider_id = "offline_finalization_fixture"
    model_id = "no_model_executed"

    def __init__(self):
        self.calls = []
        self.state = "PASS"
        self.failure = None
        self.confidence = .98

    def validate_semantic_locks(self, reference, candidate, locks, variables, context):
        self.calls.append((reference, candidate, copy.deepcopy(locks + variables), copy.deepcopy(context)))
        if self.failure:
            raise self.failure
        return {"requirements": [{"requirement_id": r["id"],
                  "observed": (not r["expected"] if self.state == "FAIL" else r["expected"])
                              if r["validator"] == "semantic_presence_lock" else "Visible structural match",
                  "status": self.state, "confidence": self.confidence, "evidence": "Synthetic fixture evidence"}
                 for r in locks + variables + context.get("preference_requirements", [])]}


class FinalizationTests(unittest.TestCase):
    def patch(self, obj, name, **kw):
        p = patch.object(obj, name, **kw)
        result = p.start()
        self.addCleanup(p.stop)
        return result

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="af-finalization-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.patch(sessions, "SESSION_ROOT", new=self.root / "sessions")
        self.patch(sessions, "TYPE_ROOT", new=self.root / "types")
        self.patch(comfy.urllib.request, "urlopen", side_effect=AssertionError("Live HTTP forbidden"))
        self.patch(quality_gate, "reward_rank", side_effect=AssertionError("No single-candidate ranking"))
        self.patch(quality_gate, "evaluate_candidates", side_effect=AssertionError("No duplicate QC stack"))
        self.patch(quality_gate.subprocess, "run", side_effect=AssertionError("No model subprocess"))
        self.session_id = "test_finalization"
        session = sessions.create_session(session_id=self.session_id, user_request="One blue shield icon",
                                           asset_type="inventory_icon")
        self.source = self.root / "source.png"
        raw = Image.new("RGB", (512, 512), "white")
        ImageDraw.Draw(raw).ellipse((80, 60, 432, 452), fill="blue")
        raw.save(self.source)
        self.type = {"id": "generic_shield", "display_name": "Generic shield fixture", "human_approved": True,
                     "human_approval": {"approved": True}, "classification": {"asset_type": "inventory_icon"},
                     "control": {"lock": {"outline": "same outline"}, "variable": [], "preference": {}}}
        self.type["snapshot_sha256"] = payload_digest(self.type)
        sessions.atomic_write_json(sessions.TYPE_ROOT / (self.type["id"] + ".json"), self.type)
        rules = validation.resolve_rules(None)
        rules["lock_bindings"] = {"outline": "silhouette"}
        self.report = {"schema_version": validation.VERSION, "status": "PASS",
                       "checks": [validation.result("fixture_validation", "PASS")],
                       "requirements": validation.requirements(self.type, rules),
                       "input_hashes": {"image": image_qc.file_sha256(self.source)},
                       "paths": {"image": str(self.source)}, "automatic_human_approval": False}
        self.report_path = self.root / "validation.json"
        sessions.atomic_write_json(self.report_path, self.report)
        candidate = sessions.add_candidate(session, image_path=self.source,
                                           settings={"run_id": "source_run", "job_index": 1})
        self.candidate_id = candidate["id"]
        candidate["decision"] = "favorite"
        session["phase"] = "TYPE_APPROVED"
        session["approved_type_id"] = self.type["id"]
        session["generation_runs"] = [{"run_id": "source_run", "status": "SUCCEEDED", "jobs": [
            {"job_index": 1, "candidate_id": self.candidate_id, "status": "SUCCEEDED",
             "validation": {"status": "PASS", "report_path": str(self.report_path),
                            "report_sha256": payload_digest(self.report)}}]}]
        sessions.save_session(session)
        self.before = copy.deepcopy(session)
        self.report_bytes = self.report_path.read_bytes()
        self.raw_bytes = self.source.read_bytes()
        self.output = self.png()
        self.provider = FakeSemantic()
        self.upload = self.patch(comfy, "provision_image", return_value={"type": "input", "filename": "fixture.png"})
        self.queue = self.patch(comfy, "queue_prompt", side_effect=self.fake_queue)
        self.wait = self.patch(comfy, "wait_for_prompt", side_effect=self.fake_wait)
        self.download = self.patch(comfy, "get_image_bytes", side_effect=lambda _: self.output)
        self.technical = self.patch(image_qc, "technical_qc", wraps=image_qc.technical_qc)

    @staticmethod
    def png(mode="RGBA", size=(512,512)):
        image = Image.new(mode, size, (0,0,0,0) if mode == "RGBA" else "white")
        ImageDraw.Draw(image).ellipse((80,60,min(432,size[0]-20),min(452,size[1]-20)), fill="blue")
        data = io.BytesIO(); image.save(data, format="PNG")
        return data.getvalue()

    def load(self):
        return sessions.load_session(self.session_id)

    def plan(self):
        return finalizer.plan_finalization(self.session_id, self.candidate_id)

    def execute(self, run=None):
        run = run or self.plan()
        return finalizer.run_finalization(self.session_id, run["run_id"], allow_processing=True,
                                         semantic_provider=self.provider)

    def fake_queue(self, payload):
        run = self.load()["finalization_runs"][-1]
        self.assertEqual(run["jobs"][0]["status"], "SUBMITTING")
        self.assertEqual(payload_digest(payload), run["plan"]["payload_sha256"])
        return {"prompt_id": "mock-bg-prompt", "node_errors": {}}

    def fake_wait(self, prompt_id, **kw):
        run = self.load()["finalization_runs"][-1]
        self.assertEqual(run["jobs"][0]["prompt_id"], prompt_id)
        history = completed_history(run["output_node_id"])
        # The real workflow also has preview outputs. They must not become Final.
        history["outputs"]["preview-only"] = {"images": [{"filename": "preview.png", "type": "temp"}]}
        return history

    def change_validation(self, state):
        self.report["status"] = state
        self.report["checks"][0]["status"] = state
        sessions.atomic_write_json(self.report_path, self.report)
        session = self.load()
        session["generation_runs"][0]["jobs"][0]["validation"].update(
            status=state, report_sha256=payload_digest(self.report))
        sessions.save_session(session)

    def test_pass_allows_offline_idempotent_plan_without_models(self):
        first = self.plan(); second = self.plan()
        self.assertEqual(first["run_id"], second["run_id"])
        self.assertEqual(first["finalization"]["status"], "PLANNED")
        self.assertEqual(len(self.load()["finalization_runs"]), 1)
        self.queue.assert_not_called(); self.upload.assert_not_called()
        self.assertEqual(self.provider.calls, [])

    def test_review_validation_rejected(self):
        self.change_validation("REVIEW")
        with self.assertRaisesRegex(ValueError, "PASS"): self.plan()
        self.queue.assert_not_called()

    def test_fail_validation_rejected(self):
        self.change_validation("FAIL")
        with self.assertRaisesRegex(ValueError, "PASS"): self.plan()
        self.queue.assert_not_called()

    def test_missing_validation_rejected(self):
        session = self.load(); session["generation_runs"] = []; sessions.save_session(session)
        with self.assertRaisesRegex(ValueError, "binding"): self.plan()

    def test_stale_source_hash_rejected(self):
        self.source.write_bytes(self.png())
        with self.assertRaisesRegex(ValueError, "current source"): self.plan()

    def test_tampered_report_rejected(self):
        self.report["unexpected"] = "mutation"; sessions.atomic_write_json(self.report_path, self.report)
        with self.assertRaisesRegex(ValueError, "integrity"): self.plan()

    def test_fail_checks_cannot_hide_under_pass_status(self):
        self.report["checks"][0]["status"] = "FAIL"
        sessions.atomic_write_json(self.report_path, self.report)
        session = self.load()
        session["generation_runs"][0]["jobs"][0]["validation"]["report_sha256"] = payload_digest(self.report)
        sessions.save_session(session)
        with self.assertRaisesRegex(ValueError, "integrity"): self.plan()

    def test_type_snapshot_or_approval_change_rejected(self):
        self.type["human_approved"] = False
        sessions.atomic_write_json(sessions.TYPE_ROOT / (self.type["id"] + ".json"), self.type)
        with self.assertRaisesRegex(ValueError, "snapshot"): self.plan()

    def test_processing_requires_explicit_opt_in(self):
        run = self.plan()
        with self.assertRaisesRegex(ValueError, "allow_processing"):
            finalizer.run_finalization(self.session_id, run["run_id"])
        self.upload.assert_not_called(); self.queue.assert_not_called()

    def test_output_durable_raw_separate_and_expected_alpha(self):
        run = self.execute()
        for record in (run["background_output"], run["final_image"]):
            self.assertEqual(Path(record["path"]).read_bytes(), self.output)
            self.assertEqual(image_qc.file_sha256(record["path"]), record["sha256"])
            self.assertNotEqual(Path(record["path"]), self.source)
        self.assertNotEqual(run["background_output"]["path"], run["final_image"]["path"])
        self.assertEqual(self.source.read_bytes(), self.raw_bytes)
        self.assertTrue(run["technical_qc"]["metadata"]["has_alpha"])
        self.assertGreater(run["alpha_stats"]["transparent_fraction"], .3)
        self.assertEqual(run["background_output"]["prompt_id"], "mock-bg-prompt")
        self.assertTrue(Path(run["plan"]["payload_snapshot_path"]).is_file())

    def test_technical_and_semantic_pass_ready_never_approved(self):
        run = self.execute()
        self.assertEqual(run["technical_qc"]["status"], "PASS")
        self.assertEqual(run["semantic_qc"]["status"], "PASS")
        self.assertEqual(run["finalization"]["status"], "READY_FOR_HUMAN_REVIEW")
        self.assertFalse(run["human_approved"])
        self.assertEqual(run["jobs"][0]["status"], "SUCCEEDED")

    def test_technical_fail_blocks_semantic_and_is_durable(self):
        self.output = self.png(size=(256,256))
        run = self.execute()
        self.assertEqual(run["finalization"]["status"], "FAILED")
        self.assertEqual(run["technical_qc"]["status"], "FAIL")
        self.assertIsNone(run["semantic_qc"]); self.assertEqual(self.provider.calls, [])
        self.assertEqual(run["jobs"][0]["status"], "SUCCEEDED")

    def test_missing_alpha_fails(self):
        self.output = self.png(mode="RGB")
        run = self.execute()
        self.assertEqual(run["technical_qc"]["status"], "FAIL")
        self.assertEqual(run["finalization"]["status"], "FAILED")

    def test_fully_transparent_output_fails(self):
        data = io.BytesIO(); Image.new("RGBA", (512,512)).save(data, format="PNG"); self.output = data.getvalue()
        run = self.execute()
        self.assertEqual(run["technical_qc"]["status"], "FAIL")
        self.assertEqual(run["finalization"]["status"], "FAILED")

    def test_semantic_fail_aggregates_without_changing_execution(self):
        self.provider.state = "FAIL"
        run = self.execute()
        self.assertEqual(run["semantic_qc"]["status"], "FAIL")
        self.assertEqual(run["finalization"]["status"], "FAILED")
        self.assertEqual(run["jobs"][0]["status"], "SUCCEEDED")

    def test_semantic_review_aggregates(self):
        self.provider.state = "REVIEW"
        run = self.execute()
        self.assertEqual(run["semantic_qc"]["status"], "REVIEW")
        self.assertEqual(run["finalization"]["status"], "REVIEW")

    def test_low_confidence_never_passes(self):
        self.provider.confidence = .5
        self.assertEqual(self.execute()["finalization"]["status"], "REVIEW")

    def test_resume_reuses_background_and_qc_without_duplicate_assets(self):
        run = self.execute(); run2 = self.execute(run)
        self.assertEqual(run2["finalization"]["status"], "READY_FOR_HUMAN_REVIEW")
        self.assertEqual(self.queue.call_count, 1); self.assertEqual(self.upload.call_count, 1)
        self.assertEqual(self.download.call_count, 1); self.assertEqual(self.technical.call_count, 1)
        self.assertEqual(len(self.provider.calls), 1)
        self.assertEqual(len(self.load()["finalization_runs"]), 1)
        self.assertEqual(len(self.load()["candidates"]), 1)

    def test_changed_final_hash_invalidates_qc_without_background_repeat(self):
        run = self.execute()
        path = Path(run["final_image"]["path"])
        with Image.open(path) as image: updated = image.copy()
        updated.putpixel((256,256), (30,10,200,255)); updated.save(path)
        resumed = self.execute(run)
        self.assertEqual(self.technical.call_count, 2); self.assertEqual(len(self.provider.calls), 2)
        self.assertEqual(self.queue.call_count, 1)
        self.assertEqual(len(resumed["qc_history"]), 1)
        self.assertNotEqual(run["final_image"]["sha256"], resumed["final_image"]["sha256"])
        self.assertEqual(resumed["qc_history"][0]["technical_qc"]["metadata"]["sha256"], run["final_image"]["sha256"])

    def test_changed_final_can_fail_revalidation(self):
        run = self.execute(); Path(run["final_image"]["path"]).write_bytes(self.png(mode="RGB"))
        resumed = self.execute(run)
        self.assertEqual(resumed["finalization"]["status"], "FAILED")
        self.assertIsNone(resumed["semantic_qc"])

    def test_background_error_persisted_and_terminal_failure_not_requeued(self):
        self.wait.side_effect = comfy.ComfyExecutionError("fixture background error")
        run = self.execute(); resumed = self.execute(run)
        self.assertEqual(resumed["finalization"]["status"], "FAILED")
        self.assertIn("fixture background error", resumed["errors"][0]["message"])
        self.assertEqual(self.queue.call_count, 1); self.assertEqual(self.wait.call_count, 1)

    def test_wait_timeout_resumes_existing_prompt(self):
        self.wait.side_effect = TimeoutError("fixture timeout")
        failed = self.execute()
        self.assertEqual(failed["jobs"][0]["prompt_id"], "mock-bg-prompt")
        self.wait.side_effect = self.fake_wait
        run = self.execute(failed)
        self.assertEqual(run["finalization"]["status"], "READY_FOR_HUMAN_REVIEW")
        self.assertEqual(self.queue.call_count, 1); self.assertEqual(self.upload.call_count, 1)

    def test_unknown_submission_does_not_repeat_post(self):
        self.queue.side_effect = TimeoutError("Lost POST response")
        failed = self.execute(); resumed = self.execute(failed)
        self.assertEqual(resumed["jobs"][0]["status"], "SUBMISSION_UNKNOWN")
        self.assertEqual(self.queue.call_count, 1); self.assertEqual(self.upload.call_count, 1)

    def test_download_error_resumes_without_wait_or_queue(self):
        self.download.side_effect = OSError("fixture download failure")
        failed = self.execute()
        self.download.side_effect = lambda _: self.output
        run = self.execute(failed)
        self.assertEqual(run["finalization"]["status"], "READY_FOR_HUMAN_REVIEW")
        self.assertEqual(self.queue.call_count, 1); self.assertEqual(self.wait.call_count, 1)

    def test_provider_error_review_and_retry_without_background_or_technical_repeat(self):
        self.provider.failure = TimeoutError("offline fixture outage")
        failed = self.execute()
        self.assertEqual(failed["finalization"]["status"], "REVIEW")
        self.assertTrue(failed["semantic_qc"]["error"])
        self.assertTrue(any(e["stage"] == "semantic_qc" for e in failed["errors"]))
        self.provider.failure = None
        resumed = self.execute(failed)
        self.assertEqual(resumed["finalization"]["status"], "READY_FOR_HUMAN_REVIEW")
        self.assertEqual(len(resumed["semantic_attempts"]), 1)
        self.assertEqual(self.technical.call_count, 1); self.assertEqual(self.queue.call_count, 1)

    def test_candidates_validation_and_human_decisions_unchanged(self):
        self.execute()
        after = self.load()
        for field in ("candidates", "generation_runs", "approved_type_id", "phase",
                      "selected_candidate_ids", "reference_candidate_ids"):
            self.assertEqual(after[field], self.before[field])
        self.assertEqual(self.report_path.read_bytes(), self.report_bytes)

    def test_pack_level_ranking_not_called(self):
        self.execute()
        quality_gate.reward_rank.assert_not_called(); quality_gate.evaluate_candidates.assert_not_called()
        quality_gate.subprocess.run.assert_not_called()

    def test_plan_or_payload_tampering_fails_before_queue(self):
        run = self.plan(); path = Path(run["plan"]["payload_snapshot_path"])
        payload = comfy.read_json(path); payload["invented"] = {}; sessions.atomic_write_json(path, payload)
        result = self.execute(run)
        self.assertEqual(result["finalization"]["status"], "FAILED")
        self.queue.assert_not_called(); self.upload.assert_not_called()

    def test_gate_rechecked_on_resume(self):
        run = self.plan(); self.change_validation("REVIEW")
        result = self.execute(run)
        self.assertEqual(result["finalization"]["status"], "FAILED")
        self.queue.assert_not_called()

    def test_background_artifact_tampering_fails(self):
        run = self.execute(); Path(run["background_output"]["path"]).write_bytes(self.png(mode="RGB"))
        result = self.execute(run)
        self.assertEqual(result["finalization"]["status"], "FAILED")
        self.assertEqual(self.technical.call_count, 1)

    def test_snapshot_semantic_scope_excludes_sales_and_base64(self):
        run = self.execute()
        rows = run["semantic_qc"]["requirements"]
        self.assertTrue({"finalization:subject", "finalization:object_count", "finalization:main_parts",
                         "finalization:major_artifact"} <= {row["id"] for row in rows})
        self.assertEqual(self.provider.calls[0][0], str(self.source))
        self.assertEqual(self.provider.calls[0][1], run["final_image"]["path"])
        encoded = json.dumps(self.load())
        self.assertNotIn("iVBOR", encoded); self.assertNotIn('"images"', encoded)
        self.assertNotIn("production_scores", encoded); self.assertNotIn("commercial_readiness", encoded)

    def test_persistence_failure_stops_before_post(self):
        run = self.plan()
        with patch.object(sessions, "save_session", side_effect=OSError("disk unavailable")):
            with self.assertRaises(SessionPersistenceError): self.execute(run)
        self.queue.assert_not_called()

    def test_additional_review_binding_cannot_be_bypassed(self):
        session = self.load()
        second = copy.deepcopy(session["generation_runs"][0]); second["run_id"] = "series_run"
        second["jobs"][0]["validation"]["status"] = "REVIEW"
        session["generation_runs"].append(second); sessions.save_session(session)
        with self.assertRaisesRegex(ValueError, "every candidate binding"): self.plan()

    def test_real_semantic_transport_uses_existing_contract_without_live_call(self):
        def fake_caller(messages, *, model):
            self.assertIn("not artistic quality", messages[0]["content"])
            self.assertEqual(len(messages[1]["images"]), 2)
            prompt = json.loads(messages[1]["content"])
            return {"requirements": [{"requirement_id": r["requirement_id"],
                                       "observed": r["expected"], "expected": "ignored legacy attack",
                                       "status": "PASS", "confidence": .99, "evidence": "Fixture evidence"}
                                      for r in prompt["requirements"]]}
        self.provider = semantic_validation.LocalQwenSemanticProvider(json_caller=fake_caller)
        run = self.execute()
        self.assertEqual(run["finalization"]["status"], "READY_FOR_HUMAN_REVIEW")
        self.assertFalse(any(r["expected"] == "ignored legacy attack" for r in run["semantic_qc"]["requirements"]))

    def test_technical_warn_maps_to_review(self):
        original = self.technical._mock_wraps
        def warning(*args):
            report = original(*args); report["status"] = "WARN"
            return report
        self.technical.side_effect = warning
        run = self.execute()
        self.assertEqual(run["semantic_qc"]["status"], "PASS")
        self.assertEqual(run["technical_qc"]["status"], "WARN")
        self.assertEqual(run["finalization"]["status"], "REVIEW")

    def test_job_identity_tampering_stops_before_processing(self):
        run = self.plan(); session = self.load()
        session["finalization_runs"][0]["jobs"][0]["job_index"] = 2
        sessions.save_session(session)
        self.assertEqual(self.execute(run)["finalization"]["status"], "FAILED")
        self.queue.assert_not_called(); self.upload.assert_not_called()

    def test_lineage_change_stops_before_processing(self):
        run = self.plan(); session = self.load()
        session["candidates"][0]["root_candidate_id"] = "unexpected-root"
        sessions.save_session(session)
        self.assertEqual(self.execute(run)["finalization"]["status"], "FAILED")
        self.queue.assert_not_called()

    def test_file_change_during_semantic_evaluation_invalidates_evidence(self):
        original = self.provider.validate_semantic_locks
        def mutate(reference, candidate, locks, variables, context):
            report = original(reference, candidate, locks, variables, context)
            Path(candidate).write_bytes(self.png(mode="RGB"))
            return report
        self.provider.validate_semantic_locks = mutate
        run = self.execute()
        self.assertEqual(run["finalization"]["status"], "FAILED")
        self.assertIsNone(run["qc_cache_key"])
        self.assertIn("input changed", run["errors"][-1]["message"])

    def test_missing_background_download_recovers_without_generation(self):
        run = self.execute()
        Path(run["background_output"]["path"]).unlink()  # Only this test's temporary artifact.
        result = self.execute(run)
        self.assertEqual(result["finalization"]["status"], "READY_FOR_HUMAN_REVIEW")
        self.assertEqual(self.queue.call_count, 1); self.assertEqual(self.wait.call_count, 1)
        self.assertEqual(self.download.call_count, 2); self.assertEqual(self.technical.call_count, 1)


if __name__ == "__main__":
    unittest.main()
