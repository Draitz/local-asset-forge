"""Recorded real evidence, isolated session copies; all inference paths forbidden."""
import copy
import json
import shutil
import subprocess
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

import asset_validation as validation
import comfy_executor as comfy
import finalize_asset
import image_visual_qc as vision
import precision_edit as precision
import production_session as sessions
import semantic_validation as semantic
import validation_replay as replay
import forge_paths

ROOT = Path(__file__).parent
SID = "e2e_fantasy_potions_20260922_105427_d044e8fb"
CID = SID + "_c041"
REAL_SESSION = Path(forge_paths.PROJECT_ROOT / "sessions") / SID / "session.json"
LIVE = REAL_SESSION.parent / "validations" / "semantic_live_20260923_103433_301730"
BASELINE = ROOT / "_task_evidence" / "validation_replay_20260923" / "before" / "session.json"
EVIDENCE_SHA256 = "771f165595947b6a1445bbe1ea02e44c1efc64401e641174c4b907acb1b0026f"


class ReplayPersistenceTests(unittest.TestCase):
    def setUp(self):
        if not BASELINE.exists() or not (LIVE / "c041_ollama_response.json").exists():
            self.skipTest("Recorded local c041 evidence unavailable")
        temp = tempfile.TemporaryDirectory(prefix="af-replay-tests-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.live = self.root / "live"; self.live.mkdir()
        for suffix in ("ollama_response", "request_without_images", "runtime", "after"):
            shutil.copyfile(LIVE / f"c041_{suffix}.json", self.live / f"c041_{suffix}.json")
        self.patch(sessions, "SESSION_ROOT", new=self.root / "sessions")
        session = json.loads(BASELINE.read_text(encoding="utf-8-sig"))
        session["id"] = SID
        self.old = self.root / "old_review.json"
        for run in session["generation_runs"]:
            for job in run.get("jobs", []):
                if job.get("candidate_id") == CID:
                    shutil.copyfile(job["validation"]["report_path"], self.old)
                    job["validation"]["report_path"] = str(self.old)
        sessions.atomic_write_json(sessions.session_path(SID), session)
        self.before = copy.deepcopy(session)
        self.old_bytes = self.old.read_bytes()
        self.real_session_bytes = REAL_SESSION.read_bytes()
        self.source_sha = precision.sha256(sessions.get_candidate(session, CID)["path"])
        self.expected_sha = EVIDENCE_SHA256
        self.guards = [self.patch(obj, name, side_effect=AssertionError("Inference/transport is forbidden"))
            for obj, name in ((semantic.LocalQwenSemanticProvider, "validate_semantic_locks"),
                              (semantic, "evaluate"), (vision, "call_vision_json"), (vision, "encode_qc_image"),
                              (urllib.request, "urlopen"), (subprocess, "run"), (comfy, "queue_prompt"),
                              (comfy, "provision_image"))]

    def patch(self, obj, name, **kw):
        p = patch.object(obj, name, **kw); value = p.start(); self.addCleanup(p.stop)
        return value

    def execute(self, publish=True):
        return replay.replay_validation(SID, CID, live_directory=self.live,
                                        expected_response_sha256=self.expected_sha, publish=publish)

    def load(self):
        return sessions.load_session(SID)

    def report(self, result):
        return comfy.read_json(result["pointer"]["report_path"])

    def assert_no_changes(self):
        self.assertEqual(self.load(), self.before)
        self.assertEqual(self.old.read_bytes(), self.old_bytes)
        self.assertEqual(REAL_SESSION.read_bytes(), self.real_session_bytes)
        self.assertFalse((sessions.session_path(SID).parent / "validations" / "replays").exists())

    def change_response(self, edit):
        path = self.live / "c041_ollama_response.json"
        envelope = comfy.read_json(path)
        message = envelope["message"]
        key = "content" if message.get("content") else "thinking"
        raw = json.loads(message[key]); edit(raw)
        message[key] = json.dumps(raw)
        sessions.atomic_write_json(path, envelope)
        self.expected_sha = precision.sha256(path)  # Deliberately corrupted TEST evidence.

    def test_new_report_references_unchanged_review_and_real_evidence(self):
        result = self.execute(); report = self.report(result)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(self.old.read_bytes(), self.old_bytes)
        self.assertNotEqual(Path(result["pointer"]["report_path"]), self.old)
        provenance = report["replay_provenance"]
        self.assertEqual(provenance["previous_validation_reports"][0]["report_path"], str(self.old))
        self.assertEqual(provenance["previous_validation_reports"][0]["report_file_sha256"], precision.sha256(self.old))
        self.assertEqual(provenance["historical_qwen_evidence"]["sha256"], EVIDENCE_SHA256)
        self.assertEqual(provenance["original_model_id"], "qwen3-vl-local:8b")
        self.assertEqual(provenance["reproducible_pass_runs"], 2)
        self.assertEqual(provenance["model_inference_calls"], 0)
        self.assertEqual(report["candidate_image_sha256"], self.source_sha)
        self.assertTrue(report["replayed_from_existing_evidence"])
        self.assertEqual(report["semantic_contract_version"], 2)
        self.assertTrue(all(r["validation_status"] == "PASS" for r in report["semantic_validation"]["requirements"]))
        self.assertEqual(next(c["status"] for c in report["checks"] if c["check"] == "boundary_seam"), "PASS")

    def test_current_pointer_is_pass_and_dry_finalization_accepts(self):
        result = self.execute(); session = self.load()
        candidate = sessions.get_candidate(session, CID)
        self.assertEqual(candidate["current_validation"], result["pointer"])
        self.assertEqual(candidate["validation_history"][0]["status"], "REVIEW")
        _, _, bindings, _, _, _ = finalize_asset._validated_source(session, CID)
        self.assertEqual(bindings[0]["status"], "PASS")
        self.assertEqual(bindings[0]["report_path"], result["pointer"]["report_path"])
        self.assertNotIn("finalization_runs", session)
        for guard in self.guards: guard.assert_not_called()

    def test_generation_series_c040_and_human_decisions_unchanged(self):
        self.execute(); after = self.load(); before = copy.deepcopy(self.before)
        changed = sessions.get_candidate(after, CID)
        self.assertFalse(changed.get("human_approved", False))
        changed.pop("current_validation"); changed.pop("validation_history")
        after["updated_at"] = before["updated_at"]
        self.assertEqual(after, before)
        self.assertEqual(REAL_SESSION.read_bytes(), self.real_session_bytes)
        self.assertEqual(precision.sha256(sessions.get_candidate(after, CID)["path"]), self.source_sha)

    def test_dry_replay_does_not_publish(self):
        result = self.execute(publish=False)
        self.assertEqual(result["status"], "PASS"); self.assertFalse(result["published"])
        self.assert_no_changes()

    def test_repeat_is_idempotent_and_preserves_first_published_bytes(self):
        first = self.execute(); before = self.load()
        saved = Path(first["pointer"]["report_path"]).read_bytes()
        second = self.execute()
        self.assertTrue(second["already_current"])
        self.assertEqual(second["pointer"], first["pointer"])
        self.assertEqual(self.load(), before)
        self.assertEqual(Path(second["pointer"]["report_path"]).read_bytes(), saved)

    def test_evidence_hash_mismatch_rejected(self):
        self.expected_sha = "0" * 64
        with self.assertRaisesRegex(ValueError, "response hash"): self.execute()
        self.assert_no_changes()

    def test_wrong_candidate_evidence_rejected(self):
        path = self.live / "c041_runtime.json"; data = comfy.read_json(path)
        data["candidate_id"] = SID + "_c040"; sessions.atomic_write_json(path, data)
        with self.assertRaisesRegex(ValueError, "candidate/model"): self.execute()
        self.assert_no_changes()

    def test_wrong_model_evidence_rejected(self):
        path = self.live / "c041_runtime.json"; data = comfy.read_json(path)
        data["actual_model"] = "another-model"; sessions.atomic_write_json(path, data)
        with self.assertRaisesRegex(ValueError, "candidate/model"): self.execute()
        self.assert_no_changes()

    def test_mismatched_historical_image_hash_rejected(self):
        path = self.live / "c041_after.json"; data = comfy.read_json(path)
        data["input_hashes"]["image"] = "0" * 64; sessions.atomic_write_json(path, data)
        with self.assertRaisesRegex(ValueError, "current image"): self.execute()
        self.assert_no_changes()

    def test_invented_live_request_definition_rejected(self):
        path = self.live / "c041_request_without_images.json"; data = comfy.read_json(path)
        message = next(m for m in data["messages"] if m["role"] == "user")
        request = json.loads(message["content"]); request["requirements"][0]["expected"] = "arbitrary replacement"
        message["content"] = json.dumps(request); sessions.atomic_write_json(path, data)
        with self.assertRaisesRegex(ValueError, "definition changed"): self.execute()
        self.assert_no_changes()

    def test_low_confidence_cannot_be_published(self):
        self.change_response(lambda raw: raw["requirements"][0].update(confidence=.1))
        with self.assertRaisesRegex(ValueError, "not reproducibly PASS"): self.execute()
        self.assert_no_changes()

    def test_missing_requirement_cannot_be_published(self):
        self.change_response(lambda raw: raw["requirements"].pop())
        with self.assertRaisesRegex(ValueError, "not reproducibly PASS"): self.execute()
        self.assert_no_changes()

    def test_current_review_never_falls_back_to_legacy_report(self):
        self.execute(); session = self.load()
        sessions.get_candidate(session, CID)["current_validation"]["status"] = "REVIEW"
        with self.assertRaisesRegex(ValueError, "PASS"): finalize_asset._validated_source(session, CID)

    def test_current_report_tampering_is_rejected(self):
        result = self.execute(); path = Path(result["pointer"]["report_path"])
        report = comfy.read_json(path); report["unexpected"] = True
        sessions.atomic_write_json(path, report)  # Temporary fixture only.
        with self.assertRaisesRegex(ValueError, "integrity"): finalize_asset._validated_source(self.load(), CID)


class SavedResponseContractTests(unittest.TestCase):
    def test_saved_response_hash_mismatch_is_review_without_provider(self):
        req = {"id": "count", "expected": 1, "validator": "semantic_count_lock", "min_confidence": .85,
               "group": "lock", "hard_semantic_lock": True, "supplemental_to": []}
        with patch.object(semantic.LocalQwenSemanticProvider, "validate_semantic_locks", side_effect=AssertionError):
            report = semantic.evaluate_saved_response({"requirements": []}, [req],
                {"image": "current", "reference": "ref"}, recorded_hashes={"image": "old", "reference": "ref"},
                model_id="historical-model", provider_id="saved")
        self.assertEqual(report["requirements"][0]["validation_status"], "REVIEW")
        self.assertTrue(report["error"])

    def test_live_provider_and_saved_evidence_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "never both"):
            validation.validate_artifact("unused", semantic_provider=object(), saved_semantic_evidence={})


if __name__ == "__main__":
    unittest.main()
