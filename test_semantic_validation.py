"""Mock-only semantic provider, transport compatibility and unchanged real fixtures."""
import copy
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import asset_validation as validation
import image_visual_qc as vision
import precision_edit as precision
import production_session as sessions
import semantic_validation as semantic
from generation_job import payload_digest
import test_asset_validation as fixtures


class SimulatedSemanticProvider:
    provider_id = "offline_mock_semantic_v1"
    model_id = "MOCK_ONLY_NO_MODEL_EXECUTED"

    def __init__(self, mutate=None, response=None):
        self.mutate, self.response, self.calls = mutate, response, []

    def validate_semantic_locks(self, reference_image, candidate_image, locks, variables, context):
        self.calls.append(copy.deepcopy((reference_image, candidate_image, locks, variables, context)))
        if self.response is not None:
            return self.response
        rows = [{"requirement_id": r["id"],
                 "observed": copy.deepcopy(r["expected"]), "status": "PASS", "confidence": .96,
                 "evidence": "SIMULATED structural evidence; no model or human assessment."}
                for r in locks + variables + context.get("preference_requirements", [])]
        if self.mutate:
            self.mutate(rows)
        return {"requirements": rows}


class OfflineOnly(unittest.TestCase):
    def setUp(self):
        network = patch("urllib.request.urlopen", side_effect=AssertionError("No live network permitted"))
        process = patch("subprocess.run", side_effect=AssertionError("No model subprocess permitted"))
        self.network, self.process = network.start(), process.start()
        self.addCleanup(network.stop); self.addCleanup(process.stop)

    def tearDown(self):
        self.network.assert_not_called()
        self.process.assert_not_called()


class SemanticTests(OfflineOnly):
    def setUp(self):
        super().setUp()
        self.f = fixtures.ValidatorTests(); self.addCleanup(self.f.doCleanups); self.f.setUp()
        self.f.asset["control"]["lock"]["fasteners"] = "two fasteners"
        self.f.seal()
        self.f.rules["semantic_lock_bindings"] = {"fasteners": {
            "id": "fastener_count", "validator": "semantic_count_lock", "expected": 2, "hard_semantic_lock": True}}

    def evaluate(self, provider=None, **kwargs):
        return self.f.evaluate(semantic_provider=provider, **kwargs)

    def test_provider_interface_batched_mock_and_pass(self):
        provider = SimulatedSemanticProvider()
        before = copy.deepcopy(self.f.asset)
        result = self.evaluate(provider)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(len(provider.calls), 1)
        ref, image, locks, variables, context = provider.calls[0]
        self.assertEqual((ref, image), (self.f.parent, self.f.final))
        self.assertEqual(locks[0]["id"], "fastener_count")
        self.assertEqual(locks[0]["expected"], 2)
        self.assertEqual(variables, [])
        self.assertEqual(context["approved_type"]["id"], self.f.asset["id"])
        self.assertEqual(self.f.asset, before)
        self.assertFalse(result["automatic_human_approval"])

    def test_deterministic_locks_and_hsv_variable_excluded_even_if_semantic_mapping_exists(self):
        self.f.rules["semantic_lock_bindings"]["position"] = {"validator": "semantic_shape_lock"}
        self.f.rules["semantic_variable_bindings"] = {"accent": {"validator": "semantic_variable"}}
        provider = SimulatedSemanticProvider()
        self.evaluate(provider, requested_variable="accent", requested_value="green")
        self.assertEqual([r["property"] for r in provider.calls[0][2]], ["fasteners"])
        self.assertEqual(provider.calls[0][3], [])

    def test_hard_semantic_fail(self):
        provider = SimulatedSemanticProvider(lambda rows: rows[0].update(status="FAIL", observed=3))
        result = self.evaluate(provider)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["semantic_validation"]["requirements"][0]["observed"], 3)

    def test_nonhard_and_supplemental_semantic_fail_are_review(self):
        provider = SimulatedSemanticProvider(lambda rows: rows[0].update(status="FAIL", observed=3))
        self.f.rules["semantic_lock_bindings"]["fasteners"]["hard_semantic_lock"] = False
        self.assertEqual(self.evaluate(provider)["status"], "REVIEW")
        self.f.rules["semantic_lock_bindings"]["fasteners"].update(hard_semantic_lock=True, supplemental_to=["geometry"])
        self.assertEqual(self.evaluate(provider)["status"], "REVIEW")

    def test_low_confidence_pass_and_fail_become_review(self):
        for status, observed in (("PASS", 2), ("FAIL", 3)):
            with self.subTest(status=status):
                provider = SimulatedSemanticProvider(lambda rows: rows[0].update(status=status, observed=observed, confidence=.4))
                self.assertEqual(self.evaluate(provider)["status"], "REVIEW")

    def test_ambiguous_and_unresolved_become_review(self):
        for change in ({"ambiguous": True}, {"status": "UNRESOLVED", "observed": None}, {"status": "REVIEW"}):
            with self.subTest(change=change):
                self.assertEqual(self.evaluate(SimulatedSemanticProvider(lambda rows: rows[0].update(change)))["status"], "REVIEW")

    def test_preference_fail_never_blocks(self):
        self.f.rules["semantic_preference_bindings"] = {"specular_variation": {
            "validator": "semantic_property_lock", "hard_semantic_lock": True}}
        provider = SimulatedSemanticProvider(lambda rows: rows[-1].update(status="FAIL", observed="different"))
        report = self.evaluate(provider)
        self.assertEqual(report["status"], "PASS")
        check = self.f.checks(report)["preference:specular_variation"]
        self.assertFalse(check["blocking"]); self.assertEqual(check["status"], "REVIEW")

    def test_absent_provider_retains_review(self):
        report = self.evaluate()
        self.assertEqual(report["status"], "REVIEW")
        self.assertNotIn("semantic_validation", report)

    def test_malformed_json_and_provider_exception_are_review(self):
        for response in ("not JSON", "```json\n{}\n```", [], {"requirements": "wrong"}, {"requirements": []}):
            with self.subTest(response=response):
                self.assertEqual(self.evaluate(SimulatedSemanticProvider(response=response))["status"], "REVIEW")
        provider = Mock(provider_id="offline_error", model_id="MOCK")
        provider.validate_semantic_locks.side_effect = RuntimeError("offline failure")
        self.assertEqual(self.evaluate(provider)["status"], "REVIEW")

    def test_extra_unknown_fields_cannot_change_approval_policy(self):
        def mutate(rows):
            rows[0].update(HUMAN_APPROVED=True, hard_semantic_lock=False, model_id="forged", images="X"*1000)
        before = copy.deepcopy(self.f.asset)
        report = self.evaluate(SimulatedSemanticProvider(mutate))
        encoded = json.dumps(report["semantic_validation"])
        for token in ("HUMAN_APPROVED", "forged", '"images"', '"unknown"'):
            self.assertNotIn(token, encoded)
        self.assertEqual(report["status"], "PASS"); self.assertEqual(before, self.f.asset)
        self.assertFalse(report["automatic_human_approval"])

    def test_missing_duplicate_ids_are_review(self):
        for mutate in (lambda rows: rows.clear(), lambda rows: rows.append(copy.deepcopy(rows[0]))):
            self.assertEqual(self.evaluate(SimulatedSemanticProvider(mutate))["status"], "REVIEW")

    def test_expected_comes_only_from_controller_with_or_without_model_field(self):
        before = copy.deepcopy(self.f.asset)
        for value in (None, 3, "shortened expected", {"redefined_lock":False}):
            with self.subTest(untrusted_expected=value):
                report = self.evaluate(SimulatedSemanticProvider(lambda rows: rows[0].update(expected=value)))
                self.assertEqual(report["status"], "PASS")
                record = report["semantic_validation"]["requirements"][0]
                self.assertEqual(record["expected"], 2)
                self.assertEqual(record["requirement_id"], "fastener_count")
                self.assertNotIn("expected", report["semantic_validation"]["raw_structured_response_snapshot"]["requirements"][0])
        report = self.evaluate(SimulatedSemanticProvider())
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["semantic_validation"]["requirements"][0]["expected"], 2)
        self.assertEqual(self.f.asset, before)

    def test_legacy_id_and_changed_expected_remain_readable_without_authority(self):
        def legacy(rows):
            rows[0]["id"] = rows[0].pop("requirement_id")
            rows[0]["expected"] = "different legacy expectation"
        report = self.evaluate(SimulatedSemanticProvider(legacy))
        record = report["semantic_validation"]["requirements"][0]
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(record["expected"], 2)
        self.assertEqual(record["id"], record["requirement_id"])
        self.assertIsNone(record["error"])

    def test_legacy_expected_cannot_validate_a_count_that_violates_controller(self):
        report = self.evaluate(SimulatedSemanticProvider(lambda rows: rows[0].update(expected=3, observed=3)))
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(report["semantic_validation"]["requirements"][0]["expected"], 2)

    def test_unknown_requirement_id_is_review_and_never_added_to_requirements(self):
        report = self.evaluate(SimulatedSemanticProvider(lambda rows: rows[0].update(requirement_id="invented")))
        self.assertEqual(report["status"], "REVIEW")
        semantic_report = report["semantic_validation"]
        self.assertEqual([r["requirement_id"] for r in semantic_report["requirements"]], ["fastener_count"])
        self.assertEqual(semantic_report["requirements"][0]["status"], "UNRESOLVED")
        self.assertIn("unknown_requirement_id", {p["code"] for p in semantic_report["protocol_issues"]})

    def test_extra_invented_requirement_is_documented_and_requires_review(self):
        report = self.evaluate(SimulatedSemanticProvider(lambda rows: rows.append({"requirement_id":"invented", "status":"PASS"})))
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(self.f.checks(report)["semantic_response_contract"]["status"], "REVIEW")
        records = report["semantic_validation"]["requirements"]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["validation_status"], "PASS")

    def test_missing_or_invalid_requirement_id_is_review(self):
        for mutate in (lambda rows: rows[0].pop("requirement_id"),
                       lambda rows: rows[0].update(requirement_id=None),
                       lambda rows: rows[0].update(requirement_id=["fastener_count"]),
                       lambda rows: rows[0].update(requirement_id="")):
            report = self.evaluate(SimulatedSemanticProvider(mutate))
            self.assertEqual(report["status"], "REVIEW")
            self.assertEqual(report["semantic_validation"]["requirements"][0]["status"], "UNRESOLVED")

    def test_conflicting_legacy_and_new_id_cannot_remap_observation(self):
        for new_id, old_id in (("fastener_count","invented"), ("invented","fastener_count"), (None,"fastener_count")):
            report = self.evaluate(SimulatedSemanticProvider(lambda rows: rows[0].update(requirement_id=new_id, id=old_id)))
            self.assertEqual(report["status"], "REVIEW")
            self.assertEqual(report["semantic_validation"]["requirements"][0]["status"], "UNRESOLVED")
            self.assertIn("conflicting_requirement_ids", {p["code"] for p in report["semantic_validation"]["protocol_issues"]})

    def test_duplicate_id_across_legacy_and_new_alias_is_review(self):
        def duplicate(rows):
            other = copy.deepcopy(rows[0])
            other["id"] = other.pop("requirement_id")
            rows.append(other)
        report = self.evaluate(SimulatedSemanticProvider(duplicate))
        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(report["semantic_validation"]["requirements"][0]["status"], "UNRESOLVED")

    def test_requirements_match_by_id_not_response_position(self):
        self.f.asset["control"]["lock"]["ridges"] = "three ridges"; self.f.seal()
        self.f.rules["semantic_lock_bindings"]["ridges"] = {
            "id":"ridge_count","validator":"semantic_count_lock","expected":3,"hard_semantic_lock":True}
        report = self.evaluate(SimulatedSemanticProvider(lambda rows: rows.reverse()))
        self.assertEqual(report["status"], "PASS")
        by_id = {r["requirement_id"]:r for r in report["semantic_validation"]["requirements"]}
        self.assertEqual(by_id["fastener_count"]["observed"], 2)
        self.assertEqual(by_id["ridge_count"]["observed"], 3)
        self.assertEqual(by_id["fastener_count"]["expected"], 2)
        self.assertEqual(by_id["ridge_count"]["expected"], 3)

    def test_invalid_response_fields_are_review_not_crash_or_failure(self):
        for change in ({"confidence": float("nan")}, {"confidence": True}, {"confidence": 1.1},
                       {"confidence": "0.96"}, {"evidence": ""}, {"status": []}, {"ambiguous": "no"},
                       {"observed": None}, {"evidence": "X"*5000}, {"status": "HUMAN_APPROVED"}):
            with self.subTest(change=change):
                report = self.evaluate(SimulatedSemanticProvider(lambda rows: rows[0].update(change)))
                self.assertEqual(report["status"], "REVIEW")

    def test_inconsistent_count_cannot_pass_or_hard_fail(self):
        for change in ({"observed": 3}, {"observed": "2 rings"}, {"status": "FAIL"}, {"observed": -1, "status": "FAIL"}):
            self.assertEqual(self.evaluate(SimulatedSemanticProvider(lambda rows: rows[0].update(change)))["status"], "REVIEW")

    def test_semantic_variables_separate_expected_and_observed(self):
        for variable, expected in (("material", "silver"), ("stopper_material", "cork"),
                                   ("ornament", "dragon"), ("potion_function", "poison")):
            with self.subTest(variable=variable):
                self.f.asset["control"]["variable"].append(variable); self.f.seal()
                provider = SimulatedSemanticProvider(lambda rows: rows[-1].update(
                    status="UNRESOLVED", observed="not visually inferable", confidence=.2))
                report = self.evaluate(provider, requested_variable=variable, requested_value=expected)
                evidence = report["semantic_validation"]["requirements"][-1]
                self.assertEqual(evidence["expected"], expected)
                self.assertEqual(evidence["observed"], "not visually inferable")
                self.assertEqual(report["status"], "REVIEW")

    def test_undeclared_variable_is_never_sent_and_fails(self):
        provider = SimulatedSemanticProvider()
        report = self.evaluate(provider, requested_variable="undeclared", requested_value="silver")
        self.assertEqual(report["status"], "FAIL"); self.assertEqual(provider.calls[0][3], [])

    def test_deterministic_fail_survives_semantic_pass(self):
        image = precision.rgba(self.f.final); image.putpixel((0,0),(0,0,0,255)); image.save(self.f.final)
        provider = SimulatedSemanticProvider()
        report = self.evaluate(provider)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["semantic_validation"]["requirements"][0]["validation_status"], "PASS")

    def test_hash_mismatch_prevents_provider_call_and_remains_fail(self):
        provider = SimulatedSemanticProvider()
        self.assertEqual(self.evaluate(provider, expected_hashes={"reference":"tampered"})["status"], "FAIL")
        self.assertEqual(provider.calls, [])

    def test_images_changed_during_validation_cannot_receive_pass(self):
        def mutate(rows):
            image = precision.rgba(self.f.final)
            image.putpixel((0,0), (0,0,0,255)); image.save(self.f.final)
        report = self.evaluate(SimulatedSemanticProvider(mutate))
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(self.f.checks(report)["semantic_input_stability"]["status"], "FAIL")

    def test_evidence_provenance_and_raw_snapshot(self):
        report = self.evaluate(SimulatedSemanticProvider())
        semantic_report = report["semantic_validation"]
        evidence = semantic_report["requirements"][0]
        self.assertEqual(evidence["reference_sha256"], precision.sha256(self.f.parent))
        self.assertEqual(evidence["candidate_sha256"], precision.sha256(self.f.final))
        self.assertEqual(evidence["provider_id"], "offline_mock_semantic_v1")
        self.assertEqual(evidence["model_id"], "MOCK_ONLY_NO_MODEL_EXECUTED")
        self.assertEqual(evidence["validator_id"], "semantic_count_lock")
        self.assertTrue(evidence["timestamp"])
        self.assertEqual(semantic_report["raw_structured_response_snapshot"]["requirements"][0]["confidence"], .96)
        self.assertEqual(len(semantic_report["raw_snapshot_sha256"]), 64)

    def test_annotation_persists_external_report_without_touching_candidates(self):
        session = {"id":"offline_semantic", "candidates":[{"id":"candidate", "path":str(self.f.final), "decision":None}]}
        run = {"run_id":"mock_validation", "status":"SUCCEEDED", "jobs":[{"job_index":1, "candidate_id":"candidate"}]}
        before = copy.deepcopy(session)
        context = {"asset_type":self.f.asset,"rules":self.f.rules,"reference_path":self.f.parent,"allowed_mask_path":self.f.mask}
        with patch.object(validation, "_artifact_context", return_value=context), patch.object(
                sessions, "session_path", return_value=self.f.root/"session.json"):
            validation.annotate_run(session, run, semantic_provider=SimulatedSemanticProvider())
        self.assertEqual(session, before); self.assertEqual(run["status"], "SUCCEEDED")
        pointer = run["jobs"][0]["validation"]
        report = json.loads(Path(pointer["report_path"]).read_text(encoding="utf-8"))
        self.assertEqual(pointer["report_sha256"], payload_digest(report))
        self.assertIn("semantic_validation", report)
        self.assertNotIn("semantic_validation", pointer)
        self.assertFalse(report["automatic_human_approval"])

    def test_invalid_rule_type_threshold_and_duplicate_id_rejected(self):
        for change in ({"validator":"invented"}, {"min_confidence":0}, {"hard_semantic_lock":"yes"}, {"expected":"two"}):
            original = copy.deepcopy(self.f.rules)
            self.f.rules["semantic_lock_bindings"]["fasteners"].update(change)
            with self.assertRaises(ValueError): self.evaluate()
            self.f.rules = original
        self.f.asset["control"]["lock"]["second"] = "other count"; self.f.seal()
        self.f.rules["semantic_lock_bindings"]["second"] = dict(self.f.rules["semantic_lock_bindings"]["fasteners"])
        with self.assertRaises(ValueError): self.evaluate()

    def test_local_provider_reuses_encoder_model_and_json_caller(self):
        caller = Mock(return_value={"requirements":[]})
        provider = semantic.LocalQwenSemanticProvider(json_caller=caller)
        req = validation.requirements(self.f.asset, self.f.rules)["semantic_requirements"]
        with patch.object(vision, "encode_qc_image", side_effect=["reference_encoded", "candidate_encoded"]) as encoder:
            provider.validate_semantic_locks(self.f.parent, self.f.final, req, [], {"approved_type":self.f.asset})
        self.assertEqual(caller.call_args.kwargs, {"model":vision.MODEL})
        self.assertEqual(encoder.call_count, 2)
        messages = caller.call_args.args[0]
        self.assertEqual(messages[1]["images"], ["reference_encoded", "candidate_encoded"])
        content = json.loads(messages[1]["content"])
        self.assertEqual(content["requirements"][0]["expected"], 2)
        self.assertEqual(content["requirements"][0]["requirement_id"], "fastener_count")
        schema = json.loads(messages[0]["content"].split("Return JSON only: ",1)[1].split(".\nReturn only",1)[0])
        self.assertEqual(set(schema["requirements"][0]), {"requirement_id","observed","status","confidence","evidence"})
        self.assertIn("Never return expected", messages[0]["content"])
        self.assertNotIn("position", messages[1]["content"])
        self.assertNotIn("specular_variation", messages[1]["content"])
        self.assertIn("Return JSON only", messages[0]["content"])

    def test_shared_vision_transport_preserves_existing_local_settings(self):
        response = Mock(); response.read.return_value = b'{"message":{"content":"{\\"ok\\":true}"}}'
        transport = Mock(); transport.return_value.__enter__ = Mock(return_value=response)
        transport.return_value.__exit__ = Mock(return_value=False)
        messages = [{"role":"user", "content":"fixture", "images":["mock_encoded"]}]
        result = vision.call_vision_json(messages, transport=transport)
        self.assertEqual(result, {"ok":True})
        request = transport.call_args.args[0]
        self.assertEqual(request.full_url, vision.OLLAMA_URL)
        payload = json.loads(request.data)
        self.assertEqual(payload, {"model":vision.MODEL,"stream":False,"think":False,"format":"json",
                                   "messages":messages,"options":{"temperature":0.0}})
        self.assertEqual(transport.call_args.kwargs["timeout"], 180)

    def test_existing_visual_reviewer_uses_shared_transport_unchanged_prompt(self):
        with patch.object(vision, "load_profile", return_value={}), patch.object(vision, "encode_qc_image", return_value="mock"), \
             patch.object(vision, "call_vision_json", return_value={"scores":{}}) as call:
            self.assertEqual(vision.call_visual_reviewer(self.f.final, {"classification":{"asset_type":"object"}}), {"scores":{}})
        messages = call.call_args.args[0]
        self.assertEqual(messages[0]["content"], vision.build_system_prompt("object", {}))
        self.assertEqual(messages[1]["images"], ["mock"])


class RealSemanticRegressionTests(OfflineOnly):
    def test_saved_real_responses_resolve_fill_boundary_without_changing_human_decisions(self):
        sid = "e2e_fantasy_potions_20260922_105427_d044e8fb"
        session_path = sessions.session_path(sid)
        saved = session_path.parent / "validations" / "semantic_live_20260923_103433_301730"
        if not all((saved/(suffix+"_ollama_response.json")).exists() for suffix in ("c040","c041")):
            self.skipTest("Saved local Qwen responses unavailable")
        original_session_bytes = session_path.read_bytes()
        session = sessions.load_session(sid)
        original_session = copy.deepcopy(session)
        for suffix, status in (("c040","REVIEW"), ("c041","PASS")):
            with self.subTest(candidate=suffix):
                source = saved / (suffix+"_ollama_response.json")
                source_bytes = source.read_bytes()
                envelope = json.loads(source_bytes)
                message = envelope["message"]
                # Same legacy transport behavior, but read recorded bytes, never a model.
                raw = json.loads(message.get("content") or message.get("thinking"))
                candidate = sessions.get_candidate(session, sid+"_"+suffix)
                run = next(r for r in session["generation_runs"] if r["run_id"] == candidate["settings"]["run_id"])
                provider = SimulatedSemanticProvider(response=raw)
                report = validation.validate_artifact(candidate["path"], **validation._artifact_context(session, candidate, run),
                                                      semantic_provider=provider)
                self.assertEqual(report["status"], status)
                previous = json.loads((saved/(suffix+"_after.json")).read_text(encoding="utf-8"))
                self.assertEqual(report["input_hashes"], previous["input_hashes"])
                semantic_report = report["semantic_validation"]
                self.assertEqual(semantic_report["protocol_issues"], [])
                self.assertTrue(all(r["validation_status"] == "PASS" for r in semantic_report["requirements"]))
                evidence = next(r for r in semantic_report["requirements"] if r["requirement_id"] == "lock:liquid_fill_boundary")
                request = next(r for r in report["requirements"]["semantic_requirements"] if r["id"] == evidence["requirement_id"])
                old_answer = next(r for r in raw["requirements"] if r["id"] == evidence["requirement_id"])
                self.assertNotEqual(old_answer["expected"], request["expected"])
                self.assertEqual(evidence["expected"], request["expected"])
                self.assertEqual(evidence["observed"], old_answer["observed"])
                self.assertEqual(evidence["confidence"], old_answer["confidence"])
                self.assertIsNone(evidence["error"])
                checks = {r["check"]:r for r in report["checks"]}
                self.assertEqual(checks["boundary_seam"]["status"], status)
                self.assertEqual(checks["protected_pixel_lock"]["metrics"]["changed_protected_pixel_count"], 0)
                self.assertFalse(report["automatic_human_approval"])
                self.assertEqual(source_bytes, source.read_bytes())
        self.assertEqual(session, original_session)
        self.assertEqual(session_path.read_bytes(), original_session_bytes)

    def test_real_c040_review_and_c041_simulated_pass_without_mutating_session(self):
        sid = "e2e_fantasy_potions_20260922_105427_d044e8fb"
        path = sessions.session_path(sid)
        if not path.exists(): self.skipTest("Local real-image fixtures unavailable")
        before = path.read_bytes()
        session = sessions.load_session(sid)
        for suffix, status in (("c040","REVIEW"), ("c041","PASS")):
            with self.subTest(candidate=suffix):
                candidate = sessions.get_candidate(session, sid+"_"+suffix)
                run = next(r for r in session["generation_runs"] if r["run_id"] == candidate["settings"]["run_id"])
                original = copy.deepcopy((session, run, candidate))
                provider = SimulatedSemanticProvider()
                report = validation.validate_artifact(candidate["path"], **validation._artifact_context(session, candidate, run),
                                                      semantic_provider=provider)
                checks = {r["check"]:r for r in report["checks"]}
                self.assertEqual(report["status"], status)
                self.assertEqual(checks["boundary_seam"]["status"], status)
                self.assertEqual(checks["protected_pixel_lock"]["metrics"]["changed_protected_pixel_count"], 0)
                self.assertFalse(report["automatic_human_approval"])
                self.assertNotEqual(candidate.get("decision"), "HUMAN_APPROVED")
                self.assertEqual((session, run, candidate), original)
                reqs = {r["property"]:r for r in provider.calls[0][2]}
                self.assertEqual(reqs["neck_rings"]["expected"], 2)
                self.assertEqual(reqs["object_count"]["expected"], 1)
                self.assertEqual(reqs["neck"]["validator"], "semantic_shape_lock")
                self.assertTrue(reqs["liquid_fill_boundary"]["supplemental_to"])
                self.assertTrue({"composition","outer_contour","bottle_body"}.isdisjoint(reqs))
                self.assertEqual(provider.calls[0][3], [])  # HSV already checks liquid color.
        self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
