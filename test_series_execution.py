"""Series adapter tests: real Precision control flow, synthetic PNGs, blocked HTTP."""

import copy
import unittest
from pathlib import Path
from unittest.mock import patch

import comfy_executor as comfy
import generation_job
import precision_edit as precision
import production_session as sessions
import series_production as series
import test_series_production as fixtures
from session_lock import session_lock


class SeriesExecutionTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.SeriesTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.f = self.fixture.f
        self.parent = self.fixture.parent
        self.fixture.approve()
        self.plan = self.fixture.plan()
        self.before = self.f.load()
        snapshot = self.plan["plan"]
        self.fixture.fixture.mock_gpu({"plan": {
            "reference": snapshot["reference"], "allowed_mask": snapshot["allowed_mask"],
            "output_roles": snapshot["workflow_snapshot"]["config"]["output_roles"],
        }})

    def execute(self, **kwargs):
        return series.run_series(self.f.session_id, series_id=self.plan["series_id"], **kwargs)

    def resume(self, **kwargs):
        return series.resume_series(self.f.session_id, series_id=self.plan["series_id"], **kwargs)

    def series_path(self):
        return Path(self.f.load()["series_plans"][0]["path"])

    def reseal_plan(self, mutate):
        plan = comfy.read_json(self.series_path())
        mutate(plan)
        plan["plan_sha256"] = generation_job.payload_digest(plan["plan"])
        sessions.atomic_write_json(self.series_path(), plan)
        self.f.change(lambda s: s["series_plans"][0].update(plan_sha256=plan["plan_sha256"]))

    def test_default_prepares_green_violet_and_reuses_red_without_http(self):
        result = self.execute()
        self.assertEqual([j["output_status"] for j in result["jobs"]], ["REUSED_REFERENCE", "PLANNED", "PLANNED"])
        red = result["jobs"][0]
        self.assertEqual(red["candidate_id"], self.parent["id"])
        self.assertIsNone(red["prompt_id"])
        self.assertEqual(red["execution"]["execution_mode"], "reused_reference")
        self.assertIsNone(red["execution"]["seed"])
        self.assertEqual(red["execution"]["final_image_path"], self.parent["path"])
        self.assertEqual(self.f.load()["candidates"], self.before["candidates"])
        self.assertEqual(len(self.f.load()["generation_runs"]), len(self.before["generation_runs"]) + 2)
        for job in result["jobs"][1:]:
            run = next(r for r in self.f.load()["generation_runs"] if r["run_id"] == job["execution"]["precision_run_id"])
            self.assertEqual(run["plan"]["parent_candidate_id"], self.parent["id"])
            self.assertEqual(run["plan"]["root_candidate_id"], self.f.parent_id)
            self.assertEqual(run["plan"]["allowed_mask"]["sha256"], job["mask_sha256"])
            self.assertEqual(run["plan"]["mask_metadata"]["mask_source"], "manual")
            self.assertEqual(run["plan"]["jobs"][0]["payload_snapshot_path"], job["payload_snapshot_path"])
        self.f.queue.assert_not_called(); self.f.upload.assert_not_called(); self.f.wait.assert_not_called()
        self.f.download.assert_not_called()

    def test_generated_jobs_register_exactly_one_final_each_preserve_phase_and_decisions(self):
        result = self.execute(allow_generation=True)
        self.assertEqual(result["status"], "SUCCEEDED")
        self.assertEqual(self.f.queue.call_count, 2)
        after = self.f.load()
        self.assertEqual(after["phase"], "TYPE_APPROVED")
        self.assertEqual(after["candidates"][:-2], self.before["candidates"])
        for field in ("selected_candidate_ids", "reference_candidate_ids", "approved_type_id", "human_approved"):
            self.assertEqual(after.get(field), self.before.get(field))
        self.assertEqual(after["generation_runs"][:-2], self.before["generation_runs"])
        for job, candidate in zip(result["jobs"][1:], after["candidates"][-2:]):
            self.assertEqual(job["output_status"], "SUCCEEDED")
            self.assertEqual(job["execution"]["resulting_candidate_id"], candidate["id"])
            self.assertEqual(job["execution"]["final_image_path"], candidate["path"])
            self.assertEqual(candidate["parent_candidate_id"], self.parent["id"])
            self.assertEqual(candidate["root_candidate_id"], self.f.parent_id)
            self.assertIsNone(candidate["decision"]); self.assertFalse(candidate["reference_locked"])
            settings = candidate["settings"]
            self.assertEqual(settings["series_binding"]["requested_value"], job["variable_value"])
            self.assertEqual(settings["series_binding"]["series_run_id"], result["series_id"])
            self.assertEqual(settings["series_binding"]["mask_provider"], "manual")
            self.assertEqual(settings["changed_protected_pixel_count"], 0)
            self.assertEqual(settings["output_descriptor"]["filename"], "final.png")
            self.assertNotEqual(settings["raw_qwen_output_path"], candidate["path"])
            self.assertTrue(Path(settings["raw_qwen_output_path"]).exists())
            self.assertEqual(job["lock_review_status"], "AWAITING_LOCK_REVIEW")

    def test_resume_completed_does_not_queue_download_or_duplicate_candidates(self):
        first = self.execute(allow_generation=True)
        before = self.f.load()["candidates"]
        self.f.queue.reset_mock(); self.f.download.reset_mock(); self.f.upload.reset_mock()
        second = self.resume()
        self.assertEqual([j["candidate_id"] for j in first["jobs"]], [j["candidate_id"] for j in second["jobs"]])
        self.assertEqual(self.f.load()["candidates"], before)
        self.f.queue.assert_not_called(); self.f.download.assert_not_called(); self.f.upload.assert_not_called()

    def test_deep_red_metadata_reuses_red_without_invented_seed_or_prompt(self):
        primary = self.plan["plan"]["asset_type_snapshot"]["references"][0]
        primary = copy.deepcopy(primary)
        primary["generation_settings"]["action_snapshot"]["target_color"] = "deep red"
        self.assertEqual(series._reference_color(primary), "red")
        primary["generation_settings"]["action_snapshot"]["target"] = "bottle/liquid color"
        self.assertIsNone(series._reference_color(primary))

    def test_unapproved_or_changed_type_rejected_before_queue(self):
        path = sessions.TYPE_ROOT / (self.fixture.type_id + ".json")
        asset_type = comfy.read_json(path); asset_type["human_approved"] = False
        asset_type["snapshot_sha256"] = generation_job.payload_digest({k: v for k, v in asset_type.items() if k != "snapshot_sha256"})
        sessions.atomic_write_json(path, asset_type)
        with self.assertRaises(series.SeriesError): self.execute(allow_generation=True)
        self.f.queue.assert_not_called()

    def test_other_variable_rejected_even_with_consistent_plan_digest(self):
        def mutate(plan):
            for group in (plan["plan"]["jobs"], plan["jobs"]): group[1]["requested_variable"] = "potion_function"
        self.reseal_plan(mutate)
        with self.assertRaisesRegex(series.SeriesError, "variable"): self.execute(allow_generation=True)
        self.f.queue.assert_not_called()

    def test_variant_parent_rejected_before_queue(self):
        def mutate(plan):
            for group in (plan["plan"]["jobs"], plan["jobs"]): group[2]["parent_candidate_id"] = self.fixture.fixture.source_id
        self.reseal_plan(mutate)
        with self.assertRaises(series.SeriesError): self.execute(allow_generation=True)
        self.f.queue.assert_not_called()

    def test_mask_parent_hash_tampering_rejected_before_queue(self):
        paths = [self.plan["plan"]["allowed_mask"]["path"], self.plan["plan"]["reference"]["path"], self.parent["path"]]
        for name in paths:
            path = Path(name); original = path.read_bytes(); path.write_bytes(original + b"tampered")
            with self.subTest(path=name), self.assertRaises((series.SeriesError, precision.PrecisionError)):
                self.execute(allow_generation=True)
            path.write_bytes(original)
        self.f.queue.assert_not_called()

    def test_recipe_change_rejected_before_queue(self):
        recipe = series.resolve_recipe("liquid_color"); recipe["settings"]["steps"] += 1
        with patch.object(series, "resolve_recipe", return_value=recipe), self.assertRaisesRegex(series.SeriesError, "recipe"):
            self.execute(allow_generation=True)
        self.f.queue.assert_not_called()

    def test_pixel_failure_preserves_other_success_and_does_not_register_bad_candidate(self):
        good = self.f.download.side_effect
        def download(item):
            data = good(item)
            if item["filename"] == "final.png" and self.f.load()["generation_runs"][-1]["plan"]["target_color"] == "green":
                import io
                from PIL import Image
                image = Image.open(io.BytesIO(data)).convert("RGBA")
                image.putpixel((0, 0), (255, 255, 255, 254))
                output = io.BytesIO(); image.save(output, format="PNG"); return output.getvalue()
            return data
        self.f.download.side_effect = download
        result = self.execute(allow_generation=True)
        self.assertEqual(result["status"], "PARTIAL_FAILED")
        self.assertEqual([j["output_status"] for j in result["jobs"]], ["REUSED_REFERENCE", "FAILED", "SUCCEEDED"])
        self.assertEqual(result["jobs"][1]["pixel_proof"]["changed_protected_pixel_count"], 1)
        self.assertIsNone(result["jobs"][1]["candidate_id"])
        self.assertEqual(len(self.f.load()["candidates"]), len(self.before["candidates"]) + 1)
        self.f.queue.reset_mock()
        again = self.resume(allow_generation=True)
        self.assertEqual(again["jobs"][2]["candidate_id"], result["jobs"][2]["candidate_id"])
        self.assertEqual(again["jobs"][1]["output_status"], "FAILED")
        self.f.queue.assert_not_called()

    def test_wait_timeout_resumes_existing_prompt_without_requeue(self):
        good = self.f.wait.side_effect
        self.f.wait.side_effect = TimeoutError("simulated timeout")
        failed = self.execute(allow_generation=True)
        self.assertEqual(self.f.queue.call_count, 2)
        ids = [j["prompt_id"] for j in failed["jobs"][1:]]
        self.assertTrue(all(ids)); self.f.wait.side_effect = good; self.f.queue.reset_mock()
        resumed = self.resume(allow_generation=True)
        self.assertEqual(resumed["status"], "SUCCEEDED")
        self.assertEqual([j["prompt_id"] for j in resumed["jobs"][1:]], ids)
        self.f.queue.assert_not_called()

    def test_uncertain_submission_is_never_queued_again(self):
        self.f.queue.side_effect = TimeoutError("lost POST response")
        failed = self.execute(allow_generation=True)
        self.assertEqual([j["output_status"] for j in failed["jobs"]][1:], ["SUBMISSION_UNKNOWN"] * 2)
        self.f.queue.reset_mock()
        self.resume(allow_generation=True)
        self.f.queue.assert_not_called()

    def test_raw_download_retry_does_not_queue_again(self):
        good = self.f.download.side_effect
        self.f.download.side_effect = lambda item: (_ for _ in ()).throw(OSError("raw download failed")) \
            if item["filename"] == "raw.png" else good(item)
        failed = self.execute(allow_generation=True)
        self.assertEqual(failed["status"], "PARTIAL_FAILED")
        self.f.download.side_effect = good; self.f.queue.reset_mock()
        self.assertEqual(self.resume(allow_generation=True)["status"], "SUCCEEDED")
        self.f.queue.assert_not_called()

    def test_lost_series_and_candidate_links_recovered_without_duplication(self):
        result = self.execute(allow_generation=True)
        before = self.f.load()["candidates"]
        self.f.change(lambda s: s["generation_runs"][-1]["jobs"][0].update(candidate_id=None, status="DOWNLOADED"))
        # Simulate a crash after Precision saved its candidate but before the Series file save.
        sessions.atomic_write_json(self.series_path(), self.plan)
        self.f.queue.reset_mock()
        resumed = self.resume()
        self.assertEqual(resumed["status"], "SUCCEEDED")
        self.assertEqual([j["candidate_id"] for j in resumed["jobs"]], [j["candidate_id"] for j in result["jobs"]])
        self.assertEqual(self.f.load()["candidates"], before)
        self.f.queue.assert_not_called()

    def test_crash_after_preparation_recovers_single_precision_run_per_item(self):
        self.execute()
        count = len(self.f.load()["generation_runs"])
        sessions.atomic_write_json(self.series_path(), self.plan)
        self.resume()
        self.assertEqual(len(self.f.load()["generation_runs"]), count)
        self.f.queue.assert_not_called()

    def test_resume_rechecks_final_and_persists_failure_without_new_candidate(self):
        result = self.execute(allow_generation=True)
        path = result["jobs"][1]["final_path"]
        image = precision.rgba(path); image.putpixel((0, 0), (255, 255, 255, 254)); image.save(path)
        before = self.f.load()["candidates"]
        self.f.queue.reset_mock()
        resumed = self.resume()
        self.assertEqual(resumed["jobs"][1]["output_status"], "FAILED")
        precision_run = next(r for r in self.f.load()["generation_runs"]
                             if r["run_id"] == result["jobs"][1]["execution"]["precision_run_id"])
        self.assertEqual(precision_run["status"], "FAILED")
        self.assertEqual(precision_run["jobs"][0]["pixel_proof"]["changed_protected_pixel_count"], 1)
        self.assertEqual(self.f.load()["candidates"], before)
        self.f.queue.assert_not_called()

    def test_resume_rejects_candidate_variant_lineage_tampering(self):
        done = self.execute(allow_generation=True)
        green, violet = done["jobs"][1:]
        self.f.change(lambda s: sessions.get_candidate(s, violet["candidate_id"]).update(
            parent_candidate_id=green["candidate_id"]))
        self.f.queue.reset_mock()
        resumed = self.resume()
        self.assertEqual(resumed["jobs"][2]["output_status"], "FAILED")
        self.assertIn("lineage", resumed["jobs"][2]["error"]["message"])
        self.f.queue.assert_not_called()

    def test_session_lock_and_regular_precision_phase_guard_remain_active(self):
        with session_lock(self.f.session_id), self.assertRaises(RuntimeError): self.execute()
        prepared = self.execute()
        with self.assertRaisesRegex(ValueError, "phase"):
            precision.run_precision(self.f.session_id, run_id=prepared["jobs"][1]["execution"]["precision_run_id"],
                                    parent_candidate_id=self.parent["id"], allow_generation=True)
        self.f.queue.assert_not_called()

    def test_persistence_failure_stops_before_any_further_job(self):
        with patch.object(series, "_save_execution", side_effect=generation_job.SessionPersistenceError("disk full")), \
                self.assertRaises(generation_job.SessionPersistenceError):
            self.execute(allow_generation=True)
        self.f.queue.assert_not_called()

    def test_negative_semantic_review_stays_failed_on_resume(self):
        done = self.execute(allow_generation=True)
        green = done["jobs"][1]
        reviewed = series.verify_series_output(self.f.session_id, series_id=done["series_id"], job_index=2,
            raw_path=green["raw_path"], final_path=green["final_path"], lock_review=self.fixture.review(fill_level=False))
        self.assertEqual(reviewed["jobs"][1]["validation"]["report_path"], green["validation"]["report_path"])
        self.assertEqual(reviewed["jobs"][1]["automatic_validation"], green["validation"])
        self.assertEqual(reviewed["jobs"][1]["output_status"], "SUCCEEDED")
        self.f.queue.reset_mock()
        resumed = self.resume(allow_generation=True)
        self.assertEqual(resumed["jobs"][1]["output_status"], "SUCCEEDED")
        self.assertEqual(resumed["status"], "SUCCEEDED")
        self.assertEqual(resumed["jobs"][1]["validation"]["status"], "FAIL")
        self.assertEqual(resumed["validation"]["status"], "FAIL")
        self.f.queue.assert_not_called()


if __name__ == "__main__":
    unittest.main()
