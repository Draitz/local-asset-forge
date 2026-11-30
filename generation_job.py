"""Shared durable singleton-job execution; candidate policy stays in each runner."""

import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError

import comfy_executor as comfy
import production_session as sessions


class SessionPersistenceError(RuntimeError):
    """Do not perform further GPU work after losing durable session state."""


class GenerationOutputError(RuntimeError):
    pass


def save(session):
    try:
        sessions.save_session(session)
    except OSError as exc:
        raise SessionPersistenceError(f"Cannot save generation session: {exc}") from exc


def error(exc, stage):
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "stage": stage,
        "timestamp": sessions.now_iso(),
    }


def payload_digest(payload):
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def existing_candidate(session, run, job):
    matches = [candidate for candidate in session["candidates"]
               if candidate.get("settings", {}).get("run_id") == run["run_id"]
               and candidate.get("settings", {}).get("job_index") == job["job_index"]]
    if len(matches) > 1:
        raise ValueError("Multiple candidates already refer to this generation job.")
    if job.get("candidate_id"):
        candidate = sessions.get_candidate(session, job["candidate_id"])
        if not matches or candidate["id"] != matches[0]["id"]:
            raise ValueError("Candidate/job link is inconsistent.")
    return matches[0] if matches else None


def process_job(session, run, job, timeout, *, register, output_directory, output_type, label,
                output_error=GenerationOutputError, select_output=None):
    stage = "recover_candidate"
    try:
        candidate = existing_candidate(session, run, job)
        if candidate:
            if not Path(candidate["path"]).is_file():
                raise FileNotFoundError(f"Registered {label} is missing: {candidate['path']}")
            job["candidate_id"] = candidate["id"]
            job["status"] = "SUCCEEDED"
            job["error"] = None
            save(session)
            return
        if job["status"] in {"SUBMITTING", "SUBMISSION_UNKNOWN"} and not job.get("prompt_id"):
            job["status"] = "SUBMISSION_UNKNOWN"
            raise RuntimeError(
                "Submission outcome is unknown; reconcile the ComfyUI job ID before resume. "
                "This job will not be automatically queued again."
            )
        if job["status"] == "FAILED" and not job.get("retryable", False):
            return
        if not job.get("prompt_id"):
            stage = "load_payload"
            payload = comfy.read_json(job["payload_snapshot_path"])
            if payload_digest(payload) != job.get("payload_sha256"):
                raise ValueError("Payload snapshot is missing its digest or was modified.")
            job["status"] = "SUBMITTING"
            save(session)
            stage = "queue"
            queued = comfy.queue_prompt(payload)
            prompt_id = queued.get("prompt_id")
            if not isinstance(prompt_id, str) or not prompt_id:
                raise RuntimeError(f"ComfyUI returned no prompt_id: {queued}")
            job["prompt_id"] = prompt_id
            job["status"] = "QUEUED"
            job["queued_at"] = sessions.now_iso()
            save(session)  # Must happen before wait/history/download.

        if not job.get("output_descriptor"):
            stage = "wait"
            history = comfy.wait_for_prompt(job["prompt_id"], timeout=timeout)
            if not history:
                raise output_error("ComfyUI returned empty history.")
            comfy.check_history_error(history)
            if not history.get("status", {}).get("completed"):
                raise output_error("ComfyUI history is not completed.")
            stage = "outputs"
            images = comfy.extract_images(history)
            if select_output is not None:
                # An opt-in runner policy may retain auxiliary descriptors and
                # select the one candidate image. Existing runners stay strict.
                images = [select_output(run, job, images)]
            if len(images) != 1:
                raise output_error(
                    f"Expected exactly 1 {label} image for batch_size=1, got {len(images)}."
                )
            descriptor = images[0]
            if (descriptor.get("node_id") != run["output_node_id"]
                    or descriptor.get("type") != output_type
                    or not descriptor.get("filename")):
                raise output_error(f"Unexpected {label} output descriptor: {descriptor}")
            job["output_descriptor"] = descriptor
            job["status"] = "GENERATED"
            save(session)

        stage = "download"
        if not job.get("local_image_path") or not Path(job["local_image_path"]).is_file():
            data = comfy.get_image_bytes(job["output_descriptor"])
            if not data:
                raise output_error("ComfyUI /view returned an empty image.")
            preview_dir = sessions.session_path(session["id"]).parent / output_directory / run["run_id"]
            preview_dir.mkdir(parents=True, exist_ok=True)
            destination = preview_dir / f"job_{job['job_index']:02d}.png"
            temporary = destination.with_suffix(".png.tmp")
            temporary.write_bytes(data)
            temporary.replace(destination)
            job["local_image_path"] = str(destination)
            job["status"] = "DOWNLOADED"
            save(session)

        stage = "register"
        register(session, run, job)
        job["status"] = "SUCCEEDED"
        job["completed_at"] = sessions.now_iso()
        job["error"] = None
        save(session)
    except SessionPersistenceError:
        raise
    except Exception as exc:
        # A lost POST response may hide a live GPU job. Never retry that POST.
        unknown_submission = (
            stage == "queue"
            and not (isinstance(exc, HTTPError) and 400 <= exc.code < 500)
        ) or job["status"] == "SUBMISSION_UNKNOWN"
        job["status"] = "SUBMISSION_UNKNOWN" if unknown_submission else "FAILED"
        job["retryable"] = bool(job.get("prompt_id")) and (
            stage == "download" or (stage == "wait" and not isinstance(exc, comfy.ComfyExecutionError))
        )
        job["error"] = error(exc, stage)
        job["errors"].append(job["error"])
        save(session)


