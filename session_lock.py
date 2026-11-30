"""Shared OS lock for preview/refine; retain the existing lock filename."""

import os
from contextlib import contextmanager

import production_session as sessions


@contextmanager
def session_lock(session_id):
    if not session_id or session_id != sessions.slugify(session_id):
        raise ValueError("Use an existing normalized session ID.")
    path = sessions.session_path(session_id)
    if not path.is_file():
        raise FileNotFoundError(f"Session missing: {path}")
    # OS locks are released on process exit; a crash leaves no stale lock owner.
    with (path.parent / ".preview.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("A generation runner already owns this session.") from exc
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("A generation runner already owns this session.") from exc
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


