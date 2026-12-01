"""
Durable music-generation worker (plan 2.1).

Generation jobs were Starlette `BackgroundTasks`: a crash between the DB commit and
task pickup left a `queued` row nobody owned, and there was no ordering, no depth
limit and no restart pickup. Only the video orchestrator used the durable queue.

Now `/generate/music` enqueues a durable task; this worker claims and runs it:

    queued  -> claimed atomically (status='running') -> pipeline
    crash   -> restart re-queues `running` tasks with attempts+1
    cancel  -> the pipeline's own cancel_event still applies

The GPU lane stays single-consumer (the pipeline acquires the device lock), so the
worker does not need its own concurrency control beyond the queue.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Dict, Optional

from app.core.task_queue import DurableTaskQueue

logger = logging.getLogger("milimo.worker")

MUSIC_TASK_TYPE = "music_generation"
DEFAULT_POLL_SECONDS = 2.0


class GenerationWorker:
    """Serialised consumer for `music_generation` tasks."""

    _instance: Optional["GenerationWorker"] = None

    def __init__(self, engine, poll_seconds: float = DEFAULT_POLL_SECONDS):
        self.engine = engine
        self.poll_seconds = poll_seconds
        self._task: Optional[asyncio.Task] = None
        self._stopping = False
        self.processed = 0
        self.failed = 0
        self.current_task_id: Optional[str] = None
        self._current_started_at: Optional[float] = None
        self._last_poll_at: Optional[float] = None

    @classmethod
    def get_instance(cls, engine=None) -> "GenerationWorker":
        if cls._instance is None and engine is not None:
            cls._instance = cls(engine)
        assert cls._instance is not None, "worker not initialised"
        return cls._instance

    # ── queue helpers ───────────────────────────────────────────────────────
    @staticmethod
    def enqueue(job_id: str, request_payload: Dict[str, Any]) -> str:
        """Persist a generation task. Returns the task id (== job id)."""
        queue = DurableTaskQueue.get_instance()
        queue.enqueue_task(
            task_id=f"gen_{job_id}",
            task_type=MUSIC_TASK_TYPE,
            payload={"job_id": str(job_id), "request": request_payload},
            initial_message="Queued for generation.",
        )
        return f"gen_{job_id}"

    def _claim_next(self) -> Optional[Dict[str, Any]]:
        """Atomically move the oldest queued music task to running."""
        queue = DurableTaskQueue.get_instance()
        conn = queue._get_connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT task_id, payload FROM durable_tasks "
                "WHERE task_type = ? AND status = 'queued' "
                "ORDER BY created_at ASC LIMIT 1",
                (MUSIC_TASK_TYPE,),
            ).fetchone()
            if row is None:
                conn.rollback()
                return None
            cur = conn.execute(
                "UPDATE durable_tasks SET status='running', updated_at=datetime('now') "
                "WHERE task_id = ? AND status = 'queued'",
                (row["task_id"],),
            )
            if cur.rowcount == 0:  # somebody else won the race
                conn.rollback()
                return None
            conn.commit()
            return {"task_id": row["task_id"], "payload": json.loads(row["payload"] or "{}")}
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _finish(self, task_id: str, *, ok: bool, error: str = "",
                job_id: Optional[str] = None) -> None:
        queue = DurableTaskQueue.get_instance()
        if ok:
            queue.update_task(task_id, status="completed", progress=100,
                              message="Generation complete.")
        else:
            queue.fail_task(task_id, error or "Generation failed")
            # A task that never reached the pipeline must not leave its job
            # `queued` forever — the UI would show a song that will never start.
            self._fail_queued_job(job_id, error)

    def _fail_queued_job(self, job_id: Optional[str], error: str) -> None:
        if not job_id:
            return
        try:
            from sqlmodel import Session

            from app.main import get_job_by_id  # local import avoids a cycle
            from app.models import JobStatus

            with Session(self.engine) as session:
                job = get_job_by_id(session, job_id)
                if job is not None and job.status == JobStatus.QUEUED:
                    job.status = JobStatus.FAILED
                    job.error_msg = (error or "Generation task failed")[:400]
                    session.add(job)
                    session.commit()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not fail queued job %s: %s", job_id, exc)

    # ── loop ────────────────────────────────────────────────────────────────
    async def _run_one(self, claimed: Dict[str, Any]) -> None:
        from sqlmodel import Session

        from app.models import GenerationRequest
        from app.services.music_service import music_service

        task_id = claimed["task_id"]
        payload = claimed.get("payload") or {}
        job_id = payload.get("job_id")
        request_payload = payload.get("request") or {}
        if not job_id:
            self._finish(task_id, ok=False, error="Task payload has no job_id")
            return

        # Skip work whose job vanished or was cancelled while queued. A lookup
        # failure closes *this* task; it must never escape and kill the lane.
        try:
            from app.main import get_job_by_id  # local import avoids a cycle

            with Session(self.engine) as session:
                # Always use the universal resolver. `session.get(Job, <hyphenated
                # str>)` raises AttributeError inside the GUID type before it can
                # return None — that exception killed the worker on 2026-12-01.
                job = get_job_by_id(session, job_id)
                # Read the status only once the job is known to exist.
                status = None
                if job is not None:
                    status = job.status.value if hasattr(job.status, "value") else str(job.status)
        except Exception as exc:
            logger.warning("Generation worker could not resolve job %s: %s", job_id, exc)
            self._finish(task_id, ok=False, error=f"Job lookup failed: {exc}"[:400], job_id=job_id)
            return
        if job is None:
            self._finish(task_id, ok=False, error="Job row no longer exists")
            return
        if status in ("cancelled", "failed", "interrupted"):
            self._finish(task_id, ok=True)
            return

        try:
            req = GenerationRequest(**request_payload)
        except Exception as exc:
            self._finish(task_id, ok=False, error=f"Invalid stored request: {exc}", job_id=job_id)
            return

        try:
            await music_service.generate_task(job_id, req, self.engine)
            self.processed += 1
            self._finish(task_id, ok=True)
        except asyncio.CancelledError:
            self._finish(task_id, ok=False, error="Cancelled by shutdown")
            raise
        except Exception as exc:
            logger.exception("Generation worker failed on %s", job_id)
            self._finish(task_id, ok=False, error=str(exc)[:400], job_id=job_id)

    def status(self) -> Dict[str, Any]:
        """Liveness for `/health`: a healthy server with a dead lane is not healthy.

        `/health` used to report only queue depth, so 226 songs could sit behind a
        crashed worker while the API said `ok` (2026-12-01).
        """
        now = time.time()
        return {
            "running": bool(self._task and not self._task.done()),
            "processed": self.processed,
            "failed": self.failed,
            "current_task": self.current_task_id,
            "current_task_age_s": (
                round(now - self._current_started_at, 1)
                if self._current_started_at and self.current_task_id else None
            ),
            "last_poll_age_s": (
                round(now - self._last_poll_at, 1) if self._last_poll_at else None
            ),
            "poll_seconds": self.poll_seconds,
        }

    async def run_forever(self) -> None:
        logger.info("Generation worker started (durable queue, single GPU lane).")
        while not self._stopping:
            self._last_poll_at = time.time()
            try:
                claimed = await asyncio.to_thread(self._claim_next)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Generation worker could not poll the queue: %s", exc)
                claimed = None

            if not claimed:
                await asyncio.sleep(self.poll_seconds)
                continue

            # A single malformed or orphaned task must not kill the single GPU
            # lane. Before this guard, one stale row (a deleted job) raised out of
            # `_run_one`, the worker task died silently, and every later song sat
            # in `queued` forever with a healthy `/health`.
            self.current_task_id = claimed.get("task_id")
            self._current_started_at = time.time()
            try:
                await self._run_one(claimed)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.failed += 1
                logger.exception("Generation worker failed on task %s", claimed.get("task_id"))
                try:
                    self._finish(claimed["task_id"], ok=False, error=str(exc)[:400])
                except Exception:  # pragma: no cover - defensive
                    logger.exception("Could not close task %s after failure", claimed.get("task_id"))
            finally:
                self.current_task_id = None
                self._current_started_at = None

    def start(self) -> asyncio.Task:
        if self._task and not self._task.done():
            return self._task
        self._stopping = False
        self._task = asyncio.create_task(self.run_forever())
        # The worker is referenced by the singleton, so a crashed task is never
        # garbage-collected and asyncio never logs its exception. Say it loudly.
        self._task.add_done_callback(self._log_unexpected_stop)
        return self._task

    @staticmethod
    def _log_unexpected_stop(task: asyncio.Task) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error("Generation worker stopped unexpectedly: %s", exc, exc_info=exc)

    async def stop(self) -> None:
        self._stopping = True
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._task = None


def requeue_interrupted(engine) -> int:
    """Restart recovery: `running` generation tasks become queued again.

    A crash mid-generation leaves the task `running`; the job itself is already
    marked INTERRUPTED by `recovery.recover_jobs`, so the task is closed honestly
    rather than re-running a half-finished song.
    """
    queue = DurableTaskQueue.get_instance()
    conn = queue._get_connection()
    try:
        # The generic recovery parks interrupted tasks at 'paused'; a music task
        # cannot resume mid-song, so close both states here.
        rows = conn.execute(
            "SELECT task_id FROM durable_tasks WHERE task_type = ? "
            "AND status IN ('running', 'paused')",
            (MUSIC_TASK_TYPE,),
        ).fetchall()
        for row in rows:
            queue.update_task(row["task_id"], status="error",
                              error="Interrupted by server restart.")
    finally:
        conn.close()
    if rows:
        logger.warning("Closed %d interrupted generation task(s) at boot.", len(rows))

    # Queued tasks whose job vanished (or already ended) can never run. They used
    # to be claimed one by one, and one orphan used to kill the worker; close them
    # in one bounded pass so a stale queue cannot clog the lane at boot.
    swept = 0
    if engine is not None:
        try:
            from sqlmodel import Session

            from app.main import get_job_by_id  # local import avoids a cycle
            from app.models import JobStatus

            terminal = {
                JobStatus.COMPLETED, JobStatus.FAILED,
                JobStatus.CANCELLED, JobStatus.INTERRUPTED,
            }
            with queue._connection() as conn:
                pending = conn.execute(
                    "SELECT task_id, payload FROM durable_tasks "
                    "WHERE task_type = ? AND status = 'queued' LIMIT 500",
                    (MUSIC_TASK_TYPE,),
                ).fetchall()
            for row in pending:
                try:
                    payload = json.loads(row["payload"] or "{}")
                    job_id = payload.get("job_id")
                    if not job_id:
                        queue.update_task(row["task_id"], status="error",
                                          error="Task payload has no job_id")
                        swept += 1
                        continue
                    with Session(engine) as session:
                        job = get_job_by_id(session, job_id)
                    if job is None:
                        queue.update_task(row["task_id"], status="error",
                                          error="Job row no longer exists")
                        swept += 1
                    elif job.status in terminal:
                        queue.update_task(row["task_id"], status="completed", progress=100,
                                          message="Job already terminal; nothing to run.")
                        swept += 1
                except Exception as exc:  # pragma: no cover - defensive
                    logger.debug("Queued task sweep skipped %s: %s", row["task_id"], exc)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Queued task sweep skipped: %s", exc)
    if swept:
        logger.warning("Closed %d queued generation task(s) whose job was gone or terminal.", swept)

    return len(rows) + swept
