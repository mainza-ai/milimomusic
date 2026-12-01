"""Phase 2 spine tests: queue integrity, recovery policy, schema authority.

These pin the behaviours that made "did my job survive a crash?" unanswerable:
a leaked fd per queue update, non-atomic task updates, three divergent recovery
policies, and a schema with no version.
"""

from __future__ import annotations

import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlmodel import Session

from app.core import recovery
from app.core.task_queue import DurableTaskQueue
from app.models import Job, JobStatus


@pytest.fixture()
def queue(tmp_path):
    return DurableTaskQueue(db_path=str(tmp_path / "tasks.db"))


def test_queue_does_not_leak_connections(queue):
    """`with sqlite3.connect(...)` commits but never closes — one fd per update."""
    task = queue.enqueue_task("t-leak", "video", payload={"a": 1})
    assert task is not None

    before = _open_fd_count()
    for i in range(60):
        queue.update_task("t-leak", progress=i)
        queue.get_task("t-leak")
    after = _open_fd_count()

    # A leak of 120 fds would be obvious; allow a little noise from the runtime.
    assert after - before < 15, f"file descriptors grew from {before} to {after}"


def _open_fd_count() -> int:
    try:
        return len(os.listdir("/dev/fd"))
    except OSError:  # pragma: no cover - non-POSIX
        return 0


def test_enqueue_is_idempotent(queue):
    queue.enqueue_task("dup", "video", payload={"v": 1})
    queue.update_task("dup", progress=42, status="running")
    again = queue.enqueue_task("dup", "video", payload={"v": 2})

    assert again is not None
    assert again.progress == 42, "a duplicate enqueue must not reset progress"
    assert again.status == "running"
    assert again.payload.get("v") == 1, "existing payload must survive"


def test_update_task_preserves_payload_merge(queue):
    queue.enqueue_task("p", "video", payload={"a": 1})
    queue.update_task("p", payload_updates={"b": 2})
    task = queue.get_task("p")
    assert task.payload == {"a": 1, "b": 2}


def test_fail_task_sets_terminal_state(queue):
    queue.enqueue_task("f", "video", payload={})
    task = queue.fail_task("f", "boom")
    assert task.status == "error"
    assert task.error == "boom"


# ── recovery policy ─────────────────────────────────────────────────────────

def test_queued_jobs_survive_restart():
    """The old reconciler failed QUEUED jobs, destroying work nobody had started."""
    from app.main import engine

    job_id = uuid.uuid4()
    with Session(engine) as session:
        session.add(Job(id=job_id, prompt="queued probe", status=JobStatus.QUEUED))
        session.commit()

    recovery.recover_jobs(engine)

    with Session(engine) as session:
        job = session.get(Job, job_id)
        assert job.status == JobStatus.QUEUED, "queued work must be preserved for re-dispatch"
        session.delete(job)
        session.commit()


def test_in_flight_jobs_are_marked_interrupted():
    from app.main import engine

    job_id = uuid.uuid4()
    with Session(engine) as session:
        session.add(Job(id=job_id, prompt="running probe", status=JobStatus.PROCESSING))
        session.commit()

    recovery.recover_jobs(engine)

    with Session(engine) as session:
        job = session.get(Job, job_id)
        assert job.status == JobStatus.INTERRUPTED
        assert "cannot be resumed" in (job.error_msg or "")
        session.delete(job)
        session.commit()


def test_stalled_job_sweeper_marks_wedged_jobs_failed():
    """A wedged model call must not hold the GPU lane forever."""
    from app.main import engine

    job_id = uuid.uuid4()
    old = datetime.now(timezone.utc) - timedelta(hours=2)
    with Session(engine) as session:
        session.add(Job(
            id=job_id,
            prompt="stalled probe",
            status=JobStatus.PROCESSING,
            last_heartbeat_at=old,
            updated_at=old,
        ))
        session.commit()

    stalled = recovery.sweep_stalled_jobs(engine, max_stall_seconds=60)
    assert str(job_id) in stalled

    with Session(engine) as session:
        job = session.get(Job, job_id)
        assert job.status == JobStatus.FAILED
        assert "Stalled" in (job.error_msg or "")
        session.delete(job)
        session.commit()


def test_fresh_heartbeat_is_not_swept():
    from app.main import engine

    job_id = uuid.uuid4()
    with Session(engine) as session:
        session.add(Job(
            id=job_id, prompt="alive probe", status=JobStatus.PROCESSING,
            last_heartbeat_at=datetime.now(timezone.utc),
        ))
        session.commit()

    assert str(job_id) not in recovery.sweep_stalled_jobs(engine, max_stall_seconds=3600)

    with Session(engine) as session:
        job = session.get(Job, job_id)
        session.delete(job)
        session.commit()


# ── schema authority ────────────────────────────────────────────────────────

def test_alembic_is_the_schema_authority():
    """The DB must be versioned, and the hot-path indexes must exist."""
    from app.main import engine

    with Session(engine) as session:
        version = session.exec(_text("SELECT version_num FROM alembic_version")).first()
        indexes = [r[0] for r in session.exec(_text(
            "SELECT name FROM sqlite_master WHERE type='index'"
        )).all()]

    assert version, "alembic_version is empty: the database is outside migration control"
    for required in ("ix_job_status_created", "ix_job_created_at", "ix_job_session_id"):
        assert required in indexes, f"missing index {required}"


def _text(sql):
    from sqlalchemy import text

    return text(sql)


def test_new_job_columns_exist():
    from app.main import engine

    with Session(engine) as session:
        cols = {r[1] for r in session.exec(_text("PRAGMA table_info(job)")).all()}
    for required in ("provenance_json", "quality", "last_heartbeat_at", "attempts", "max_attempts"):
        assert required in cols, f"job.{required} missing — migration 0003 did not apply"


def test_duplicate_playlist_membership_is_rejected():
    """A unique index now backs the rule instead of handler-side luck."""
    from app.main import engine

    with Session(engine) as session:
        idx = {r[0] for r in session.exec(_text(
            "SELECT name FROM sqlite_master WHERE type='index'"
        )).all()}
    assert "ux_playlist_track" in idx
    assert "ux_agent_assignment_role" in idx


def test_owner_id_is_present_and_stamped():
    """D2: every job row is owned, so a hosted mode is a migration not a rewrite."""
    from app.main import engine
    from app.models import Job
    import uuid as _uuid

    job_id = _uuid.uuid4()
    with Session(engine) as session:
        session.add(Job(id=job_id, prompt="owner probe", status=JobStatus.QUEUED))
        session.commit()
        job = session.get(Job, job_id)
        assert job.owner_id == "local"
        session.delete(job)
        session.commit()


def test_scoped_helper_is_a_noop_for_the_local_owner():
    from sqlmodel import select

    from app.core.sharing import owner_id, scoped
    from app.main import engine
    from app.models import Job

    assert owner_id() == "local"
    with Session(engine) as session:
        statement = scoped(select(Job), Job)
        # The statement must still execute (no schema assumptions).
        session.exec(statement).all()


# ── soft delete (plan 2.11) ────────────────────────────────────────────────

def test_delete_is_soft_by_default(client):
    """A mistaken DELETE must be recoverable; ?purge=true is the explicit erase."""
    import uuid as _uuid

    from app.main import engine
    from app.models import Job

    job_id = _uuid.uuid4()
    with Session(engine) as session:
        session.add(Job(id=job_id, prompt="soft delete probe", status=JobStatus.COMPLETED))
        session.commit()

    res = client.request("DELETE", f"/jobs/{job_id}")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["soft"] is True

    with Session(engine) as session:
        job = session.get(Job, job_id)
        assert job is not None, "the row must survive a soft delete"
        assert job.deleted_at is not None

    # It must disappear from history.
    history = client.get("/history?limit=200").json()
    assert all(str(j.get("id")).replace("-", "") != job_id.hex for j in history)


def test_purge_removes_the_row(client):
    import uuid as _uuid

    from app.main import engine
    from app.models import Job

    job_id = _uuid.uuid4()
    with Session(engine) as session:
        session.add(Job(id=job_id, prompt="purge probe", status=JobStatus.COMPLETED))
        session.commit()

    res = client.request("DELETE", f"/jobs/{job_id}?purge=true")
    assert res.status_code == 200, res.text

    with Session(engine) as session:
        assert session.get(Job, job_id) is None


# ── durable generation worker (plan 2.1) ───────────────────────────────────

def test_generation_enqueues_a_durable_task(queue, monkeypatch):
    """A generation job must survive a crash between commit and pickup."""
    import app.core.worker as worker_mod

    monkeypatch.setattr(worker_mod.DurableTaskQueue, "get_instance",
                        classmethod(lambda cls, db_path=None: queue))

    task_id = worker_mod.GenerationWorker.enqueue("job-abc", {"prompt": "x", "duration_ms": 5000})
    assert task_id == "gen_job-abc"

    stored = queue.get_task(task_id)
    assert stored is not None
    assert stored.task_type == worker_mod.MUSIC_TASK_TYPE
    assert stored.status == "queued"
    assert stored.payload["job_id"] == "job-abc"


def test_worker_claims_each_task_once(queue, monkeypatch):
    import app.core.worker as worker_mod

    monkeypatch.setattr(worker_mod.DurableTaskQueue, "get_instance",
                        classmethod(lambda cls, db_path=None: queue))
    worker = worker_mod.GenerationWorker(engine=None, poll_seconds=0)

    worker_mod.GenerationWorker.enqueue("job-1", {"prompt": "a"})
    worker_mod.GenerationWorker.enqueue("job-2", {"prompt": "b"})

    first = worker._claim_next()
    second = worker._claim_next()
    third = worker._claim_next()

    assert first and second
    assert first["payload"]["job_id"] != second["payload"]["job_id"]
    assert third is None, "a claimed task must not be handed out twice"


def test_cancelled_job_is_not_executed(queue, monkeypatch):
    """A job cancelled while queued must not start when the worker reaches it."""
    import uuid as _uuid

    import app.core.worker as worker_mod
    from app.main import engine
    from app.models import Job

    monkeypatch.setattr(worker_mod.DurableTaskQueue, "get_instance",
                        classmethod(lambda cls, db_path=None: queue))
    worker = worker_mod.GenerationWorker(engine=engine, poll_seconds=0)

    job_id = _uuid.uuid4()
    with Session(engine) as session:
        session.add(Job(id=job_id, prompt="queued then cancelled", status=JobStatus.CANCELLED))
        session.commit()

    worker_mod.GenerationWorker.enqueue(job_id.hex, {"prompt": "x"})
    claimed = worker._claim_next()
    assert claimed is not None

    import asyncio as _asyncio
    _asyncio.get_event_loop_policy().new_event_loop().run_until_complete(worker._run_one(claimed))

    stored = queue.get_task(claimed["task_id"])
    assert stored.status == "completed", "the task should close without running the pipeline"

    with Session(engine) as session:
        job = session.get(Job, job_id)
        session.delete(job)
        session.commit()


def test_interrupted_generation_tasks_are_closed(queue, monkeypatch):
    """A music task cannot resume mid-song; boot recovery must close it honestly."""
    import app.core.worker as worker_mod

    monkeypatch.setattr(worker_mod.DurableTaskQueue, "get_instance",
                        classmethod(lambda cls, db_path=None: queue))

    worker_mod.GenerationWorker.enqueue("job-x", {"prompt": "x"})
    queue.update_task("gen_job-x", status="paused", message="Interrupted by system restart.")

    closed = worker_mod.requeue_interrupted(engine=None)
    assert closed == 1
    assert queue.get_task("gen_job-x").status == "error"


def test_orphaned_music_task_is_closed_and_the_lane_keeps_moving(queue, monkeypatch):
    """A queued task whose job vanished must fail *that task*, not the worker.

    Regression (2026-12-01): a stale probe row was claimed at boot, the job lookup
    raised, the unhandled exception killed the generation task, and every later
    song stayed `queued` while `/health` reported a healthy server.
    """
    import asyncio as _asyncio
    import uuid as _uuid

    import app.core.worker as worker_mod
    from app.main import engine

    monkeypatch.setattr(worker_mod.DurableTaskQueue, "get_instance",
                        classmethod(lambda cls, db_path=None: queue))
    worker = worker_mod.GenerationWorker(engine=engine, poll_seconds=0)

    missing = _uuid.uuid4().hex
    worker_mod.GenerationWorker.enqueue(missing, {"prompt": "gone", "duration_ms": 5000})
    claimed = worker._claim_next()
    assert claimed is not None

    _asyncio.run(worker._run_one(claimed))

    stored = queue.get_task(claimed["task_id"])
    assert stored.status == "error"
    assert "no longer exists" in (stored.error or "")

    # The lane is free: the next queued task can be claimed.
    worker_mod.GenerationWorker.enqueue("job-next", {"prompt": "next"})
    assert worker._claim_next() is not None


def test_a_failing_job_lookup_does_not_escape_the_worker(queue, monkeypatch):
    import asyncio as _asyncio
    import uuid as _uuid

    import app.core.worker as worker_mod
    import app.main as main_mod
    from app.main import engine

    monkeypatch.setattr(worker_mod.DurableTaskQueue, "get_instance",
                        classmethod(lambda cls, db_path=None: queue))
    worker = worker_mod.GenerationWorker(engine=engine, poll_seconds=0)

    job_id = _uuid.uuid4()
    worker_mod.GenerationWorker.enqueue(job_id.hex, {"prompt": "x"})
    claimed = worker._claim_next()
    assert claimed is not None

    def boom(_session, _job_id):
        raise RuntimeError("database went away")

    monkeypatch.setattr(main_mod, "get_job_by_id", boom)
    _asyncio.run(worker._run_one(claimed))          # must not raise

    stored = queue.get_task(claimed["task_id"])
    assert stored.status == "error"
    assert "lookup failed" in (stored.error or "").lower()


def test_the_worker_survives_a_task_that_raises(queue, monkeypatch):
    import asyncio as _asyncio

    import app.core.worker as worker_mod

    monkeypatch.setattr(worker_mod.DurableTaskQueue, "get_instance",
                        classmethod(lambda cls, db_path=None: queue))
    worker = worker_mod.GenerationWorker(engine=None, poll_seconds=0)

    state = {"claims": 0}

    def claim_next():
        state["claims"] += 1
        if state["claims"] == 1:
            return {"task_id": "gen_boom", "payload": {"job_id": "job-boom"}}
        worker._stopping = True
        return None

    async def run_one(_claimed):
        raise RuntimeError("pipeline exploded")

    monkeypatch.setattr(worker, "_claim_next", claim_next)
    monkeypatch.setattr(worker, "_run_one", run_one)
    monkeypatch.setattr(worker, "_finish", lambda *a, **k: None)

    _asyncio.run(worker.run_forever())               # returns instead of dying

    assert state["claims"] >= 2, "a failure must not stop the consumer loop"


def test_hyphenated_job_ids_resolve_in_the_worker(queue, monkeypatch):
    """Hyphenated UUID strings raised inside session.get; the resolver handles them.

    Regression (2026-12-01): `/generate/music` enqueues `str(job.id)` (hyphenated),
    and `session.get(Job, "<uuid-with-dashes>")` raised AttributeError before the
    universal resolver ran.
    """
    import asyncio as _asyncio
    import uuid as _uuid

    import app.core.worker as worker_mod
    from app.main import engine
    from app.models import Job, JobStatus

    monkeypatch.setattr(worker_mod.DurableTaskQueue, "get_instance",
                        classmethod(lambda cls, db_path=None: queue))
    worker = worker_mod.GenerationWorker(engine=engine, poll_seconds=0)

    job_id = _uuid.uuid4()
    with Session(engine) as session:
        session.add(Job(id=job_id, prompt="hyphenated", status=JobStatus.CANCELLED))
        session.commit()

    worker_mod.GenerationWorker.enqueue(str(job_id), {"prompt": "x", "duration_ms": 5000})
    claimed = worker._claim_next()
    assert claimed is not None
    _asyncio.run(worker._run_one(claimed))

    stored = queue.get_task(claimed["task_id"])
    assert stored.status == "completed", stored.error

    with Session(engine) as session:
        session.delete(session.get(Job, job_id))
        session.commit()


def test_a_task_that_cannot_start_fails_its_job(queue, monkeypatch):
    """The job row must not stay `queued` when the task dies before the pipeline."""
    import asyncio as _asyncio
    import uuid as _uuid

    import app.core.worker as worker_mod
    from app.main import engine
    from app.models import Job, JobStatus

    monkeypatch.setattr(worker_mod.DurableTaskQueue, "get_instance",
                        classmethod(lambda cls, db_path=None: queue))
    worker = worker_mod.GenerationWorker(engine=engine, poll_seconds=0)

    job_id = _uuid.uuid4()
    with Session(engine) as session:
        session.add(Job(id=job_id, prompt="bad request", status=JobStatus.QUEUED))
        session.commit()

    worker_mod.GenerationWorker.enqueue(str(job_id),
                                        {"prompt": "x", "duration_ms": "not-a-number"})
    claimed = worker._claim_next()
    assert claimed is not None
    _asyncio.run(worker._run_one(claimed))

    assert queue.get_task(claimed["task_id"]).status == "error"
    with Session(engine) as session:
        job = session.get(Job, job_id)
        assert job.status == JobStatus.FAILED
        assert "Invalid stored request" in (job.error_msg or "")
        session.delete(job)
        session.commit()


def test_pipeline_accepts_a_hyphenated_job_id():
    """The worker stores ids as hyphenated strings; the GUID binder needs a UUID.

    Regression (2026-12-01): the pipeline claim raised
    `AttributeError: 'str' object has no attribute 'hex'` before generation began.
    """
    import asyncio as _asyncio
    import uuid as _uuid

    from app.main import engine
    from app.models import GenerationRequest, Job, JobStatus
    from app.orchestration.pipeline import pipeline_orchestrator
    from app.services.music_service import event_manager

    job_id = _uuid.uuid4()
    with Session(engine) as session:
        session.add(Job(id=job_id, prompt="cancelled before start",
                        status=JobStatus.CANCELLED))
        session.commit()

    req = GenerationRequest(prompt="x", duration_ms=5000)
    # Returns at the QUEUED claim (rowcount 0) instead of raising AttributeError.
    _asyncio.run(pipeline_orchestrator.run(str(job_id), req, engine, event_manager))

    with Session(engine) as session:
        job = session.get(Job, job_id)
        assert job.status == JobStatus.CANCELLED
        session.delete(job)
        session.commit()


def test_boot_sweep_closes_queued_tasks_whose_job_is_gone(queue, monkeypatch):
    """A stale queued row must not be handed to the lane after a restart."""
    import uuid as _uuid

    import app.core.worker as worker_mod
    from app.main import engine

    monkeypatch.setattr(worker_mod.DurableTaskQueue, "get_instance",
                        classmethod(lambda cls, db_path=None: queue))

    missing = _uuid.uuid4().hex
    worker_mod.GenerationWorker.enqueue(missing, {"prompt": "gone", "duration_ms": 5000})

    closed = worker_mod.requeue_interrupted(engine)

    assert closed >= 1
    stored = queue.get_task(f"gen_{missing}")
    assert stored.status == "error"
    assert "no longer exists" in (stored.error or "")
