import asyncio
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# Anchor the working directory to the backend root so all relative artifact paths
# (generated_audio/, data/, llm_config.json, database.db) resolve consistently and the
# /audio static mount + exports work regardless of where uvicorn was launched from.
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sys
from pathlib import Path
_repo_root = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).parent
_muscriptor_path = str(_repo_root / "muscriptor")
_mulacover_path = str(_repo_root / "mulacover" / "src")
if _muscriptor_path not in sys.path:
    sys.path.insert(0, _muscriptor_path)
if _mulacover_path not in sys.path:
    sys.path.insert(0, _mulacover_path)

import logging
logger = logging.getLogger("milimo.main")
import io
import zipfile
import json
import re
import time
import shutil
import threading
import uuid
from pathlib import Path
from datetime import datetime, timedelta, timezone
from contextlib import asynccontextmanager

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] %(name)s: %(message)s',
    datefmt='%H:%M:%S'
)

logging.getLogger("multipart").setLevel(logging.WARNING)
# Access logging is ON: the previous version silenced it entirely, so nothing
# recorded what the API served. One structured line per request, with a
# correlation id the client can quote.
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)  # replaced by RequestContextMiddleware
from app.core.observability import RequestContextMiddleware, configure_logging
configure_logging()
logging.getLogger("uvicorn.error").setLevel(logging.INFO)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks, UploadFile, File, Form, Body, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlmodel import SQLModel, Session, create_engine, select, or_, text
from typing import List, Optional, Dict, Any, Sequence
from uuid import UUID

from app.core.hardware_lock import GlobalHardwareCoordinator
from app.services.music_service import music_service, event_manager
from app.services.llm_service import LLMService
from app.services.model_manager import model_manager
from app.services.voice_service import voice_service
from app.transcription.muscriptor_provider import muscriptor_provider
from app.transcription.real_separator import separate_sources
from app.transcription.instrument_stems import render_instrument_parts
from app.transcription.mastering import master_track
from app.transcription.karaoke import lyric_sync_engine, _resolve_audio_file
from app.providers.registry import provider_registry
from app.models import (
    Job,
    JobStatus,
    JobUpdate,
    ShareRequest,
    StoryboardRequest,
    WorkspaceSessionRequest,
    GalleryRouteRequest,
    PlaylistTrackRequest,
    ProjectTrackRequest,
    ReleaseTrackAttachRequest,
    ReleaseTrackOrderRequest,
    ProduceReleaseRequest,
    CommitVocalRequest,
    VoiceConvertRequest,
    RetakeClipRequest,
    EditorRetakeRequest,
    ActiveModelRequest,
    ProfileCoverRequest,
    AgentResumeRequest,
    VideoStoryboardRequest,
    VideoRenderRequestModel,
    ActiveVideoEngineRequest,
    EditorProjectRequest,
    DEFAULT_SESSION_TITLE,
    validate_display_name,
    GenerationRequest,
    LyricsRequest,
    LyricsChatRequest,
    EnhancePromptRequest,
    RewriteCaptionRequest,
    InspirationRequest,
    LLMConfigUpdate,
    ProviderConfig,
    VoiceProfileCreate,
    MasteringRequest,
    Project,
    ProjectCreate,
    ProjectUpdate,
    Session as StudioSession,
    SessionCreate,
    SessionUpdate,
    SessionMessage,
    SessionMessageCreate,
    CoverPromptRequest,
    CoverImageRequest,
    JobCoverGenerateRequest,
    ArtistProfile,
    ArtistProfileCreate,
    ArtistProfileUpdate,
    AgentAssignment,
    AgentAssignmentSet,
    AgentAssignmentCreate,
    Release,
    ReleaseCreate,
    ReleaseUpdate,
    AgentRun,
    AgentRunRequest,
    Playlist,
    PlaylistTrack,
    PlaylistCreate,
    PlaylistUpdate,
    StudioUserProfile,
    StudioUserProfileUpdate,
    VideoPlanRequest,
    VideoRenderRequest,
    LyricVideoRequest,
    DirectorTreatmentRequest,
    ReimagineSceneRequest,
    KeyframesRequest,
    SceneRegenerateRequest,
    CoverGenerationRequest,
    LeadSheetExtractRequest,
    TrackExtendRequest,
    TrackInpaintRequest,
    VisualAsset,
    VisualAssetCreate,
    VisualAssetUpdate
)
from app.agents.registry import AGENTS, get_agent, list_agents
from app.agents.runtime.context import RunContext
from app.agents.runtime.overrides import resolve_artist_grounding
from app.agents.runtime.policy import ResiliencePolicy
from app.core.llm_contracts import (
    AllProvidersFailedError,
    LLMAuthError,
    LLMBadModelError,
    LLMParseError,
    LLMQuotaError,
    LLMTimeoutError,
    LLMUpstreamError,
)

from sqlalchemy import event, func

from app.release_state import (
    ACTIVE_RUN_STATUSES,
    resolve_track_rows,
    transition_release,
)

# Database
sqlite_file_name = os.environ.get("MILIMO_DB_NAME", "jobs.db")
sqlite_url = os.environ.get("MILIMO_DATABASE_URL", f"sqlite:///{sqlite_file_name}")
engine = create_engine(
    sqlite_url,
    connect_args={"check_same_thread": False, "timeout": 15},
)


@event.listens_for(engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA busy_timeout=10000")
    # A checkpoint makes WAL space reusable but does not shrink the file; this caps it
    # at 64 MiB so one long-lived reader cannot grow it without bound.
    cursor.execute("PRAGMA journal_size_limit=67108864")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def create_db_and_tables():
    """Bring the database to the current schema.

    Migrations are now versioned (Alembic). The legacy `create_all` + ad-hoc
    `ALTER TABLE` path below is retained **only** as a fallback for environments
    where Alembic cannot run, and it logs loudly when it is used.
    """
    from app.core.migrations import ensure_schema

    ensure_schema(engine, fallback_create_all=_legacy_create_db_and_tables)


def _legacy_create_db_and_tables():
    logger.warning(
        "Using the legacy schema bootstrap (create_all + column patch). "
        "Run `alembic upgrade head` to bring this database under version control."
    )
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        session.exec(text("PRAGMA journal_mode=WAL;"))
        session.exec(text("PRAGMA foreign_keys=ON;"))
        
        # Automatic Migration: check and add missing columns to job table
        existing_cols = {row[1] for row in session.exec(text("PRAGMA table_info(job);")).all()}
        # Index backfill: fresh DBs get these via SQLModel index=True, but
        # pre-existing tables only ever received the COLUMNS — queries filtering
        # release_id/artist_profile_id would table-scan forever.
        for index_stmt in (
            "CREATE INDEX IF NOT EXISTS ix_job_release_id ON job (release_id)",
            "CREATE INDEX IF NOT EXISTS ix_job_artist_profile_id ON job (artist_profile_id)",
        ):
            session.exec(text(index_stmt))
        new_columns = {
            "model_provider": "VARCHAR",
            "llm_model": "VARCHAR",
            "parent_job_id": "VARCHAR",
            "temperature": "FLOAT",
            "cfg_scale": "FLOAT",
            "topk": "INTEGER",
            "cover_image_path": "VARCHAR",
            "image_prompt": "VARCHAR",
            "midi_path": "VARCHAR",
            "musicxml_path": "VARCHAR",
            "notes_json": "TEXT",
            "stems_json": "TEXT",
            "beat_grid_json": "TEXT",
            "timed_lyrics_json": "TEXT",
            "structured_caption_json": "TEXT",
            "voice_profile_id": "VARCHAR",
            "project_id": "VARCHAR",
            "session_id": "VARCHAR",
            "artist_profile_id": "VARCHAR",
            "release_id": "VARCHAR",
            "mastered_path": "TEXT",
            "is_cover": "BOOLEAN DEFAULT 0",
            "cover_mode": "VARCHAR",
            "ref_audio_path": "VARCHAR",
            "melody_midi_path": "VARCHAR",
            "chord_midi_path": "VARCHAR",
            "drum_midi_path": "VARCHAR",
            "bpm": "FLOAT",
            "is_extension": "BOOLEAN DEFAULT 0",
            "is_repair": "BOOLEAN DEFAULT 0",
            "extend_from_sec": "FLOAT",
            "extension_mode": "VARCHAR",
            "tail_lyrics_ok": "BOOLEAN",
            "replay_verified": "BOOLEAN",
            "model_prompt": "TEXT",
            "model_lyrics": "TEXT",
            "video_path": "VARCHAR",
            "video_config_json": "TEXT",
            "provenance_json": "TEXT",
            "quality": "VARCHAR",
            "last_heartbeat_at": "DATETIME",
            "attempts": "INTEGER DEFAULT 0",
            "max_attempts": "INTEGER DEFAULT 2",
            "session_state_json": "TEXT",
            "owner_id": "VARCHAR DEFAULT 'local'",
            "deleted_at": "DATETIME"
        }
        for col, col_type in new_columns.items():
            if col not in existing_cols:
                try:
                    session.exec(text(f"ALTER TABLE job ADD COLUMN {col} {col_type};"))
                except Exception as e:
                    logger.warning(f"Migration notice for job.{col}: {e}")
        # Automatic Migration for project table
        existing_proj_cols = {row[1] for row in session.exec(text("PRAGMA table_info(project);")).all()}
        proj_columns = {
            "cover_image_path": "VARCHAR",
            "image_prompt": "VARCHAR"
        }
        for col, col_type in proj_columns.items():
            if col not in existing_proj_cols:
                try:
                    session.exec(text(f"ALTER TABLE project ADD COLUMN {col} {col_type};"))
                except Exception as e:
                    logger.warning(f"Migration notice for project.{col}: {e}")
        # Automatic Migration for agentrun table (orchestration columns)
        existing_run_cols = {row[1] for row in session.exec(text("PRAGMA table_info(agentrun);")).all()}
        run_columns = {
            "parent_run_id": "VARCHAR",
            "state_json": "TEXT DEFAULT '{}'",
            "progress": "INTEGER DEFAULT 0",
            "budget_json": "TEXT DEFAULT '{}'",
            "release_id": "VARCHAR",
        }
        for col, col_type in run_columns.items():
            if col not in existing_run_cols:
                try:
                    session.exec(text(f"ALTER TABLE agentrun ADD COLUMN {col} {col_type};"))
                except Exception as e:
                    logger.warning(f"Migration notice for agentrun.{col}: {e}")
        # Backfill: legacy album/retry runs carried release_id only inside
        # input_json. Promote it to the indexed column, then index it.
        session.exec(text(
            "UPDATE agentrun SET release_id = json_extract(input_json, '$.release_id') "
            "WHERE release_id IS NULL AND json_extract(input_json, '$.release_id') IS NOT NULL"
        ))
        session.exec(text("CREATE INDEX IF NOT EXISTS ix_agentrun_release_id ON agentrun (release_id)"))

        # Automatic Migration for release table (curation columns)
        existing_rel_cols = {row[1] for row in session.exec(text("PRAGMA table_info(release);")).all()}
        release_columns = {
            "track_order_json": "TEXT DEFAULT '[]'",
            "cover_image_path": "VARCHAR",
        }
        for col, col_type in release_columns.items():
            if col not in existing_rel_cols:
                try:
                    session.exec(text(f"ALTER TABLE release ADD COLUMN {col} {col_type};"))
                except Exception as e:
                    logger.warning(f"Migration notice for release.{col}: {e}")
        # Automatic Migration for artistprofile table (identity columns)
        existing_prof_cols = {row[1] for row in session.exec(text("PRAGMA table_info(artistprofile);")).all()}
        profile_columns = {
            "lore_json": "TEXT DEFAULT '{}'",
            "default_provider": "VARCHAR",
            "default_model": "VARCHAR",
            "voice_profile_id": "VARCHAR",
        }
        for col, col_type in profile_columns.items():
            if col not in existing_prof_cols:
                try:
                    session.exec(text(f"ALTER TABLE artistprofile ADD COLUMN {col} {col_type};"))
                except Exception as e:
                    logger.warning(f"Migration notice for artistprofile.{col}: {e}")
        # visualasset.engine — records what actually rendered each image.
        existing_va_cols = {row[1] for row in session.exec(text("PRAGMA table_info(visualasset);")).all()}
        if existing_va_cols and "engine" not in existing_va_cols:
            try:
                session.exec(text("ALTER TABLE visualasset ADD COLUMN engine VARCHAR;"))
            except Exception as e:
                logger.warning(f"Migration notice for visualasset.engine: {e}")
        session.commit()

        # Automatic Normalization for job IDs (SQLite stores UUID as TEXT, SQLAlchemy GUID expects canonical 32-hex)
        try:
            hyphen_jobs = session.exec(text("SELECT id FROM job WHERE length(id) = 36 AND id LIKE '%-%';")).all()
            for row in hyphen_jobs:
                old_id = row[0]
                new_id = old_id.replace("-", "")
                session.exec(text("UPDATE job SET id = :new WHERE id = :old;").params(new=new_id, old=old_id))
                session.exec(text("UPDATE session SET active_job_id = :new WHERE active_job_id = :old;").params(new=new_id, old=old_id))
                session.exec(text("UPDATE sessionmessage SET generated_job_id = :new WHERE generated_job_id = :old;").params(new=new_id, old=old_id))
                session.exec(text("UPDATE playlisttrack SET job_id = :new WHERE job_id = :old;").params(new=new_id, old=old_id))
                session.exec(text("UPDATE job SET parent_job_id = :new WHERE parent_job_id = :old;").params(new=new_id, old=old_id))
            if hyphen_jobs:
                session.commit()
                logger.info(f"Normalized {len(hyphen_jobs)} hyphenated job ID(s) in SQLite to canonical 32-hex.")
        except Exception as e:
            logger.warning(f"Job ID normalization check skipped: {e}")

        # Synchronize static storage artifacts between backend/ and canonical root directories
        try:
            if backend_covers_dir.exists() and covers_dir != backend_covers_dir:
                for item in backend_covers_dir.iterdir():
                    if item.is_file() and not item.name.startswith("."):
                        target = covers_dir / item.name
                        if not target.exists():
                            try:
                                shutil.copy2(item, target)
                            except Exception:
                                pass
            if backend_audio_dir.exists() and gen_audio_dir != backend_audio_dir:
                for item in backend_audio_dir.iterdir():
                    if item.is_file() and not item.name.startswith("."):
                        target = gen_audio_dir / item.name
                        if not target.exists():
                            try:
                                shutil.copy2(item, target)
                            except Exception:
                                pass
        except Exception as e:
            logger.warning(f"Storage synchronization notice: {e}")


def reconcile_orphan_agent_runs() -> int:
    """Deprecated shim: use `app.core.recovery.recover_agent_runs`."""
    from app.core import recovery as recovery_mod
    return recovery_mod.recover_agent_runs(engine)["interrupted"]


def reconcile_orphan_jobs() -> int:
    """Deprecated shim: use `app.core.recovery.recover_jobs`.

    Kept because tests and tooling import it. The policy lives in one place now.
    """
    from app.core import recovery as recovery_mod
    return recovery_mod.recover_jobs(engine)["interrupted"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not acquire_instance_lock():
        # Another live backend owns the GPU/DB. Hard-fail the boot.
        import sys as _sys
        _sys.stderr.write("REFUSING TO START: another instance holds the lock.\n")
        os._exit(3)

    create_db_and_tables()
    # One recovery policy for jobs, durable tasks and agent runs.
    from app.core import recovery as recovery_mod
    recovery_mod.recover_on_boot(engine)

    # Cap MLX's buffer pool once at boot (0 disables). Without a cap the pool grows to
    # the machine's limit and RSS never falls after a model unload.
    try:
        from app.core.memory import configure_mlx_cache_limit

        configure_mlx_cache_limit()
    except Exception as _mem_err:  # pragma: no cover - best effort
        logger.debug(f"MLX cache limit not applied: {_mem_err}")

    # Warm the model catalogue in the background: the first /models/tree or
    # /videos/models request otherwise pays a ~1.1 s filesystem scan (perf phase).
    async def _warm_model_tree():
        try:
            from app.services.model_manager import model_manager as _mm

            await asyncio.to_thread(_mm.get_model_tree)
            logger.info("Model catalogue warmed")
        except Exception as _warm_err:  # pragma: no cover - best effort
            logger.debug(f"Model catalogue warm-up skipped: {_warm_err}")

    asyncio.create_task(_warm_model_tree())

    # Render takes that were in flight when the process died (plan 7.28).
    try:
        from app.services.video import takes as _takes

        with Session(engine) as _session:
            _takes.reconcile_stale_renders(_session)
    except Exception as _render_reconcile_err:  # pragma: no cover - defensive
        logger.warning(f"Video render reconciliation skipped: {_render_reconcile_err}")

    # Stuck-job sweeper: a wedged model call must not hold the GPU lane forever.
    async def _stall_sweeper():
        interval = int(os.environ.get("MILIMO_STALL_SWEEP_SECONDS", "120"))
        max_stall = int(os.environ.get("MILIMO_STALL_AFTER_SECONDS", "900"))
        while True:
            try:
                await asyncio.sleep(max(30, interval))
                await asyncio.to_thread(recovery_mod.sweep_stalled_jobs, engine, max_stall)
                # Render takes have their own timeout: a wedged export would
                # otherwise sit in `rendering` for the life of the process.
                try:
                    from app.services.video import takes as _takes

                    render_stall = int(os.environ.get("MILIMO_RENDER_STALL_SECONDS", "3600"))
                    with Session(engine) as _s:
                        await asyncio.to_thread(_takes.sweep_stalled_renders, _s, render_stall)
                except Exception as _render_sweep_err:  # pragma: no cover - defensive
                    logger.debug(f"Render stall sweep skipped: {_render_sweep_err}")

                # Memory trend (plan 10.8) + WAL truncation (plan 10.7). Both are
                # cheap and both answer "is something growing?".
                try:
                    from app.core.memory_guard import sample as _mem_sample

                    await asyncio.to_thread(_mem_sample)
                except Exception as _mem_sweep_err:  # pragma: no cover - defensive
                    logger.debug(f"Memory sample skipped: {_mem_sweep_err}")
                try:
                    from app.core.storage_gc import checkpoint_wal as _checkpoint

                    await asyncio.to_thread(_checkpoint)
                except Exception as _wal_sweep_err:  # pragma: no cover - defensive
                    logger.debug(f"WAL checkpoint skipped: {_wal_sweep_err}")
            except asyncio.CancelledError:
                raise
            except Exception as _sweep_err:  # pragma: no cover - defensive
                logger.warning(f"Stall sweeper error: {_sweep_err}")

    _sweeper_task = asyncio.create_task(_stall_sweeper())

    # Durable generation worker: survives restarts via the queue.
    from app.core.worker import GenerationWorker, requeue_interrupted
    requeue_interrupted(engine)
    _generation_worker = GenerationWorker.get_instance(engine)
    _generation_worker.start()
    try:
        _retention_days = int(os.environ.get("MILIMO_RUN_RETENTION_DAYS", "30"))
    except ValueError:
        _retention_days = 30
    if _retention_days > 0:
        pruned = prune_agent_runs(_retention_days)
        if pruned:
            logger.info(f"Ledger retention: pruned {pruned} run(s) older than {_retention_days}d.")
    from app.core.storage_gc import start_storage_gc, stop_storage_gc
    start_storage_gc()
    await music_service.initialize()
    try:
        yield
    finally:
        stop_storage_gc()
        await _generation_worker.stop()
        _sweeper_task.cancel()
        try:
            await _sweeper_task
        except (asyncio.CancelledError, Exception):
            pass
    run_registry.shutdown_all()
    active = music_service.shutdown_all()
    if active:
        logger.warning(f"{active} generation(s) were still active at shutdown; "
                       "their threads cannot be preempted mid-inference — outputs "
                       "will be discarded by terminal-state guards.")
    event_manager.shutdown()
    release_instance_lock()


from app.core.security import require_auth, SecurityGate
from app.core.instance_lock import acquire_instance_lock, release_instance_lock
from app.agents.orchestrator import RunRegistry
from app.core.ratelimit import enforce_rate_limit
run_registry = RunRegistry()

# Strong references to fire-and-forget tasks. Python GC can collect an
# unreferenced task MID-FLIGHT — album runs would vanish nondeterministically.
_background_tasks: set = set()


def spawn_background_task(coro) -> asyncio.Task:
    task = asyncio.get_running_loop().create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task
app = FastAPI(lifespan=lifespan, title="Milimo Music v2 API — AI Music Production DAW",
              dependencies=[Depends(require_auth)])

# ── Security posture (Phase 1) ──────────────────────────────────────────────
# Auth: optional bearer token via MILIMO_AUTH_TOKEN. Unset = open localhost dev.
# CORS: explicit allowlist from MILIMO_CORS_ORIGINS; sane localhost default
# WITHOUT credentials (the wildcard+credentials combo was spec-invalid).
_cors_env = (os.environ.get("MILIMO_CORS_ORIGINS") or "").strip()
if _cors_env:
    _cors_origins = [o.strip() for o in _cors_env.split(",") if o.strip()]
    _cors_credentials = True
else:
    _cors_origins = [
        "http://localhost:5173", "http://localhost:4173", "http://localhost:3000",
        "http://127.0.0.1:5173", "http://127.0.0.1:4173", "http://127.0.0.1:3000",
    ]
    _cors_credentials = True

# Applied to the *entire* ASGI surface, so `app.mount()` sub-apps (/stems,
# /generated_audio) can no longer escape authentication. Registered before CORS
# so CORS is added later and therefore wraps this gate — its headers ride along
# on 401/403 responses.
app.add_middleware(SecurityGate)

# Correlation id + one structured access line (added after SecurityGate so it runs
# inside it: an unauthorised request is still logged with its id).
app.add_middleware(RequestContextMiddleware)

# Compression is OPT-IN: on loopback gzip's break-even link speed is far below what
# the socket delivers, so it spends CPU to arrive later. Enable only for a LAN/remote
# client (MILIMO_COMPRESS=1). Streaming paths are always excluded.
from app.core.perf import (  # noqa: E402
    SelectiveGZipMiddleware,
    cached_json,
    compression_enabled,
    state_token,
)

if compression_enabled():
    app.add_middleware(SelectiveGZipMiddleware, minimum_size=1024)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:[0-9]+)?$",
    allow_credentials=_cors_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# Every route requires the bearer token when MILIMO_AUTH_TOKEN is set;
# exemptions (/health, docs, static media) live inside the dependency itself.
from starlette.responses import JSONResponse  # noqa: E402

# Rate limiting on expensive routes (agents/generation/uploads/mastering).
@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    return await enforce_rate_limit(request, call_next)


# Global exception handler: uniform envelope, no internal leakage (G-class fix).

def _build_cors_headers(origin: Optional[str]) -> dict:
    if not origin:
        return {}
    if "*" in _cors_origins or origin in _cors_origins or re.match(r"^https?://(localhost|127\.0\.0\.1)(:[0-9]+)?$", origin):
        return {
            "Access-Control-Allow-Origin": origin,
            "Access-Control-Allow-Credentials": "true",
            "Access-Control-Allow-Methods": "*",
            "Access-Control-Allow-Headers": "*",
        }
    return {}


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled error on {request.method} {request.url.path}: {exc}")
    origin = request.headers.get("origin")
    headers = _build_cors_headers(origin)
    return JSONResponse(
        status_code=500,
        content={"error": {"code": "internal_error", "message": "Unexpected server error."}},
        headers=headers,
    )


# One error envelope for the whole surface: `{detail, error:{code,message,details}}`.
# `detail` is preserved so existing UI code keeps working; `error.code` is always
# present so new code can branch on the failure kind instead of parsing prose.
from app.core.errors import install_error_handlers
from app.core.ids import canonical_id, canonical_or_raw
from app.core import ids as ids_mod
ids_mod.install()  # one UUID encoding at the persistence boundary (plan 2.8)
from fastapi import Header

_idempotency_singleton = None


def _idempotency_store():
    """Process-wide idempotency store bound to the app engine."""
    global _idempotency_singleton
    if _idempotency_singleton is None:
        from app.core.idempotency import IdempotencyStore
        _idempotency_singleton = IdempotencyStore(engine)
    return _idempotency_singleton

install_error_handlers(app)



# Static Files (Audio & Covers Serving) & Canonical Storage Initialization
from app.core.paths import (
    get_models_dir, get_data_dir, get_generated_audio_dir,
    resolve_audio_file, resolve_stem_file, resolve_image_file,
    win_long_path, win_path_length_warning, describe_fs_error,
)
from app.core.media_paths import (
    AUDIO_EXTS, IMAGE_EXTS, VIDEO_EXTS, ALL_MEDIA_EXTS,
    MediaPathError, is_allowed_media_path, resolve_media_reference,
    safe_media_name, to_public_media_reference,
)


def _guard_media(value, *, allow_exts=None, must_exist=True, field="path"):
    """Turn a request-supplied media reference into a validated absolute path.

    Status codes are chosen to avoid an existence oracle: anything the guard will
    not serve (missing, or outside the media directories) is a **404**; only a
    malformed reference (traversal, NUL, wrong extension) is a **400**.
    """
    try:
        return resolve_media_reference(
            value, allow_exts=allow_exts, must_exist=must_exist, field=field
        )
    except MediaPathError as exc:
        status = 400 if exc.kind == "invalid" else 404
        raise HTTPException(
            status_code=status,
            detail={"error": {"code": "invalid_media_path", "message": str(exc)}},
        )

get_models_dir()
get_models_dir("audio")
get_models_dir("image")
get_models_dir("video")
get_models_dir("audio_separator")
get_data_dir()
(get_data_dir() / "checkpoints").mkdir(parents=True, exist_ok=True)
(get_data_dir() / "datasets").mkdir(parents=True, exist_ok=True)
(get_data_dir() / "covers").mkdir(parents=True, exist_ok=True)

gen_audio_dir = get_generated_audio_dir()
backend_audio_dir = Path("generated_audio").resolve()
(gen_audio_dir / "stems").mkdir(parents=True, exist_ok=True)
(gen_audio_dir / "mastered").mkdir(parents=True, exist_ok=True)
(gen_audio_dir / "converted_vocals").mkdir(parents=True, exist_ok=True)
(gen_audio_dir / "videos").mkdir(parents=True, exist_ok=True)
(gen_audio_dir / "videos" / "keyframes").mkdir(parents=True, exist_ok=True)

covers_dir = get_data_dir() / "covers"
backend_covers_dir = Path("data/covers").resolve()
covers_dir.mkdir(parents=True, exist_ok=True)
backend_covers_dir.mkdir(parents=True, exist_ok=True)

audio_dirs = [gen_audio_dir, backend_audio_dir]
stems_dirs = [gen_audio_dir / "stems", backend_audio_dir / "stems"]
covers_dirs = [covers_dir, backend_covers_dir]

from app.core.ranged_static import RangedStaticFiles
app.mount("/audio", RangedStaticFiles(directories=audio_dirs), name="audio")
app.mount("/generated_audio", RangedStaticFiles(directories=audio_dirs), name="generated_audio")
app.mount("/stems", RangedStaticFiles(directories=stems_dirs), name="stems")
app.mount("/covers", RangedStaticFiles(directories=covers_dirs), name="covers")


# --- Core & Health ---

from app.core import memory  # noqa: E402  (used by /health and /system/memory)


@app.get("/health")
def health_check(response: Response):
    """Liveness + the three things an operator actually needs: DB, disk, queue."""
    from app.core.storage_gc import disk_status, ensure_disk_headroom

    db_ok = True
    try:
        with Session(engine) as session:
            session.exec(text("SELECT 1"))
    except Exception:
        db_ok = False

    queue_depth = None
    try:
        from app.core.task_queue import task_queue
        with task_queue._connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM durable_tasks WHERE status IN ('queued','running')"
            ).fetchone()
            queue_depth = int(row["n"]) if row else 0
    except Exception:
        queue_depth = None

    # Worker liveness (2026-12-01). Queue depth alone was not enough: 226 songs sat
    # behind a dead generation lane while `/health` happily said "ok".
    worker_status = None
    try:
        from app.core.worker import GenerationWorker

        instance = getattr(GenerationWorker, "_instance", None)
        if instance is not None:
            worker_status = instance.status()
    except Exception:  # pragma: no cover - defensive
        worker_status = None

    worker_stalled = bool(
        worker_status
        and not worker_status.get("running")
        and (queue_depth or 0) > 0
    )

    disk = disk_status()
    degraded = (not db_ok) or bool(ensure_disk_headroom()) or worker_stalled
    if degraded:
        response.status_code = 503

    active_caps = provider_registry.get_active_capabilities()
    return {
        "status": "degraded" if degraded else "ok",
        "db": "ok" if db_ok else "unreachable",
        "disk": disk,
        "disk_headroom_ok": ensure_disk_headroom() is None,
        "queue_depth": queue_depth,
        # `running: false` with a non-empty queue is the failure mode that used to
        # be invisible; it now degrades the health check.
        "worker": worker_status or {"running": False, "note": "worker not initialised"},
        "generation": music_service.active_status(),
        "active_provider": active_caps.provider_id,
        "display_name": active_caps.display_name,
        "version": active_caps.version,
        # Process hygiene (plan 10.10): a zombie FFmpeg or a leaked pipe is visible
        # here before it becomes a failure.
        "process": memory.process_hygiene(),
        "memory": {
            "rss_mb": memory.process_stats().get("rss_mb"),
            "footprint_mb": memory.process_stats().get("footprint_mb"),
        },
    }


@app.get("/system/telemetry")
def get_system_telemetry():
    """Return real-time VRAM, RAM, and active neural engine accelerator metrics."""
    from app.core.hardware_coordinator import HardwareCoordinator
    return HardwareCoordinator.get_comprehensive_telemetry()


@app.post("/system/flush")
def flush_system_memory():
    """Evict dormant tensors and empty GPU/MPS cache."""
    from app.core.hardware_lock import GlobalHardwareCoordinator
    return GlobalHardwareCoordinator.flush_memory()


@app.get("/system/memory-policy")
def get_system_memory_policy():
    """Return active memory lifecycle policy ('eager' vs 'warm_ttl') and registered modalities."""
    from app.core.hardware_lock import GlobalHardwareCoordinator
    return GlobalHardwareCoordinator.get_memory_policy()


@app.post("/system/memory-policy")
def set_system_memory_policy(payload: Dict[str, Any] = Body(...)):
    """Configure memory lifecycle policy ('eager' or 'warm_ttl') and TTL seconds."""
    from app.core.hardware_lock import GlobalHardwareCoordinator
    policy = payload.get("policy", "eager")
    ttl = payload.get("ttl_seconds")
    return GlobalHardwareCoordinator.set_memory_policy(policy, ttl_seconds=ttl)


# --- Model Management & Tree Endpoints ---

@app.get("/models/tree")
def get_model_tree(request: Request):
    """Return model tree with install states (memoised; ETag-friendly).

    A 304 here saves both the 1 s scan and the client's parse + re-render.
    """
    from app.services.model_manager import model_tree_generation

    payload = {"models": model_manager.get_model_tree()}
    return cached_json(request, payload, token=state_token("tree", model_tree_generation()))


@app.get("/models/capabilities")
def get_model_capabilities():
    """Return capability manifests for all registered generation providers."""
    return {"capabilities": [c.model_dump() for c in provider_registry.list_capabilities()]}


@app.get("/models/hardware")
def get_hardware_profile():
    """Detect hardware configuration and capability recommendations."""
    return {"hardware": model_manager.detect_hardware()}


@app.get("/system/capabilities")
def get_capability_matrix():
    """What this build can actually do on this machine (decision D6).

    The UI uses this to *disable* engines with a stated reason instead of letting
    the user pick something that fails at runtime.
    """
    from app.core.capabilities import build_matrix

    return build_matrix()


@app.get("/models/check/{model_id}")
def check_model_dependencies(model_id: str):
    """Check if a selected model variant is downloaded or missing."""
    return model_manager.check_missing_dependencies(model_id)


@app.get("/models/active")
def get_active_model_variant():
    """Get active model variant and provider."""
    return {
        "active_provider": provider_registry.get_active_provider_id(),
        "active_model": model_manager.get_active_model()
    }


def _invalidate_model_tree() -> None:
    """Installations changed: the cached catalogue and its ETag must follow."""
    try:
        from app.services.model_manager import invalidate_model_tree

        invalidate_model_tree()
    except Exception as _exc:  # pragma: no cover - defensive
        logger.debug(f"Model tree invalidation skipped: {_exc}")


@app.post("/models/select")
def set_active_model_variant(body: ActiveModelRequest):
    """Set the active model variant (e.g., minimax_music3_bf16 vs mxfp4)."""
    model_id = body.model_id
    try:
        updated = model_manager.set_active_model(model_id)
        _invalidate_model_tree()
        return {"status": "ok", "active_model": updated}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/models/auto-install-check")
def check_auto_install():
    """Check if the platform needs auto-download of smallest audio model."""
    needed_repo = model_manager.check_auto_download_needed()
    return {"needs_download": needed_repo is not None, "recommended_repo_id": needed_repo}


@app.post("/models/active/{provider_id}")
def set_active_generation_provider(provider_id: str):
    """Switch active default generation model."""
    success = provider_registry.set_active_provider(provider_id)
    if not success:
        raise HTTPException(status_code=400, detail=f"Unknown provider: {provider_id}")
    return {"active_provider": provider_id, "capabilities": provider_registry.get_active_capabilities().model_dump()}



# --- Voice Training Studio & Profiles API ---

@app.get("/voice/profiles")
def list_voice_profiles():
    """List all custom and pre-trained vocal identities."""
    return {"profiles": voice_service.list_profiles()}


@app.post("/voice/profiles")
async def create_voice_profile(request: Request):
    """Create a new Voice Identity profile with mandatory consent confirmation, supporting both JSON and multipart dataset uploads."""
    content_type = request.headers.get("content-type", "")
    dataset_bytes = None
    dataset_filename = None

    if "multipart/form-data" in content_type:
        form = await request.form()
        name = form.get("name")
        description = form.get("description", "")
        consent_confirmed_val = form.get("consent_confirmed")
        consent_confirmed = str(consent_confirmed_val).lower() in ("true", "1", "yes")
        f0_method = form.get("f0_method", "rmvpe")
        file_obj = form.get("audio_file")
        if file_obj and hasattr(file_obj, "read"):
            dataset_bytes = await file_obj.read()
            dataset_filename = getattr(file_obj, "filename", "dataset.wav")
    else:
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail={"error": {"code": "bad_json", "message": "Invalid JSON body."}})
        name = body.get("name")
        description = body.get("description", "")
        consent_confirmed = bool(body.get("consent_confirmed", False))
        f0_method = body.get("f0_method", "rmvpe")

    if not name or not str(name).strip():
        raise HTTPException(status_code=400, detail={"error": {"code": "invalid_request", "message": "Voice name is required."}})
    if not consent_confirmed:
        raise HTTPException(status_code=400, detail={"error": {"code": "invalid_request", "message": "You must confirm you have the legal right or consent to train this vocal identity."}})

    try:
        profile = voice_service.create_profile(
            name=str(name).strip(),
            description=str(description or "").strip(),
            consent_confirmed=consent_confirmed,
            f0_method=str(f0_method or "rmvpe").strip(),
            dataset_bytes=dataset_bytes,
            dataset_filename=dataset_filename
        )
        return {"profile": profile}
    except ValueError as e:
        raise HTTPException(status_code=400, detail={"error": {"code": "invalid_request", "message": str(e)}})


@app.delete("/voice/profiles/{profile_id}")
def delete_voice_profile(profile_id: str):
    """Delete a voice profile."""
    if voice_service.delete_profile(profile_id):
        return {"success": True, "profile_id": profile_id}
    raise HTTPException(status_code=404, detail="Profile not found")


# --- Production DAW Workspace & Export Routes ---

@app.post("/transcribe/upload")
async def transcribe_uploaded_audio(file: UploadFile = File(...)):
    """
    Import user audio file into the DAW, separating stems and generating MIDI/MusicXML.
    Uploads are hardened: extension whitelist, size cap, magic-byte sniff,
    randomized containment-safe filename (audit A4 fix).
    """
    import uuid
    job_id = str(uuid.uuid4())
    from app.core.uploads import save_upload
    upload_path, safe_name = await save_upload(file, "generated_audio", kind="audio")

    # 1. Real neural source separation (BS-Roformer) & MuScriptor transcription under GPU device lock
    loop = asyncio.get_running_loop()
    async with GlobalHardwareCoordinator.scoped_device("transcribe_upload"):
        separation_res = await loop.run_in_executor(
            None, separate_sources, upload_path, "generated_audio/stems", job_id, 1
        )
        transcription = await muscriptor_provider.transcribe(upload_path, job_id)

    real_stems = dict(separation_res.stems) if hasattr(separation_res, "stems") else dict(separation_res)
    stems_source_id = getattr(separation_res, "source_id", "bs_roformer_6stem")

    # 2b. MuScriptor-derived per-instrument stems (dynamic instrument parts + GM programs)
    instrument_parts: dict[str, str] = {}
    instrument_programs: dict[str, int] = {}
    try:
        instrument_parts, instrument_programs = render_instrument_parts(
            transcription.notes, job_id, duration_sec=None
        )
    except Exception as e:
        logger.warning(f"Per-instrument stem rendering skipped for import {job_id}: {e}")

    dynamic_stems_payload = {
        "stems_source": stems_source_id,
        "instrumental_parts": instrument_parts,
        "instrument_programs": instrument_programs,
        "sources_available": [stems_source_id, "muscriptor"],
        "default_source": stems_source_id if real_stems else "muscriptor",
    }
    for stem_k, stem_v in real_stems.items():
        dynamic_stems_payload[stem_k] = stem_v

    # 3. Create Job session in DB
    job = Job(
        id=UUID(job_id),
        title=f"Imported: {file.filename}",
        prompt="User imported audio",
        audio_path=f"/audio/{safe_name}",
        status=JobStatus.COMPLETED,
        midi_path=transcription.midi_path,
        musicxml_path=transcription.musicxml_path,
        notes_json=json.dumps(transcription.notes),
        beat_grid_json=json.dumps(transcription.beat_grid),
        stems_json=json.dumps(dynamic_stems_payload)
    )

    with Session(engine) as session:
        session.add(job)
        session.commit()
        session.refresh(job)

    return {"job_id": job.id, "job": job}


def job_audio_public(job: Job) -> str:
    """Public (/audio/...) URL of a job's master — the canonical stored form."""
    return job.audio_path or ""


def get_job_by_id(session: Session, job_id_input: Any) -> Optional[Job]:
    """Universal robust job lookup handling UUID objects, hyphenated strings, and raw 32-hex strings."""
    if not job_id_input:
        return None
    
    clean_str = str(job_id_input).strip()
    hex_str = clean_str.replace("-", "")
    try:
        hyphen_str = str(UUID(hex_str)) if len(hex_str) == 32 else clean_str
    except Exception:
        hyphen_str = clean_str

    # 1. Direct text condition on id column (bypasses SQLAlchemy SQLite GUID hex stripping for hyphenated IDs)
    try:
        stmt = select(Job).where(text("id = :c OR id = :h OR id = :hyp")).params(c=clean_str, h=hex_str, hyp=hyphen_str)
        job = session.exec(stmt).first()
        if job:
            return job
    except Exception:
        pass

    # 2. Try UUID object
    try:
        u = UUID(hex_str)
        job = session.get(Job, u)
        if job:
            return job
    except Exception:
        pass

    # 3. Try session.get with string forms
    try:
        job = session.get(Job, hex_str)
        if job:
            return job
        job = session.get(Job, clean_str)
        if job:
            return job
    except Exception:
        pass

    # 4. Try select with hex_str and clean_str
    try:
        job = session.exec(select(Job).where(Job.id == hex_str)).one_or_none()
        if job:
            return job
    except Exception:
        pass

    try:
        job = session.exec(select(Job).where(Job.id == clean_str)).one_or_none()
        if job:
            return job
    except Exception:
        pass

    return None


@app.get("/transcribe/export/{job_id}/{export_format}")
def export_track_asset(job_id: str, export_format: str):
    """
    Export DAW assets: midi, musicxml, ableton, lrc, srt, stems.
    """
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        job_id_str = str(job.id)

        if export_format == "midi":
            if not job.midi_path:
                raise HTTPException(status_code=404, detail="MIDI not available for this track")
            file_path = resolve_audio_file(job.midi_path) or job.midi_path.replace("/audio/", "generated_audio/")
            if not os.path.isfile(file_path):
                raise HTTPException(status_code=404, detail="MIDI file not found on disk")
            return FileResponse(file_path, media_type="audio/midi", filename=f"{job.title or 'milimo_track'}.mid")

        elif export_format == "musicxml":
            if not job.musicxml_path:
                raise HTTPException(status_code=404, detail="MusicXML not available")
            file_path = resolve_audio_file(job.musicxml_path) or job.musicxml_path.replace("/audio/", "generated_audio/")
            if not os.path.isfile(file_path):
                raise HTTPException(status_code=404, detail="MusicXML file not found on disk")
            return FileResponse(file_path, media_type="application/vnd.recordare.musicxml+xml", filename=f"{job.title or 'milimo_track'}.musicxml")

        elif export_format == "lrc":
            timed_lines = json.loads(job.timed_lyrics_json) if job.timed_lyrics_json else []
            lrc_content = lyric_sync_engine.generate_lrc(timed_lines)
            return Response(content=lrc_content, media_type="text/plain", headers={
                "Content-Disposition": f"attachment; filename={job.title or 'milimo_lyrics'}.lrc"
            })

        elif export_format == "srt":
            timed_lines = json.loads(job.timed_lyrics_json) if job.timed_lyrics_json else []
            srt_content = lyric_sync_engine.generate_srt(timed_lines)
            return Response(content=srt_content, media_type="text/plain", headers={
                "Content-Disposition": f"attachment; filename={job.title or 'milimo_lyrics'}.srt"
            })

        elif export_format == "ableton":
            # Export DAW Ableton session descriptor
            notes = json.loads(job.notes_json) if job.notes_json else []
            beat_grid = json.loads(job.beat_grid_json) if job.beat_grid_json else {}
            stems = json.loads(job.stems_json) if job.stems_json else {}
            parts = stems.get("instrumental_parts", {})
            stems_src = stems.get("stems_source", "bs_roformer_6stem")

            instrument_tracks = [
                {"name": inst, "audio": url, "source": "muscriptor",
                 "program": stems.get("instrument_programs", {}).get(inst, 0)}
                for inst, url in parts.items()
            ]

            # Dynamically build neural stem tracks for all available stems (vocals, drums, bass, guitar, piano, other)
            reserved_keys = {"stems_source", "instrumental_parts", "instrument_programs", "sources_available", "default_source"}
            neural_tracks = []
            for stem_key, stem_url in stems.items():
                if stem_key not in reserved_keys and stem_url and isinstance(stem_url, str):
                    neural_tracks.append({
                        "name": stem_key.capitalize(),
                        "audio": stem_url,
                        "source": stems_src
                    })

            ableton_desc = {
                "format": "ableton-midi-multitrack",
                "bpm": beat_grid.get("bpm", 120.0),
                "source": stems_src,
                "tracks": neural_tracks,
                "instrumental_parts": instrument_tracks,
                "note_events": notes
            }
            return Response(content=json.dumps(ableton_desc, indent=2), media_type="application/json", headers={
                "Content-Disposition": f"attachment; filename={job.title or 'milimo_ableton'}.json"
            })

        elif export_format in ("stems", "zip"):
            import io
            import zipfile
            stems = json.loads(job.stems_json) if job.stems_json else {}
            parts = stems.get("instrumental_parts", {})
            reserved_keys = {"stems_source", "instrumental_parts", "instrument_programs", "sources_available", "default_source"}

            stem_files_to_zip: dict[str, str] = {}
            # 1. Neural stems (Vocals, Drums, Bass, Other)
            for stem_key, stem_url in stems.items():
                if stem_key not in reserved_keys and stem_url and isinstance(stem_url, str):
                    resolved_stem = resolve_audio_file(stem_url) or resolve_stem_file(job.id, stem_key, stems)
                    if resolved_stem and os.path.exists(resolved_stem):
                        stem_files_to_zip[f"{stem_key.capitalize()}.wav"] = resolved_stem

            # 2. MuScriptor Instrumental parts
            for part_name, part_url in parts.items():
                if part_url and isinstance(part_url, str):
                    resolved_part = resolve_audio_file(part_url)
                    if resolved_part and os.path.exists(resolved_part):
                        clean_name = part_name.replace("/", "_").replace("\\", "_")
                        stem_files_to_zip[f"Part - {clean_name}.wav"] = resolved_part

            # 3. Check disk for unindexed stems if dictionary lookup was empty
            if not stem_files_to_zip:
                for default_stem in ["vocals", "drums", "bass", "other"]:
                    d_path = resolve_stem_file(job.id, default_stem)
                    if d_path and os.path.exists(d_path):
                        stem_files_to_zip[f"{default_stem.capitalize()}.wav"] = d_path

            # 4. Fallback to master audio if no stems on disk
            if not stem_files_to_zip and job.audio_path:
                m_path = resolve_audio_file(job.audio_path)
                if m_path and os.path.exists(m_path):
                    stem_files_to_zip["Master.wav"] = m_path

            if not stem_files_to_zip:
                raise HTTPException(status_code=404, detail="No stem audio files found for this track")

            mem_zip = io.BytesIO()
            with zipfile.ZipFile(mem_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                for arcname, fpath in stem_files_to_zip.items():
                    zf.write(fpath, arcname=arcname)
            mem_zip.seek(0)

            clean_title = (job.title or "milimo_stems").replace(" ", "_")
            return Response(
                content=mem_zip.getvalue(),
                media_type="application/zip",
                headers={
                    "Content-Disposition": f'attachment; filename="{clean_title}_stems.zip"'
                }
            )

        else:
            raise HTTPException(status_code=400, detail=f"Unsupported format: {export_format}")


@app.get("/workspace/{job_id}/stems/export")
def export_workspace_stems(job_id: str):
    """Alias for DAW multitrack stems ZIP export."""
    return export_track_asset(job_id=job_id, export_format="stems")


@app.post("/mastering/match/{job_id}")
async def apply_reference_mastering(job_id: UUID, req: MasteringRequest = MasteringRequest()):
    """Real mastering: Matchering against a reference track, or honest -14 LUFS
    normalization when no reference is given. Never overwrites the original
    master — results land in `mastered_path` (B8 fix)."""
    audio_public = ""
    with Session(engine) as session:
        job = session.get(Job, job_id)
        if not job or not job.audio_path:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Track not found"}})

        audio_public = job.audio_path  # plain str — safe beyond this block
        reference_public = None
        if req.reference_job_id:
            ref_job = get_job_by_id(session, str(req.reference_job_id))
            if not ref_job or not ref_job.audio_path:
                raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Reference track not found"}})
            reference_public = ref_job.audio_path

    try:
        result = await master_track(
            job_id=str(job_id),
            target_audio_path_public=audio_public,
            reference_audio_path_public=reference_public,
            target_lufs=req.target_lufs,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail={"error": {"code": "file_missing", "message": str(e)}})
    except RuntimeError as e:
        logger.error(f"Mastering unavailable for {job_id}: {e}")
        raise HTTPException(status_code=503, detail={"error": {"code": "mastering_unavailable", "message": str(e)}})
    except Exception as e:
        logger.error(f"Mastering failed for {job_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail={"error": {"code": "mastering_failed", "message": "Mastering DSP failed — the original track is untouched."}})

    with Session(engine) as session:
        job = session.get(Job, job_id)
        if not job:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Track deleted during mastering."}})
        job.mastered_path = result.mastered_audio_path
        session.add(job)
        session.commit()

    resp = {
        "status": "mastered",
        "method": result.method,
        "audio_path": result.mastered_audio_path,
        "original_audio_path": audio_public,
        "lufs": result.measured_lufs,
        "target_lufs": result.target_lufs,
        "peak_limited": getattr(result, "peak_limited", False),
    }
    if getattr(result, "peak_limited", False):
        resp["note"] = ("Target LUFS not fully reached: peak headroom exhausted. "
                        "Apply a limiter/compressor stage (or lower the target) to close the gap.")
    return resp


@app.get("/tracks/{job_id}/sheets")
def get_track_sheets(job_id: str):
    """List available engraved sheet music scores and PDFs for a track."""
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Track not found")
        clean_id = str(job.id).replace("-", "")
        sheets = muscriptor_provider.get_available_sheets(clean_id)
        return {"job_id": str(job.id), "sheets": sheets}


def _generate_synthetic_peaks(seed_str: str, buckets: int = 240) -> List[float]:
    import hashlib
    import math
    h = int(hashlib.md5(str(seed_str).encode('utf-8')).hexdigest()[:8], 16)
    peaks = []
    for i in range(buckets):
        t = i / max(1, buckets - 1)
        base = 0.35 + 0.25 * math.sin(t * 8.0 + (h % 10)) + 0.15 * math.cos(t * 19.0 + (h % 7))
        mod = ((h ^ (i * 2654435761)) % 1000) / 3000.0
        val = max(0.08, min(1.0, base + mod))
        peaks.append(round(val, 3))
    return peaks


@app.get("/tracks/{job_id}/peaks")
def get_track_peaks(job_id: str, buckets: int = 240):
    """Normalized waveform peaks for lightweight library waveforms.

    Library rows must never download multi-MB masters just to draw a waveform.
    This computes an amplitude envelope from the master ONCE, caches it to disk
    beside the media, and serves a few-KB JSON payload instead.

    Sync handler on purpose: FastAPI runs it in the threadpool, keeping the
    event loop free while soundfile reads blocks from disk.
    """
    import numpy as np
    import soundfile as sf

    buckets = max(32, min(720, buckets))
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job or not job.audio_path:
            return {
                "job_id": str(job_id),
                "buckets": buckets,
                "duration": 30.0,
                "peaks": _generate_synthetic_peaks(job_id, buckets),
                "synthetic": True
            }
        audio_name = os.path.basename(job.audio_path)
        duration = getattr(job, "duration", None) or 30.0

    media_dir = os.path.abspath("generated_audio")
    audio_path = os.path.abspath(os.path.join(media_dir, audio_name))
    # Containment: never compute/serve anything outside the media directory.
    if not audio_path.startswith(media_dir + os.sep) or not os.path.exists(audio_path):
        return {
            "job_id": str(job_id),
            "buckets": buckets,
            "duration": duration,
            "peaks": _generate_synthetic_peaks(job_id, buckets),
            "synthetic": True
        }

    cache_dir = os.path.join(media_dir, ".peaks")
    os.makedirs(cache_dir, exist_ok=True)
    stem = os.path.splitext(audio_name)[0]
    cache_path = os.path.join(cache_dir, f"{stem}.{buckets}.json")

    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r") as f:
                return json.load(f)
        except Exception:
            pass  # corrupted cache → fall through and recompute

    try:
        with sf.SoundFile(audio_path) as f:
            total = len(f)
            if total == 0:
                return {
                    "job_id": str(job_id),
                    "buckets": buckets,
                    "duration": duration,
                    "peaks": _generate_synthetic_peaks(job_id, buckets),
                    "synthetic": True
                }
            duration = round(total / f.samplerate, 3)
            edges = np.linspace(0, total, buckets + 1, dtype=int)
            peaks: List[float] = []
            for i in range(buckets):
                n = int(edges[i + 1] - edges[i])
                if n <= 0:
                    peaks.append(0.0)
                    continue
                f.seek(int(edges[i]))
                seg = f.read(n, dtype="float32", always_2d=True)
                mono = seg.mean(axis=1)
                peaks.append(float(np.abs(mono).max()) if len(mono) else 0.0)
    except Exception as e:
        logger.warning(f"Peaks computation fallback for {audio_name}: {e}")
        return {
            "job_id": str(job_id),
            "buckets": buckets,
            "duration": duration,
            "peaks": _generate_synthetic_peaks(job_id, buckets),
            "synthetic": True
        }

    max_p = max(peaks) or 1.0
    if max_p > 0:
        peaks = [round(p / max_p, 3) for p in peaks]
    payload = {"job_id": str(job_id), "buckets": buckets, "duration": duration, "peaks": peaks}
    try:
        with open(cache_path, "w") as f:
            json.dump(payload, f)
    except Exception:
        pass  # cache write is best-effort; recompute next time
    return payload


# ---------------------------------------------------------------------------
# AI Agent Foundation — surface layer
# (wiki/concepts/agent-foundation.md §runtime · artist-profiles-vision.md)
# ---------------------------------------------------------------------------

_AGENT_ERROR_MAP = {
    LLMAuthError: (502, "upstream_auth"),
    LLMQuotaError: (429, "upstream_quota"),
    LLMTimeoutError: (504, "upstream_timeout"),
    LLMBadModelError: (400, "bad_model"),
    LLMParseError: (502, "upstream_parse"),
    AllProvidersFailedError: (502, "all_providers_failed"),
    LLMUpstreamError: (502, "upstream_error"),
}


def _agent_error_response(exc: Exception) -> HTTPException:
    """Uniform error envelope for the agent surface: {error:{code,message}}."""
    for etype, (status, code) in _AGENT_ERROR_MAP.items():
        if isinstance(exc, etype):
            detail = {"error": {"code": code, "message": str(exc)}}
            if hasattr(exc, "attempts"):
                detail["error"]["attempts"] = exc.attempts
            return HTTPException(status_code=status, detail=detail)
    logger.error(f"Unhandled agent error: {exc}", exc_info=True)
    return HTTPException(status_code=500, detail={
        "error": {"code": "internal_error", "message": "Agent run failed unexpectedly."}
    })


@app.get("/agents")
def list_available_agents():
    """Registry listing with input schemas — self-describing agent surface."""
    return {"agents": list_agents()}


@app.post("/agents/{agent_name}/run")
async def run_agent(agent_name: str, payload: AgentRunRequest):
    """Execute a registered agent once, persisting a full AgentRun ledger row.

    The experiencer is single-step (seconds), so it runs to completion in-request;
    multi-step orchestrations (album runs) will return run_id immediately and
    stream progress over /events keyed by run_id.
    """
    try:
        entry = get_agent(agent_name)
    except KeyError:
        raise HTTPException(status_code=404, detail={
            "error": {"code": "unknown_agent", "message": f"No agent registered as '{agent_name}'."}
        })

    try:
        validated_input = entry.input_schema.model_validate(payload.input or {})
    except Exception as e:
        raise HTTPException(status_code=422, detail={
            "error": {"code": "invalid_input", "message": str(e)}
        })

    ctx = RunContext(
        agent_name=agent_name,
        session_id=payload.session_id,
        project_id=payload.project_id,
        artist_profile_id=payload.profile_id,
    )

    # Crew overrides + artist grounding: one DB round-trip before execution.
    chain_head, artist_lore = None, ""
    if payload.profile_id:
        with Session(engine) as session:
            chain_head, artist_lore = resolve_artist_grounding(session, payload.profile_id, agent_name)
    if artist_lore:
        ctx.artist_lore = artist_lore

    with Session(engine) as session:
        run_row = AgentRun(
            agent_name=agent_name,
            status="running",
            input_json=json.dumps(payload.input or {}, default=str),
            session_id=payload.session_id,
            project_id=payload.project_id,
            profile_id=payload.profile_id,
        )
        session.add(run_row)
        session.commit()
        session.refresh(run_row)
        run_id = str(run_row.id)

    started = time.monotonic()
    try:
        result = await entry.agent.run(validated_input, ctx, ResiliencePolicy(chain_head=chain_head))
    except Exception as exc:
        exc_response = _agent_error_response(exc)
        err_detail = getattr(exc_response, "detail", {})
        err_meta = err_detail.get("error", {}) if isinstance(err_detail, dict) else {}
        attempts_json = json.dumps(err_meta.get("attempts", []), default=str)
        with Session(engine) as session:
            row = session.get(AgentRun, UUID(run_id))
            row.status = "failed"
            row.error_type = err_meta.get("code", "internal_error")
            row.error_message = str(exc)[:2000]
            row.attempts_json = attempts_json
            row.finished_at = datetime.now(timezone.utc)
            session.add(row)
            session.commit()
        raise exc_response

    latency_ms = int((time.monotonic() - started) * 1000)
    output = result.output.model_dump(mode="json") if hasattr(result.output, "model_dump") else str(result.output)
    with Session(engine) as session:
        row = session.get(AgentRun, UUID(run_id))
        row.status = "succeeded"
        row.output_json = json.dumps({
            "output": output,
            "shortfall_notes": getattr(result, "shortfall_notes", ""),
        }, default=str)
        row.tokens_in = getattr(result, "tokens_in", 0)
        row.tokens_out = getattr(result, "tokens_out", 0)
        row.latency_ms = getattr(result, "latency_ms", latency_ms)
        row.attempts_json = json.dumps([a.to_dict() for a in getattr(result, "attempts", [])], default=str)
        row.finished_at = datetime.now(timezone.utc)
        session.add(row)
        session.commit()
        session.refresh(row)

    return {"run": row, "result": output}


@app.get("/agents/runs")
def list_agent_runs(profile_id: str = None, limit: int = 50, offset: int = 0):
    """Run history ledger — newest first, optionally scoped to an artist."""
    q = select(AgentRun)
    if profile_id:
        q = q.where(AgentRun.profile_id == canonical_id(profile_id))
    with Session(engine) as session:
        total = session.exec(select(func.count()).select_from(q.subquery())).one()
        q = (q.order_by(AgentRun.created_at.desc())
             .offset(max(0, offset)).limit(max(1, min(200, limit))))
        rows = session.exec(q).all()
        return {"runs": [
            {"id": str(r.id), "agent_name": r.agent_name, "status": r.status,
             "progress": r.progress, "error_message": r.error_message,
             "latency_ms": r.latency_ms, "tokens_in": r.tokens_in,
             "tokens_out": r.tokens_out, "created_at": str(r.created_at),
             "parent_run_id": r.parent_run_id}
            for r in rows
        ], "total": int(total[0]) if isinstance(total, Sequence) else int(total)}


@app.get("/agents/runs/stats")
def agent_run_stats(profile_id: str = None, window_days: int = 0):
    """Aggregates over the newest runs (same scope as the ledger list, capped
    at 500). latency percentiles computed in Python — SQLite has no percentile."""
    with Session(engine) as session:
        q = select(AgentRun)
        if profile_id:
            q = q.where(AgentRun.profile_id == canonical_id(profile_id))
        rows = session.exec(q.order_by(AgentRun.created_at.desc()).limit(500)).all()
        if window_days and window_days > 0:
            cutoff = datetime.now(timezone.utc) - timedelta(days=window_days)

            def _ts(r: AgentRun):
                try:
                    d = r.created_at if isinstance(r.created_at, datetime) else datetime.fromisoformat(str(r.created_at))
                    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
                except (ValueError, TypeError):
                    return None
            rows = [r for r in rows if (_ts(r) is None or _ts(r) >= cutoff)]

        def _pct(vals: List[int], p: float):
            if not vals:
                return None
            s = sorted(vals)
            return s[min(len(s) - 1, int(p * len(s)))]

        statuses: Dict[str, int] = {}
        for r in rows:
            statuses[r.status] = statuses.get(r.status, 0) + 1
        total = len(rows)
        succeeded = statuses.get("succeeded", 0)
        latencies = [int(r.latency_ms) for r in rows if r.latency_ms]
        by_agent: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            a = by_agent.setdefault(r.agent_name, {"count": 0, "succeeded": 0, "failed": 0, "tokens_out": 0})
            a["count"] += 1
            if r.status == "succeeded":
                a["succeeded"] += 1
            if r.status == "failed":
                a["failed"] += 1
            a["tokens_out"] += r.tokens_out or 0
        return {
            "total": total,
            "statuses": statuses,
            "success_rate": round(succeeded / total, 3) if total else None,
            "latency_ms": {"p50": _pct(latencies, 0.5), "p95": _pct(latencies, 0.95)},
            "tokens_in": sum(r.tokens_in or 0 for r in rows),
            "tokens_out": sum(r.tokens_out or 0 for r in rows),
            "by_agent": by_agent,
        }


@app.get("/agents/runs/{run_id}")
def get_agent_run(run_id: UUID):
    with Session(engine) as session:
        row = session.get(AgentRun, run_id)
        if not row:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Run not found."}})
        return {"run": row}


@app.post("/agents/runs/{run_id}/cancel")
def cancel_agent_run(run_id: UUID):
    """Cancel a running agent/album run. Falls back to marking the DB row
    cancelled when no live task exists (mirrors /jobs/{id}/cancel)."""
    live_cancelled = run_registry.cancel(str(run_id))
    with Session(engine) as session:
        row = session.get(AgentRun, run_id)
        if not row:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Run not found."}})
        # `queued` and `awaiting_approval` also block delete/create operations, so
        # they must be cancellable too — otherwise a stale queued row is a
        # permanent 409 on the artist it belongs to.
        if row.status in ACTIVE_RUN_STATUSES:
            row.status = "cancelled"
            row.finished_at = datetime.now(timezone.utc)
            session.add(row)
            session.commit()
    return {"id": str(run_id), "status": "cancelling" if live_cancelled else "cancelled", "live": live_cancelled}


# ---------------------------------------------------------------------------
# Model download manager — REAL streamed HF downloads (B2), no fake spinners.
# Per-file progress via hf_hub_download loop; resumable by construction
# (hf cache resumes partial files); cancel honored between files.
# ---------------------------------------------------------------------------
_model_downloads: Dict[str, Dict[str, Any]] = {}
_download_cancels: Dict[str, threading.Event] = {}
_REPO_ID_RE = re.compile(r"^[\w.-]+/[\w.\-]+$")


def _models_root(category: Optional[str] = None) -> str:
    from app.core.paths import get_models_dir
    return str(get_models_dir(category))


class ModelDownloadRequest(SQLModel):
    repo_id: Optional[str] = None
    model_id: Optional[str] = None
    category: Optional[str] = None  # explicit user override: audio | image | video


@app.post("/models/download")
async def start_model_download(payload: ModelDownloadRequest, background_tasks: BackgroundTasks):
    from huggingface_hub import HfApi

    target_repo = payload.repo_id
    category = None
    category_source = "catalog"
    if payload.model_id:
        tree = model_manager.get_model_tree()
        matched = next((m for m in tree if m["id"] == payload.model_id), None)
        if matched:
            if not target_repo and matched.get("repo_id"):
                target_repo = matched["repo_id"]
            category = matched.get("category")

    if payload.category:
        from app.services.modality import VALID_CATEGORIES
        if payload.category not in VALID_CATEGORIES:
            raise HTTPException(status_code=400, detail={"error": {"code": "bad_category", "message": "category must be audio, image, or video."}})
        category = payload.category
        category_source = "user"

    if not target_repo or not _REPO_ID_RE.match(target_repo):
        raise HTTPException(status_code=400, detail={"error": {"code": "bad_repo_id", "message": "repo_id must look like 'org/model'."}})

    # Special composite bundle handler for MuLaCover
    if payload.model_id == "mulacover" or target_repo == "HeartMuLa/MuLaCover":
        from app.services.mulacover.bundle_downloader import (
            download_mulacover_bundle,
            get_bundle_manifest,
            resolve_mulacover_dir
        )
        local_dir = str(resolve_mulacover_dir())
        
        # Concurrency guard
        for existing in _model_downloads.values():
            if existing.get("status") in ("queued", "downloading") and os.path.abspath(
                existing.get("local_dir", "")
            ) == os.path.abspath(local_dir):
                raise HTTPException(status_code=409, detail={
                    "error": {"code": "download_in_progress",
                              "message": f"'MuLaCover Bundle' is already downloading (id {existing.get('id')})."}})

        bundle_info = await asyncio.to_thread(lambda: get_bundle_manifest(Path(local_dir)))
        total_bytes = bundle_info["total_bytes"]
        total_files = bundle_info["total_files"]

        disk = shutil.disk_usage(os.path.dirname(local_dir))
        if total_bytes and disk.free < int(total_bytes * 1.1):
            raise HTTPException(status_code=507, detail={
                "error": {"code": "insufficient_disk",
                          "message": f"MuLaCover bundle needs ~{total_bytes / 1e9:.1f} GB; only {disk.free / 1e9:.1f} GB free."}})

        download_id = str(uuid.uuid4())
        rec = {
            "id": download_id, "repo_id": "HeartMuLa/MuLaCover", "status": "queued",
            "total_files": total_files, "files_done": 0, "current_file": "",
            "received_bytes": 0, "total_bytes": total_bytes,
            "local_dir": os.path.abspath(local_dir), "category": "audio",
            "category_source": "catalog", "error": "", "speed_mbps": 0.0,
        }
        _invalidate_model_tree()
        _model_downloads[download_id] = rec
        cancel_event = threading.Event()
        _download_cancels[download_id] = cancel_event
        background_tasks.add_task(download_mulacover_bundle, download_id, rec, cancel_event, Path(local_dir))
        return _snapshot_download(download_id)

    try:
        info = await asyncio.to_thread(
            lambda: HfApi().model_info(repo_id=target_repo, files_metadata=True)
        )
    except Exception as e:
        logger.warning(f"Model metadata fetch failed for {target_repo}: {e}")
        raise HTTPException(status_code=400, detail={"error": {"code": "repo_not_found", "message": f"Could not resolve '{target_repo}' on Hugging Face: {e}"}})

    files = [(s.rfilename, int(s.size or 0)) for s in (info.siblings or []) if s.size]
    total_bytes = sum(sz for _, sz in files)
    if not category:
        from app.services.modality import infer_modality
        pipe = getattr(info, "pipeline_tag", "") or ""
        hf_tags = list(getattr(info, "tags", None) or [])
        try:
            card = getattr(info, "cardData", None)
            if isinstance(card, dict):
                for k in ("pipeline_tag", "tags"):
                    v = card.get(k)
                    if not pipe and k == "pipeline_tag" and isinstance(v, str):
                        pipe = v
                    if isinstance(v, list):
                        hf_tags.extend(str(t) for t in v)
        except Exception:
            pass
        category, reason = infer_modality(
            target_repo,
            filenames=[s.rfilename for s in (info.siblings or [])],
            pipeline_tag=pipe,
            hf_tags=hf_tags,
        )
        category_source = reason
    else:
        reason = category_source

    models_dir = _models_root(category)
    local_dir = os.path.join(models_dir, target_repo.replace("/", "__"))

    # Concurrency guard: refuse a second active download targeting the same dir.
    for existing in _model_downloads.values():
        if existing.get("status") in ("queued", "downloading") and os.path.abspath(
            existing.get("local_dir", "")
        ) == os.path.abspath(local_dir):
            raise HTTPException(status_code=409, detail={
                "error": {"code": "download_in_progress",
                          "message": f"'{target_repo}' is already downloading (id {existing.get('id')})."}})

    # Memory budget (plan 10.12): refusing with a reason beats swapping the machine
    # into unresponsiveness. Only models above the *recommended working set* are refused.
    try:
        from app.core.memory import fits

        budget = fits(total_bytes / (1024 * 1024))
        if not budget["ok"]:
            raise HTTPException(status_code=507, detail={"error": {
                "code": "insufficient_memory",
                "message": budget["reason"],
                "budget_mb": budget.get("budget_mb"),
                "required_mb": budget.get("required_mb"),
            }})
    except HTTPException:
        raise
    except Exception as _budget_err:
        logger.debug(f"Memory budget check skipped: {_budget_err}")

    disk = shutil.disk_usage(models_dir)
    if total_bytes and disk.free < int(total_bytes * 1.1) + 512 * 1024 * 1024:
        raise HTTPException(status_code=507, detail={
            "error": {"code": "insufficient_disk",
                      "message": f"Download needs ~{total_bytes / 1e9:.1f} GB; only {disk.free / 1e9:.1f} GB free."}})

    download_id = str(uuid.uuid4())
    _model_downloads[download_id] = {
        "id": download_id, "repo_id": target_repo, "status": "queued",
        "total_files": len(files), "files_done": 0, "current_file": "",
        "received_bytes": 0, "total_bytes": total_bytes,
        "local_dir": os.path.abspath(local_dir), "category": category,
        "category_source": category_source, "error": "", "speed_mbps": 0.0,
    }
    cancel_event = threading.Event()
    _download_cancels[download_id] = cancel_event
    background_tasks.add_task(_model_download_worker, download_id, target_repo, local_dir, files, cancel_event, category)
    return _snapshot_download(download_id)


@app.get("/models/downloads/{download_id}")
def get_model_download(download_id: str):
    snap = _snapshot_download(download_id)
    if not snap:
        raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Download not found."}})
    return snap


@app.post("/models/downloads/{download_id}/cancel")
def cancel_model_download(download_id: str):
    ev = _download_cancels.get(download_id)
    rec = _model_downloads.get(download_id)
    if not rec:
        raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Download not found."}})
    if ev is not None:
        ev.set()
    return {"id": download_id, "status": rec["status"], "cancel_requested": True}


@app.get("/models/search")
def search_models(
    q: str = Query(..., min_length=1, description="Search query for Hugging Face models"),
    pipeline: Optional[str] = Query(None, description="Optional pipeline tag filter (e.g. text-to-audio, text-to-image)"),
    limit: int = Query(20, ge=1, le=50, description="Max results to return")
):
    """Dynamically search Hugging Face Hub for models."""
    try:
        results = model_manager.search_huggingface(query=q, pipeline_tag=pipeline, limit=limit)
        return {"query": q, "count": len(results), "models": results}
    except Exception as e:
        logger.error(f"Hugging Face search failed for query '{q}': {e}")
        raise HTTPException(status_code=500, detail=f"Hugging Face search failed: {str(e)}")


@app.delete("/models/custom/{model_id}")
def delete_custom_model(model_id: str):
    """Delete a custom registered model and its local files."""
    success = model_manager.delete_custom_model(model_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Custom model '{model_id}' not found.")
    _invalidate_model_tree()
    return {"status": "deleted", "model_id": model_id}


class CustomModelUpdateRequest(SQLModel):
    category: Optional[str] = None
    name: Optional[str] = None


@app.patch("/models/custom/{model_id}")
def update_custom_model(model_id: str, req: CustomModelUpdateRequest):
    """Update custom model metadata (e.g. category audio/image/video)."""
    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    updated = model_manager.update_custom_model(model_id, updates)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Custom model '{model_id}' not found.")
    return {"status": "success", "model": updated}


def _snapshot_download(download_id: str) -> Optional[Dict[str, Any]]:
    rec = _model_downloads.get(download_id)
    if not rec:
        return None
    pct = round(100 * rec["received_bytes"] / rec["total_bytes"]) if rec["total_bytes"] else None
    return {**rec, "progress_percent": pct}


def _model_download_worker(download_id: str, repo_id: str, local_dir: str, files: List[Any], cancel_event: threading.Event, category: Optional[str] = None):
    from huggingface_hub import hf_hub_download

    rec = _model_downloads[download_id]
    rec["status"] = "downloading"
    # Windows still enforces MAX_PATH; the extended-length form keeps our own
    # file operations working on deep model paths. `local_dir` stays plain for
    # huggingface_hub, which builds and opens its own paths.
    long_dir = win_long_path(local_dir)
    path_warning = win_path_length_warning(
        [os.path.join(local_dir, fname) for fname, _ in files]
    )
    if path_warning:
        logger.warning(path_warning)
        rec["warning"] = path_warning
    try:
        os.makedirs(long_dir, exist_ok=True)
        # Account for already-present complete shards (resume / retry of same repo).
        completed_bytes = 0
        for fname, size in files:
            dest = os.path.join(long_dir, fname)
            try:
                if os.path.isfile(dest) and os.path.getsize(dest) == size:
                    rec["files_done"] += 1
                    completed_bytes += size
            except OSError:
                pass
        rec["received_bytes"] = completed_bytes
        for fname, size in files:
            if cancel_event.is_set():
                rec["status"] = "cancelled"
                return
            dest = os.path.join(long_dir, fname)
            try:
                if os.path.isfile(dest) and os.path.getsize(dest) == size:
                    continue  # already complete; counted above
            except OSError:
                pass
            rec["current_file"] = fname
            last_err: Optional[Exception] = None

            # Byte-level progress while a single (possibly 28 GB) shard transfers.
            # Without this, progress only moved between files, so a large model
            # looked frozen — and a failure at 61% looked like a hang.
            base_done_bytes = completed_bytes
            stop_monitor = threading.Event()

            def _monitor_progress():
                last_bytes = 0
                last_t = time.monotonic()
                while not stop_monitor.is_set():
                    time.sleep(0.5)
                    current_bytes = 0
                    dest = os.path.join(long_dir, fname)
                    try:
                        if os.path.isfile(dest):
                            current_bytes = os.path.getsize(dest)
                        else:
                            for root_dir, _, walked in os.walk(long_dir):
                                for candidate in walked:
                                    if candidate.endswith(".incomplete"):
                                        p_path = os.path.join(root_dir, candidate)
                                        if os.path.isfile(p_path):
                                            current_bytes += os.path.getsize(p_path)
                    except OSError:
                        pass
                    now = time.monotonic()
                    dt = max(0.1, now - last_t)
                    if rec.get("total_bytes"):
                        rec["received_bytes"] = min(rec["total_bytes"], base_done_bytes + current_bytes)
                    rec["speed_mbps"] = round(((current_bytes - last_bytes) / dt) / (1024 * 1024), 2)
                    last_bytes = current_bytes
                    last_t = now

            monitor = threading.Thread(target=_monitor_progress, daemon=True)
            monitor.start()
            try:
                for attempt in range(3):
                    try:
                        hf_hub_download(repo_id=repo_id, filename=fname, local_dir=local_dir)
                        last_err = None
                        break
                    except Exception as e:
                        last_err = e
                        logger.warning(f"Download {download_id} {fname} attempt {attempt + 1}/3 failed: {e}")
                        time.sleep(2 ** attempt)
            finally:
                stop_monitor.set()
                monitor.join(timeout=1.0)
            if last_err is not None:
                raise last_err
            rec["files_done"] += 1
            completed_bytes += size
            rec["received_bytes"] = completed_bytes
        rec["status"] = "completed"
        rec["current_file"] = ""
        try:
            # Remove hf transfer bookkeeping polluting the weights dir (harmless, keeps layout canonical).
            import glob as _glob
            for stray in _glob.glob(os.path.join(long_dir, ".cache", "huggingface", "download", "*.lock")):
                try:
                    os.remove(stray)
                except OSError:
                    pass
        except Exception:
            pass
        _invalidate_model_tree()
        try:
            meta = {"local_path": os.path.abspath(local_dir)}
            if category:
                meta["category"] = category
            model_manager.register_custom_model(repo_id, metadata=meta)
        except Exception as reg_err:
            logger.warning(f"Could not auto-register custom model {repo_id}: {reg_err}")
    except Exception as e:
        rec["status"] = "error"
        rec["error"] = describe_fs_error(e)
        logger.error(f"Model download {download_id} failed: {e}")
    finally:
        _download_cancels.pop(download_id, None)


@app.get("/profiles")
def list_artist_profiles(
    project_id: Optional[str] = None,
    with_stats: int = 0,
    limit: int = 100,
    offset: int = 0,
    q: Optional[str] = None,
):
    """List artist profiles. `with_stats=1` adds per-profile crew/release counts
    and last-activity (the artist grid renders them without N detail fetches).
    `q` is a server-side text filter (name/bio/tags, case-insensitive) so
    search stays correct while paged."""
    with Session(engine) as session:
        stmt = select(ArtistProfile)
        if project_id:
            stmt = stmt.where(ArtistProfile.project_id == project_id)
        if q and q.strip():
            needle = f"%{q.strip().lower()}%"
            stmt = stmt.where(or_(
                func.lower(ArtistProfile.name).like(needle),
                func.lower(ArtistProfile.bio).like(needle),
                func.lower(ArtistProfile.tags).like(needle),
            ))
        total = session.exec(select(func.count()).select_from(stmt.subquery())).one()
        profiles = session.exec(
            stmt.order_by(ArtistProfile.created_at.desc())
            .offset(max(0, offset)).limit(max(1, min(200, limit)))
        ).all()
        out: Dict[str, Any] = {"profiles": profiles, "total": int(total[0]) if isinstance(total, Sequence) else int(total)}
        if with_stats and profiles:
            ids = [str(p.id) for p in profiles]
            # Group rows are keyed by the canonical column value; the response is
            # keyed by the hyphenated id the client used.
            canonical = {canonical_id(i) or i: i for i in ids}
            stats = {pid: {"crew_count": 0, "release_count": 0, "last_activity": None} for pid in ids}
            for pid, cnt in session.exec(
                select(AgentAssignment.profile_id, func.count())
                .where(AgentAssignment.profile_id.in_(list(canonical)))
                .group_by(AgentAssignment.profile_id)
            ).all():
                key = canonical.get(pid)
                if key in stats:
                    stats[key]["crew_count"] = int(cnt)
            for pid, cnt, latest in session.exec(
                select(Release.profile_id, func.count(), func.max(Release.created_at))
                .where(Release.profile_id.in_(list(canonical)))
                .group_by(Release.profile_id)
            ).all():
                key = canonical.get(pid)
                if key in stats:
                    stats[key]["release_count"] = int(cnt)
                    stats[key]["last_activity"] = str(latest) if latest else None
            for p in profiles:
                prof_ts = str(p.updated_at) if p.updated_at else None
                cur = stats[str(p.id)]["last_activity"]
                stats[str(p.id)]["last_activity"] = max(prof_ts, cur) if (prof_ts and cur) else (prof_ts or cur)
            out["stats"] = stats
        return out


@app.patch("/profiles/{profile_id}/cover")
async def set_profile_cover(profile_id: UUID, payload: ProfileCoverRequest):
    """Attach an uploaded image (via /upload/image) as the artist's visual identity."""
    path = (payload.cover_image_path or "").strip()
    if not path or not path.startswith("/"):
        raise HTTPException(status_code=422, detail={"error": {"code": "invalid_input", "message": "cover_image_path must be a public /image path from /upload/image."}})
    with Session(engine) as session:
        profile = session.get(ArtistProfile, profile_id)
        if not profile:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Artist profile not found."}})
        profile.cover_image_path = path
        profile.updated_at = datetime.now(timezone.utc)
        session.add(profile)
        session.commit()
        session.refresh(profile)
        return profile


@app.post("/profiles")
def create_artist_profile(payload: ArtistProfileCreate):
    with Session(engine) as session:
        # Project scoping enforcement: a profile may only point at a real project.
        if payload.project_id:
            try:
                pid = UUID(payload.project_id)
            except (ValueError, AttributeError):
                raise HTTPException(status_code=422, detail={"error": {"code": "invalid_input", "message": "project_id must be a valid UUID."}})
            if not session.get(Project, pid):
                raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Project not found for this profile."}})
        profile = ArtistProfile(**payload.model_dump())
        session.add(profile)
        session.commit()
        session.refresh(profile)
        return profile


@app.get("/profiles/{profile_id}")
def get_artist_profile(profile_id: UUID):
    with Session(engine) as session:
        profile = session.get(ArtistProfile, profile_id)
        if not profile:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Artist profile not found."}})
        assignments = session.exec(
            select(AgentAssignment).where(AgentAssignment.profile_id == canonical_id(profile.id))
        ).all()
        releases = session.exec(
            select(Release).where(Release.profile_id == canonical_id(profile.id)).order_by(Release.created_at.desc())
        ).all()
        return {"profile": profile, "assignments": assignments, "releases": releases}


@app.post("/profiles/{profile_id}/lore/generate")
async def generate_profile_lore(profile_id: UUID):
    """World-Builder run: imagine/refresh the artist's canonical lore document.

    Grounded on the profile's name/bio/tags and any existing lore (regeneration
    extends rather than contradicts). Persists to lore_json on success and
    writes a full ledger row; crew model overrides apply like any other
    profile-scoped agent run."""
    entry = get_agent("world_builder")
    with Session(engine) as session:
        profile = session.get(ArtistProfile, profile_id)
        if not profile:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Artist profile not found."}})
        brief = entry.input_schema.model_validate({
            "artist_name": profile.name,
            "artist_bio": profile.bio or "",
            "tags": profile.tags or "",
        })
        chain_head, existing_lore = resolve_artist_grounding(session, str(profile_id), "world_builder")

    ctx = RunContext(
        agent_name="world_builder",
        artist_profile_id=canonical_id(profile_id),
        artist_lore=existing_lore or None,
    )
    with Session(engine) as session:
        run_row = AgentRun(
            agent_name="world_builder", status="running",
            profile_id=canonical_id(profile_id),
            input_json=brief.model_dump_json(),
        )
        session.add(run_row)
        session.commit()
        session.refresh(run_row)
        run_id = str(run_row.id)

    ctx.run_id = run_id
    started = time.monotonic()
    try:
        result = await entry.agent.run(brief, ctx, ResiliencePolicy(chain_head=chain_head))
    except Exception as exc:
        exc_response = _agent_error_response(exc)
        err_detail = getattr(exc_response, "detail", {})
        err_meta = err_detail.get("error", {}) if isinstance(err_detail, dict) else {}
        with Session(engine) as session:
            row = session.get(AgentRun, UUID(run_id))
            row.status = "failed"
            row.error_type = err_meta.get("code", "internal_error")
            row.error_message = str(exc)[:2000]
            row.attempts_json = json.dumps(err_meta.get("attempts", []), default=str)
            row.finished_at = datetime.now(timezone.utc)
            session.add(row)
            session.commit()
        raise exc_response

    output = result.output.model_dump(mode="json")
    with Session(engine) as session:
        row = session.get(AgentRun, UUID(run_id))
        row.status = "succeeded"
        row.output_json = json.dumps({"output": output}, default=str)
        row.tokens_in = getattr(result, "tokens_in", 0)
        row.tokens_out = getattr(result, "tokens_out", 0)
        row.latency_ms = getattr(result, "latency_ms", int((time.monotonic() - started) * 1000))
        row.attempts_json = json.dumps([a.to_dict() for a in getattr(result, "attempts", [])], default=str)
        row.finished_at = datetime.now(timezone.utc)
        session.add(row)
        # Persist canon onto the artist.
        profile = session.get(ArtistProfile, profile_id)
        profile.lore_json = json.dumps(output, default=str)
        profile.updated_at = datetime.now(timezone.utc)
        session.add(profile)
        session.commit()
        session.refresh(profile)
    return {"run": run_id, "lore": output, "profile": profile}


@app.patch("/profiles/{profile_id}")
def update_artist_profile(profile_id: UUID, payload: ArtistProfileUpdate):
    with Session(engine) as session:
        profile = session.get(ArtistProfile, profile_id)
        if not profile:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Artist profile not found."}})
        updates = payload.model_dump(exclude_unset=True)
        for k, v in updates.items():
            setattr(profile, k, v)
        profile.updated_at = datetime.now(timezone.utc)
        session.add(profile)
        session.commit()
        session.refresh(profile)
        return profile


@app.delete("/profiles/{profile_id}")
def delete_artist_profile(profile_id: UUID):
    """Delete an artist identity with an explicit, tested cascade policy:

    - Refuse (409) while any active run references the profile or one of its
      releases — cancel the run first.
    - Crew assignments die with the profile.
    - Release containers are deleted; their Jobs are DETACHED (release_id and
      artist_profile_id cleared) so finished tracks survive in Explore as
      standalone history instead of dangling or disappearing.
    """
    with Session(engine) as session:
        profile = session.get(ArtistProfile, profile_id)
        if not profile:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Artist profile not found."}})
        releases = session.exec(
            select(Release).where(Release.profile_id == canonical_id(profile.id))
        ).all()
        release_ids = {canonical_id(r.id) for r in releases}
        # Block deletion while a run is live on this profile or one of its
        # releases (indexed: profile_id / release_id columns; in_([]) is safe).
        blocking = session.exec(
            select(AgentRun).where(
                AgentRun.status.in_(ACTIVE_RUN_STATUSES),
                or_(
                    AgentRun.profile_id == canonical_id(profile_id),
                    AgentRun.release_id.in_(list(release_ids)),
                ),
            )
        ).all()
        if blocking:
            raise HTTPException(status_code=409, detail={
                "error": {"code": "active_run",
                          "message": f"An agent run is {blocking[0].status} for this artist — cancel it before deleting."}})
        detached = 0
        for a in session.exec(
            select(AgentAssignment).where(AgentAssignment.profile_id == canonical_id(profile.id))
        ).all():
            session.delete(a)
        for rel in releases:
            for job in session.exec(select(Job).where(Job.release_id == canonical_id(rel.id))).all():
                job.release_id = None
                job.artist_profile_id = None
                session.add(job)
                detached += 1
            session.delete(rel)
        session.delete(profile)
        session.commit()
        return {"status": "deleted", "id": str(profile_id), "releases_deleted": len(releases), "jobs_detached": detached}


@app.put("/profiles/{profile_id}/assignments")
def set_artist_assignments(profile_id: UUID, payload: AgentAssignmentSet):
    ALLOWED_ROLES = {"experiencer", "songwriter", "producer", "stylist", "critic"}
    # Providers an override may pin to — mirrors LLMService._get_provider's
    # dispatch table. Unknown names would waste a failover attempt per run.
    ALLOWED_PROVIDERS = {"nvidia", "deepseek", "openai", "gemini", "openrouter",
                         "opencode", "omlx", "ollama", "lmstudio", "anthropic"}
    for a in (payload.assignments if hasattr(payload, "assignments") else []):
        if getattr(a, "role", "") not in ALLOWED_ROLES:
            raise HTTPException(status_code=422, detail={"error": {"code": "invalid_input", "message": f"Unknown crew role '{a.role}'. Allowed: {sorted(ALLOWED_ROLES)}"}})
        provider = getattr(a, "model_provider", None)
        if provider and provider not in ALLOWED_PROVIDERS:
            raise HTTPException(status_code=422, detail={"error": {"code": "invalid_input", "message": f"Unknown provider '{provider}'. Allowed: {sorted(ALLOWED_PROVIDERS)}"}})
    """Replace the artist's entire crew atomically (no drift, no partial state)."""
    with Session(engine) as session:
        profile = session.get(ArtistProfile, profile_id)
        if not profile:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Artist profile not found."}})
        for name in {a.agent_name for a in payload.assignments}:
            if name not in AGENTS:
                raise HTTPException(status_code=400, detail={
                    "error": {"code": "unknown_agent", "message": f"No agent registered as '{name}'."}
                })
        existing = session.exec(
            select(AgentAssignment).where(AgentAssignment.profile_id == canonical_id(profile.id))
        ).all()
        for a in existing:
            session.delete(a)
        created = []
        for spec in payload.assignments:
            row = AgentAssignment(
                profile_id=canonical_id(profile_id),
                role=spec.role,
                agent_name=spec.agent_name,
                model_provider=spec.model_provider,
                model=spec.model,
                config_json=spec.config_json,
            )
            session.add(row)
            created.append(row)
        profile.updated_at = datetime.now(timezone.utc)
        session.add(profile)
        session.commit()
        for r in created:
            session.refresh(r)
        return {"assignments": created}


@app.post("/releases")
def create_release(payload: ReleaseCreate):
    with Session(engine) as session:
        profile = session.get(ArtistProfile, UUID(payload.profile_id))
        if not profile:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Artist profile not found."}})
        release = Release(profile_id=canonical_id(payload.profile_id), title=payload.title, description=payload.description)
        # Persist the studio's vision so produce() reuses ITS seeds (track
        # target honored) instead of re-imagining with the default count.
        if payload.vision:
            release.vision_json = json.dumps(payload.vision, default=str)
        session.add(release)
        session.commit()
        session.refresh(release)
        return release


@app.get("/releases/{release_id}")
def get_release(release_id: UUID):
    with Session(engine) as session:
        release = session.get(Release, release_id)
        if not release:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Release not found."}})
        track_total = len(session.exec(select(Job.id).where(Job.release_id == canonical_id(release_id), Job.deleted_at.is_(None))).all())
        active = session.exec(
            select(AgentRun.id).where(
                AgentRun.agent_name == "album_orchestrator",
                AgentRun.status.in_(ACTIVE_RUN_STATUSES),
                AgentRun.release_id == canonical_id(release_id),
            )
        ).first()
        return {"release": release, "track_total": track_total, "active_run": active is not None}


@app.patch("/releases/{release_id}")
def update_release(release_id: UUID, payload: ReleaseUpdate):
    """Rename / re-describe a release or move it through the status lifecycle."""
    with Session(engine) as session:
        release = session.get(Release, release_id)
        if not release:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Release not found."}})
        updates = payload.model_dump(exclude_unset=True)
        new_status = updates.pop("status", None)
        if new_status is not None:
            try:
                transition_release(release, str(new_status))
            except ValueError as e:
                raise HTTPException(status_code=422, detail={"error": {"code": "invalid_transition", "message": str(e)}})
        title = updates.get("title")
        if title is not None and not str(title).strip():
            raise HTTPException(status_code=422, detail={"error": {"code": "invalid_input", "message": "Release title cannot be empty."}})
        for k, v in updates.items():
            setattr(release, k, v)
        release.updated_at = datetime.now(timezone.utc)
        session.add(release)
        session.commit()
        session.refresh(release)
        return release


@app.delete("/releases/{release_id}")
def delete_release(release_id: UUID):
    """Delete a release container. Its Jobs are DETACHED (release_id cleared,
    artist provenance kept) so finished tracks survive in Explore. Refuses
    while an album run is live on this release."""
    with Session(engine) as session:
        release = session.get(Release, release_id)
        if not release:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Release not found."}})
        active = session.exec(
            select(AgentRun).where(
                AgentRun.agent_name == "album_orchestrator",
                AgentRun.status.in_(ACTIVE_RUN_STATUSES),
                AgentRun.release_id == canonical_id(release_id),
            )
        ).all()
        if active:
            raise HTTPException(status_code=409, detail={"error": {"code": "run_active",
                "message": f"An album run is {active[0].status} for this release — cancel it before deleting."}})
        detached = 0
        for job in session.exec(select(Job).where(Job.release_id == canonical_id(release_id))).all():
            job.release_id = None
            session.add(job)
            detached += 1
        session.delete(release)
        session.commit()
        return {"status": "deleted", "id": str(release_id), "jobs_detached": detached}


def prune_agent_runs(max_age_days: int) -> int:
    """Ledger retention (C3): drop old leaf run rows so agent_runs cannot grow
    unbounded. Album cursors (album_orchestrator/track_retry) are NEVER pruned —
    the tracklist dedupe and resume paths depend on them. Created_at values mix
    naive/aware storage, so age is judged after parsing (honest over clever)."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    with Session(engine) as session:
        rows = session.exec(
            select(AgentRun).where(
                AgentRun.status.not_in(ACTIVE_RUN_STATUSES),
                AgentRun.agent_name.not_in(["album_orchestrator", "track_retry"]),
            )
        ).all()
        doomed = []
        for r in rows:
            try:
                created = r.created_at if isinstance(r.created_at, datetime) else datetime.fromisoformat(str(r.created_at))
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                if created < cutoff:
                    doomed.append(r)
            except (ValueError, TypeError):
                continue  # unparseable timestamp → keep (never silently lose history)
        for r in doomed:
            session.delete(r)
        session.commit()
        return len(doomed)


@app.delete("/agents/runs")
def prune_agent_runs_endpoint(older_than_days: Optional[int] = None):
    """Manual ledger prune. Defaults to MILIMO_RUN_RETENTION_DAYS (30)."""
    days = older_than_days
    if days is None:
        try:
            days = int(os.environ.get("MILIMO_RUN_RETENTION_DAYS", "30"))
        except ValueError:
            days = 30
    if days <= 0:
        raise HTTPException(status_code=422, detail={"error": {"code": "invalid_input", "message": "older_than_days must be a positive integer."}})
    deleted = prune_agent_runs(days)
    return {"status": "pruned", "older_than_days": days, "deleted": deleted}


@app.get("/releases/{release_id}/tracks")
def release_tracks(release_id: UUID):
    """Tracklist with artifact inventory — the artist section's view of its music.

    Retry deduplication: when an album orchestrator cursor exists for this
    release, it decides which Job won each seed slot; superseded retry rows
    are hidden while failed attempts without a winning replacement stay
    visible. Non-orchestrated releases list every Job chronologically."""
    with Session(engine) as session:
        release = session.get(Release, release_id)
        if not release:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Release not found."}})
        rows = session.exec(
            select(Job).where(Job.release_id == canonical_id(release_id)).order_by(Job.created_at)
        ).all()
        album_runs = session.exec(
            select(AgentRun)
            .where(AgentRun.agent_name == "album_orchestrator", AgentRun.release_id == canonical_id(release_id))
            .order_by(AgentRun.created_at.desc())
        ).all()
        out = []
        # 3A: critic verdicts (if the album run collected any) join by slot.
        reviews: Dict[str, Any] = {}
        if album_runs:
            try:
                _rv = json.loads(album_runs[0].state_json or "{}").get("reviews")
                if isinstance(_rv, dict):
                    reviews = _rv
            except Exception:
                reviews = {}
        for j, seed_slot in resolve_track_rows(rows, album_runs, str(release_id)):
            if j is None:
                # Tombstone: cursor's winning job is gone (deleted/detached).
                # Synthetic id (never submitted to mutations — the frontend
                # excludes missing rows from reorder payloads, and track-order
                # validation would 422 unknown ids).
                out.append({
                    "id": f"missing-slot-{seed_slot}",
                    "title": "(missing track)", "status": "missing",
                    "duration_ms": 0, "seed": None, "seed_slot": seed_slot,
                    "artifacts": {"audio": None, "midi": None, "musicxml": None,
                                  "stems": None, "mastered": None},
                    "used_real_inference": False, "review": None, "created_at": "",
                })
                continue
            review = reviews.get(str(seed_slot)) if seed_slot is not None else None
            out.append({
                "id": str(j.id), "title": j.title, "status": j.status.value if hasattr(j.status, "value") else str(j.status),
                "duration_ms": j.duration_ms, "seed": j.seed, "seed_slot": seed_slot,
                "artifacts": {"audio": j.audio_path, "midi": j.midi_path,
                              "musicxml": j.musicxml_path, "stems": j.stems_json,
                              "mastered": j.mastered_path},
                "used_real_inference": not bool(j.used_fallback_synth),
                "review": review,
                "created_at": str(j.created_at),
            })
        done = sum(1 for r in out if r["status"] == "completed")
        # B2: explicit curation order wins; unordered tracks keep cursor/natural
        # order after the positioned ones (stable sort).
        try:
            order = json.loads(release.track_order_json or "[]")
        except Exception:
            order = []
        if isinstance(order, list) and order:
            pos = {str(x): i for i, x in enumerate(order)}
            out.sort(key=lambda r: pos.get(r["id"], len(order)))
        return {"release_id": str(release_id), "title": release.title,
                "status": release.status,
                "tracks": out, "succeeded": done, "total": len(out),
                "rollup": "completed" if done == len(out) and out else ("partial" if done else "pending")}


@app.patch("/releases/{release_id}/track-order")
def set_release_track_order(release_id: UUID, payload: ReleaseTrackOrderRequest):
    """Curate the tracklist order. `job_ids` may be a subset — ordered jobs are
    positioned first, remaining tracks keep their natural order after them."""
    ids_raw = (payload.job_ids if payload.job_ids is not None else payload.track_order) or []
    if not isinstance(ids_raw, list):
        raise HTTPException(status_code=422, detail={"error": {"code": "invalid_input", "message": "job_ids must be an array of track ids."}})
    seen: set = set()
    ids = []
    for x in ids_raw:
        s = str(x)
        if s not in seen:
            seen.add(s)
            ids.append(s)
    with Session(engine) as session:
        release = session.get(Release, release_id)
        if not release:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Release not found."}})
        valid = {str(r) for r in session.exec(select(Job.id).where(Job.release_id == canonical_id(release_id), Job.deleted_at.is_(None))).all()}
        unknown = [i for i in ids if i not in valid]
        if unknown:
            raise HTTPException(status_code=422, detail={"error": {"code": "invalid_input", "message": f"Unknown track ids for this release: {unknown[:3]}"}})
        release.track_order_json = json.dumps(ids)
        release.updated_at = datetime.now(timezone.utc)
        session.add(release)
        session.commit()
        return {"status": "ok", "track_order": ids}


@app.delete("/releases/{release_id}/tracks/{job_id}")
def detach_release_track(release_id: UUID, job_id: UUID):
    """Detach a single track from a release without deleting the job or project."""
    with Session(engine) as session:
        release = session.get(Release, release_id)
        if not release:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Release not found."}})
        job = session.get(Job, job_id)
        # Release ids are stored canonically; compare like for like (plan 2.8).
        if not job or canonical_id(job.release_id) != canonical_id(release_id):
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Track not found in this release."}})

        job.release_id = None
        session.add(job)

        try:
            order = json.loads(release.track_order_json or "[]")
            if isinstance(order, list) and str(job_id) in order:
                order = [x for x in order if x != str(job_id)]
                release.track_order_json = json.dumps(order)
                session.add(release)
        except Exception:
            pass

        session.commit()
        return {"status": "ok", "message": "Track detached from release."}


@app.post("/releases/{release_id}/tracks")
def attach_release_track(release_id: UUID, payload: ReleaseTrackAttachRequest):
    """Attach an existing job/track to a release."""
    target_job_id = payload.job_id if payload else None
    if not target_job_id:
        raise HTTPException(status_code=422, detail={"error": {"code": "invalid_input", "message": "job_id is required."}})
    with Session(engine) as session:
        release = session.get(Release, release_id)
        if not release:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Release not found."}})
        job = session.get(Job, UUID(str(target_job_id)))
        if not job:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Job not found."}})

        job.release_id = canonical_id(release_id)
        if release.profile_id:
            job.artist_profile_id = str(release.profile_id)
        session.add(job)

        try:
            order = json.loads(release.track_order_json or "[]")
            if isinstance(order, list) and str(target_job_id) not in order:
                order.append(str(target_job_id))
                release.track_order_json = json.dumps(order)
                session.add(release)
        except Exception:
            pass

        session.commit()
        return {"status": "ok", "message": "Track attached to release."}


@app.post("/releases/{release_id}/tracks/{job_id}/retry")
async def retry_release_track(release_id: UUID, job_id: UUID):
    """Re-produce ONE failed album seed (its own run, own ledger row).

    Refuses when the job isn't a recorded failed attempt (only failures are
    retryable — completed slots are already the truth) or when another run is
    live on the release. On success the album cursor's slot winner is
    replaced, so the tracklist dedupes to the new job automatically."""
    from app.agents.orchestrator.album import AlbumOrchestrator, retry_single_seed

    with Session(engine) as session:
        release = session.get(Release, release_id)
        if not release:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Release not found."}})

        # Live-run guard first: any active orchestrator/retry on this release
        # blocks new work regardless of what is being retried.
        live = session.exec(
            select(AgentRun).where(
                AgentRun.agent_name.in_(["album_orchestrator", "track_retry"]),
                AgentRun.status.in_(ACTIVE_RUN_STATUSES),
                AgentRun.release_id == canonical_id(release_id),
            )
        ).all()
        if live:
            raise HTTPException(status_code=409, detail={"error": {"code": "run_active",
                "message": f"A run is {live[0].status} for this release — wait or cancel it first."}})

        target: Optional[tuple] = None  # (album_run, seed_slot)
        for r in session.exec(
            select(AgentRun).where(
                AgentRun.agent_name == "album_orchestrator",
                AgentRun.release_id == canonical_id(release_id),
            )
        ).all():
            try:
                st = json.loads(r.state_json or "{}")
            except Exception:
                continue
            for slot, jids in (st.get("failed_jobs") or {}).items():
                jid_list = jids if isinstance(jids, list) else [jids]
                if str(job_id) in [str(x) for x in jid_list]:
                    target = (r, int(slot))
                    break
            if target:
                break
        if target is None:
            raise HTTPException(status_code=422, detail={"error": {"code": "not_retryable",
                "message": "Only failed album track attempts can be retried."}})
        # Retry inherits the album run's crew flags.
        try:
            album_cfg = json.loads(target[0].input_json or "{}")
        except Exception:
            album_cfg = {}
        crew = album_cfg.get("crew") if isinstance(album_cfg.get("crew"), dict) else {}

        parent = AgentRun(agent_name="track_retry", status="queued",
                          profile_id=str(release.profile_id),
                          release_id=canonical_id(release_id),
                          input_json=json.dumps({
                              "release_id": str(release_id),
                              "job_id": str(job_id),
                              "seed_slot": target[1],
                              "album_run_id": str(target[0].id),
                              "crew": crew,
                          }))
        session.add(parent)
        session.commit()
        session.refresh(parent)

    orchestrator = AlbumOrchestrator(run_registry, event_manager.publish)
    spawn_background_task(retry_single_seed(
        parent_run_id=parent.id, release_id=release_id,
        engine=engine, orchestrator=orchestrator))
    return {"run_id": str(parent.id), "status": "queued", "seed_slot": target[1]}


@app.post("/releases/{release_id}/produce", status_code=202)
async def produce_release(release_id: UUID, payload: Optional[ProduceReleaseRequest] = None):
    """Album Orchestrator: vision → per-seed songwriter+generation children.

    Gated-by-default (pauses after each track; approve via /agents/runs/{id}/resume).
    body: {"autopilot": bool, "budget": {"deadline_s"?: float}}"""
    from app.agents.orchestrator import BudgetState
    from app.agents.orchestrator.album import AlbumOrchestrator

    autopilot = bool(payload.autopilot) if payload else False
    caps = (payload.budget if payload else None) or {}
    budget = BudgetState(
        deadline_s=float(caps["deadline_s"]) if caps.get("deadline_s") else None,
    )

    with Session(engine) as session:
        release = session.get(Release, release_id)
        if not release:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Release not found."}})
        # Concurrency guard: one live orchestrator per release. Producing twice
        # would double-spend and interleave two cursors on the same slots.
        active = session.exec(
            select(AgentRun).where(
                AgentRun.agent_name == "album_orchestrator",
                AgentRun.status.in_(ACTIVE_RUN_STATUSES),
                AgentRun.release_id == canonical_id(release_id),
            )
        ).all()
        if active:
            raise HTTPException(status_code=409, detail={"error": {"code": "run_active",
                "message": f"An album run is already {active[0].status} for this release — resume or cancel it before producing again."}})
        # Crew flags (opt-in): stylist refines tags pre-generation; critic gates
        # the draft with one bounded revision. Default OFF — cost control.
        crew_in = (payload.crew if payload else None) or {}
        crew = {"stylist": bool(crew_in.get("stylist")), "critic": bool(crew_in.get("critic"))}
        parent = AgentRun(agent_name="album_orchestrator", status="queued",
                          input_json=json.dumps({"release_id": str(release_id), "autopilot": autopilot, "crew": crew}),
                          profile_id=str(release.profile_id),
                          release_id=canonical_id(release_id),
                          budget_json=json.dumps({"caps": {"deadline_s": budget.deadline_s}}))
        session.add(parent)
        session.commit()
        session.refresh(parent)

    orchestrator = AlbumOrchestrator(run_registry, event_manager.publish)
    spawn_background_task(orchestrator.execute(
        parent_run_id=parent.id, release_id=release_id,
        autopilot=autopilot, engine=engine, budget=budget))
    return {"run_id": str(parent.id), "status": "queued", "autopilot": autopilot}


@app.post("/agents/runs/{run_id}/resume")
async def resume_agent_run(run_id: UUID, payload: Optional[AgentResumeRequest] = None):
    """Approve + continue a gated album run (or re-kick an interrupted one).
    Cursor state_json decides what still needs doing."""
    from app.agents.orchestrator.album import AlbumOrchestrator

    with Session(engine) as session:
        run = session.get(AgentRun, run_id)
        if not run:
            raise HTTPException(status_code=404, detail={"error": {"code": "not_found", "message": "Run not found."}})
        if run.status not in ("awaiting_approval", "interrupted"):
            raise HTTPException(status_code=409, detail={"error": {"code": "invalid_state",
                "message": f"Run is '{run.status}'; only awaiting_approval/interrupted runs can resume."}})
        try:
            cfg = json.loads(run.input_json or "{}")
        except Exception:
            cfg = {}
        release_id = UUID(cfg["release_id"])
        run.status = "running"
        session.add(run); session.commit()

    orchestrator = AlbumOrchestrator(run_registry, event_manager.publish)
    spawn_background_task(orchestrator.execute(
        parent_run_id=run_id, release_id=release_id,
        autopilot=bool(payload.autopilot) if payload else False,
        engine=engine))
    return {"run_id": str(run_id), "status": "resumed"}


@app.get("/profiles/{profile_id}/releases")
def list_releases(profile_id: UUID, limit: int = 100, offset: int = 0):
    with Session(engine) as session:
        base = select(Release).where(Release.profile_id == canonical_id(profile_id))
        total = session.exec(select(func.count()).select_from(base.subquery())).one()
        releases = session.exec(
            base.order_by(Release.created_at.desc())
            .offset(max(0, offset)).limit(max(1, min(200, limit)))
        ).all()
        return {"releases": releases, "total": int(total[0]) if isinstance(total, Sequence) else int(total)}


@app.post("/tracks/{job_id}/midi")
async def update_track_midi(job_id: str, notes: List[Dict[str, Any]] = Body(...)):
    """Save edited note events from the DAW Piano Roll and re-generate MIDI and MusicXML."""
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Track not found")

        clean_id = str(job.id).replace("-", "")
        bg = json.loads(job.beat_grid_json) if job.beat_grid_json else {}
        bpm = float(bg.get("bpm", 120.0))

        result = await muscriptor_provider.update_midi_notes(clean_id, notes, bpm=bpm)
        job.notes_json = result.notes_json
        job.midi_path = result.midi_path
        job.musicxml_path = result.musicxml_path

        session.add(job)
        session.commit()
        session.refresh(job)

        return {"status": "saved", "job": job}


@app.get("/workspace/{job_id}/session")
def get_workspace_session(job_id: str):
    """Return the saved DAW session for a track (plan 3.8).

    Mix levels, loop region, tempo map, automation curves and clip edits live on
    the Job, not in one browser's localStorage, so opening the workspace on
    another machine (or after clearing storage) restores the arrangement.
    """
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Track not found")
        raw = job.session_state_json
    if not raw:
        return {"job_id": str(job_id), "version": 1, "state": None}
    try:
        state = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("Discarding unparseable session_state_json for job %s", job_id)
        state = None
    return {"job_id": str(job_id), "version": 1, "state": state}


@app.put("/workspace/{job_id}/session")
def put_workspace_session(job_id: str, payload: WorkspaceSessionRequest):
    """Persist the DAW session. The body is opaque to the server (versioned JSON)."""
    state = payload.state
    if not isinstance(state, dict):
        raise HTTPException(status_code=422, detail={"error": {
            "code": "invalid_session_state", "message": "state must be an object"}})

    serialised = json.dumps(state)
    if len(serialised) > 2_000_000:
        raise HTTPException(status_code=413, detail={"error": {
            "code": "session_too_large", "message": "Session state exceeds 2 MB."}})

    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Track not found")
        job.session_state_json = serialised
        job.updated_at = datetime.now(timezone.utc)
        session.add(job)
        session.commit()
    return {"status": "saved", "job_id": str(job_id), "bytes": len(serialised)}


@app.post("/tracks/{job_id}/midi/import")
async def import_midi_into_track(job_id: str, file: UploadFile = File(...)):
    """Import a Standard MIDI File into a track's piano roll (plan 3.7).

    The DAW could only *export* MIDI, so an external part (or a take from another
    tool) had no way in. Notes are parsed into the same NoteEvent shape the piano
    roll edits, then persisted through the normal path so undo, save and
    transcription stay consistent.
    """
    from app.core.uploads import save_upload
    from app.core.paths import get_generated_audio_dir
    from app.transcription.muscriptor_provider import muscriptor_provider

    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Track not found")

    upload_dir = get_generated_audio_dir() / "symbolic" / "imports"
    dest_path, filename = await save_upload(file, str(upload_dir), kind="midi")

    try:
        import pretty_midi

        midi = pretty_midi.PrettyMIDI(dest_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "invalid_midi", "message": f"Could not read MIDI file: {exc}"}})

    notes = []
    for instrument in midi.instruments:
        name = (instrument.name or "").strip() or ("Drums" if instrument.is_drum else "Piano")
        for note in instrument.notes:
            notes.append({
                "pitch": int(note.pitch),
                "start_time": round(float(note.start), 4),
                "duration": round(max(0.01, float(note.end) - float(note.start)), 4),
                "end_time": round(float(note.end), 4),
                "velocity": int(note.velocity),
                "instrument": name,
                "channel": 9 if instrument.is_drum else int(instrument.program // 8),
                "note_name": pretty_midi.note_number_to_name(int(note.pitch)),
            })

    if not notes:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "empty_midi", "message": "The MIDI file contains no notes."}})

    notes.sort(key=lambda n: (n["start_time"], n["pitch"]))
    tempo = 120.0
    try:
        times = midi.get_tempo_changes()[1]
        if len(times):
            tempo = float(times[0])
    except Exception:
        pass

    result = await muscriptor_provider.update_midi_notes(job_id, notes, bpm=tempo)
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if job:
            job.notes_json = result.notes_json
            job.midi_path = result.midi_path
            job.musicxml_path = result.musicxml_path
            job.updated_at = datetime.now(timezone.utc)
            session.add(job)
            session.commit()

    return {
        "status": "imported",
        "job_id": str(job_id),
        "notes": notes,
        "count": len(notes),
        "bpm": tempo,
        "filename": filename,
    }


@app.get("/tracks/{job_id}/lrc")
def get_track_lrc(job_id: str):
    """Generate and download standard .lrc synchronized lyrics for a track."""
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Track not found")

        timed_lines = []
        if job.timed_lyrics_json:
            try:
                timed_lines = json.loads(job.timed_lyrics_json)
            except Exception:
                timed_lines = []

        if not timed_lines and job.lyrics:
            dur = 180.0
            resolved = _resolve_audio_file(job.audio_path)
            if resolved:
                try:
                    import soundfile as sf
                    dur = float(sf.info(resolved).duration)
                except Exception:
                    pass
            elif getattr(job, "duration_ms", None):
                dur = float(job.duration_ms) / 1000.0
            stems_dict = json.loads(job.stems_json) if job.stems_json else {}
            vocal_stem = stems_dict.get("vocals") or stems_dict.get("part_vocals") or job.audio_path
            timed_lines = lyric_sync_engine.align_lyrics(job.lyrics, duration_sec=dur, vocal_stem_path=vocal_stem)

        title = job.title or job.prompt or "Milimo Track"
        lrc_text = lyric_sync_engine.generate_lrc(timed_lines, title=title)
        return Response(
            content=lrc_text,
            media_type="text/plain",
            headers={"Content-Disposition": f'attachment; filename="{title}.lrc"'}
        )


@app.post("/tracks/{job_id}/realign_lyrics")
def realign_track_lyrics(job_id: str, lyrics: Optional[str] = Body(None, embed=True)):
    """Recompute neural acoustic lyric timestamps on-demand for a track."""
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Track not found")

        if lyrics is not None:
            job.lyrics = lyrics

        eff_lyrics = job.lyrics or job.prompt or ""
        stems_dict = json.loads(job.stems_json) if job.stems_json else {}
        vocal_path = stems_dict.get("vocals") or stems_dict.get("part_vocals") or job.audio_path

        duration_sec = 180.0
        resolved_audio = _resolve_audio_file(job.audio_path)
        if resolved_audio:
            try:
                import soundfile as sf
                duration_sec = float(sf.info(resolved_audio).duration)
            except Exception:
                pass
        elif getattr(job, "duration_ms", None):
            duration_sec = float(job.duration_ms) / 1000.0

        timed = lyric_sync_engine.align_lyrics(
            lyrics=eff_lyrics,
            duration_sec=duration_sec,
            vocal_stem_path=vocal_path
        )
        job.timed_lyrics_json = json.dumps(timed)
        job.updated_at = datetime.now(timezone.utc)
        session.add(job)
        session.commit()
        session.refresh(job)

        event_manager.publish("job_update", {
            "job_id": str(job.id),
            "status": job.status,
            "title": job.title or job.prompt,
            "lyrics": job.lyrics,
            "timed_lyrics_json": job.timed_lyrics_json,
        })
        return {"status": "realigned", "timed_lyrics": timed, "job": job}


@app.post("/tracks/{job_id}/separate")
async def separate_track_stems(job_id: str):
    """Separate on-demand the master audio of a track into real neural stems (vocals, drums, bass, other)."""
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Track not found")
        if not job.audio_path:
            raise HTTPException(status_code=400, detail="Track has no audio")

        resolved_master = _resolve_audio_file(job.audio_path)
        if not resolved_master or not os.path.exists(resolved_master):
            raise HTTPException(status_code=404, detail="Audio file not found on disk")

        clean_id = str(job.id).replace("-", "")
        loop = asyncio.get_running_loop()
        separation_res = await loop.run_in_executor(
            None, separate_sources, resolved_master, "generated_audio/stems", clean_id, 1
        )
        real_stems = dict(separation_res.stems) if hasattr(separation_res, "stems") else dict(separation_res)
        stems_source_id = getattr(separation_res, "source_id", "bs_roformer_6stem")

        existing_stems = json.loads(job.stems_json) if job.stems_json else {}
        for k, v in real_stems.items():
            existing_stems[k] = v
        existing_stems["stems_source"] = stems_source_id
        if "sources_available" not in existing_stems:
            existing_stems["sources_available"] = [stems_source_id]
        elif stems_source_id not in existing_stems["sources_available"]:
            existing_stems["sources_available"].append(stems_source_id)

        job.stems_json = json.dumps(existing_stems)
        session.add(job)
        session.commit()
        session.refresh(job)

        return {"status": "success", "job": job}


@app.post("/workspace/{job_id}/notes")
async def save_workspace_notes(job_id: str, notes: List[Dict[str, Any]] = Body(...)):
    """Save edited note events from the Piano Roll editor and synchronize MIDI + MusicXML on disk."""
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Track not found")

        clean_id = str(job.id).replace("-", "")
        bg = json.loads(job.beat_grid_json) if job.beat_grid_json else {}
        bpm = float(bg.get("bpm", 120.0))

        result = await muscriptor_provider.update_midi_notes(clean_id, notes, bpm=bpm)
        job.notes_json = result.notes_json
        job.midi_path = result.midi_path
        job.musicxml_path = result.musicxml_path

        session.add(job)
        session.commit()
        session.refresh(job)
        return {
            "status": "saved",
            "note_count": len(notes),
            "midi_path": result.midi_path,
            "musicxml_path": result.musicxml_path,
            "job": job
        }


# --- LLM Config & Co-Writer Endpoints ---

@app.get("/models/lyrics")
def get_lyrics_models():
    return {"models": LLMService.get_models()}


@app.get("/config/llm")
def get_llm_config():
    return LLMService.get_config()


@app.post("/config/llm")
def update_llm_config(config: LLMConfigUpdate):
    try:
        if config.provider:
            LLMService.set_active_provider(config.provider)
        # Batch the provider updates: each `update_config` used to persist the whole
        # file, so one save made ten sequential writes (and ten chances to truncate).
        payload = config.model_dump(exclude_unset=True)
        batched = {
            name: payload[name]
            for name in LLMService.PROVIDER_NAMES
            if isinstance(payload.get(name), dict) and payload[name]
        }
        if batched:
            LLMService.update_configs(batched)
        return LLMService.get_config()
    except Exception as e:
        logger.error(f"Route failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail={"error": {"code": "internal_error", "message": "Unexpected server error."}})


@app.post("/config/fetch-models")
def fetch_models(request: LLMConfigUpdate):
    try:
        provider = request.provider
        if not provider:
            raise HTTPException(status_code=400, detail="Provider required")
        api_key = None
        base_url = None
        if provider == "nvidia" and request.nvidia:
            api_key = request.nvidia.api_key
            base_url = request.nvidia.base_url
        elif provider == "openai" and request.openai:
            api_key = request.openai.api_key
        elif provider == "deepseek" and request.deepseek:
            api_key = request.deepseek.api_key
        elif provider == "gemini" and request.gemini:
            api_key = request.gemini.api_key
        elif provider == "openrouter" and request.openrouter:
            api_key = request.openrouter.api_key
        elif provider == "lmstudio" and request.lmstudio:
            base_url = request.lmstudio.base_url
        elif provider == "ollama" and request.ollama:
            base_url = request.ollama.base_url
        elif provider == "opencode" and request.opencode:
            api_key = request.opencode.api_key
            base_url = request.opencode.base_url
        elif provider == "omlx" and request.omlx:
            api_key = request.omlx.api_key
            base_url = request.omlx.base_url
        elif provider == "anthropic" and request.anthropic:
            api_key = request.anthropic.api_key
            base_url = request.anthropic.base_url

        models = LLMService.fetch_available_models(provider, api_key, base_url)
        return {"models": models}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch models: {str(e)}")


@app.post("/generate/enhance_prompt")
def enhance_prompt(req: EnhancePromptRequest):
    try:
        result = LLMService.enhance_prompt(req.concept, req.model_name)
        return result
    except Exception:
        return {"topic": req.concept, "tags": "Pop, Electronic, Modern DAW Master"}


@app.post("/generate/rewrite_caption")
async def rewrite_caption(req: RewriteCaptionRequest):
    """Rewrite a brief into a professional three-heading MiniMax structured caption
    (official music-caption-rewriter workflow). Never blocks generation: the service
    falls back to a constructed caption and reports it honestly via 'rewritten'/
    'fallback_reason' instead of raising."""
    result = await LLMService.rewrite_caption(
        concept=req.concept,
        lyrics=req.lyrics,
        tags=req.tags,
        model=req.model_name,
    )
    caption = result.get("structured_caption", {})
    return {
        "global_metadata": caption.get("global_metadata", ""),
        "vocal_details": caption.get("vocal_details", ""),
        "arrangement": caption.get("arrangement", ""),
        "rewritten": result.get("rewritten", False),
        "fallback_reason": result.get("fallback_reason"),
        "families": result.get("families", []),
        "templates": result.get("templates", []),
    }


@app.post("/generate/evaluate_inspiration")
def generate_inspiration(req: InspirationRequest):
    try:
        result = LLMService.generate_inspiration(req.model_name)
        return result
    except Exception:
        return {"topic": "A cinematic journey through neon skies", "tags": "Synthwave, Electronic, 128 BPM, Punchy Drums"}


@app.post("/generate/styles")
def generate_styles(req: InspirationRequest):
    try:
        styles = LLMService.generate_styles_list(req.model_name)
        return {"styles": styles}
    except Exception:
        return {"styles": ["Pop", "Rock", "Synthwave", "R&B", "Acoustic", "Cinematic"]}


@app.post("/generate/cover-prompt")
def generate_cover_prompt(req: CoverPromptRequest):
    """Generate an evocative visual prompt for album artwork from song/project metadata.

    Returns {prompt, llm_used, provider} — llm_used is False exactly when the
    deterministic (lyrics-blind) fallback fired, so the UI can badge generic
    prompts instead of shipping them silently.
    """
    from app.services.llm_service import LLMService
    return LLMService.generate_cover_prompt(
        title=req.title,
        description=req.description,
        tags=req.tags,
        genre=req.genre,
        lyrics=req.lyrics,
    )


@app.post("/upload/image")
async def upload_cover_image(file: UploadFile = File(...)):
    """Upload custom cover art (PNG/JPG/WEBP). SVG excluded (stored-XSS, audit A7);
    content sniffed against magic bytes; size capped; name randomized."""
    from app.core.uploads import save_upload
    primary_dir = str(get_data_dir() / "covers")
    dest_path, filename = await save_upload(
        file, primary_dir, kind="image"
    )

    backend_dest = os.path.abspath(os.path.join("data", "covers", filename))
    if os.path.abspath(dest_path) != backend_dest and os.path.exists(dest_path):
        try:
            shutil.copy2(dest_path, backend_dest)
        except Exception:
            pass

    return {
        "url": f"/covers/{filename}",
        "filename": filename,
        "content_type": file.content_type
    }


@app.post("/upload/audio")
async def upload_audio_file(file: UploadFile = File(...)):
    """Upload reference audio file for cover / remix conditioning or stem separation."""
    from app.core.uploads import save_upload
    dest_path, filename = await save_upload(
        file, "generated_audio", kind="audio"
    )
    return {
        "url": f"/audio/{filename}",
        "filename": filename,
        "path": dest_path,
        "content_type": file.content_type,
    }


@app.post("/upload/midi")
async def upload_midi_file(file: UploadFile = File(...)):
    """Upload MIDI file for symbolic lead sheet conditioning (melody, chords, drums)."""
    from app.core.uploads import save_upload
    from app.core.paths import get_generated_audio_dir
    upload_dir = get_generated_audio_dir() / "symbolic" / "uploads"
    dest_path, filename = await save_upload(
        file, str(upload_dir), kind="midi"
    )
    return {
        "url": f"/audio/symbolic/uploads/{filename}",
        "filename": filename,
        "path": dest_path,
        "content_type": file.content_type,
    }



@app.post("/generate/cover-image")
def generate_cover_image(req: CoverImageRequest):
    """Generate or synthesize visual artwork for project/song cover using FLUX.2/FLUX.1/SDXL image studio."""
    from app.services.image_service import image_service
    return image_service.generate_cover(
        prompt=req.prompt,
        style=req.style or "cinematic album cover",
        aspect_ratio=req.aspect_ratio or "1:1",
        model_id=req.model_id,
        title=req.title,
        artist=req.artist,
    )


# ---------------------------------------------------------------------------
# Visual Asset Gallery Studio Endpoints (Universal Local Asset Vault)
# ---------------------------------------------------------------------------
@app.get("/images/gallery")
def get_visual_gallery(
    asset_type: Optional[str] = None,
    job_id: Optional[str] = None,
    project_id: Optional[str] = None,
    favorite_only: bool = False,
    limit: int = 50,
    offset: int = 0
):
    """Retrieve visual assets stored in the local studio gallery."""
    from sqlmodel import select
    with Session(engine) as session:
        statement = select(VisualAsset)
        if asset_type:
            statement = statement.where(VisualAsset.asset_type == asset_type)
        if job_id:
            statement = statement.where(VisualAsset.linked_job_id == job_id)
        if project_id:
            statement = statement.where(VisualAsset.linked_project_id == project_id)
        if favorite_only:
            statement = statement.where(VisualAsset.is_favorite == True)
        statement = statement.order_by(VisualAsset.created_at.desc()).offset(offset).limit(limit)
        results = session.exec(statement).all()
        return {"assets": results, "total": len(results)}


@app.post("/images/generate")
def generate_gallery_image(req: VisualAssetCreate):
    """Generate a new image in the Image Studio and catalog it in the visual gallery."""
    from app.services.image_service import image_service
    return image_service.generate_visual_asset(
        prompt=req.prompt,
        title=req.title,
        negative_prompt=req.negative_prompt,
        style=req.style or "cinematic concept art",
        aspect_ratio=req.aspect_ratio or "1:1",
        asset_type=req.asset_type or "concept_art",
        model_id=req.model_id,
        linked_job_id=req.linked_job_id,
        linked_project_id=req.linked_project_id,
    )


@app.post("/images/assets/{asset_id}/set-cover/{job_id}")
def set_asset_as_job_cover(asset_id: UUID, job_id: UUID):
    """Assign an asset from the visual gallery as the official cover artwork for a track."""
    from app.models import VisualAsset, Job
    with Session(engine) as session:
        asset = session.get(VisualAsset, asset_id)
        if not asset:
            raise HTTPException(status_code=404, detail="Visual asset not found.")
        job = session.get(Job, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Track job not found.")

        job.cover_image_path = asset.image_url
        asset.linked_job_id = str(job_id)
        session.add(job)
        session.add(asset)
        session.commit()
        return {"success": True, "job_id": str(job_id), "cover_image_path": job.cover_image_path}


@app.delete("/images/assets/{asset_id}")
def delete_visual_asset(asset_id: UUID):
    """Delete a visual asset from the local studio gallery."""
    from app.models import VisualAsset
    with Session(engine) as session:
        asset = session.get(VisualAsset, asset_id)
        if not asset:
            raise HTTPException(status_code=404, detail="Visual asset not found.")
        if asset.image_path and os.path.isfile(asset.image_path):
            try:
                os.remove(asset.image_path)
            except Exception:
                pass
        session.delete(asset)
        session.commit()
        return {"success": True, "deleted_id": str(asset_id)}


@app.patch("/images/assets/{asset_id}")
def update_visual_asset(asset_id: UUID, req: VisualAssetUpdate):
    """Update title, favorite status, or type of a visual asset."""
    from app.models import VisualAsset
    with Session(engine) as session:
        asset = session.get(VisualAsset, asset_id)
        if not asset:
            raise HTTPException(status_code=404, detail="Visual asset not found.")
        if req.title is not None:
            asset.title = req.title
        if req.is_favorite is not None:
            asset.is_favorite = req.is_favorite
        if req.asset_type is not None:
            asset.asset_type = req.asset_type
        session.add(asset)
        session.commit()
        session.refresh(asset)
        return {"success": True, "asset": asset}



def _resolve_job_artist_name(session: Session, job: Job) -> Optional[str]:
    """Resolve the owning artist name for a track's cover byline.

    Prefers the direct Job.artist_profile_id link, falls back through
    Job.release_id → Release.profile_id. Returns None for standalone tracks
    (title-only cover) — never fabricates a name.
    """
    profile_id = (getattr(job, "artist_profile_id", None) or "").strip() if getattr(job, "artist_profile_id", None) else ""
    if not profile_id and getattr(job, "release_id", None):
        try:
            release = session.get(Release, UUID(str(job.release_id)))
            if release is not None and getattr(release, "profile_id", None):
                profile_id = str(release.profile_id)
        except Exception:
            profile_id = ""
    if not profile_id:
        return None
    try:
        profile = session.get(ArtistProfile, UUID(profile_id))
    except Exception:
        return None
    name = (getattr(profile, "name", "") or "").strip() if profile is not None else ""
    return name or None


# --- Studio Sessions & Multi-Turn Producer Endpoints ---

@app.get("/sessions")
def list_sessions():
    with Session(engine) as session:
        sessions = session.exec(select(StudioSession).order_by(StudioSession.updated_at.desc())).all()
        result = []
        for s in sessions:
            s_id = s.id
            messages = session.exec(select(SessionMessage).where(SessionMessage.session_id == s_id)).all()
            jobs = session.exec(select(Job).where(Job.session_id == canonical_id(s_id), Job.deleted_at.is_(None))).all()
            s_dict = s.model_dump()
            s_dict["message_count"] = len(messages)
            s_dict["job_count"] = len(jobs)
            s_dict["jobs"] = [j.model_dump() for j in jobs]
            result.append(s_dict)
        return result


@app.post("/sessions", response_model=StudioSession, status_code=201)
def create_session(data: SessionCreate):
    with Session(engine) as session:
        try:
            title = validate_display_name(data.title, field="title") or DEFAULT_SESSION_TITLE
        except ValueError as e:
            raise HTTPException(status_code=422, detail={"error": {"code": "invalid_input", "message": str(e)}})
        new_session = StudioSession(
            title=title,
            project_id=data.project_id,
            active_job_id=data.active_job_id
        )
        session.add(new_session)
        session.commit()
        session.refresh(new_session)
        return new_session


@app.get("/sessions/{session_id}")
def get_session(session_id: UUID):
    with Session(engine) as session:
        studio_session = session.get(StudioSession, session_id)
        if not studio_session:
            raise HTTPException(status_code=404, detail="Session not found")
            
        messages = session.exec(
            select(SessionMessage)
            .where(SessionMessage.session_id == session_id)
            .order_by(SessionMessage.created_at.asc())
        ).all()
        
        jobs = session.exec(
            select(Job)
            .where(Job.session_id == canonical_id(session_id))
            .order_by(Job.created_at.desc())
        ).all()
        
        s_dict = studio_session.model_dump()
        s_dict["messages"] = [m.model_dump() for m in messages]
        s_dict["jobs"] = [j.model_dump() for j in jobs]
        return s_dict


@app.patch("/sessions/{session_id}", response_model=StudioSession)
def update_session(session_id: UUID, data: SessionUpdate):
    with Session(engine) as session:
        studio_session = session.get(StudioSession, session_id)
        if not studio_session:
            raise HTTPException(status_code=404, detail="Session not found")
            
        if data.title is not None:
            try:
                studio_session.title = validate_display_name(data.title, field="title", allow_none=False) or studio_session.title
            except ValueError as e:
                raise HTTPException(status_code=422, detail={"error": {"code": "invalid_input", "message": str(e)}})
        if data.project_id is not None:
            studio_session.project_id = canonical_or_raw(data.project_id)
        if data.active_job_id is not None:
            studio_session.active_job_id = canonical_or_raw(data.active_job_id)
            
        studio_session.updated_at = datetime.now(timezone.utc)
        session.add(studio_session)
        session.commit()
        session.refresh(studio_session)
        return studio_session


@app.delete("/sessions/{session_id}")
def delete_session(session_id: UUID):
    with Session(engine) as session:
        studio_session = session.get(StudioSession, session_id)
        if not studio_session:
            raise HTTPException(status_code=404, detail="Session not found")
            
        # Delete session messages
        messages = session.exec(select(SessionMessage).where(SessionMessage.session_id == session_id)).all()
        for m in messages:
            session.delete(m)
            
        # Dissociate jobs
        jobs = session.exec(select(Job).where(Job.session_id == canonical_id(session_id), Job.deleted_at.is_(None))).all()
        for j in jobs:
            j.session_id = None
            session.add(j)
            
        session.delete(studio_session)
        session.commit()
        return {"status": "deleted", "id": session_id}


@app.post("/sessions/{session_id}/chat")
async def session_chat(session_id: UUID, message_data: SessionMessageCreate):
    with Session(engine) as db_session:
        studio_session = db_session.get(StudioSession, session_id)
        if not studio_session:
            raise HTTPException(status_code=404, detail="Session not found")
            
        # 1. Save user message
        user_msg = SessionMessage(
            session_id=session_id,
            role="user",
            content=message_data.content,
            audio_attachment_path=message_data.audio_attachment_path
        )
        db_session.add(user_msg)
        
        # 2. Query Producer LLM for full track composition (Title, Tags, Topic, Lyrics, Captions)
        full_preset = await LLMService.produce_full_track(message_data.content)
        
        # Build rich producer message
        title_val = full_preset.get("title", "Studio Master")
        tags_val = full_preset.get("tags", "Pop, Electronic")
        topic_val = full_preset.get("topic", message_data.content)
        lyrics_val = full_preset.get("lyrics", "")
        
        if full_preset.get("is_instrumental"):
            producer_reply = (
                f"### 🎵 Proposed Track: **{title_val}**\n"
                f"**Style & Instrumentation:** `{tags_val}`\n\n"
                f"**Direction:** {topic_val}\n\n"
                f"*(Instrumental Master arrangement ready in Composer)*"
            )
        else:
            producer_reply = (
                f"### 🎵 Proposed Track: **{title_val}**\n"
                f"**Style:** `{tags_val}`\n\n"
                f"#### **Lyrics:**\n"
                f"{lyrics_val}"
            )
        
        producer_msg = SessionMessage(
            session_id=session_id,
            role="producer",
            content=producer_reply,
            preset_data_json=json.dumps(full_preset)
        )
        db_session.add(producer_msg)
        
        # Auto-rename only while the title is still the default (case-insensitive,
        # so frontend-created variants match too). Deliberate short/custom names
        # ("EP", "V2") are never clobbered.
        if (studio_session.title or "").strip().lower() == DEFAULT_SESSION_TITLE.lower():
            studio_session.title = title_val[:32]
            
        studio_session.updated_at = datetime.now(timezone.utc)
        db_session.commit()
        db_session.refresh(studio_session)
        db_session.refresh(user_msg)
        db_session.refresh(producer_msg)
        
        messages = db_session.exec(
            select(SessionMessage)
            .where(SessionMessage.session_id == session_id)
            .order_by(SessionMessage.created_at.asc())
        ).all()
        
        session_dict = studio_session.model_dump()
        session_dict["messages"] = [m.model_dump() for m in messages]
        
        return {
            "session": session_dict,
            "user_message": user_msg.model_dump(),
            "producer_message": producer_msg.model_dump(),
            "preset": full_preset
        }


# --- Style Registry ---
from app.services.style_registry import StyleRegistry, Style
from pydantic import BaseModel


class StyleCreate(BaseModel):
    name: str
    description: Optional[str] = None


class PathsConfig(BaseModel):
    model_config = {"protected_namespaces": (), "extra": "allow"}
    models_directory: Optional[str] = None
    model_directory: Optional[str] = None  # backward compat alias
    checkpoints_directory: Optional[str] = None
    datasets_directory: Optional[str] = None
    heartmula_model_path: Optional[str] = None


@app.get("/styles")
def get_styles():
    registry = StyleRegistry()
    styles = registry.get_all_styles()
    return {"styles": [s.to_dict() for s in styles]}


@app.post("/styles/custom")
def add_custom_style(style: StyleCreate):
    try:
        registry = StyleRegistry()
        created = registry.add_custom_style(style.name, style.description)
        return {"style": created.to_dict()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail={"error": {"code": "invalid_request", "message": str(e)}})


@app.delete("/styles/custom/{name}")
def remove_custom_style(name: str):
    registry = StyleRegistry()
    if registry.remove_custom_style(name):
        return {"status": "deleted", "name": name}
    raise HTTPException(status_code=404, detail=f"Custom style '{name}' not found")


# --- Paths Configuration ---
from app.services.config_manager import ConfigManager


@app.get("/config/paths")
def get_paths_config():
    config = ConfigManager().get_config()
    return config.get("paths", {})


@app.post("/config/paths")
def update_paths_config(paths: PathsConfig):
    updates = paths.model_dump(exclude_unset=True)
    if "model_directory" in updates and "models_directory" not in updates:
        updates["models_directory"] = updates["model_directory"]
    elif "models_directory" in updates and "model_directory" not in updates:
        updates["model_directory"] = updates["models_directory"]
    if updates:
        ConfigManager().update_config({"paths": updates})
    return ConfigManager().get_config().get("paths", {})


@app.post("/config/paths/validate")
def validate_paths_config(paths: PathsConfig):
    from app.core.paths import get_repo_root
    repo_root = get_repo_root()
    data = paths.model_dump(exclude_unset=True)
    results = {}
    for key, val in data.items():
        if not val or not isinstance(val, str):
            continue
        expanded = os.path.expanduser(val.strip())
        if not os.path.isabs(expanded):
            candidate = (repo_root / expanded).resolve()
        else:
            candidate = Path(expanded).resolve()
        is_valid = candidate.is_dir()
        results[key] = {"valid": is_valid, "path": str(candidate)}
    return results


# --- Lyrics & Co-Writer Endpoints ---

@app.post("/generate/lyrics")
async def generate_lyrics(req: LyricsRequest):
    try:
        from app.services.lyrics_graph import sanitize_lyrics
        lyrics = await LLMService.generate_lyrics_async(req.topic, req.model_name, req.seed_lyrics, req.tags)
        return {"lyrics": sanitize_lyrics(lyrics)}
    except Exception as e:
        logger.error(f"Route failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail={"error": {"code": "internal_error", "message": "Unexpected server error."}})


@app.post("/generate/lyrics-chat")
async def chat_with_lyrics(req: LyricsChatRequest):
    try:
        from app.core.agent_memory import capture_and_trim
        from app.services.lyrics_graph import sanitize_lyrics

        # Conversation memory is budgeted, not unbounded: an eight-hour session must
        # not grow the prompt until the provider silently drops the instructions at
        # the top. The report travels back so the UI can say turns were dropped.
        history, memory_report = capture_and_trim(req.chat_history)

        result = await LLMService.chat_with_lyrics_async(
            req.current_lyrics,
            req.user_message,
            req.model_name,
            history,
            req.topic,
            req.get_tags_string()
        )
        if isinstance(result, dict):
            result["memory"] = memory_report
        if result and "lyrics" in result:
            result["lyrics"] = sanitize_lyrics(result["lyrics"])
        return result
    except Exception as e:
        logger.error(f"Route failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail={"error": {"code": "internal_error", "message": "Unexpected server error."}})


class ProducerComposeRequest(BaseModel):
    prompt: str
    model_name: Optional[str] = None


@app.post("/producer/compose")
async def producer_compose(req: ProducerComposeRequest):
    """The 'Ask Producer' flow.

    Given a free-text prompt, the producer (LLM) actually writes the full lyrics,
    derives section structure, a title, and style tags — and returns them so the
    frontend can populate the composer panel and then generate the final track.
    """
    try:
        prompt = (req.prompt or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt is required")
        # None lets LLMService use the active configured model; a real model string may be passed.
        model_name = req.model_name

        # 1) Write the actual lyrics through the AI Co-Writer (real lyrics + section tags).
        try:
            lyrics = await LLMService.generate_lyrics_async(prompt, model_name)
        except Exception as e:
            lyrics = f"[Verse 1]\n{prompt}\n[Chorus]\n{prompt}"
            logger = logging.getLogger(__name__)
            logger.warning(f"Producer lyric generation failed, using prompt fallback: {e}")

        # 2) Ask the LLM to derive title + genre/style tags (JSON).
        title = None
        tags = None
        structured_caption_text = None
        try:
            derived = LLMService.enhance_prompt(
                prompt + "\n\nReturn ONLY a strict JSON object with keys: title, genre(s), mood(s), instruments.",
                model_name
            ) if hasattr(LLMService, "enhance_prompt") else None
        except Exception:
            derived = None

        # Fallback derivation without depending on enhance_prompt's return shape.
        try:
            if derived and isinstance(derived, dict):
                title = derived.get("title")
                _genre = derived.get("genre") or derived.get("genres") or ""
                _mood = derived.get("mood") or ""
                _instruments = derived.get("instruments") or ""
                tags = ", ".join(x for x in [_genre, _mood] if x)
                structured_caption_text = _instruments
        except Exception:
            pass

        if not title:
            words = [w for w in re.sub(r"[^A-Za-z0-9 ]", " ", prompt).split() if len(w) > 3]
            title = " ".join(words[:5])[:60] or "Untitled Session"
        if not tags:
            tags = "Pop, Electronic"
        if not structured_caption_text:
            structured_caption_text = "Drums, Bass, Synths, Vocals"

        return {
            "title": title,
            "lyrics": lyrics,
            "tags": tags,
            "structured_caption": {
                "global_metadata": f"Genre: {tags.split(',')[0].strip()}\nMood: Energetic & Upbeat",
                "vocal_details": "Lead Vocals: Clear, Expressive, Dynamic",
                "arrangement": f"Instrumentation: {structured_caption_text}\nProduction: Studio Master",
            },
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Route failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail={"error": {"code": "internal_error", "message": "Unexpected server error."}})


# --- Music Generation & Track Extensions ---

def _refuse_if_disk_full():
    """Refuse new generation when the media volume is nearly full.

    The first symptom of a full disk used to be SQLITE_FULL mid-transaction
    (i.e. data loss) rather than a clear error.
    """
    from app.core.storage_gc import ensure_disk_headroom

    reason = ensure_disk_headroom()
    if reason:
        raise HTTPException(status_code=507, detail={"error": {
            "code": "insufficient_storage", "message": reason}})


@app.post("/generate/music", status_code=202)
async def generate_music(
    req: GenerationRequest,
    background_tasks: BackgroundTasks,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
):
    # Direct Python callers (e.g. /generate/cover re-entering here) get the raw
    # Header marker instead of a resolved string.
    if not isinstance(idempotency_key, str):
        idempotency_key = None

    _refuse_if_disk_full()

    # Idempotency: a retried request must not create a second job (and a second
    # GPU run). Replays the stored response; a key reused for different work is a
    # 409 rather than a silent mismatch.
    _idem = _idempotency_store()
    # Snapshot the body BEFORE the handler fills in defaults (a generated seed, the
    # resolved active provider, ...) — the fingerprint must describe what the
    # client sent, not what the server derived.
    _idem_payload = req.model_dump() if idempotency_key else None
    if idempotency_key:
        _cached = _idem.lookup(idempotency_key, _idem_payload)
        if _cached and _cached.get("__conflict__"):
            raise HTTPException(status_code=409, detail={"error": {
                "code": "idempotency_conflict",
                "message": "This Idempotency-Key was already used with a different request body.",
            }})
        if _cached:
            from starlette.responses import JSONResponse as _JSONResponse
            return _JSONResponse(status_code=202, content={**_cached, "idempotent_replay": True})
    # Upfront validation for MuLaCover
    is_cover_job = getattr(req, "is_cover", False) or (req.model_provider == "mulacover")
    if is_cover_job:
        if not (getattr(req, "ref_audio_path", None) or (getattr(req, "melody_midi_path", None) and getattr(req, "chord_midi_path", None))):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "code": "missing_symbolic_input",
                        "message": "MuLaCover requires reference audio or both melody_midi_path and chord_midi_path."
                    }
                }
            )
        from app.services.mulacover.bundle_downloader import is_mulacover_installed
        if not is_mulacover_installed():
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "code": "model_not_installed",
                        "message": "MuLaCover checkpoints (~8.3 GB) are not installed. Please download the bundle via Model Manager or Cover Studio."
                    }
                }
            )

    import random
    seed_val = req.seed if req.seed is not None else random.randint(0, 2**32 - 1)

    lyrics_content = None if req.is_instrumental else req.lyrics

    chosen_provider = req.model_provider
    if not chosen_provider or chosen_provider == "minimax_music3":
        try:
            active_audio = model_manager.get_active_model("audio")
            if active_audio and active_audio.get("id"):
                chosen_provider = active_audio["id"]
        except Exception:
            pass
    if not chosen_provider:
        chosen_provider = "minimax_music3"
    req.model_provider = chosen_provider

    job = Job(
        title=req.title,
        prompt=req.prompt, 
        lyrics=lyrics_content, 
        duration_ms=req.duration_ms, 
        tags=req.tags, 
        seed=seed_val,
        model_provider=chosen_provider,
        llm_model=req.llm_model,
        parent_job_id=req.parent_job_id,
        project_id=canonical_or_raw(req.project_id),
        session_id=canonical_or_raw(req.session_id),
        cover_image_path=req.cover_image_path,
        image_prompt=req.image_prompt,
        temperature=req.temperature,
        cfg_scale=req.cfg_scale,
        topk=req.topk,
        voice_profile_id=req.voice_profile_id,
        is_cover=getattr(req, "is_cover", False) or False,
        cover_mode="audio_reference" if getattr(req, "ref_audio_path", None) else ("symbolic_midi" if getattr(req, "melody_midi_path", None) else None),
        ref_audio_path=getattr(req, "ref_audio_path", None),
        melody_midi_path=getattr(req, "melody_midi_path", None),
        chord_midi_path=getattr(req, "chord_midi_path", None),
        drum_midi_path=getattr(req, "drum_midi_path", None),
        bpm=getattr(req, "bpm", None),
    )

    with Session(engine) as session:
        session.add(job)
        session.commit()
        session.refresh(job)
        
        job_id_val = job.id
        job_id_str = str(job.id)
        job_status = job.status
        job_prompt = job.prompt
        job_provider = job.model_provider
        job_title = job.title
        job_cover = job.cover_image_path

        # If linked to a session, update session active_job_id and timestamp
        if req.session_id:
            try:
                studio_session = session.get(StudioSession, UUID(req.session_id))
                if studio_session:
                    studio_session.active_job_id = canonical_id(job_id_str)
                    studio_session.updated_at = datetime.now(timezone.utc)
                    session.add(studio_session)
                    session.commit()
            except Exception as e:
                logger.warning(f"Session link notice: {e}")
    # Publish initial queued event to SSE subscribers
    event_manager.publish("job_update", {
        "job_id": job_id_str,
        "status": "queued",
        "prompt": job_prompt,
        "model_provider": job_provider
    })

    # Durable queue (plan 2.1): a crash between this commit and pickup used to
    # leave a queued row nobody owned.
    from app.core.worker import GenerationWorker

    try:
        GenerationWorker.enqueue(job_id_val, req.model_dump())
    except Exception as _q_err:
        logger.warning(f"Durable enqueue failed ({_q_err}); falling back to BackgroundTasks")
        background_tasks.add_task(music_service.generate_task, job_id_val, req, engine)
    
    _response = {
        "job_id": job_id_val,
        "status": job_status,
        "model_provider": job_provider,
        "title": job_title,
        "cover_image_path": job_cover,
    }
    if idempotency_key:
        _idem.remember(idempotency_key, _idem_payload, _response)
    return _response


@app.post("/generate/cover")
async def generate_cover(req: CoverGenerationRequest, background_tasks: BackgroundTasks):
    """Generate a cover song or music remix via MuLaCover."""
    if not (req.ref_audio_path or (req.melody_midi_path and req.chord_midi_path)):
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "code": "missing_symbolic_input",
                    "message": "MuLaCover requires reference audio or both melody_midi_path and chord_midi_path."
                }
            }
        )
    from app.services.mulacover.bundle_downloader import is_mulacover_installed
    if not is_mulacover_installed():
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "code": "model_not_installed",
                    "message": "MuLaCover checkpoints (~8.3 GB) are not installed. Please download the bundle via Model Manager or Cover Studio."
                }
            }
        )

    gen_req = GenerationRequest(
        title=req.title or "MuLaCover Remix",
        prompt=req.prompt or "",
        lyrics=req.lyrics,
        tags=req.tags,
        duration_ms=req.duration_ms,
        temperature=req.temperature,
        cfg_scale=req.cfg_scale,
        topk=req.topk,
        model_provider=req.model_provider or "mulacover",
        project_id=canonical_or_raw(req.project_id),
        session_id=canonical_or_raw(req.session_id),
        voice_profile_id=req.voice_profile_id,
        is_cover=True,
        ref_audio_path=req.ref_audio_path,
        melody_midi_path=req.melody_midi_path,
        chord_midi_path=req.chord_midi_path,
        drum_midi_path=req.drum_midi_path,
        bpm=req.bpm,
        transcription_engine=req.transcription_engine or "milimo_neural",
    )
    return await generate_music(gen_req, background_tasks)


@app.post("/transcribe/lead-sheet")
async def transcribe_lead_sheet(req: LeadSheetExtractRequest):
    """Extract lead sheet (melody, chords, drums) from reference audio for PianoRoll inspection."""
    from app.services.mulacover.symbolic_hub import symbolic_hub, detect_tempo
    import uuid

    audio_path = _guard_media(req.audio_path, allow_exts=AUDIO_EXTS, field="audio_path")
    if not audio_path or not os.path.isfile(audio_path):
        raise HTTPException(status_code=404, detail=f"Audio file not found: {req.audio_path}")

    export_id = str(uuid.uuid4())
    from app.core.paths import get_generated_audio_dir
    output_dir = get_generated_audio_dir() / "symbolic" / export_id
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Tempo detection is a full-file analysis: run it off the event loop.
        resolved_bpm = await asyncio.to_thread(detect_tempo, audio_path, req.bpm)
        if req.transcription_engine == "upstream":
            condition = symbolic_hub.transcribe_upstream(audio_path, bpm=resolved_bpm)
        else:
            condition = await symbolic_hub.transcribe_milimo_neural(audio_path, job_id=export_id, bpm=resolved_bpm)

        exported_paths = symbolic_hub.export_lead_sheet(condition, output_dir)
        formatted_paths = {}
        for k, v in exported_paths.items():
            clean = str(v).replace("generated_audio/", "/audio/").replace("backend/generated_audio/", "/audio/")
            if not clean.startswith("/"):
                clean = f"/{clean}"
            formatted_paths[k] = clean
            if k == "drums":
                formatted_paths["drum"] = clean

        return {
            "export_id": export_id,
            "bpm": condition.bpm or resolved_bpm,
            "paths": formatted_paths,
            "symbolic_length_16th": condition.symbolic_length,
        }
    except Exception as e:
        logger.error(f"Lead sheet transcription failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")


@app.get("/jobs/{job_id}/symbolic")
async def get_job_symbolic(job_id: UUID):
    """Get the exported symbolic lead sheet MIDI paths for a job."""
    from app.core.paths import get_generated_audio_dir

    midis = {}
    bpm = None

    with Session(engine) as session:
        job = session.get(Job, job_id)
        if job:
            if job.melody_midi_path:
                midis["melody"] = job.melody_midi_path
            if job.chord_midi_path:
                midis["chord"] = job.chord_midi_path
            if job.drum_midi_path:
                midis["drums"] = job.drum_midi_path
            if job.bpm:
                bpm = job.bpm

    canonical_dir = get_generated_audio_dir() / "symbolic" / str(job_id)
    fallback_dir = Path("generated_audio/symbolic") / str(job_id)
    symbolic_dir = canonical_dir if canonical_dir.is_dir() else fallback_dir

    if symbolic_dir.is_dir():
        for name in ("melody", "chord", "drums"):
            if name not in midis:
                p = symbolic_dir / f"{name}.mid"
                if p.is_file():
                    midis[name] = f"/audio/symbolic/{job_id}/{name}.mid"

        if bpm is None:
            bpm_file = symbolic_dir / "bpm.txt"
            if bpm_file.is_file():
                try:
                    bpm = float(bpm_file.read_text().strip())
                except Exception:
                    pass

    if not midis:
        raise HTTPException(status_code=404, detail="No symbolic lead sheet found for this job")

    return {
        "job_id": str(job_id),
        "bpm": bpm,
        "files": midis,
    }


def split_remaining_lyrics(full_text: str, timed_json: Optional[str], cut_sec: float) -> str:
    """Return the lyric lines at/after the cut point for extension conditioning.

    Keeps the line active at the cut (<=1.5s overlap for rhyme/flow context)
    plus everything after it, preserving the preceding section header.
    Returns "" when no timed data exists or nothing remains past the cut.
    """
    if not timed_json:
        return ""
    try:
        lines = json.loads(timed_json)
    except Exception:
        return ""
    if not isinstance(lines, list) or not lines:
        return ""
    kept: List[str] = []
    pending_header: Optional[str] = None
    header_emitted_for: Optional[str] = None
    for ln in lines:
        if not isinstance(ln, dict):
            continue
        text = str(ln.get("text", "")).strip()
        if not text:
            continue
        if ln.get("is_section"):
            pending_header = text
            continue
        try:
            start = float(ln.get("start", 0.0))
            end = float(ln.get("end", start))
        except (TypeError, ValueError):
            continue
        if end > cut_sec - 1.5:
            if pending_header and header_emitted_for != pending_header:
                kept.append(pending_header)
                header_emitted_for = pending_header
            kept.append(text)
    return "\n".join(kept).strip()


@app.post("/tracks/{job_id}/extend")
async def extend_track(job_id: UUID, req: TrackExtendRequest, background_tasks: BackgroundTasks):
    """Extend an existing track past its duration while preserving musical and acoustic continuity."""
    with Session(engine) as session:
        parent_job = session.get(Job, job_id)
        if not parent_job:
            raise HTTPException(status_code=404, detail="Parent track not found")
        if not parent_job.audio_path:
            raise HTTPException(status_code=400, detail="Parent track has no generated audio to extend")

        # Resolve parent audio path on disk
        from app.transcription.karaoke import _resolve_audio_file
        from app.providers.minimax_provider import (
            extract_audio_musical_attributes,
            build_locked_continuation_caption,
        )

        parent_audio_path = parent_job.audio_path
        resolved_parent_path = _resolve_audio_file(parent_audio_path)
        musical_profile = extract_audio_musical_attributes(
            audio_path=resolved_parent_path,
            notes_json=parent_job.notes_json,
            beat_grid_json=parent_job.beat_grid_json,
            stored_bpm=parent_job.bpm,
        )
        parent_bpm = musical_profile["bpm"]

        # Parse parent beat grid
        parent_bg = None
        if parent_job.beat_grid_json:
            try:
                parent_bg = json.loads(parent_job.beat_grid_json)
            except Exception:
                pass
        if not parent_bg:
            parent_bg = {"bpm": parent_bpm, "beats_per_bar": 4, "first_downbeat": 0.0}
        elif parent_bpm:
            parent_bg["bpm"] = parent_bpm

        # Repair a fallback beat grid (120 BPM / downbeat 0.0 placeholder from
        # failed transcription beat detection): the cut snap, crossfade clamp,
        # and DAW bars built on it get an arbitrary bar phase. Measure the real
        # grid from the audio and persist the repair on the parent row.
        try:
            from app.providers.minimax_provider import repair_beat_grid
            _repaired_bg, _was_repaired = repair_beat_grid(resolved_parent_path, parent_bg)
            if _was_repaired:
                parent_bg = _repaired_bg
                parent_job.beat_grid_json = json.dumps(parent_bg)
                session.add(parent_job)
                session.commit()
                logger.info(f"Extend {job_id}: repaired parent beat grid to {parent_bg}")
        except Exception as _rbe:
            logger.debug(f"Beat grid repair skipped: {_rbe}")

        # Resolve parent cut point
        parent_dur_sec = float(parent_job.duration_ms) / 1000.0 if parent_job.duration_ms else 60.0
        extend_from = req.extend_from_sec if req.extend_from_sec is not None else parent_dur_sec
        extend_from = max(5.0, min(extend_from, parent_dur_sec))

        # Crossfade sanity: never longer than one bar at the detected tempo,
        # never shorter than 0.5s (avoids clicks without smearing phrasing).
        crossfade_sec = req.crossfade_sec or 1.5
        try:
            _bar = 4.0 * (60.0 / float(parent_bg.get("bpm", 0.0) or 0.0))
            if _bar > 0:
                _clamped = max(0.5, min(crossfade_sec, _bar))
                if abs(_clamped - crossfade_sec) > 1e-9:
                    logger.info(f"Extend {job_id}: crossfade clamped {crossfade_sec:.2f}s -> {_clamped:.2f}s (one bar)")
                    crossfade_sec = _clamped
        except Exception:
            pass

        # Beat-grid snap: align cut point to nearest musical downbeat (measure start)
        if parent_bg and parent_bg.get("bpm", 0.0) > 40.0:
            bg_bpm = float(parent_bg["bpm"])
            bpb = int(parent_bg.get("beats_per_bar", 4))
            f_down = float(parent_bg.get("first_downbeat", 0.0))
            bar_dur = bpb * (60.0 / bg_bpm)
            k = round((extend_from - f_down) / bar_dur)
            snapped = f_down + k * bar_dur
            if 5.0 <= snapped <= parent_dur_sec and abs(snapped - extend_from) <= 1.5:
                logger.info(f"Beat-grid snap on extend: cut point shifted from {extend_from:.2f}s to {snapped:.2f}s")
                extend_from = snapped

        if req.target_duration_sec <= extend_from:
            raise HTTPException(
                status_code=400,
                detail=f"Target duration ({req.target_duration_sec}s) must be greater than extension start ({extend_from:.2f}s)"
            )

        delta_sec = max(5.0, req.target_duration_sec - extend_from + crossfade_sec)
        delta_ms = int(delta_sec * 1000)

        # Snapshot parent fields locally inside session to avoid DetachedInstanceError
        parent_title = parent_job.title or "Track"
        parent_prompt = parent_job.prompt or ""
        parent_lyrics = parent_job.lyrics or ""
        parent_tags = parent_job.tags or ""
        parent_seed = parent_job.seed
        parent_provider = parent_job.model_provider or "minimax_music3"
        parent_temp = parent_job.temperature or 1.0
        parent_cfg = parent_job.cfg_scale or 1.5
        parent_topk = parent_job.topk or 50
        parent_project_id = parent_job.project_id
        parent_session_id = parent_job.session_id
        parent_cover_image = parent_job.cover_image_path

        # Parse structured caption if present
        structured_meta = None
        if parent_job.structured_caption_json:
            try:
                structured_meta = json.loads(parent_job.structured_caption_json)
            except Exception:
                pass

        # Build locked structured caption for continuation (locking BPM, Key, Scale, and Instruments)
        locked_structured_meta = build_locked_continuation_caption(
            parent_prompt=parent_prompt,
            parent_tags=parent_tags,
            parent_structured_caption=structured_meta,
            musical_profile=musical_profile,
        )

        # Continuation lyrics logic:
        # Default = the UNSUNG remainder (timed lines at/after the cut point),
        # so the tail sings what the parent never reached instead of re-placing
        # the whole song. Only explicit user input or explicit opt-in
        # (auto_generate_lyrics=True) overrides this.
        #
        # Replay-conditioning rule (see resolve_extension_lyrics): the KV replay
        # must condition on the FULL parent lyrics verbatim. The remainder
        # slice is transcription-normalized text and must NEVER steer the
        # replay — it travels separately as tail_lyrics for the fallback path
        # and the UI preview. Only genuinely new lyrics may steer, flagged.
        has_additional_lyrics = bool(req.additional_lyrics and req.additional_lyrics.strip())
        auto_gen_opt_in = getattr(req, "auto_generate_lyrics", False)

        remaining_lyrics = split_remaining_lyrics(
            parent_lyrics, parent_job.timed_lyrics_json, extend_from
        )

        from app.providers.minimax_provider import decide_extension_lyrics
        steer_lyrics = ""
        full_lyrics = parent_lyrics or ""

        if has_additional_lyrics:
            steer_lyrics, full_lyrics = decide_extension_lyrics(
                parent_lyrics, req.additional_lyrics, None
            )
        elif auto_gen_opt_in:
            try:
                from app.services.llm_service import LLMService
                topic = f"Continuation of song: {parent_lyrics[-250:] if parent_lyrics else parent_prompt}"
                ai_lyrics = await LLMService.generate_lyrics_async(topic=topic, tags=parent_tags or "pop")
                if ai_lyrics and ai_lyrics.strip():
                    steer_lyrics, full_lyrics = decide_extension_lyrics(
                        parent_lyrics, None, ai_lyrics
                    )
            except Exception as e:
                logger.warning("Failed to auto-generate continuation lyrics: %s", e)
        else:
            # Default: the replay conditions on the full parent lyrics verbatim
            # (byte-identical replay); the unsung remainder travels separately
            # as tail_lyrics for the fresh-segment fallback path and the UI
            # preview. The library record keeps the full parent lyrics.
            full_lyrics = parent_lyrics or ""
            if remaining_lyrics:
                logger.info(
                    f"Extend {job_id}: {len(remaining_lyrics)} chars of remaining lyrics "
                    f"from {extend_from:.1f}s available for the tail"
                )

        # Will the replay conditioning be steered? Only genuinely new lyrics
        # steer; the default (no new lyrics) always replays verbatim.
        from app.providers.minimax_provider import resolve_extension_lyrics
        _, conditioning_steered = resolve_extension_lyrics(parent_lyrics, steer_lyrics)

        # Guard: extending past the last sung line with no new lyrics only
        # makes sense for instrumentals. For vocal tracks it would generate
        # an unlyric'd tail or silence. (No timed alignment at all = allow it:
        # fall back to full-parent conditioning as before.)
        _has_timed = bool((parent_job.timed_lyrics_json or "").strip())
        if not has_additional_lyrics and not auto_gen_opt_in and not remaining_lyrics and (parent_lyrics or "").strip() and _has_timed:
            raise HTTPException(
                status_code=400,
                detail=(
                    "No unsung lyrics remain after the cut point "
                    f"({extend_from:.1f}s). Move the cut earlier, provide "
                    "continuation lyrics, or enable auto-generate lyrics."
                ),
            )

        # Seed: explicit override (tail re-roll with variation) or inherit the
        # parent seed for maximum continuity.
        effective_seed = req.seed if req.seed is not None else parent_seed

        # Predict which extension path will run so the UI can show it pre-queue.
        # state_restored = exact KV restore from saved song state (fastest);
        # kv_rollforward = deterministic replay + continuation;
        # fresh_segment_fallback = standalone tail (no MLX weights/seed).
        expected_mode = "fresh_segment_fallback"
        try:
            from app.providers.minimax_provider import _MLX_AUDIO_AVAILABLE
            from app.providers.minimax_local_hooks import load_song_state
            _active = model_manager.get_active_model("audio")
            _snap = os.environ.get("MINIMAX_MODEL_PATH") or (_active.get("local_path") if _active else None)
            if _MLX_AUDIO_AVAILABLE and _snap and os.path.isdir(_snap) and effective_seed is not None:
                expected_mode = "kv_rollforward"
                try:
                    _st = load_song_state(str(job_id), snapshot_path=_snap)
                    if _st and int(_st.get("frames", 0)) > 0:
                        expected_mode = "state_restored"
                except Exception:
                    pass
        except Exception:
            pass

        child_job = Job(
            title=f"{parent_title} (Extended)",
            prompt=req.prompt or parent_prompt,
            lyrics=full_lyrics,
            duration_ms=int(req.target_duration_sec * 1000),
            tags=parent_tags,
            seed=effective_seed,
            model_provider=parent_provider,
            parent_job_id=str(job_id),
            is_extension=True,
            extend_from_sec=extend_from,
            temperature=parent_temp,
            cfg_scale=parent_cfg,
            topk=parent_topk,
            project_id=parent_project_id,
            session_id=parent_session_id,
            cover_image_path=parent_cover_image,
            bpm=parent_bpm,
            structured_caption_json=json.dumps(locked_structured_meta),
            beat_grid_json=json.dumps(parent_bg),
        )
        session.add(child_job)
        session.commit()
        session.refresh(child_job)

        child_job_id = child_job.id
        child_job_id_str = str(child_job.id)
        child_title = child_job.title
        child_prompt = child_job.prompt
        child_provider = child_job.model_provider

        # Link to session if parent was in one
        if parent_session_id:
            try:
                studio_session = session.get(StudioSession, UUID(str(parent_session_id)))
                if studio_session:
                    studio_session.active_job_id = canonical_id(child_job_id_str)
                    studio_session.updated_at = datetime.now(timezone.utc)
                    session.add(studio_session)
                    session.commit()
            except Exception as e:
                logger.debug("Session update notice during extend: %s", e)

    # Publish SSE queued event
    event_manager.publish("job_update", {
        "job_id": child_job_id_str,
        "status": "queued",
        "prompt": child_prompt,
        "model_provider": child_provider,
        "is_extension": True,
        "parent_job_id": str(job_id)
    })

    gen_prompt = req.prompt.strip() if (req.prompt and req.prompt.strip()) else parent_prompt

    gen_req = GenerationRequest(
        title=child_title,
        prompt=gen_prompt,
        lyrics=steer_lyrics,
        tail_lyrics=remaining_lyrics,
        duration_ms=delta_ms,
        tags=parent_tags,
        seed=effective_seed,
        model_provider=child_provider,
        parent_job_id=str(job_id),
        is_extension=True,
        extend_from_sec=extend_from,
        target_duration_sec=req.target_duration_sec,
        crossfade_sec=crossfade_sec,
        parent_audio_path=parent_audio_path,
        parent_prompt=parent_prompt,
        parent_lyrics=parent_lyrics,
        parent_structured_caption=structured_meta,
        project_id=parent_project_id,
        session_id=parent_session_id,
        temperature=parent_temp,
        cfg_scale=parent_cfg,
        topk=parent_topk,
        structured_caption=locked_structured_meta,
        beat_grid=parent_bg,
        bpm=parent_bpm,
    )

    background_tasks.add_task(music_service.generate_task, child_job_id, gen_req, engine)

    return {
        "job_id": str(child_job_id),
        "status": "queued",
        "title": child_title,
        "parent_job_id": str(job_id),
        "extend_from_sec": extend_from,
        "target_duration_sec": req.target_duration_sec,
        "model_provider": child_provider,
        "seed": effective_seed,
        "crossfade_sec": crossfade_sec,
        "expected_mode": expected_mode,
        "conditioning_steered": bool(conditioning_steered),
        "remaining_lyrics": remaining_lyrics,
        "remaining_chars": len(remaining_lyrics),
    }


@app.post("/jobs/{job_id}/inpaint")
async def inpaint_track(job_id: UUID, req: TrackInpaintRequest, background_tasks: BackgroundTasks):
    with Session(engine) as session:
        parent_job = session.get(Job, job_id)
        if not parent_job:
            raise HTTPException(status_code=404, detail="Parent track not found")
        if not parent_job.audio_path:
            raise HTTPException(status_code=400, detail="Parent track has no audio to repair")
        parent_dur = (parent_job.duration_ms / 1000.0) if parent_job.duration_ms else 60.0
        if req.start_time >= req.end_time:
            raise HTTPException(status_code=400, detail="start_time must be less than end_time")
        if req.start_time >= parent_dur:
            raise HTTPException(status_code=400, detail=f"start_time ({req.start_time}s) exceeds track duration ({parent_dur:.1f}s)")

    from app.services.inpainting_service import inpainting_service
    repair_job_id = inpainting_service.create_repair_job(str(job_id), req, engine)
    background_tasks.add_task(
        inpainting_service.regenerate_segment,
        parent_job_id=str(job_id),
        repair_job_id=repair_job_id,
        start_sec=req.start_time,
        end_sec=req.end_time,
        crossfade_sec=req.crossfade_sec,
        prompt=req.prompt,
        db_engine=engine,
    )
    return {
        "status": "queued",
        "job_id": repair_job_id,
        "parent_job_id": str(job_id),
        "message": "In-painting started",
    }


@app.get("/jobs/{job_id}", response_model=Job)
def get_job_status(job_id: str):
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job


@app.get("/history", response_model=List[Job])
def get_history(limit: int = 50, offset: int = 0, status: Optional[str] = None, search: Optional[str] = None):
    with Session(engine) as session:
        query = select(Job).where(Job.deleted_at.is_(None)).order_by(Job.created_at.desc())

        if status and status != 'all':
            if status == 'favorites':
                query = query.where(Job.is_favorite == True)
            else:
                query = query.where(or_(
                    Job.status == status,
                    Job.status == status.upper(),
                    Job.status == status.lower()
                ))
            
        if search:
            query = query.where(or_(
                Job.title.contains(search), 
                Job.prompt.contains(search), 
                Job.tags.contains(search)
            ))
            
        jobs = session.exec(query.offset(offset).limit(limit)).all()
        return jobs


@app.post("/jobs/{job_id}/favorite", response_model=Job)
def toggle_favorite(job_id: str):
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        job.is_favorite = not job.is_favorite
        session.add(job)
        session.commit()
        session.refresh(job)
        return job


@app.patch("/jobs/{job_id}", response_model=Job)
def update_job(job_id: str, data: JobUpdate):
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        updates = data.model_dump(exclude_unset=True)
        if "title" in updates and updates["title"] is not None:
            try:
                updates["title"] = validate_display_name(updates["title"], field="title", allow_none=False)
            except ValueError as e:
                raise HTTPException(status_code=422, detail={"error": {"code": "invalid_input", "message": str(e)}})
        allowed_fields = ["title", "tags", "prompt", "is_favorite", "project_id", "cover_image_path", "lyrics"]
        if updates.get("cover_image_path"):
            updates["cover_image_path"] = _guard_media(
                updates["cover_image_path"], allow_exts=IMAGE_EXTS, field="cover_image_path"
            )
        for key in allowed_fields:
            if key in updates:
                setattr(job, key, updates[key])

        job.updated_at = datetime.now(timezone.utc)
        session.add(job)
        session.commit()
        session.refresh(job)

        event_manager.publish("job_update", {
            "job_id": str(job.id),
            "status": job.status,
            "title": job.title or job.prompt,
            "lyrics": job.lyrics,
        })
        return job


@app.post("/jobs/{job_id}/generate-cover", response_model=Job)
def generate_job_cover(job_id: str, req: Optional[JobCoverGenerateRequest] = None):
    """Generate or regenerate album cover artwork for an existing track at any time."""
    from app.services.image_service import image_service
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        prompt = (req.prompt if req and req.prompt else None)
        if not prompt:
            # Lyrics-aware visual prompt (pure imagery — never the raw title fed
            # to diffusion, which invites garbled AI-rendered lettering).
            # generate_cover_prompt never raises: worst case is a flagged fallback.
            from app.services.llm_service import LLMService
            cover_prompt_res = LLMService.generate_cover_prompt(
                title=job.title,
                tags=job.tags,
                lyrics=job.lyrics,
            )
            prompt = cover_prompt_res["prompt"]
            if not cover_prompt_res["llm_used"]:
                logger.warning(f"Job {job_id} cover uses generic prompt (LLM unavailable).")
        style = (req.style if req and req.style else None) or job.tags or "cinematic album cover"
        aspect_ratio = (req.aspect_ratio if req and req.aspect_ratio else "1:1")
        model_id = (req.model_id if req and req.model_id else None) or image_service.get_default_image_model()

        # Title-only when no human title exists — never stamp prompt excerpts.
        # Artist byline resolves from the owning profile; explicit req wins.
        overlay_title = (job.title or "").strip() or None
        overlay_artist = ((req.artist or "").strip() if req and req.artist else "") or _resolve_job_artist_name(session, job)

        cover_res = image_service.generate_cover(
            prompt=prompt,
            style=style,
            aspect_ratio=aspect_ratio,
            model_id=model_id,
            title=overlay_title,
            artist=overlay_artist,
            job_id_hint=str(job.id),
        )
        cover_url = cover_res.get("url")
        job.cover_image_path = cover_url
        job.image_prompt = prompt
        job.updated_at = datetime.now(timezone.utc)
        session.add(job)
        session.commit()
        session.refresh(job)

        event_manager.publish("job_update", {
            "job_id": str(job.id),
            "status": job.status,
            "cover_image_path": job.cover_image_path,
            "title": job.title or job.prompt,
        })
        return job


@app.post("/jobs/{job_id}/upload-cover", response_model=Job)
async def upload_job_cover(job_id: str, file: UploadFile = File(...)):
    """Upload custom image (PNG/JPG/JPEG/WEBP) and assign it directly as the track's cover photo."""
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        from app.core.uploads import save_upload
        primary_dir = str(get_data_dir() / "covers")
        dest_path, filename = await save_upload(file, primary_dir, kind="image")

        backend_dest = os.path.abspath(os.path.join("data", "covers", filename))
        if os.path.abspath(dest_path) != backend_dest and os.path.exists(dest_path):
            try:
                shutil.copy2(dest_path, backend_dest)
            except Exception:
                pass

        cover_url = f"/covers/{filename}"
        job.cover_image_path = cover_url
        job.updated_at = datetime.now(timezone.utc)
        session.add(job)

        # Catalog in VisualAsset gallery so user can view/re-use in Image Studio
        try:
            from app.models import VisualAsset
            asset = VisualAsset(
                title=f"{job.title or 'Track'} Cover Art",
                prompt=f"User upload ({file.filename or 'custom_cover'})",
                image_url=cover_url,
                image_path=dest_path,
                asset_type="album_cover",
                style="user_upload",
                aspect_ratio="1:1",
                engine="user_upload",
                linked_job_id=str(job.id),
                linked_project_id=str(job.project_id) if job.project_id else None,
            )
            session.add(asset)
        except Exception as _e:
            logger.debug(f"Could not catalog user-uploaded cover in VisualAsset: {_e}")

        session.commit()
        session.refresh(job)

        event_manager.publish("job_update", {
            "job_id": str(job.id),
            "status": job.status,
            "cover_image_path": job.cover_image_path,
            "title": job.title or job.prompt,
        })
        return job


@app.post("/tracks/{job_id}/share")
def create_track_share(job_id: str, payload: Optional[ShareRequest] = None):
    """Mint a signed, expiring, read-only link for one track (decision D2)."""
    from app.core.sharing import mint_share_token

    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Track not found")
        if not job.audio_path:
            raise HTTPException(status_code=400, detail="Track has no audio to share yet")

    ttl = payload.ttl_hours if payload else None
    share = mint_share_token(str(job_id), ttl_hours=ttl)
    return {**share, "status": "ok"}


@app.get("/share/{token}")
def open_shared_track(token: str, download: int = 0):
    """Read-only access to a shared track — no API token required.

    Serves the metadata (and optionally the audio) for a minted share link. The
    signature is verified before the database is touched.
    """
    from app.core.sharing import verify_share_token

    payload = verify_share_token(token)
    if not payload:
        raise HTTPException(status_code=403, detail={"error": {
            "code": "invalid_share_token",
            "message": "This share link is invalid or has expired.",
        }})

    with Session(engine) as session:
        job = get_job_by_id(session, payload["j"])
        if not job:
            raise HTTPException(status_code=404, detail="Track not found")

        if download:
            resolved = resolve_audio_file(job.audio_path) if job.audio_path else None
            if not resolved or not os.path.isfile(resolved):
                raise HTTPException(status_code=404, detail="Audio file not found on disk")
            if not is_allowed_media_path(resolved, allow_exts=ALL_MEDIA_EXTS):
                raise HTTPException(status_code=404, detail="Audio file not found on disk")
            safe_title = re.sub(r"[^a-zA-Z0-9_\- ]", "", job.title or "track").strip().replace(" ", "_")
            return FileResponse(resolved, media_type="audio/wav",
                                filename=f"{safe_title or 'track'}{os.path.splitext(resolved)[1]}")

        try:
            timed = json.loads(job.timed_lyrics_json) if job.timed_lyrics_json else []
        except (TypeError, ValueError):
            timed = []
        return {
            "job_id": str(job.id),
            "title": job.title,
            "prompt": job.prompt,
            "lyrics": job.lyrics,
            "tags": job.tags,
            "duration_ms": job.duration_ms,
            "audio_url": f"/share/{token}?download=1" if job.audio_path else None,
            "cover_image_path": job.cover_image_path,
            "timed_lyrics": timed,
            "quality": job.quality,
            "expires_at": payload.get("e"),
        }


@app.get("/jobs/{job_id}/studio-pack")
def export_studio_pack(job_id: str):
    import io, zipfile, json, os, re
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
            
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            # 1. Master Audio — the mastered file when it exists (plan 7.23).
            # The pack used to ship the *unmastered* master even after mastering.
            pack_master = None
            for candidate in (getattr(job, "mastered_path", None), job.audio_path):
                if not candidate:
                    continue
                local_path = candidate.lstrip("/")
                for p in (local_path,
                          f"generated_audio/{os.path.basename(local_path)}",
                          f"data/{local_path}"):
                    if os.path.exists(p):
                        pack_master = p
                        break
                if pack_master:
                    break
            if pack_master:
                arc = "master_audio_mastered.wav" if getattr(job, "mastered_path", None) else "master_audio.wav"
                zf.write(pack_master, arcname=arc)
            
            # 2. Stems
            if job.stems_json:
                try:
                    stems_data = json.loads(job.stems_json)
                    for stem_name in ["vocals", "drums", "bass", "other"]:
                        p = stems_data.get(stem_name)
                        if p and os.path.exists(p.lstrip("/")):
                            zf.write(p.lstrip("/"), arcname=f"stems/{stem_name}.wav")
                    parts = stems_data.get("instrumental_parts", {})
                    for part_name, part_path in parts.items():
                        if part_path and os.path.exists(part_path.lstrip("/")):
                            clean_part = re.sub(r'[^a-zA-Z0-9_-]', '_', part_name)
                            zf.write(part_path.lstrip("/"), arcname=f"stems/instruments/{clean_part}.wav")
                except Exception as e:
                    logger.warning(f"Stem packing error: {e}")
                # A stem package without a manifest is four anonymous WAVs (plan 7.23).
                try:
                    from app.services.video.export_presets import probe_streams as _probe

                    stem_manifest = {
                        "source": json.loads(job.stems_json).get("stems_source") if job.stems_json else None,
                        "stems": [],
                    }
                    for stem_name in ["vocals", "drums", "bass", "other"]:
                        stem_path = (json.loads(job.stems_json) or {}).get(stem_name)
                        if not stem_path:
                            continue
                        resolved = stem_path.lstrip("/")
                        if not os.path.isfile(resolved):
                            continue
                        streams = _probe(resolved) or {}
                        stem_manifest["stems"].append({
                            "name": stem_name,
                            "file": f"stems/{stem_name}.wav",
                            "bytes": streams.get("size"),
                            "sample_rate": streams.get("audio_sample_rate"),
                            "channels": streams.get("audio_channels"),
                            "duration_s": streams.get("duration"),
                        })
                    zf.writestr("stems/manifest.json", json.dumps(stem_manifest, indent=2))
                except Exception as _stem_err:
                    logger.debug(f"Stem manifest skipped: {_stem_err}")
            # 3. Transcription & Scores
            if job.midi_path and os.path.exists(job.midi_path.lstrip("/")):
                zf.write(job.midi_path.lstrip("/"), arcname="transcription/score.mid")
            if job.musicxml_path and os.path.exists(job.musicxml_path.lstrip("/")):
                zf.write(job.musicxml_path.lstrip("/"), arcname="transcription/score.musicxml")
            if job.notes_json:
                zf.writestr("transcription/notes.json", job.notes_json)
                
            # 4. Lyrics
            if job.timed_lyrics_json:
                try:
                    timed_data = json.loads(job.timed_lyrics_json)
                    lrc_lines = []
                    for seg in timed_data:
                        start_s = seg.get("start", 0.0)
                        mins = int(start_s // 60)
                        secs = start_s % 60
                        lrc_lines.append(f"[{mins:02d}:{secs:05.2f}]{seg.get('text', '')}")
                    zf.writestr("lyrics/timed_lyrics.lrc", "\n".join(lrc_lines))
                except Exception:
                    pass
            if job.lyrics:
                zf.writestr("lyrics/lyrics.txt", job.lyrics)
                
            # 5. Metadata Manifest
            metadata = {
                "id": str(job.id),
                "title": job.title or "Untitled Studio Master",
                "prompt": job.prompt,
                "tags": job.tags,
                "model_provider": job.model_provider,
                "seed": job.seed,
                "temperature": job.temperature,
                "cfg_scale": job.cfg_scale,
                "topk": job.topk,
                "duration_ms": job.duration_ms,
                "created_at": job.created_at.isoformat() if job.created_at else None,
                "structured_caption": json.loads(job.structured_caption_json) if job.structured_caption_json else None,
                "beat_grid": json.loads(job.beat_grid_json) if job.beat_grid_json else None,
                # Provenance travels with the audio it describes (plan 7.23).
                "quality": getattr(job, "quality", None),
                "provenance": json.loads(job.provenance_json) if getattr(job, "provenance_json", None) else None,
                "used_fallback_synth": getattr(job, "used_fallback_synth", None),
                "fallback_reason": getattr(job, "fallback_reason", None),
                "mastered_path_included": bool(getattr(job, "mastered_path", None)),
            }
            zf.writestr("metadata.json", json.dumps(metadata, indent=2))

            # The portable, hashed record of the whole session (plan 7.22).
            try:
                from app.core.artifact_manifest import build_manifest
                from app.services.video import takes as takes_service

                manifest = build_manifest(
                    job, takes=takes_service.list_takes(session, str(job.id))
                )
                zf.writestr("manifest.json", json.dumps(manifest, indent=2))
            except Exception as _manifest_err:
                logger.debug(f"Manifest in pack skipped: {_manifest_err}")
            
        zip_buffer.seek(0)
        safe_title = re.sub(r'[^a-zA-Z0-9_-]', '_', job.title or "milimo_track")
        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{safe_title}_studio_pack.zip"'}
        )


@app.post("/jobs/{job_id}/voice-convert", response_model=Job)
async def voice_convert_job(job_id: str, body: VoiceConvertRequest):
    voice_profile_id = body.voice_profile_id
    if not voice_profile_id:
        raise HTTPException(status_code=400, detail="voice_profile_id is required")
    pitch_shift = int(body.pitch_shift)
    raw_dry_wet = float(body.dry_wet)
    dry_wet = raw_dry_wet / 100.0 if raw_dry_wet > 1.0 else max(0.0, min(1.0, raw_dry_wet))
    formant_preserve = bool(body.formant_preserve)
    f0_method = str(body.f0_method or "rmvpe").lower()
        
    from app.services.voice_service import voice_service
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if not job.audio_path:
            raise HTTPException(status_code=400, detail="Job does not have completed audio")
            
        stems = json.loads(job.stems_json) if job.stems_json else {}
        target_vocal = stems.get("vocals", job.audio_path).lstrip("/")
        
        try:
            async with GlobalHardwareCoordinator.scoped_device("voice_convert"):
                converted_audio_url = await voice_service.convert_vocals(
                    vocal_stem_path=target_vocal,
                    profile_id=voice_profile_id,
                    job_id=f"{job.id}_{uuid.uuid4().hex[:4]}",
                    pitch_shift=pitch_shift,
                    dry_wet=dry_wet,
                    formant_preserve=formant_preserve,
                    f0_method=f0_method
                )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Voice conversion failed: {str(e)}")
        
        new_stems = dict(stems) if stems else {}
        new_stems["vocals"] = converted_audio_url

        # Remix converted vocal with backing tracks into a full stereo master mix
        try:
            remixed_master_url = voice_service.remix_master_with_vocal(
                original_audio_path=job.audio_path,
                converted_vocal_path=converted_audio_url,
                stems_dict=new_stems,
                output_filename=f"converted_{job.id}_{voice_profile_id}.wav"
            )
        except Exception as e:
            logger.warning(f"Remixing master failed: {e}. Falling back to converted vocal stem.")
            remixed_master_url = converted_audio_url

        new_job = Job(
            prompt=f"Voice Converted ({voice_profile_id}): {job.prompt}",
            lyrics=job.lyrics,
            tags=job.tags,
            title=f"{job.title or 'Track'} ({voice_profile_id})",
            duration_ms=job.duration_ms,
            audio_path=remixed_master_url,
            stems_json=json.dumps(new_stems),
            midi_path=job.midi_path,
            musicxml_path=job.musicxml_path,
            notes_json=job.notes_json,
            parent_job_id=str(job.id),
            project_id=job.project_id,
            session_id=job.session_id,
            cover_image_path=job.cover_image_path,
            status="completed",
            model_provider=job.model_provider,
            voice_profile_id=voice_profile_id
        )
        session.add(new_job)
        session.commit()
        session.refresh(new_job)
        return new_job


@app.post("/tracks/{job_id}/commit-vocal", response_model=Job)
def commit_vocal_to_track(job_id: str, body: CommitVocalRequest):
    """Commit a converted vocal take or microphone stem in-place onto the specified track."""
    vocal_path = body.vocal_path
    if not vocal_path:
        raise HTTPException(status_code=400, detail="vocal_path is required")
    master_path = body.master_path

    # Both fields reach the filesystem (and `master_path` lands on job.audio_path,
    # which /download_track serves), so they must name media, not arbitrary files.
    vocal_path = _guard_media(vocal_path, allow_exts=ALL_MEDIA_EXTS, field="vocal_path")
    if master_path:
        master_path = _guard_media(master_path, allow_exts=ALL_MEDIA_EXTS, field="master_path")

    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Track not found")

        stems = json.loads(job.stems_json) if job.stems_json else {}
        # Store the public URL form, not the resolved absolute path, so the
        # frontend keeps building `<audio src="/audio/...">`.
        stems["vocals"] = to_public_media_reference(vocal_path)
        job.stems_json = json.dumps(stems)
        if master_path:
            job.audio_path = to_public_media_reference(master_path)
        job.updated_at = datetime.now(timezone.utc)
        session.add(job)
        session.commit()
        session.refresh(job)

        event_manager.publish("job_update", {
            "job_id": str(job.id),
            "status": job.status,
            "title": job.title or job.prompt,
            "lyrics": job.lyrics,
        })
        return job


@app.get("/jobs/{job_id}/export")
def export_job_audio(
    job_id: str,
    format: str = "wav",
    sample_rate: int = 48000,
    lufs: Optional[float] = None,
):
    """Transcode the delivered master to the requested container / sample rate.

    The export modal used to append a new extension to the existing WAV, so
    choosing "MP3 at 96 kHz" downloaded a WAV named `.mp3`. This performs a real
    FFmpeg transcode (cached per job+format+rate) so the bytes match the label.
    """
    import subprocess

    fmt = (format or "wav").lower().strip().lstrip(".")
    if fmt not in {"wav", "flac", "mp3"}:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "unsupported_format", "message": "format must be one of wav, flac, mp3"}})
    if sample_rate not in {44100, 48000, 96000}:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "unsupported_sample_rate", "message": "sample_rate must be 44100, 48000 or 96000"}})

    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Track not found")
        source_ref = job.mastered_path or job.audio_path
        if not source_ref:
            raise HTTPException(status_code=404, detail="Track has no audio to export")
        job_title = job.title or "track"

    resolved = resolve_audio_file(source_ref)
    if not resolved or not os.path.isfile(resolved):
        raise HTTPException(status_code=404, detail="Audio file not found on disk")

    out_dir = get_generated_audio_dir() / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"{os.path.splitext(os.path.basename(resolved))[0]}_{sample_rate}.{fmt}"
    out_path = out_dir / out_name

    if not out_path.exists() or out_path.stat().st_mtime < os.path.getmtime(resolved):
        codec = {"wav": ["-c:a", "pcm_s24le"], "flac": ["-c:a", "flac"],
                 "mp3": ["-c:a", "libmp3lame", "-q:a", "2"]}[fmt]
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", resolved, "-ar", str(sample_rate), *codec, str(out_path)]
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=600)
        except FileNotFoundError:
            raise HTTPException(status_code=503, detail={"error": {
                "code": "ffmpeg_missing", "message": "FFmpeg is required to transcode exports."}})
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or b"").decode("utf-8", "ignore")[:300]
            raise HTTPException(status_code=500, detail={"error": {
                "code": "transcode_failed", "message": detail or "FFmpeg failed"}})

    media_type = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg"}[fmt]
    safe_title = re.sub(r"[^a-zA-Z0-9_\- ]", "", job_title).strip().replace(" ", "_") or "track"
    return FileResponse(
        str(out_path),
        media_type=media_type,
        filename=f"{safe_title}_{sample_rate // 1000}k.{fmt}",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.get("/download_track/{job_id}")
def download_track(job_id: str):
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job or not job.audio_path:
            raise HTTPException(status_code=404, detail="Track not found")

        from app.transcription.karaoke import _resolve_audio_file
        resolved = _resolve_audio_file(job.audio_path)
        if not resolved or not os.path.isfile(resolved):
            filename = job.audio_path.replace("/audio/", "")
            resolved = f"generated_audio/{filename}"
            if not os.path.isfile(resolved):
                raise HTTPException(status_code=404, detail="Audio file not found on disk")

        # Defense in depth: legacy rows may hold a path written before the
        # request-side guard existed. Never serve outside the media roots.
        if not is_allowed_media_path(resolved, allow_exts=ALL_MEDIA_EXTS):
            raise HTTPException(status_code=404, detail="Audio file not found on disk")

        ext = os.path.splitext(resolved)[1].lower()
        media_type = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".m4a": "audio/mp4",
        }.get(ext, "application/octet-stream")

        safe_title = re.sub(r'[^a-zA-Z0-9_\- ]', '', job.title or "untitled").strip().replace(" ", "_")
        download_name = f"{safe_title}{ext or '.wav'}"

        headers = {
            "Content-Disposition": f'attachment; filename="{download_name}"',
            "Access-Control-Expose-Headers": "Content-Disposition",
        }

        return FileResponse(resolved, media_type=media_type, filename=download_name, headers=headers)


def _delete_job_artifacts(job_id_str: str, audio_public_path: Optional[str] = None) -> int:
    """Remove EVERY artifact belonging to a job (Phase 3 cascade completion).

    The old implementation removed only the master + 4 fixed stems, orphaning
    instrument stems, mastered/, converted_vocals/, tokens, covers and peaks.
    """
    import glob

    removed = 0
    # Different pipeline stages persist under different id forms:
    # masters/stems/instruments use str(uuid) (hyphenated); MuScriptor outputs
    # (tokens/sheets/MIDI/XML) use clean 32-hex. Sweep BOTH.
    raw_hex = job_id_str.replace("-", "")
    id_forms = {job_id_str, raw_hex}
    try:
        if len(raw_hex) == 32:
            id_forms.add(str(UUID(raw_hex)))
    except Exception:
        pass

    patterns: List[str] = []
    for form in id_forms:
        patterns += [
            f"generated_audio/{form}.mp3",
            f"generated_audio/{form}.wav",
            f"generated_audio/{form}.ogg",
            f"generated_audio/{form}.flac",
            f"generated_audio/{form}.m4a",
            f"generated_audio/stems/{form}_*.wav",
            f"generated_audio/mastered/{form}*",
            f"generated_audio/converted_vocals/{form}_*.wav",
            f"generated_tokens/{form}*",
            f"generated_audio/{form}.mid",
            f"generated_audio/{form}.musicxml",
            f"data/covers/{form}*",
            os.path.join("generated_audio", ".peaks", f"{form}.*.json"),
            f"generated_audio/videos/{form}_reactive.mp4",
            f"generated_audio/videos/{form}_master_mv.mp4",
            os.path.join("backend", "generated_audio", "videos", f"{form}_reactive.mp4"),
            os.path.join("backend", "generated_audio", "videos", f"{form}_master_mv.mp4"),
        ]
    if audio_public_path:
        master_name = os.path.basename(audio_public_path)
        patterns.append(f"generated_audio/{master_name}")
        stem = os.path.splitext(master_name)[0]
        patterns.append(os.path.join("generated_audio", ".peaks", f"{stem}.*.json"))

    for pattern in patterns:
        for path in glob.glob(pattern):
            try:
                if os.path.isfile(path):
                    os.remove(path)
                    removed += 1
            except OSError as e:
                logger.warning(f"Cascade delete skipped {path}: {e}")

    for form in id_forms:
        sheet_dir = os.path.join("generated_audio", "sheets", form)
        if os.path.isdir(sheet_dir):
            try:
                shutil.rmtree(sheet_dir, ignore_errors=True)
                removed += 1
            except Exception as e:
                logger.warning(f"Cascade delete skipped sheet dir {sheet_dir}: {e}")

    return removed


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str, purge: bool = False):
    """Remove a track.

    Default is a **soft delete**: the row is hidden (`deleted_at`) and the audio is
    kept, so a mistaken click is recoverable. `?purge=true` performs the previous
    irreversible behaviour (row + every artifact).
    """
    music_service.cancel_job(str(job_id))

    if not purge:
        with Session(engine) as session:
            job = get_job_by_id(session, job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")
            if job.deleted_at is None:
                job.deleted_at = datetime.now(timezone.utc)
                # Free the slots it occupied without destroying anything.
                session.exec(text("DELETE FROM playlisttrack WHERE job_id = :tid;").params(tid=job.id.hex))
                session.add(job)
                session.commit()
            job_id_str = str(job.id)
        event_manager.publish("job_update", {"job_id": job_id_str, "status": "deleted", "deleted": True})
        return {"status": "deleted", "job_id": job_id_str, "soft": True,
                "note": "Audio and metadata are kept. Use ?purge=true to erase permanently."}

    clean_str = str(job_id).strip()
    hex_str = clean_str.replace("-", "")
    try:
        hyphen_str = str(UUID(hex_str)) if len(hex_str) == 32 else clean_str
    except Exception:
        hyphen_str = clean_str

    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        job_id_str = str(job.id)
        audio_public = job.audio_path
        all_ids = list({clean_str, hex_str, hyphen_str, job_id_str, job_id_str.replace("-", "")})

        # Relational cascades: nullify / clean up references
        try:
            for tid in all_ids:
                session.exec(text("UPDATE session SET active_job_id = NULL WHERE active_job_id = :tid;").params(tid=tid))
                session.exec(text("UPDATE sessionmessage SET generated_job_id = NULL WHERE generated_job_id = :tid;").params(tid=tid))
                session.exec(text("DELETE FROM playlisttrack WHERE job_id = :tid;").params(tid=tid))
                session.exec(text("UPDATE job SET parent_job_id = NULL WHERE parent_job_id = :tid;").params(tid=tid))
        except Exception as e:
            logger.warning(f"Relational cascade notice on delete for {job_id}: {e}")

        # Clean release track order
        try:
            releases = session.exec(select(Release)).all()
            for r in releases:
                if r.track_order_json:
                    order = json.loads(r.track_order_json)
                    if isinstance(order, list):
                        new_order = [t for t in order if t not in all_ids]
                        if len(new_order) != len(order):
                            r.track_order_json = json.dumps(new_order)
                            session.add(r)
        except Exception as e:
            logger.warning(f"Release track order cleanup notice on delete for {job_id}: {e}")

        # Delete job row via direct SQL across all UUID representations, expunging from ORM tracking
        session.expunge(job)
        for tid in all_ids:
            session.exec(text("DELETE FROM job WHERE id = :tid;").params(tid=tid))

        session.commit()

    removed_files = _delete_job_artifacts(job_id_str, audio_public)
    return {"status": "deleted", "id": job_id_str, "removed_files": removed_files}


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    if music_service.cancel_job(str(job_id)):
        return {"status": "cancelling", "id": job_id}
    
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if job and job.status in [JobStatus.QUEUED, JobStatus.PROCESSING]:
            job.status = JobStatus.CANCELLED
            job.error_msg = "Cancelled by user"
            session.add(job)
            session.commit()
            event_manager.publish("job_update", {
                "job_id": str(job.id),
                "status": JobStatus.CANCELLED.value,
                "error": "Cancelled by user",
            })
            return {"status": "cancelled", "id": job_id}
            
    raise HTTPException(status_code=400, detail="Job not active or already completed")


# --- Projects System API ---

@app.post("/projects", response_model=Project, status_code=201)
def create_project(data: ProjectCreate):
    with Session(engine) as session:
        project = Project(
            name=data.name,
            description=data.description,
            cover_image_path=data.cover_image_path,
            image_prompt=data.image_prompt,
            tags=data.tags,
            bpm=data.bpm or 120,
            key_signature=data.key_signature or "C Major",
            color=data.color or "teal",
            icon=data.icon or "folder"
        )
        session.add(project)
        session.commit()
        session.refresh(project)
        return project


@app.get("/projects")
def list_projects():
    with Session(engine) as session:
        projects = session.exec(select(Project).order_by(Project.updated_at.desc())).all()
        result = []
        for p in projects:
            p_id_str = canonical_id(p.id)
            # Count child sessions
            jobs = session.exec(select(Job).where(Job.project_id == p_id_str, Job.deleted_at.is_(None))).all()
            total_duration_s = sum((j.duration_ms or 0) / 1000 for j in jobs if j.status == JobStatus.COMPLETED)
            stems_count = sum(1 for j in jobs if j.stems_json is not None)
            midi_count = sum(1 for j in jobs if j.midi_path is not None)
            
            p_dict = p.model_dump()
            p_dict["track_count"] = len(jobs)
            p_dict["total_duration_s"] = total_duration_s
            p_dict["stems_count"] = stems_count
            p_dict["midi_count"] = midi_count
            result.append(p_dict)
        return result


@app.get("/projects/{project_id}")
def get_project(project_id: UUID):
    with Session(engine) as session:
        project = session.get(Project, project_id)
        if not project:
            raise HTTPException(status_code=404, detail="Project not found")
        
        p_id_str = canonical_id(project_id)
        jobs = session.exec(select(Job).where(Job.project_id == p_id_str, Job.deleted_at.is_(None)).order_by(Job.created_at.desc())).all()
        
        p_dict = project.model_dump()
        p_dict["jobs"] = [j.model_dump() for j in jobs]
        p_dict["track_count"] = len(jobs)
        p_dict["total_duration_s"] = sum((j.duration_ms or 0) / 1000 for j in jobs if j.status == JobStatus.COMPLETED)
        p_dict["stems_count"] = sum(1 for j in jobs if j.stems_json is not None)
        p_dict["midi_count"] = sum(1 for j in jobs if j.midi_path is not None)
        return p_dict


@app.put("/projects/{project_id}", response_model=Project)
def update_project(project_id: UUID, data: ProjectUpdate):
    with Session(engine) as session:
        project = session.get(Project, project_id)
        if not project:
            raise HTTPException(status_code=404, detail="Project not found")
        
        if data.name is not None:
            try:
                project.name = validate_display_name(data.name, field="name", allow_none=False) or project.name
            except ValueError as e:
                raise HTTPException(status_code=422, detail={"error": {"code": "invalid_input", "message": str(e)}})
        if data.description is not None:
            project.description = data.description
        if data.cover_image_path is not None:
            project.cover_image_path = data.cover_image_path
        if data.image_prompt is not None:
            project.image_prompt = data.image_prompt
        if data.tags is not None:
            project.tags = data.tags
        if data.bpm is not None:
            project.bpm = data.bpm
        if data.key_signature is not None:
            project.key_signature = data.key_signature
        if data.color is not None:
            project.color = data.color
        if data.icon is not None:
            project.icon = data.icon
            
        project.updated_at = datetime.now(timezone.utc)
        session.add(project)
        session.commit()
        session.refresh(project)
        return project


@app.delete("/projects/{project_id}")
def delete_project(project_id: UUID):
    with Session(engine) as session:
        project = session.get(Project, project_id)
        if not project:
            raise HTTPException(status_code=404, detail="Project not found")
        
        # Dissociate child jobs rather than deleting audio files
        p_id_str = canonical_id(project_id)
        jobs = session.exec(select(Job).where(Job.project_id == p_id_str, Job.deleted_at.is_(None))).all()
        for j in jobs:
            j.project_id = None
            session.add(j)
            
        session.delete(project)
        session.commit()
        return {"status": "deleted", "id": project_id}


@app.post("/projects/{project_id}/tracks")
def add_track_to_project(project_id: UUID, body: ProjectTrackRequest):
    job_id_str = body.job_id
    if not job_id_str:
        raise HTTPException(status_code=400, detail="job_id is required")
        
    try:
        job_uuid = UUID(str(job_id_str).strip())
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid job_id format (must be a valid UUID)")

    with Session(engine) as session:
        project = session.get(Project, project_id)
        if not project:
            raise HTTPException(status_code=404, detail="Project not found")
            
        job = session.get(Job, job_uuid)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
            
        job.project_id = canonical_id(project_id)
        project.updated_at = datetime.now(timezone.utc)
        session.add(job)
        session.add(project)
        session.commit()
        return {"status": "added", "project_id": str(project_id), "job_id": str(job_uuid)}


@app.delete("/projects/{project_id}/tracks/{job_id}")
def remove_track_from_project(project_id: UUID, job_id: UUID):
    with Session(engine) as session:
        project = session.get(Project, project_id)
        job = session.get(Job, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        job.project_id = None
        session.add(job)
        if project:
            project.updated_at = datetime.now(timezone.utc)
            session.add(project)
        session.commit()
        return {"status": "removed", "project_id": str(project_id), "job_id": str(job_id)}


@app.post("/projects/{project_id}/duplicate", response_model=Project)
def duplicate_project(project_id: UUID):
    """Duplicate an existing project folder as a template (preserves BPM, key, tags, color, artwork)."""
    with Session(engine) as session:
        project = session.get(Project, project_id)
        if not project:
            raise HTTPException(status_code=404, detail="Project not found")
            
        dup = Project(
            name=f"{project.name} (Copy)",
            description=project.description,
            cover_image_path=project.cover_image_path,
            image_prompt=project.image_prompt,
            tags=project.tags,
            bpm=project.bpm,
            key_signature=project.key_signature,
            color=project.color,
            icon=project.icon
        )
        session.add(dup)
        session.commit()
        session.refresh(dup)
        return dup


@app.get("/projects/{project_id}/export")
def export_project_studio_pack(project_id: UUID):
    """Export all completed tracks, multitrack stems, MIDI scores, lyrics, and metadata for this project as a ZIP archive."""
    with Session(engine) as session:
        project = session.get(Project, project_id)
        if not project:
            raise HTTPException(status_code=404, detail="Project not found")
            
        p_id_str = canonical_id(project_id)
        jobs = session.exec(select(Job).where(Job.project_id == p_id_str, Job.deleted_at.is_(None)).order_by(Job.created_at.asc())).all()
        
        zip_buffer = io.BytesIO()
        safe_proj_name = re.sub(r'[^a-zA-Z0-9_-]', '_', project.name or "project").strip()
        
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            meta = {
                "project_id": str(project.id),
                "name": project.name,
                "project_name": project.name,
                "description": project.description,
                "bpm": project.bpm,
                "key_signature": project.key_signature,
                "tags": project.tags,
                "color": project.color,
                "track_count": len(jobs),
                "total_tracks": len(jobs),
                "created_at": project.created_at.isoformat() if project.created_at else None,
                "exported_at": datetime.now(timezone.utc).isoformat(),
                "tracks": []
            }
            
            for idx, job in enumerate(jobs, 1):
                clean_title = re.sub(r'[^a-zA-Z0-9_-]', '_', job.title or f"track_{idx}").strip()
                folder_prefix = f"tracks/{idx:02d}_{clean_title}"
                
                meta["tracks"].append({
                    "track_number": idx,
                    "job_id": str(job.id),
                    "title": job.title,
                    "prompt": job.prompt,
                    "tags": job.tags,
                    "duration_ms": job.duration_ms,
                    "status": str(job.status)
                })
                
                # 1. Master Audio
                if job.audio_path:
                    local_p = job.audio_path.lstrip("/")
                    candidates = [local_p, f"generated_audio/{os.path.basename(local_p)}", f"data/{local_p}"]
                    for cp in candidates:
                        if os.path.isfile(cp):
                            ext = os.path.splitext(cp)[1] or ".wav"
                            zf.write(cp, arcname=f"{folder_prefix}/master_audio{ext}")
                            break
                            
                # 2. Separated Stems
                if job.stems_json:
                    try:
                        stems_data = json.loads(job.stems_json)
                        for stem_k in ["vocals", "drums", "bass", "other", "guitar", "piano"]:
                            sp = stems_data.get(stem_k)
                            if sp:
                                sp_clean = sp.lstrip("/")
                                if os.path.isfile(sp_clean):
                                    zf.write(sp_clean, arcname=f"{folder_prefix}/stems/{stem_k}.wav")
                    except Exception:
                        pass
                        
                # 3. MIDI & Scores
                if job.midi_path and os.path.isfile(job.midi_path.lstrip("/")):
                    zf.write(job.midi_path.lstrip("/"), arcname=f"{folder_prefix}/score.mid")
                if job.musicxml_path and os.path.isfile(job.musicxml_path.lstrip("/")):
                    zf.write(job.musicxml_path.lstrip("/"), arcname=f"{folder_prefix}/score.musicxml")
                if job.notes_json:
                    zf.writestr(f"{folder_prefix}/notes.json", job.notes_json)
                    
                # 4. Lyrics
                if job.lyrics:
                    zf.writestr(f"{folder_prefix}/lyrics.txt", job.lyrics)
                    
            zf.writestr("project_metadata.json", json.dumps(meta, indent=2))
            
        zip_buffer.seek(0)
        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{safe_proj_name}_studio_pack.zip"'}
        )


# ==========================================
# AI Music Video Studio API
# ==========================================

@app.post("/videos/storyboard/{job_id}")
async def generate_video_storyboard(job_id: str, body: Optional[VideoStoryboardRequest] = None):
    visual_style = (body.visual_style if body else None) or "neon-cyberpunk"
    custom_style_prompt = body.custom_style_prompt if body else None
    from app.services.video_service import video_service
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        scenes = await video_service.generate_storyboard(job, visual_style=visual_style, custom_style_prompt=custom_style_prompt)
        return {
            "status": "ok",
            "job_id": job_id,
            "visual_style": visual_style,
            "scenes": scenes
        }


@app.patch("/videos/{job_id}/storyboard")
def update_video_storyboard(job_id: str, payload: StoryboardRequest):
    """Persist hand-edited scenes (plan 4.3).

    Scene edits and clip reordering used to be client-only: a reload discarded them
    and a reorder silently detached every later scene from its lyric window. The
    edited plan is stored on the job and reused by the renderer.
    """
    clips = payload.clips or payload.scenes
    if not isinstance(clips, list) or not clips:
        raise HTTPException(status_code=422, detail={"error": {
            "code": "invalid_storyboard", "message": "clips must be a non-empty list"}})

    normalised = []
    for idx, clip in enumerate(clips):
        if not isinstance(clip, dict):
            raise HTTPException(status_code=422, detail={"error": {
                "code": "invalid_storyboard", "message": f"clip {idx} must be an object"}})
        start = float(clip.get("start_time", idx))
        duration = float(clip.get("duration", 0) or 0)
        if duration <= 0:
            raise HTTPException(status_code=422, detail={"error": {
                "code": "invalid_storyboard", "message": f"clip {idx} has no duration"}})
        normalised.append({
            **clip,
            "clip_index": idx + 1,
            "start_time": round(start, 3),
            "end_time": round(float(clip.get("end_time", start + duration) or (start + duration)), 3),
            "duration": round(duration, 3),
        })

    # Reject overlaps/gaps that would desync picture from the song.
    normalised.sort(key=lambda c: c["start_time"])
    drift = []
    for prev, cur in zip(normalised, normalised[1:]):
        gap = cur["start_time"] - prev["end_time"]
        if abs(gap) > 0.05:
            drift.append(round(gap, 3))

    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        try:
            config = json.loads(job.video_config_json) if job.video_config_json else {}
        except (TypeError, ValueError):
            config = {}
        config["storyboard"] = normalised
        config["storyboard_edited_at"] = datetime.now(timezone.utc).isoformat()
        job.video_config_json = json.dumps(config)
        job.updated_at = datetime.now(timezone.utc)
        session.add(job)
        session.commit()

    return {
        "status": "saved",
        "job_id": str(job_id),
        "clips": normalised,
        "count": len(normalised),
        # Surfaced so the UI can warn that picture and lyrics no longer line up.
        "timeline_gaps": drift,
    }


@app.get("/videos/{job_id}/storyboard")
def get_video_storyboard(job_id: str):
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        raw = job.video_config_json
    if not raw:
        return {"job_id": str(job_id), "clips": None}
    try:
        config = json.loads(raw)
    except (TypeError, ValueError):
        return {"job_id": str(job_id), "clips": None}
    return {"job_id": str(job_id), "clips": config.get("storyboard"),
            "edited_at": config.get("storyboard_edited_at")}


@app.post("/videos/render/{job_id}")
async def render_music_video(job_id: str, body: Optional[VideoRenderRequestModel] = None):
    visual_style = (body.visual_style if body else None) or "neon-cyberpunk"
    resolution = (body.resolution if body else None) or "720p"
    from app.services.video_service import video_service
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if not job.audio_path:
            raise HTTPException(status_code=400, detail="Job has no completed audio to render.")
        
        try:
            video_url = await video_service.render_audio_reactive_video(
                job=job,
                visual_style=visual_style,
                resolution=resolution
            )
            job.video_path = video_url
            job.video_config_json = json.dumps({
                "model_name": "audioreactive",
                "visual_style": visual_style,
                "resolution": resolution,
                "mode": "audioreactive",
            })
            session.add(job)
            session.commit()
            session.refresh(job)
            return {
                "status": "completed",
                "job_id": job_id,
                "video_url": video_url,
                "visual_style": visual_style
            }
        except Exception as e:
            logger.error(f"Video rendering failed for {job_id}: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Video rendering failed: {str(e)}")


@app.get("/videos/models")
def get_video_models(request: Request):
    """Video model catalogue (derived from the model tree, so equally cacheable)."""
    from app.services.model_manager import model_tree_generation
    from app.services.video_service import video_service

    payload = video_service.get_available_video_models()
    return cached_json(request, payload, token=state_token("video-models", model_tree_generation()))


def _delete_video_side_artifacts(job_id: str) -> int:
    """Remove keyframes, scene plates and cached thumbnails belonging to a video job."""
    data_dir = get_data_dir()
    search = [
        data_dir / "video_cache" / "keyframes",
        data_dir / "video_cache" / "scene_stills",
        data_dir / "video_cache" / "thumbs",
        get_generated_audio_dir() / "videos" / "keyframes",
        get_generated_audio_dir() / "videos",
    ]
    job_stem = str(job_id)
    removed = 0
    for folder in search:
        if not folder.is_dir():
            continue
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for entry in entries:
            if not entry.is_file():
                continue
            # Plates/keyframes are named with the job id; thumbnails are keyed by
            # source filename, so only remove those whose name contains the id.
            if job_stem in entry.name:
                try:
                    os.remove(entry.path)
                    removed += 1
                except OSError:
                    continue
    if removed:
        logger.info(f"Deleted {removed} keyframe/plate artifact(s) for video job {job_id}")
    return removed


@app.delete("/videos/{job_id}")
async def delete_music_video(job_id: str):
    """Delete a track's rendered video (file + DB reference) without touching the track.

    Containment-safe: only removes files inside the video output directories
    (canonical + backend mirror) referenced by the job's video_path.
    """
    from app.services.video_service import VIDEO_DIR  # canonical videos dir

    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if not job.video_path:
            raise HTTPException(status_code=404, detail="No video to delete")

        video_public = job.video_path
        removed = 0
        if video_public:
            name = os.path.basename(video_public)
            video_dirs = [
                VIDEO_DIR,
                os.path.abspath(os.path.join("backend", "generated_audio", "videos")),
                os.path.abspath(os.path.join("generated_audio", "videos")),
            ]
            for d in set(video_dirs):
                candidate = os.path.join(d, name)
                # Containment: only the basename inside a known video dir.
                if os.path.isdir(d) and os.path.abspath(candidate).startswith(os.path.abspath(d) + os.sep):
                    try:
                        if os.path.isfile(candidate):
                            os.remove(candidate)
                            removed += 1
                            logger.info(f"Deleted video file {candidate}")
                    except OSError as e:
                        logger.warning(f"Video delete skipped {candidate}: {e}")

        # Cascade: the rendered video is not the only artifact. Keyframes, scene
        # plates and their prompt sidecars used to stay on disk forever, so a
        # delete/re-render loop grew without bound.
        removed += _delete_video_side_artifacts(job_id)

        job.video_path = None
        job.video_config_json = None
        session.add(job)
        session.commit()
        session.refresh(job)

        status_val = job.status.value if hasattr(job.status, "value") else str(job.status)
        job_id_str = str(job.id)
        title_str = job.title or job.prompt

    event_manager.publish("job_update", {
        "job_id": job_id_str,
        "status": status_val,
        "video_path": None,
        "title": title_str,
    })
    return {"status": "deleted", "job_id": job_id_str, "removed_files": removed}


class SceneRetakeRequest(SQLModel):
    render_id: Optional[str] = None
    prompt: Optional[str] = None
    visual_style: Optional[str] = None
    transition_style: Optional[str] = None
    subtitle_style: Optional[str] = None
    export_preset: Optional[str] = None
    aspect_ratio: Optional[str] = None
    resolution: Optional[str] = None
    enable_lip_sync: Optional[bool] = True
    burn_lyrics: Optional[bool] = True
    width: Optional[int] = None
    height: Optional[int] = None


@app.post("/videos/scenes/{job_id}/{clip_index}/rerender", status_code=202)
async def rerender_video_scene(job_id: str, clip_index: int, req: SceneRetakeRequest = Body(default=SceneRetakeRequest())):
    """Re-render ONE scene and re-assemble from the kept clips (plan 7.11).

    The whole-film re-render used to be the only way to fix one shot. This reuses
    every other scene from the take's workspace, then produces a *new* take so the
    previous master survives.
    """
    from app.services.video import takes as takes_service
    from app.services.video_service import video_service

    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if not job.audio_path:
            raise HTTPException(status_code=400, detail="Job has no completed audio to render.")

        render_id = req.render_id
        if render_id:
            take = takes_service.get_take(session, render_id)
            if not take or str(take.job_id) != str(job.id):
                raise HTTPException(status_code=404, detail="Render take not found for this track.")
        else:
            completed = [t for t in takes_service.list_takes(session, str(job.id)) if t["status"] == "completed"]
            if not completed:
                raise HTTPException(status_code=409, detail={"error": {
                    "code": "no_take_to_retake",
                    "message": "Render the full video once before retaking a scene.",
                }})
            render_id = completed[0]["id"]

    active = video_service.active_render_for_job(str(job.id))
    if active:
        raise HTTPException(status_code=409, detail={"error": {
            "code": "render_in_progress",
            "message": f"This track is already rendering (task {active}).",
        }})

    task_id = str(uuid.uuid4())
    config = req.model_dump() if hasattr(req, "model_dump") else req.dict()
    config["mode"] = "scene_retake"

    async def _run_bg():
        try:
            await video_service.render_scene_retake(
                job=job, task_id=task_id, render_id=render_id,
                clip_index=clip_index, config=config,
            )
        except asyncio.CancelledError:
            logger.info(f"Scene retake {task_id} cancelled.")
        except Exception as e:
            logger.error(f"Scene retake failed for {job_id}: {e}")
        finally:
            video_service.unregister_render_task(task_id)
            video_service.release_job_render(str(job_id), task_id)

    video_service.claim_job_render(str(job.id), task_id)
    bg_task = asyncio.create_task(_run_bg())
    video_service.register_render_task(task_id, bg_task)
    return {
        "status": "queued",
        "task_id": task_id,
        "job_id": job_id,
        "clip_index": clip_index,
        "render_id": render_id,
        "message": "Scene retake started; other scenes are reused from the take.",
    }


class VideoExportRequest(SQLModel):
    render_id: Optional[str] = None
    aspect_ratio: Optional[str] = None
    resolution: Optional[str] = None
    mode: Optional[str] = "crop"          # crop | pad
    start: Optional[float] = None
    duration: Optional[float] = None


class VideoVariantsRequest(SQLModel):
    render_id: Optional[str] = None
    aspects: List[str] = ["16:9", "9:16", "1:1"]
    resolution: Optional[str] = "1080p"
    mode: Optional[str] = "crop"


def _resolve_master_for_job(session, job, render_id: Optional[str]):
    """Pick the take to deliver from: explicit id, the selected take, or the job."""
    from app.services.video import takes as takes_service

    if render_id:
        take = takes_service.get_take(session, render_id)
        if take and str(take.job_id) == str(job.id) and take.file_path:
            return take
        return None
    rows = takes_service.list_takes(session, str(job.id))
    # Prefer the selected take, then the newest completed one: exporting right after
    # a render should not require an extra "select" round-trip.
    for wanted in (lambda t: t.get("is_selected"), lambda t: t.get("status") == "completed"):
        for t in rows:
            if wanted(t) and t.get("file_path"):
                take = takes_service.get_take(session, t["id"])
                if take and take.file_path:
                    return take
    # No take bookkeeping (older renders): fall back to the job pointer.
    if job.video_path:
        from app.core.paths import get_generated_audio_dir

        candidate = get_generated_audio_dir() / "videos" / os.path.basename(job.video_path.split("?")[0])
        if candidate.is_file():
            return type("Take", (), {"id": None, "file_path": str(candidate),
                                     "config_json": job.video_config_json,
                                     "job_id": job.id})()
    return None


@app.get("/jobs/{job_id}/manifest.json")
def get_job_artifact_manifest(job_id: str):
    """Reproducible manifest for this session (plan 7.22).

    Seeds, sampling parameters, verbatim prompt/lyrics, per-stage provenance,
    artifact hashes, app version + git commit and the video takes — the artifact
    a paper, an archive or a bug report can cite.
    """
    from fastapi.responses import JSONResponse

    from app.core.artifact_manifest import build_manifest
    from app.services.video import takes as takes_service

    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        take_rows = takes_service.list_takes(session, str(job.id))
        manifest = build_manifest(job, takes=take_rows)
        title = (job.title or "milimo_session").replace(" ", "_").replace("/", "-")

    return JSONResponse(
        content=manifest,
        headers={"Content-Disposition": f'attachment; filename="{title}_manifest.json"'},
    )


class CharacterCreateRequest(SQLModel):
    name: str
    description: Optional[str] = None
    # A filesystem path to an upload/gallery image; validated when copied.
    plate_source: Optional[str] = None


class CharacterUpdateRequest(SQLModel):
    name: Optional[str] = None
    description: Optional[str] = None
    plate_source: Optional[str] = None


@app.get("/characters")
def list_characters_endpoint():
    """Reusable performer identities (plan 8.3)."""
    from app.services.characters import list_characters

    with Session(engine) as session:
        return {"status": "ok", "characters": list_characters(session)}


@app.post("/characters", status_code=201)
def create_character_endpoint(req: CharacterCreateRequest):
    from app.services.characters import create_character

    with Session(engine) as session:
        try:
            character = create_character(
                session, name=req.name, description=req.description,
                plate_source=req.plate_source,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"error": {
                "code": "invalid_character", "message": str(exc)}})
        return {"status": "ok", "character": character.to_dict()}


@app.patch("/characters/{character_id}")
def update_character_endpoint(character_id: str, req: CharacterUpdateRequest):
    from app.services.characters import update_character

    with Session(engine) as session:
        try:
            character = update_character(
                session, character_id, name=req.name,
                description=req.description, plate_source=req.plate_source,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"error": {
                "code": "invalid_character", "message": str(exc)}})
        if not character:
            raise HTTPException(status_code=404, detail="Character not found")
        return {"status": "ok", "character": character.to_dict()}


@app.delete("/characters/{character_id}")
def delete_character_endpoint(character_id: str):
    from app.services.characters import delete_character

    with Session(engine) as session:
        if not delete_character(session, character_id):
            raise HTTPException(status_code=404, detail="Character not found")
    return {"status": "deleted", "character_id": character_id}


@app.get("/system/memory")
def get_memory_snapshot():
    """Process + accelerator + system memory, as the app sees it (memory phase).

    `/health` reports disk, DB and queue depth but not memory, so a leak was invisible
    until the machine swapped. This is the missing half of that picture.
    """
    from app.core.memory import snapshot

    return {"status": "ok", **snapshot()}


@app.get("/system/memory/history")
def get_memory_history(limit: int = 60):
    """Memory trend and leak verdict (plan 10.8).

    A snapshot cannot tell "large" from "leaking"; a positive slope while idle can.
    """
    from app.core.memory_guard import history, report

    return {"status": "ok", "report": report(), "samples": history(limit)}


@app.post("/system/memory/release")
def release_memory_endpoint(reason: str = "manual"):
    """Drop cached accelerator memory (MLX pool, MPS allocator) on demand."""
    from app.core.memory import release

    return {"status": "ok", **release(reason)}


@app.get("/system/licences")
def get_licence_audit(request: Request):
    """Which models this build may legally ship — and which defaults block that.

    The catalogue has always recorded a licence per model and nothing read it. This
    reports the classification plus every model that is non-commercial (or
    unclassified) *and* reachable as a default (audit finding G8).
    """
    from app.core.licensing import (
        audit_catalogue,
        audit_dependencies,
        collect_catalogue,
        resolve_effective_defaults,
    )
    from app.services.model_manager import model_tree_generation

    report = audit_catalogue(collect_catalogue(), defaults=resolve_effective_defaults())
    report["dependencies"] = audit_dependencies()
    return cached_json(
        request,
        {"status": "ok", **report},
        token=state_token("licences", model_tree_generation(),
                          os.environ.get("MILIMO_NONCOMMERCIAL_OK")),
    )


@app.get("/videos/lipsync-engines")
def list_lipsync_engines():
    """Lip-sync engines with real availability and the reason each is unavailable.

    The render request has always carried `lip_sync_engine`; this is the catalogue
    the inspector renders so the choice is real and the alternatives are honest
    about why they cannot run (plan 7.27).
    """
    from app.services.video.lip_sync.registry import engine_catalogue

    engines = [e.to_dict() for e in engine_catalogue()]
    return {"status": "ok", "engines": engines}


@app.get("/videos/capability-matrix")
def get_video_capability_matrix(request: Request):
    """What this machine will actually render per engine (plan 8.10).

    The clamp lives in the generator; this exposes it *before* a long render so the
    picker can say "832×480 on this Mac" instead of letting the user discover it.
    """
    from app.services.video.capability import matrix

    report = matrix()
    return cached_json(
        request, {"status": "ok", **report},
        token=state_token("capability", report.get("device"),
                          os.environ.get("MILIMO_RIFE_CMD"),
                          os.environ.get("MILIMO_INTERP_MODE")),
    )


@app.get("/videos/presets")
def list_video_presets(request: Request):
    """Delivery presets a render can target (plan 7.15). Static, so cacheable."""
    from app.services.video.export_presets import list_presets

    return cached_json(
        request, {"status": "ok", "presets": list_presets()},
        token=state_token("video-presets", "v1"), max_age=3600,
    )


@app.post("/videos/{job_id}/export/{preset_id}", status_code=202)
async def export_video_for_preset(job_id: str, preset_id: str, req: VideoExportRequest = Body(default=VideoExportRequest())):
    """Re-deliver the current master for a destination preset (plan 7.15)."""
    from app.services.video import takes as takes_service
    from app.services.video import deliver as _deliver
    from app.services.video.deliver import size_for, transcode
    from app.services.video.export_presets import PRESETS, get_preset
    from app.services.video_service import VIDEO_DIR

    if preset_id not in PRESETS:
        raise HTTPException(status_code=404, detail={"error": {
            "code": "unknown_preset",
            "message": f"Unknown preset '{preset_id}'. Try one of: {', '.join(PRESETS)}",
        }})

    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        take = _resolve_master_for_job(session, job, req.render_id)
        if not take:
            raise HTTPException(status_code=409, detail={"error": {
                "code": "no_master",
                "message": "This track has no rendered video to export.",
            }})
        src_path = take.file_path
        job_uuid = job.id
        job_title = job.title or job_id

    preset = get_preset(preset_id)
    width = height = None
    if req.aspect_ratio:
        pixels = size_for(req.aspect_ratio, req.resolution or "1080p")
        if pixels:
            width, height = pixels

    task_id = str(uuid.uuid4())
    out_name = f"{job_uuid}_{preset_id}_{uuid.uuid4().hex[:6]}.mp4"
    out_path = os.path.join(VIDEO_DIR, out_name)

    from app.services.video.video_orchestrator import video_orchestrator as _orch

    _orch.begin_task(task_id, str(job_uuid), step=f"Exporting {preset.label}")
    cancel_event = _deliver.register_cancel(task_id)

    async def _run_bg():
        try:
            ok = await asyncio.to_thread(
                transcode, src_path, out_path, preset,
                width=width, height=height,
                mode=req.mode or "crop",
                start=req.start, duration=req.duration,
                cancel_event=cancel_event,
            )
            if not ok:
                raise RuntimeError("Export encode failed")
            from app.services.video.export_presets import probe_streams
            from app.services.video.qc import run_qc

            streams = await asyncio.to_thread(probe_streams, out_path)
            qc = await asyncio.to_thread(
                run_qc, out_path,
                expected_width=width or streams.get("width"),
                expected_height=height or streams.get("height"),
                target_lufs=preset.loudness_lufs,
            )
            with Session(engine) as session:
                take_row = takes_service.create_take(
                    session, job_id=str(job_uuid), task_id=task_id, kind="export",
                    config={"preset": preset_id, "source_render": getattr(take, "id", None),
                            "aspect_ratio": req.aspect_ratio, "mode": req.mode},
                )
                takes_service.finish_take(
                    session, take_row, status="completed",
                    video_path=f"/audio/videos/{out_name}",
                    file_path=out_path,
                    qc=qc,
                    duration_ms=int((streams.get("duration") or 0) * 1000) or None,
                    width=streams.get("width"), height=streams.get("height"),
                    fps=streams.get("fps"),
                )
                take_id = str(take_row.id)
            logger.info(f"Exported {job_title} as {preset_id}: {out_name}")
            _orch.end_task(task_id, status="completed",
                           step=f"Exported {preset.label}",
                           video_url=f"/audio/videos/{out_name}")
            del take_id
        except Exception as exc:
            logger.error(f"Export failed for {job_id}: {exc}")
            _orch.end_task(task_id, status="error", error=str(exc)[:300])
        finally:
            _deliver.release_cancel(task_id)

    bg_task = asyncio.create_task(_run_bg())
    video_service = __import__("app.services.video_service", fromlist=["video_service"]).video_service
    video_service.register_render_task(task_id, bg_task)
    return {"status": "queued", "task_id": task_id, "job_id": job_id,
            "preset": preset.to_dict(), "output": out_name}


@app.post("/videos/{job_id}/variants", status_code=202)
async def render_aspect_variants(job_id: str, req: VideoVariantsRequest = Body(default=VideoVariantsRequest())):
    """Derive other aspect ratios from one master (plan 7.17)."""
    from app.services.video import takes as takes_service
    from app.services.video.deliver import size_for, transcode
    from app.services.video.export_presets import get_preset
    from app.services.video_service import VIDEO_DIR

    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        take = _resolve_master_for_job(session, job, req.render_id)
        if not take:
            raise HTTPException(status_code=409, detail={"error": {
                "code": "no_master",
                "message": "This track has no rendered video to derive variants from.",
            }})
        src_path = take.file_path
        job_uuid = job.id

    task_id = str(uuid.uuid4())
    preset = get_preset("default")
    plan = []
    for aspect in req.aspects:
        pixels = size_for(aspect, req.resolution or "1080p")
        if not pixels:
            continue
        out_name = f"{job_uuid}_variant_{aspect.replace(':', 'x')}_{uuid.uuid4().hex[:6]}.mp4"
        plan.append({"aspect": aspect, "width": pixels[0], "height": pixels[1],
                     "out_name": out_name, "out_path": os.path.join(VIDEO_DIR, out_name)})

    if not plan:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "no_supported_aspect",
            "message": "None of the requested aspect ratios has a size for that resolution.",
        }})

    from app.services.video.video_orchestrator import video_orchestrator as _orch

    _orch.begin_task(task_id, str(job_uuid), step="Deriving aspect variants",
                     total_clips=len(plan))

    async def _run_bg():
        from app.services.video.export_presets import probe_streams
        from app.services.video.qc import run_qc

        for done, item in enumerate(plan, 1):
            _orch.update_task(task_id, step=f"Variant {item['aspect']} ({done}/{len(plan)})",
                              progress=5 + int(90 * (done - 1) / max(1, len(plan))),
                              current_clip=done)
            try:
                ok = await asyncio.to_thread(
                    transcode, src_path, item["out_path"], preset,
                    width=item["width"], height=item["height"], mode=req.mode or "crop",
                )
                if not ok:
                    logger.warning(f"Variant {item['aspect']} failed for {job_id}")
                    continue
                streams = await asyncio.to_thread(probe_streams, item["out_path"])
                qc = await asyncio.to_thread(
                    run_qc, item["out_path"],
                    expected_width=item["width"], expected_height=item["height"],
                    target_lufs=preset.loudness_lufs,
                )
                with Session(engine) as session:
                    row = takes_service.create_take(
                        session, job_id=str(job_uuid), task_id=task_id, kind="variant",
                        config={"aspect_ratio": item["aspect"], "source_render": getattr(take, "id", None)},
                    )
                    takes_service.finish_take(
                        session, row, status="completed",
                        video_path=f"/audio/videos/{item['out_name']}",
                        file_path=item["out_path"], qc=qc,
                        duration_ms=int((streams.get("duration") or 0) * 1000) or None,
                        width=streams.get("width"), height=streams.get("height"),
                        fps=streams.get("fps"),
                    )
            except Exception as exc:
                logger.error(f"Variant {item['aspect']} failed for {job_id}: {exc}")

        _orch.end_task(task_id, status="completed", step="Variants ready")

    bg_task = asyncio.create_task(_run_bg())
    video_service = __import__("app.services.video_service", fromlist=["video_service"]).video_service
    video_service.register_render_task(task_id, bg_task)
    return {"status": "queued", "task_id": task_id, "job_id": job_id,
            "variants": [{k: v for k, v in item.items() if k != "out_path"} for item in plan]}


@app.get("/videos/{job_id}/renders")
def list_video_takes(job_id: str):
    """Every render take for a track, newest first (plan 7.4)."""
    from app.services.video import takes as takes_service

    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        takes = takes_service.list_takes(session, str(job.id))
    return {"status": "ok", "job_id": job_id, "takes": takes, "count": len(takes)}


@app.post("/videos/renders/{render_id}/select")
def select_video_take(render_id: str):
    """Make this take the track's current video (and its config)."""
    from app.services.video import takes as takes_service

    with Session(engine) as session:
        take = takes_service.get_take(session, render_id)
        if not take:
            raise HTTPException(status_code=404, detail="Render take not found")
        selected = takes_service.select_take(session, str(take.job_id), render_id)
        if not selected:
            raise HTTPException(status_code=409, detail={"error": {
                "code": "take_not_selectable",
                "message": "Only a completed take can be selected.",
            }})
        return {"status": "ok", "take": selected.to_dict()}


@app.delete("/videos/renders/{render_id}")
def delete_video_take(render_id: str):
    """Delete one take and its artifacts (never the track)."""
    from app.services.video import takes as takes_service

    with Session(engine) as session:
        take = takes_service.get_take(session, render_id)
        if not take:
            raise HTTPException(status_code=404, detail="Render take not found")
        result = takes_service.delete_take(session, str(take.job_id), render_id)
    if not result.get("deleted"):
        raise HTTPException(status_code=404, detail="Render take not found")
    return {"status": "deleted", "render_id": render_id, **result}


@app.get("/videos/active-engine")
def get_active_video_engine():
    """Resolve the video engine the Music Videos page should use.

    Single source of truth = the video model marked active in Models & HW
    (model_manager -> active_models.json). Maps that model to the page's engine
    key so the page follows the user's Models & HW selection instead of a
    hardcoded default. NOTE: registered before /videos/{job_id} so the path
    param route cannot shadow it.
    """
    from app.services.video_service import video_service
    return video_service.get_active_video_engine()


@app.post("/videos/active-engine")
def set_active_video_engine(body: ActiveVideoEngineRequest):
    """Set the active video engine, persist to active_models.json, and sync with model_manager."""
    engine_or_model = body.engine or body.model_id
    if not engine_or_model:
        raise HTTPException(status_code=400, detail="engine or model_id is required")
    from app.services.video_service import video_service
    try:
        return video_service.set_active_video_engine(engine_or_model)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/videos/providers")
def get_video_providers():
    """Return available video generation and lip-sync providers (Local M3 Max, Fal.ai, Replicate)."""
    from app.services.video_service import video_service
    return video_service.get_video_providers()


@app.get("/videos/{job_id}")
def get_music_video(job_id: str):
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return {
            "job_id": job_id,
            "video_path": job.video_path,
            "has_video": bool(job.video_path)
        }


@app.post("/videos/plan/{job_id}")
async def plan_music_video(job_id: str, req: VideoPlanRequest = Body(default=VideoPlanRequest())):
    """Plan multi-scene video clips respecting model duration constraints and AI Director styling."""
    from app.services.video_service import video_service
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        model_name = req.model_name or "wan_14b"
        model_max = video_service.get_model_max_duration(model_name)
        if req.max_clip_duration is not None and float(req.max_clip_duration) > 0:
            clip_dur = max(1.0, min(float(req.max_clip_duration), model_max))
        else:
            clip_dur = model_max

    use_llm = req.use_llm if req.use_llm is not None else True
    force_refresh = req.force_refresh if req.force_refresh is not None else False

    # Plan 8.17: resolve the same character the render will use, so the approved
    # storyboard and the rendered scenes describe one performer.
    character_desc = req.character_desc
    if req.character_id:
        try:
            from app.services.characters import resolve_for_render

            with Session(engine) as _cs:
                character = resolve_for_render(_cs, req.character_id)
            character_desc = character.get("description") or character_desc
        except Exception as _char_err:
            logger.warning(f"Plan character {req.character_id} unresolved: {_char_err}")

    if req.async_mode:
        task_id = f"plan_{uuid.uuid4().hex[:10]}"
        asyncio.create_task(
            video_service.plan_music_video_async(
                job_id=job.id,
                task_id=task_id,
                max_clip_duration=clip_dur,
                model_name=model_name,
                bpm=req.bpm,
                visual_style=req.visual_style or "neon-cyberpunk",
                custom_style_prompt=req.custom_style_prompt,
                pacing_bias=req.pacing_bias or 0,
                character_desc=character_desc,
                visible_cast=req.visible_cast,
                user_scenes=req.scenes,
                use_llm=use_llm,
                force_refresh=force_refresh
            )
        )
        return {
            "status": "queued",
            "task_id": task_id,
            "job_id": job.id,
            "message": "AI Visual Director planning task enqueued"
        }

    plan_dict = await asyncio.to_thread(
        video_service.segment_song_for_video,
        job=job,
        max_clip_duration=clip_dur,
        model_name=model_name,
        bpm=req.bpm,
        visual_style=req.visual_style or "neon-cyberpunk",
        custom_style_prompt=req.custom_style_prompt,
        pacing_bias=req.pacing_bias or 0,
        character_desc=req.character_desc,
        visible_cast=req.visible_cast,
        user_scenes=req.scenes,
        use_llm=use_llm,
        force_refresh=force_refresh,
        return_plan=True
    )

    clips = plan_dict.get("clips", [])
    treatment = plan_dict.get("treatment")

    with Session(engine) as session:
        j = session.get(Job, job.id)
        if j:
            existing_cfg = {}
            if j.video_config_json:
                try:
                    existing_cfg = json.loads(j.video_config_json)
                except Exception:
                    pass
            if treatment:
                existing_cfg["director_treatment"] = treatment
            existing_cfg["scenes"] = clips
            existing_cfg["visual_style"] = req.visual_style or "neon-cyberpunk"
            existing_cfg["model_name"] = model_name
            j.video_config_json = json.dumps(existing_cfg, default=str)
            session.add(j)
            session.commit()

    return {
        "status": "ok",
        **plan_dict
    }


@app.delete("/videos/timeline/{job_id}")
def clear_video_timeline(job_id: str):
    """Purge planned scenes, director treatment, and cached keyframes for a song timeline."""
    from app.services.video_service import video_service
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        res = video_service.clear_job_timeline(job)
        session.add(job)
        session.commit()
        return res


@app.post("/videos/director-treatment/{job_id}")
async def generate_director_treatment_endpoint(
    job_id: str,
    req: DirectorTreatmentRequest = Body(default=DirectorTreatmentRequest())
):
    """Conceive a full narrative and visual treatment with scene-by-scene cinematography using the AI Visual Director."""
    from app.services.video_service import video_service
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

    treatment = await asyncio.to_thread(
        video_service.generate_director_treatment,
        job=job,
        model_name=req.model_name or "wan_14b",
        max_clip_duration=req.max_clip_duration,
        visual_style=req.visual_style or "neon-cyberpunk",
        custom_style_prompt=req.custom_style_prompt,
        pacing_bias=req.pacing_bias or 0,
        visible_cast=req.visible_cast,
        character_desc=req.character_desc
    )

    with Session(engine) as session:
        j = session.get(Job, job.id)
        if j:
            existing_cfg = {}
            if j.video_config_json:
                try:
                    existing_cfg = json.loads(j.video_config_json)
                except Exception:
                    pass
            existing_cfg.update({
                "director_treatment": treatment,
                "visual_style": req.visual_style,
                "model_name": req.model_name
            })
            j.video_config_json = json.dumps(existing_cfg, default=str)
            session.add(j)
            session.commit()

    return {
        "status": "ok",
        "job_id": job_id,
        "treatment": treatment
    }


@app.get("/videos/director-treatment/{job_id}")
def get_director_treatment_endpoint(job_id: str):
    """Retrieve existing saved AI Director Treatment for a job."""
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.video_config_json:
            try:
                cfg = json.loads(job.video_config_json)
                treatment = cfg.get("director_treatment")
                if treatment:
                    return {"status": "ok", "job_id": job_id, "treatment": treatment}
            except Exception:
                pass
        return {"status": "none", "job_id": job_id, "treatment": None}


@app.post("/videos/director-treatment/{job_id}/re-imagine-scene/{clip_index}")
async def reimagine_scene_endpoint(
    job_id: str,
    clip_index: int,
    req: ReimagineSceneRequest = Body(default=ReimagineSceneRequest())
):
    """Re-imagine a single scene with alternate cinematography or user creative direction."""
    from app.services.video_service import video_service
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        scene_res = video_service.reimagine_scene(
            job=job,
            clip_index=clip_index,
            current_scene=req.current_scene or {},
            user_instruction=req.user_instruction,
            visual_style=req.visual_style or "neon-cyberpunk",
            character_desc=req.character_desc
        )
        return {
            "status": "ok",
            "job_id": job_id,
            "clip_index": clip_index,
            "scene": scene_res
        }


def _create_render_take(job_id: str, task_id: str, kind: str, config: Dict[str, Any]) -> Optional[str]:
    """Insert a take row for this render (plan 7.4). Returns its id or None."""
    try:
        from app.services.video import takes as takes_service

        with Session(engine) as session:
            take = takes_service.create_take(
                session, job_id=job_id, task_id=task_id, kind=kind, config=config
            )
            return str(take.id)
    except Exception as exc:
        logger.warning(f"Could not open a render take for {job_id}: {exc}")
        return None


def _fail_render_take(render_id: Optional[str], error: Exception) -> None:
    if not render_id:
        return
    try:
        from app.services.video import takes as takes_service

        with Session(engine) as session:
            take = takes_service.get_take(session, render_id)
            if take:
                takes_service.finish_take(session, take, status="failed", error=str(error)[:500])
    except Exception as exc:
        logger.debug(f"Could not mark take {render_id} failed: {exc}")


def _estimate_render_cost(config: Dict[str, Any], job: Any) -> Dict[str, Any]:
    """Cost estimate for a cloud render; local renders cost nothing."""
    from app.services.video.pricing import estimate_cloud_cost

    provider = str(config.get("provider") or "local")
    if provider not in ("cloud_fal", "cloud_minimax"):
        return {"service": "local", "usd": 0.0, "currency": "USD",
                "seconds": 0.0, "note": "Local render — no per-second charge."}

    scenes = config.get("scenes") or config.get("clips") or []
    clip_seconds = float(config.get("max_clip_duration") or 5.0)
    service = "minimax" if provider == "cloud_minimax" else "fal"
    if scenes:
        seconds = 0.0
        for sc in scenes:
            try:
                seconds += float(sc.get("duration") or clip_seconds)
            except (TypeError, ValueError):
                seconds += clip_seconds
        est = estimate_cloud_cost(service, 1.0, seconds, config.get("model_name"))
    else:
        duration = float(getattr(job, "duration_ms", 0) or 0) / 1000.0 or 180.0
        clip_count = max(1.0, duration / max(1.0, clip_seconds))
        est = estimate_cloud_cost(service, clip_count, clip_seconds, config.get("model_name"))
    return est


@app.post("/videos/render-advanced/{job_id}", status_code=202)
async def render_advanced_music_video_endpoint(job_id: str, req: VideoRenderRequest = Body(default=VideoRenderRequest())):
    """Start production multi-clip video pipeline with lip-sync, karaoke lyric burning, and scene stitching."""
    from app.services.video_service import video_service
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if not job.audio_path:
            raise HTTPException(status_code=400, detail="Job has no completed audio to render.")

        active = video_service.active_render_for_job(str(job.id))
        if active:
            raise HTTPException(status_code=409, detail={"error": {
                "code": "render_in_progress",
                "message": f"'{job.title or job_id}' is already rendering (task {active}). "
                           f"Cancel it or wait for it to finish.",
            }})

        task_id = str(uuid.uuid4())
        config = req.model_dump() if hasattr(req, "model_dump") else req.dict()
        # Plan 7.7: a cloud render costs real money per generated second. Above the
        # threshold the caller must confirm explicitly instead of discovering the bill.
        estimate = _estimate_render_cost(config, job)
        config["cost_estimate"] = estimate
        from app.services.video.pricing import CONFIRMATION_THRESHOLD_USD, requires_confirmation

        if requires_confirmation(estimate, CONFIRMATION_THRESHOLD_USD) and not config.get("confirm_cost"):
            raise HTTPException(status_code=409, detail={"error": {
                "code": "cost_confirmation_required",
                "message": (
                    f"This cloud render is estimated at ${estimate.get('usd'):.2f} "
                    f"({estimate.get('seconds')}s of generated video). "
                    f"Re-send with confirm_cost=true to proceed."
                ),
                "estimate": estimate,
                "threshold_usd": CONFIRMATION_THRESHOLD_USD,
            }})
        # Plan 7.4: every render is a take, so a re-render never destroys the last one.
        render_id = _create_render_take(str(job.id), task_id, "advanced", config)
        if render_id:
            config["render_id"] = render_id

        async def _run_bg():
            try:
                url = await video_service.render_advanced_music_video(job, task_id, config)
                with Session(engine) as s:
                    j = s.get(Job, job.id)
                    if j:
                        j.video_path = url
                        j.video_config_json = json.dumps(config, default=str)
                        s.add(j)
                        s.commit()
            except asyncio.CancelledError:
                logger.info(f"Background video render task {task_id} successfully cancelled.")
            except Exception as e:
                logger.error(f"Background advanced video render failed for {job_id}: {e}")
                _fail_render_take(render_id, e)
            finally:
                video_service.unregister_render_task(task_id)
                video_service.release_job_render(str(job_id), task_id)

        video_service.claim_job_render(str(job.id), task_id)
        bg_task = asyncio.create_task(_run_bg())
        video_service.register_render_task(task_id, bg_task)
        return {
            "status": "queued",
            "task_id": task_id,
            "job_id": job_id,
            "cost_estimate": config["cost_estimate"],
            "message": "Production music video rendering started in background."
        }


@app.post("/videos/render-lyric/{job_id}")
async def render_lyric_video_endpoint(job_id: str, req: LyricVideoRequest = Body(default=LyricVideoRequest())):
    """Start fast-path local lyric music video rendering (< 45s) with word-level karaoke sync and hardware acceleration."""
    from app.services.video_service import video_service
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if not job.audio_path:
            raise HTTPException(status_code=400, detail="Job has no completed audio to render.")

        active = video_service.active_render_for_job(str(job.id))
        if active:
            raise HTTPException(status_code=409, detail={"error": {
                "code": "render_in_progress",
                "message": f"'{job.title or job_id}' is already rendering (task {active}). "
                           f"Cancel it or wait for it to finish.",
            }})

        task_id = str(uuid.uuid4())
        config = req.model_dump() if hasattr(req, "model_dump") else req.dict()
        config["mode"] = "lyric_studio"
        if not config.get("cover_image_path") and getattr(job, "cover_image_path", None):
            config["cover_image_path"] = job.cover_image_path
        render_id = _create_render_take(str(job.id), task_id, "lyric", config)
        if render_id:
            config["render_id"] = render_id

        async def _run_bg():
            try:
                with Session(engine) as s:
                    fresh_job = get_job_by_id(s, job_id) or job
                if not config.get("cover_image_path") and getattr(fresh_job, "cover_image_path", None):
                    config["cover_image_path"] = fresh_job.cover_image_path

                url = await video_service.render_lyric_music_video(fresh_job, task_id, config)
                if url:
                    with Session(engine) as s:
                        j = s.get(Job, job.id)
                        if j:
                            j.video_path = url
                            j.video_config_json = json.dumps(config, default=str)
                            s.add(j)
                            s.commit()
            except asyncio.CancelledError:
                logger.info(f"Background lyric video render task {task_id} successfully cancelled.")
            except Exception as e:
                logger.error(f"Background lyric video render failed for {job_id}: {e}")
                _fail_render_take(render_id, e)
            finally:
                video_service.unregister_render_task(task_id)
                video_service.release_job_render(str(job_id), task_id)

        video_service.claim_job_render(str(job.id), task_id)
        bg_task = asyncio.create_task(_run_bg())
        video_service.register_render_task(task_id, bg_task)
        return {
            "status": "queued",
            "task_id": task_id,
            "job_id": job_id,
            "message": "Fast-path lyric video rendering started in background."
        }


@app.get("/videos/tasks/{task_id}")
def get_video_task_status(task_id: str):
    """Check status and progress of an active background music video render task."""
    from app.services.video_service import video_service
    task = video_service.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Video task not found.")
    return task


@app.get("/videos/keyframes/{job_id}")
def get_video_keyframes_endpoint(job_id: str):
    """Retrieve existing pre-rendered scene keyframe stills for a job."""
    from app.services.video_service import video_service
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        kf_map = video_service.get_job_keyframes(str(job.id))
        return {
            "status": "ok",
            "job_id": str(job.id),
            "keyframes": kf_map
        }


@app.post("/videos/tasks/{task_id}/cancel")
def cancel_video_task_endpoint(task_id: str):
    """Cancel an active background music video rendering task."""
    from app.services.video import deliver as _deliver

    from app.services.video_service import video_service
    ok = video_service.cancel_video_task(task_id)
    # Exports run in a worker thread; their own event is the only thing that stops
    # the FFmpeg child (plan 8.18).
    ok = _deliver.cancel_task(task_id) or ok
    return {"status": "cancelled", "task_id": task_id, "ok": ok}


@app.post("/videos/keyframes/{job_id}/cancel")
def cancel_keyframe_generation_endpoint(job_id: str):
    """Cancel active keyframe still generation for a track."""
    from app.services.video_service import video_service
    ok = video_service.cancel_keyframe_generation(job_id)
    return {"status": "cancelled", "job_id": job_id, "ok": ok}


@app.post("/videos/keyframes/{job_id}")
async def generate_video_keyframes(job_id: str, req: KeyframesRequest = Body(default=KeyframesRequest()), response: Response = None):
    """Generate visual keyframe stills for each scene asynchronously with live progress tracking."""
    from app.services.video_service import video_service
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        res = req.resolution or "720p"
        ar = req.aspect_ratio or "16:9"
        if ar == "9:16":
            w, h = (1080, 1920) if res == "1080p" else (720, 1280)
        elif ar == "1:1":
            w, h = (1080, 1080) if res == "1080p" else (720, 720)
        elif ar == "21:9":
            w, h = (2560, 1080) if res == "1080p" else (1680, 720)
        else:
            w, h = (1920, 1080) if res == "1080p" else (1280, 720)

        task_id = f"kf_{uuid.uuid4().hex[:12]}"

        if req.background:
            if response is not None:
                response.status_code = 202  # accepted, not finished

            async def _run_kf_bg():
                try:
                    await video_service.generate_scene_keyframes(
                        job=job,
                        visual_style=req.visual_style or "neon-cyberpunk",
                        width=w, height=h,
                        custom_style_prompt=req.custom_style_prompt,
                        force_regenerate=req.force_regenerate,
                        user_scenes=req.scenes,
                        task_id=task_id
                    )
                except asyncio.CancelledError:
                    logger.info(f"Background keyframe generation task {task_id} successfully cancelled.")
                except Exception as e:
                    logger.error(f"Background keyframe generation failed for {job_id}: {e}")
                    # VideoService has no `update_task`; the durable queue owns
                    # task state. The old call raised AttributeError inside the
                    # error handler, so the row never reached a terminal state.
                    from app.core.task_queue import DurableTaskQueue
                    DurableTaskQueue.get_instance().fail_task(task_id, str(e))
                finally:
                    video_service.unregister_render_task(task_id)

            bg_task = asyncio.create_task(_run_kf_bg())
            video_service.register_render_task(task_id, bg_task)
            return {
                "status": "queued",
                "task_id": task_id,
                "job_id": job_id,
                "visual_style": req.visual_style,
                "aspect_ratio": ar,
                "message": "Keyframe still generation started in background."
            }
        else:
            keyframes = await video_service.generate_scene_keyframes(
                job=job,
                visual_style=req.visual_style or "neon-cyberpunk",
                width=w, height=h,
                custom_style_prompt=req.custom_style_prompt,
                force_regenerate=req.force_regenerate,
                user_scenes=req.scenes,
                task_id=task_id
            )
            return {
                "status": "ok",
                "job_id": job_id,
                "keyframes": keyframes
            }


@app.post("/videos/retake-clip/{job_id}/{clip_index}")
async def retake_video_clip_endpoint(job_id: str, clip_index: int, payload: Optional[RetakeClipRequest] = None):
    """Generate a visual retake for a specific planned scene clip with a fresh keyframe."""
    from app.services.video_service import KEYFRAMES_DIR
    from app.services.image_service import image_service
    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        prompt = payload.prompt if payload else None
        visual_style = (payload.visual_style if payload else None) or "neon-cyberpunk"
        res = (payload.resolution if payload else None) or "720p"
        ar = (payload.aspect_ratio if payload else None) or "16:9"
        if ar == "9:16":
            w, h = (1080, 1920) if res == "1080p" else (720, 1280)
        elif ar == "1:1":
            w, h = (1080, 1080) if res == "1080p" else (720, 720)
        elif ar == "21:9":
            w, h = (2560, 1080) if res == "1080p" else (1680, 720)
        else:
            w, h = (1920, 1080) if res == "1080p" else (1280, 720)

        kf_filename = f"keyframe_{job.id}_{clip_index:03d}.png"
        kf_path = os.path.join(KEYFRAMES_DIR, kf_filename)
        os.makedirs(KEYFRAMES_DIR, exist_ok=True)

        # Camera and lighting used to be accepted by the modal and dropped here.
        camera = (payload.camera if payload else None) or ""
        lighting = (payload.lighting if payload else None) or ""
        prompt_parts = [p for p in ((prompt or "").strip(), camera.strip(), lighting.strip()) if p]
        composed_prompt = ", ".join(prompt_parts) if prompt_parts else ""

        degraded = False
        degrade_reason = None

        if composed_prompt:
            rendered_ok = False
            try:
                gen = image_service.generate_scene_background(
                    prompt=composed_prompt,
                    style=visual_style,
                    width=w,
                    height=h
                )
                if gen.get("ok") and gen.get("dest_path") and os.path.isfile(gen["dest_path"]):
                    shutil.copy(gen["dest_path"], kf_path)
                    # Record what this frame was diffused from, and mark it user-approved:
                    # a retake is the shot the user picked, so the scene pre-build must
                    # never re-diffuse over it — even if the storyboard prompt differs.
                    image_service.stamp_scene_plate(kf_path, composed_prompt, visual_style, approved=True)
                    rendered_ok = True
            except Exception as e:
                logger.warning(f"Could not generate retake keyframe: {e}")

            if not rendered_ok:
                # A raster placeholder is NOT a retake. Say so on the response and
                # never stamp it as approved diffusion output.
                degraded = True
                degrade_reason = (
                    "Diffusion was unavailable; this is a procedural placeholder still, "
                    "not a generated keyframe."
                )
                try:
                    image_service._generate_raster_cover(
                        prompt=f"{composed_prompt} (Retake #{clip_index})",
                        style=visual_style,
                        width=w,
                        height=h,
                        dest_path=kf_path
                    )
                except Exception as ex:
                    logger.error(f"Fallback retake keyframe still generation also failed: {ex}")

        kf_url = f"/audio/videos/keyframes/{kf_filename}" if os.path.isfile(kf_path) else None

        return {
            "status": "ok" if not degraded else "degraded",
            "job_id": job_id,
            "clip_index": clip_index,
            "keyframe_url": kf_url,
            "prompt": composed_prompt,
            "camera": camera,
            "lighting": lighting,
            "degraded": degraded,
            "reason": degrade_reason,
        }


# ==========================================
# Playlists API
# ==========================================

@app.get("/playlists")
def list_playlists():
    with Session(engine) as session:
        playlists = session.exec(select(Playlist).order_by(Playlist.updated_at.desc())).all()
        result = []
        for pl in playlists:
            tracks = session.exec(
                select(PlaylistTrack)
                .where(PlaylistTrack.playlist_id == pl.id)
                .order_by(PlaylistTrack.position.asc(), PlaylistTrack.added_at.asc())
            ).all()
            pl_dict = pl.model_dump()
            pl_dict["track_count"] = len(tracks)
            pl_dict["song_ids"] = [t.job_id for t in tracks]
            result.append(pl_dict)
        return result


@app.post("/playlists")
def create_playlist(data: PlaylistCreate):
    with Session(engine) as session:
        playlist = Playlist(
            name=data.name,
            description=data.description or "",
            cover_color=data.cover_color or "from-teal-500 to-cyan-500"
        )
        session.add(playlist)
        session.commit()
        session.refresh(playlist)

        song_ids = []
        if data.song_ids:
            for idx, j_id in enumerate(data.song_ids):
                track = PlaylistTrack(
                    playlist_id=playlist.id,
                    job_id=str(j_id),
                    position=idx
                )
                session.add(track)
                song_ids.append(str(j_id))
            playlist.updated_at = datetime.now(timezone.utc)
            session.add(playlist)
            session.commit()
            session.refresh(playlist)

        pl_dict = playlist.model_dump()
        pl_dict["track_count"] = len(song_ids)
        pl_dict["song_ids"] = song_ids
        return pl_dict


@app.get("/playlists/{playlist_id}")
def get_playlist(playlist_id: str):
    with Session(engine) as session:
        playlist = session.get(Playlist, playlist_id)
        if not playlist:
            raise HTTPException(status_code=404, detail="Playlist not found")
        tracks = session.exec(
            select(PlaylistTrack)
            .where(PlaylistTrack.playlist_id == playlist.id)
            .order_by(PlaylistTrack.position.asc(), PlaylistTrack.added_at.asc())
        ).all()
        job_ids = [t.job_id for t in tracks]
        jobs_map = {}
        if job_ids:
            for j_id in job_ids:
                try:
                    job = session.get(Job, UUID(j_id))
                    if job:
                        jobs_map[j_id] = job.model_dump()
                except Exception:
                    pass

        pl_dict = playlist.model_dump()
        pl_dict["track_count"] = len(tracks)
        pl_dict["song_ids"] = job_ids
        pl_dict["tracks"] = [jobs_map[jid] for jid in job_ids if jid in jobs_map]
        return pl_dict


@app.put("/playlists/{playlist_id}")
def update_playlist(playlist_id: str, data: PlaylistUpdate):
    with Session(engine) as session:
        playlist = session.get(Playlist, playlist_id)
        if not playlist:
            raise HTTPException(status_code=404, detail="Playlist not found")
        if data.name is not None:
            playlist.name = data.name
        if data.description is not None:
            playlist.description = data.description
        if data.cover_color is not None:
            playlist.cover_color = data.cover_color
        playlist.updated_at = datetime.now(timezone.utc)
        session.add(playlist)
        session.commit()
        session.refresh(playlist)

        tracks = session.exec(
            select(PlaylistTrack).where(PlaylistTrack.playlist_id == playlist.id)
        ).all()
        pl_dict = playlist.model_dump()
        pl_dict["track_count"] = len(tracks)
        pl_dict["song_ids"] = [t.job_id for t in tracks]
        return pl_dict


@app.delete("/playlists/{playlist_id}")
def delete_playlist(playlist_id: str):
    with Session(engine) as session:
        playlist = session.get(Playlist, playlist_id)
        if not playlist:
            raise HTTPException(status_code=404, detail="Playlist not found")
        tracks = session.exec(select(PlaylistTrack).where(PlaylistTrack.playlist_id == playlist.id)).all()
        for t in tracks:
            session.delete(t)
        session.delete(playlist)
        session.commit()
        return {"status": "deleted", "id": playlist_id}


@app.post("/playlists/{playlist_id}/tracks")
def add_track_to_playlist(playlist_id: str, body: PlaylistTrackRequest):
    # FK comparisons are string equality: store the canonical 32-hex form.
    job_id_str = canonical_or_raw(body.job_id) or ""

    with Session(engine) as session:
        playlist = session.get(Playlist, playlist_id)
        if not playlist:
            raise HTTPException(status_code=404, detail="Playlist not found")
        # The FK would reject this anyway; answer with a useful message instead of
        # a 500, and never store a dangling membership.
        if not get_job_by_id(session, job_id_str):
            raise HTTPException(status_code=404, detail={"error": {
                "code": "track_not_found",
                "message": f"No track with id {job_id_str}."}})
        
        existing = session.exec(
            select(PlaylistTrack)
            .where(PlaylistTrack.playlist_id == playlist_id, PlaylistTrack.job_id == job_id_str)
        ).first()
        if not existing:
            current_count = len(session.exec(select(PlaylistTrack).where(PlaylistTrack.playlist_id == playlist_id)).all())
            track = PlaylistTrack(
                playlist_id=playlist_id,
                job_id=job_id_str,
                position=current_count
            )
            session.add(track)
            playlist.updated_at = datetime.now(timezone.utc)
            session.add(playlist)
            session.commit()
        return {"status": "added", "playlist_id": playlist_id, "job_id": job_id_str}


@app.delete("/playlists/{playlist_id}/tracks/{job_id}")
def remove_track_from_playlist(playlist_id: str, job_id: str):
    # Membership rows store the canonical form, so a hyphenated URL must normalise.
    job_id_str = canonical_or_raw(job_id) or str(job_id)
    with Session(engine) as session:
        playlist = session.get(Playlist, playlist_id)
        if not playlist:
            raise HTTPException(status_code=404, detail="Playlist not found")
        tracks = session.exec(
            select(PlaylistTrack)
            .where(PlaylistTrack.playlist_id == playlist_id, PlaylistTrack.job_id == job_id_str)
        ).all()
        for t in tracks:
            session.delete(t)
        playlist.updated_at = datetime.now(timezone.utc)
        session.add(playlist)
        session.commit()
        return {"status": "removed", "playlist_id": playlist_id, "job_id": job_id_str}


# ==========================================
# Studio User Profile API
# ==========================================

@app.get("/profile/studio")
def get_studio_profile():
    with Session(engine) as session:
        profile = session.get(StudioUserProfile, "default")
        if not profile:
            profile = StudioUserProfile(
                id="default",
                artist_name="Mainza Kangombe",
                bio="Founder & Audio Architect. Exploring generative AI soundscapes, neural synthesis, and offline DAW workflows."
            )
            session.add(profile)
            session.commit()
            session.refresh(profile)
        p_dict = profile.model_dump()
        try:
            p_dict["social_links"] = json.loads(profile.social_links_json or "{}")
        except Exception:
            p_dict["social_links"] = {}
        try:
            p_dict["preferences"] = json.loads(profile.preferences_json or "{}")
        except Exception:
            p_dict["preferences"] = {}
        return p_dict


@app.put("/profile/studio")
def update_studio_profile(data: StudioUserProfileUpdate):
    with Session(engine) as session:
        profile = session.get(StudioUserProfile, "default")
        if not profile:
            profile = StudioUserProfile(id="default")
            session.add(profile)

        if data.artist_name is not None:
            profile.artist_name = data.artist_name
        if data.bio is not None:
            profile.bio = data.bio
        if data.email is not None:
            profile.email = data.email
        if data.avatar_url is not None:
            profile.avatar_url = data.avatar_url
        if data.social_links is not None:
            profile.social_links_json = json.dumps(data.social_links)
        if data.preferences is not None:
            profile.preferences_json = json.dumps(data.preferences)
        profile.updated_at = datetime.now(timezone.utc)
        session.add(profile)
        session.commit()
        session.refresh(profile)

        p_dict = profile.model_dump()
        try:
            p_dict["social_links"] = json.loads(profile.social_links_json or "{}")
        except Exception:
            p_dict["social_links"] = {}
        try:
            p_dict["preferences"] = json.loads(profile.preferences_json or "{}")
        except Exception:
            p_dict["preferences"] = {}
        return p_dict


@app.get("/events")
async def events(
    request: Request,
    job_id: Optional[str] = Query(default=None, description="Only deliver events for this job"),
):
    """Server-Sent Events with replay.

    Every event carries a monotonic `id:`; a reconnect sends `Last-Event-ID` and the
    server replays whatever the client missed from a bounded ring. `job_id` filters
    the stream so five idle tabs no longer receive five copies of every other job's
    prompt and lyrics.
    """
    last_event_id = 0
    raw_last = request.headers.get("last-event-id") or request.query_params.get("last_event_id")
    if raw_last:
        try:
            last_event_id = int(raw_last)
        except (TypeError, ValueError):
            last_event_id = 0

    def _matches(payload: str) -> bool:
        if not job_id:
            return True
        # Cheap containment check: the payload embeds its job_id as JSON.
        return f'"{job_id}"' in payload

    async def event_generator():
        q = event_manager.subscribe()
        try:
            yield ": ping\n\n"
            # Replay the gap first (bounded by the ring), then live events.
            if last_event_id:
                for seq, evt_name, payload_json in event_manager.replay_since(last_event_id):
                    if evt_name == "shutdown":
                        continue
                    if not _matches(payload_json):
                        continue
                    yield event_manager.format_event(seq, evt_name, payload_json)
            while True:
                try:
                    data = await asyncio.wait_for(q.get(), timeout=15.0)
                    if "event: shutdown" in data:
                        break
                    if job_id and "event: job_" in data and not _matches(data):
                        continue
                    yield data
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        except asyncio.CancelledError:
            pass
        except Exception:
            pass
        finally:
            event_manager.unsubscribe(q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


# --- Non-Destructive Multitrack Timeline & Gallery Media Bridge Endpoints ---

@app.get("/api/v1/thumbnail/{filename}")
def get_video_thumbnail(filename: str):
    """Serve cached first-frame JPEG poster for fast gallery loading."""
    from app.services.gallery.media_bridge import MediaBridge
    from app.core.paths import resolve_video_file
    try:
        clean_name = safe_media_name(filename, allow_exts=VIDEO_EXTS)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    # Search common video locations
    found = resolve_video_file(clean_name)
    if not found:
        candidates = [
            Path("generated_audio") / "videos" / clean_name,
            Path("generated_audio") / clean_name,
            Path("data/videos") / clean_name,
            Path("assets") / clean_name,
        ]
        for c in candidates:
            if c.exists():
                found = str(c)
                break
    if not found:
        raise HTTPException(status_code=404, detail="Video file not found")

    poster = MediaBridge.get_first_frame_poster(found)
    if not poster or not os.path.exists(poster):
        raise HTTPException(status_code=404, detail="Thumbnail could not be generated")

    return FileResponse(
        poster,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"}
    )


@app.post("/api/gallery/route")
def route_gallery_media(payload: GalleryRouteRequest):
    """1-Click Gallery-to-Input media routing to Studio / Director slots."""
    from app.services.gallery.media_bridge import MediaBridge

    media_path = payload.media_path
    target_slot = payload.target_slot
    if not media_path or not target_slot:
        raise HTTPException(status_code=400, detail="media_path and target_slot are required")

    # Resolve strictly inside the media roots. The previous implementation also
    # searched Path(".") and Path(".."), i.e. the repo parent — a read-and-route
    # primitive for any file on the host.
    resolved_str = _guard_media(media_path, allow_exts=ALL_MEDIA_EXTS, field="media_path")
    resolved = Path(resolved_str)

    try:
        routed = MediaBridge.route_to_input(
            media_path=str(resolved),
            target_slot=target_slot,
            target_job_or_session_id=payload.target_job_or_session_id,
            extra_params=payload.extra_params,
        )
        return {"status": "ok", "routed": routed.to_dict()}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/editor/projects")
def save_editor_project(payload: EditorProjectRequest):
    """Create or update a non-destructive multi-track editor project."""
    from app.services.timeline.editor_projects import EditorProject
    from app.core.win_safe_files import atomic_write_json
    try:
        # `extra=allow` keeps the opaque project document intact.
        document = payload.model_dump()
        project = EditorProject.from_dict(document)
        # Containment: the id becomes a filename.
        if any(sep in project.project_id for sep in ("/", "\\", "..")):
            raise HTTPException(status_code=422, detail={"error": {
                "code": "invalid_project_id", "message": "project_id must be a plain identifier."}})
        out_dir = Path("data/editor_projects")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{project.project_id}.json"
        atomic_write_json(out_file, project.to_dict(), make_backup=True)
        return {"status": "ok", "project": project.to_dict()}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed saving project: {e}")


@app.get("/api/editor/projects/{project_id}")
def get_editor_project(project_id: str):
    """Load an existing editor project by ID."""
    from app.services.timeline.editor_projects import EditorProject
    from app.core.win_safe_files import safe_load_json
    proj_file = Path("data/editor_projects") / f"{project_id}.json"
    if not proj_file.exists():
        raise HTTPException(status_code=404, detail="Editor project not found")
    data = safe_load_json(proj_file)
    if not data:
        raise HTTPException(status_code=500, detail="Corrupted project file")
    return {"status": "ok", "project": data}


@app.post("/api/editor/projects/{project_id}/clip/{clip_id}/retake")
def apply_clip_retake(project_id: str, clip_id: str, payload: EditorRetakeRequest):
    """Apply an AI take replacement to a timeline clip without altering cuts or audio sync."""
    from app.services.timeline.editor_projects import EditorProject, EditorProjectManager
    from app.core.win_safe_files import atomic_write_json, safe_load_json
    proj_file = Path("data/editor_projects") / f"{project_id}.json"
    if not proj_file.exists():
        raise HTTPException(status_code=404, detail="Editor project not found")
    data = safe_load_json(proj_file)
    project = EditorProject.from_dict(data)

    new_asset_path = payload.asset_path
    if not new_asset_path:
        raise HTTPException(status_code=400, detail="new_asset_path is required")

    success = EditorProjectManager.apply_retake_to_clip(project, clip_id, new_asset_path)
    if not success:
        raise HTTPException(status_code=404, detail="Clip not found in project tracks")

    atomic_write_json(proj_file, project.to_dict(), make_backup=True)
    return {"status": "ok", "project": project.to_dict()}


@app.post("/api/editor/projects/{project_id}/compile")
def compile_editor_render(project_id: str):
    """Render a non-destructive timeline project to a real MP4 (202 + poll).

    This endpoint used to return the FFmpeg command string it would have run and an
    `output_path` that was never written, so "Export" produced JSON and claimed
    success. Rendering now happens in a worker thread with FFmpeg progress
    reporting; poll `GET /api/editor/renders/{task_id}`.
    """
    from app.services.timeline.render import timeline_renderer, _project_file
    from app.services.timeline.editor_projects import EditorProject
    from app.core.win_safe_files import safe_load_json

    project_file = _project_file(project_id)
    if project_file is None:
        raise HTTPException(status_code=404, detail={"error": {
            "code": "project_not_found", "message": "Editor project not found."}})

    try:
        project = EditorProject.from_dict(safe_load_json(project_file))
    except Exception as exc:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "invalid_project", "message": f"Could not read project: {exc}"}})

    task = timeline_renderer.start_render(project)
    return JSONResponse(
        status_code=202,
        content={
            "status": "queued",
            "task_id": task.task_id,
            "project_id": project_id,
            "poll": f"/api/editor/renders/{task.task_id}",
        },
    )


@app.post("/api/editor/projects/{project_id}/bounce")
def bounce_editor_project(project_id: str, format: str = "wav"):
    """Audio-only mixdown of the timeline (plan 7.25).

    The DAW could store mix levels, automation and clip edits, but the only render
    target was `.mp4` — so a musician could not get a mix out of it. Supports
    wav (24-bit PCM), flac and mp3.
    """
    from app.core.win_safe_files import safe_load_json
    from app.services.timeline.editor_projects import EditorProject
    from app.services.timeline.render import _project_file, timeline_renderer

    fmt = (format or "wav").lower()
    if fmt not in ("wav", "flac", "mp3"):
        raise HTTPException(status_code=400, detail={"error": {
            "code": "unsupported_format",
            "message": "format must be one of: wav, flac, mp3."}})

    project_file = _project_file(project_id)
    if project_file is None or not project_file.exists():
        raise HTTPException(status_code=404, detail={"error": {
            "code": "project_not_found", "message": "Editor project not found."}})
    try:
        project = EditorProject.from_dict(safe_load_json(project_file))
    except Exception as exc:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "invalid_project", "message": f"Could not read project: {exc}"}})

    task = timeline_renderer.start_bounce(project, audio_format=fmt)
    return JSONResponse(
        status_code=202,
        content={"status": "queued", "task_id": task.task_id, "project_id": project_id,
                 "format": fmt, "poll": f"/api/editor/renders/{task.task_id}"},
    )


@app.get("/videos/{job_id}/report")
def get_video_report(job_id: str):
    """Cut list + delivery + QC for the selected take (plan 7.25).

    A video without a report cannot be audited or re-cut elsewhere: this is the
    per-scene table (prompt, timing, provider, seed) plus the QC verdict and the
    caption sidecars. Written next to the master as `<stem>_report.json` too.
    """
    from app.services.video import takes as takes_service

    with Session(engine) as session:
        job = get_job_by_id(session, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        take_rows = takes_service.list_takes(session, str(job.id))
        selected = next((t for t in take_rows if t.get("is_selected")), None) or (take_rows[0] if take_rows else None)

    scenes: List[Dict[str, Any]] = []
    if selected:
        plan = takes_service.load_clip_plan(selected["id"]) or {}
        scenes = plan.get("scenes") or []

    cut_list = [
        {
            "clip_index": s.get("clip_index"),
            "start_time": s.get("start_time"),
            "end_time": s.get("end_time"),
            "duration": s.get("duration"),
            "scene_type": s.get("scene_type"),
            "is_vocal": s.get("is_vocal"),
            "section": s.get("section_label"),
            "prompt": s.get("prompt"),
            "camera": s.get("camera"),
            "lighting": s.get("lighting"),
        }
        for s in scenes
    ]

    report = {
        "job_id": job_id,
        "title": job.title,
        "video_path": job.video_path,
        "selected_take": selected,
        "cut_list": cut_list,
        "scene_count": len(cut_list),
        "qc": (selected or {}).get("qc"),
        "config": (selected or {}).get("config"),
        "captions": {
            suffix: True for suffix in ("srt", "vtt", "ass")
            if job.video_path and os.path.isfile(
                os.path.splitext(
                    os.path.join(
                        str(get_generated_audio_dir() / "videos"),
                        os.path.basename(job.video_path.split("?")[0]),
                    )
                )[0] + f".{suffix}"
            )
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    # Persist beside the master so the pack/archive carries it too.
    try:
        if selected and selected.get("file_path"):
            sidecar = os.path.splitext(selected["file_path"])[0] + "_report.json"
            with open(sidecar, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, default=str)
    except OSError as exc:
        logger.debug(f"Could not write video report sidecar: {exc}")

    return report


@app.get("/api/editor/renders/{task_id}")
def get_editor_render_status(task_id: str):
    from app.services.timeline.render import timeline_renderer

    task = timeline_renderer.get_status(task_id)
    if not task:
        raise HTTPException(status_code=404, detail={"error": {
            "code": "render_not_found", "message": "Render task not found."}})
    return task.to_dict()


@app.post("/api/editor/renders/{task_id}/cancel")
def cancel_editor_render(task_id: str):
    from app.services.timeline.render import timeline_renderer

    ok = timeline_renderer.cancel_render(task_id)
    return {"status": "cancelling" if ok else "not_active", "task_id": task_id}


# --- Frontend Static Files & SPA Fallback (Unified Single-Process Mode) ---

frontend_dist = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../frontend/dist"))
if os.path.exists(frontend_dist):
    assets_dir = os.path.join(frontend_dist, "assets")
    if os.path.exists(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend_assets")

    @app.api_route("/{full_path:path}", methods=["GET", "HEAD"])
    async def serve_frontend(full_path: str):
        # Specific API prefixes should return 404 JSON if not matched by earlier routes
        api_prefixes = ("api/", "models/", "audio/", "covers/", "videos/", "mastering/", "stem-separation/", "events")
        if any(full_path.startswith(p) for p in api_prefixes):
            raise HTTPException(status_code=404, detail="Endpoint not found")

        # Static file lookup — must stay inside frontend/dist (the `:path`
        # converter passes `..` through untouched).
        if full_path:
            dist_root = Path(frontend_dist).resolve()
            try:
                candidate = (dist_root / full_path).resolve()
            except (OSError, ValueError):
                raise HTTPException(status_code=404, detail="Not found")
            if candidate.is_file() and (candidate == dist_root or dist_root in candidate.parents):
                return FileResponse(candidate)

        # SPA history fallback
        index_file = os.path.join(frontend_dist, "index.html")
        if os.path.exists(index_file):
            return FileResponse(index_file)
        raise HTTPException(status_code=404, detail="Frontend build index.html not found")


if __name__ == "__main__":
    import uvicorn
    # Security default: bind loopback. LAN exposure = explicit opt-in via HOST env.
    host = os.environ.get("HOST") or os.environ.get("MILIMO_HOST") or "127.0.0.1"
    port = int(os.environ.get("PORT") or os.environ.get("MILIMO_PORT") or 8000)
    uvicorn.run(app, host=host, port=port, timeout_graceful_shutdown=5)
