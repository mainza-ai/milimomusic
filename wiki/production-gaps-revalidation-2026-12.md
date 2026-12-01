---
title: Production Gaps Revalidation 2026-12
type: report
tags: [report, reliability, queue, worker, generation, startup, audit, gaps]
created: 2026-12-01
updated: 2026-12-01
sources: []
aliases: [Production Gaps December 2026, Runtime Reliability Audit]
---

# Production Gaps Revalidation — 2026-12-01

> **Report basis.** No new report text was attached to the request. This pass therefore
> revalidates the repository's only production report,
> [`devs/PRODUCTION_GAPS_REPORT.md`](../devs/PRODUCTION_GAPS_REPORT.md) (2026-08-20),
> against the **current** code and a **live** server, and records the new defects the
> live run exposed. Every claim below has a file, log line, or measured output behind it.

## 1. Verdict

**Startup and the UI are healthy. The generation path was silently dead.** The server
answered `/health` with `200 ok` while 226 songs were stranded in the durable queue — the
worker had died on the first orphaned row at boot, and nothing surfaced it.

That is fixed (worker resilience, id coercion, boot sweep, health liveness), but the
**live end-to-end audio pipeline could not be completed in this sandbox**: every attempt
that reached a Metal/MPS kernel aborted the process because `MTLCompilerService` is
unreachable from this headless session. This is an environment limitation, not app logic;
it is recorded as gap **G5** with a concrete fix direction.

| Area | State | Evidence |
|---|---|---|
| API + SPA startup | ✅ working | `/health` 200 `status=ok`; `/` 200 `text/html`; static bundle 200 |
| Durable queue | ✅ fixed in this pass | 226 stuck rows cleared; worker survives orphaned tasks; boot sweep |
| Generation worker | ✅ fixed in this pass | crashed on `AttributeError`; now per-task isolation + `/health` liveness |
| Pipeline id handling | ✅ fixed in this pass | hyphenated ids raised in the GUID binder before generation |
| Audio generation (live) | ⛔ environment-blocked | MLX loaded, then `Unable to reach MTLCompilerService` aborts the process |
| Old report items 1–10 | mostly ✅ (see §5) | revalidated against current code |

## 2. How this was verified

- Server launched with `./milimo start`; `/health`, `/`, `/docs`, `/openapi.json` probed.
- A generation request was enqueued and polled; the durable task table and job rows were
  inspected directly.
- The worker and pipeline were read at the failing line and the exceptions reproduced in
  tests.
- The MLX path was exercised with the conda environment that has `mlx_audio` and the
  27 GB weights; the crash message is quoted in **F4**.
- Automated checks: the worker/queue tests (`test_phase2_spine.py`) and ops-hygiene tests
  pass; the full suite is reported at the end of the pass.

## 3. Findings fixed in this pass

### F1 — A single orphaned queue row killed the generation worker (P0)

The worker claimed `gen_f14cd94d…` at boot. Its job row no longer existed, and this line
evaluated `job.status` **before** checking `job is None`:

```python
status = job.status.value if hasattr(job.status, "value") else str(job.status) if job else None
```

`AttributeError` escaped `_run_one` and `run_forever` had no per-task guard, so the worker
task died. It is referenced by the singleton, so asyncio never logged the exception: the
server stayed "healthy" while **226 tasks** queued behind it.

**Fix:** resolve the job first, then read status; wrap each claimed task so one failure
cannot stop the lane; log an unexpected worker death in a done-callback.
`backend/app/core/worker.py`.

**Regression tests:** `test_orphaned_music_task_is_closed_and_the_lane_keeps_moving`,
`test_the_worker_survives_a_task_that_raises`.

### F2 — Generation enqueued hyphenated ids that the pipeline could not write (P0)

The worker stores `job_id` as a string. `pipeline._run_locked` used it in
`UPDATE job … WHERE job.id = ?`; the GUID column binder calls `.hex` on the value:

```
AttributeError: 'str' object has no attribute 'hex'
[SQL: UPDATE job SET status=? WHERE job.id = ? AND job.status = ?]
```

The claim never committed, so even a healthy worker could not start a song.

**Fix:** coerce once at `pipeline.run()` entry (`UUID(str(value).replace('-', ''))`), with a
clear error for a non-UUID. `backend/app/orchestration/pipeline.py`.

**Regression tests:** `test_pipeline_accepts_a_hyphenated_job_id`,
`test_hyphenated_job_ids_resolve_in_the_worker`.

### F3 — A task that could not start left its job `queued` forever (P1)

`_finish(ok=False)` closed the task but not the job, so the UI showed a song that would
never start.

**Fix:** `_fail_queued_job()` transitions a still-`QUEUED` job to `FAILED` with the task's
error when a task dies before the pipeline.

**Regression test:** `test_a_task_that_cannot_start_fails_its_job`.

### F4 — Stale queued rows were re-claimed one by one at every boot (P1)

225 of the 226 queued rows were probe artefacts (`distinct takes`, `idempotent synthwave`,
`idempotency probe`, empty prompt) from earlier automated runs. Boot recovery closed
`running`/`paused` tasks but not queued ones whose job was gone or terminal.

**Fix:** `requeue_interrupted()` now sweeps up to 500 queued music tasks and closes those
whose job is missing/terminal, before the worker starts.

**Regression test:** `test_boot_sweep_closes_queued_tasks_whose_job_is_gone`.

### F5 — `/health` could not tell "queue full" from "lane dead" (P1)

Queue depth was reported; worker liveness was not. **Fix:** `/health` now carries a
`worker` block (`running`, `processed`, `failed`, `current_task`,
`current_task_age_s`, `last_poll_age_s`) and returns **503 degraded** when the worker is
not running with a non-empty queue.

```
worker: {'running': True, 'processed': 0, 'failed': 0, 'current_task': None,
         'last_poll_age_s': 0.7, 'poll_seconds': 2.0}
```

**Regression test:** the `/health` assertion in `test_ops_hygiene.py`.

## 4. Findings that remain open

### G5 — The audio pipeline cannot run headless here (P0, environment)

With `mlx_audio` present, the MLX model loaded and autoregressive hooks ran; then:

```
RuntimeError: [metal::Device] Unable to load kernel s_copyint32int32
Unable to reach MTLCompilerService. … error 141 - Reentrancy avoided
```

Without `mlx_audio`, the DSP fallback is used, but separation/transcription still selects
MPS and the process **aborts** at the same service. `/health` is unaffected until a
generation starts.

**Direction:** an explicit device override (`MILIMO_DEVICE=cpu`) threaded through
`real_separator`, the transcription path and the providers, plus a `doctor` check that
reports "GPU present but Metal compiler unreachable". **Not implemented in this pass** —
it touches several device-selection sites and needs a CPU end-to-end run to verify.

### G6 — Environment drift is invisible until a job fails (P1)

The `milimomusic` conda env existed but held `sqlmodel 0.0.16` (cannot import
`app/models.py`) and no `alembic`; the launcher therefore fell back to another interpreter
without MLX audio. This pass repaired the local env (symlinked `sqlmodel 0.0.39`,
`alembic`, `mako` from the base env; migrations now run instead of the `create_all`
fallback), and the requirements floor is now `sqlmodel>=0.0.21` (previous pass). A
`./milimo doctor` that checks the requirements, weights, DB head and device would make
this a one-command diagnosis.

```
WARNING milimo.migrations: Alembic migration failed (No module named 'alembic.config').
Falling back to create_all + the legacy column patch …
```

### G7 — Queue hygiene has no operator surface (P2)

Clearing 225 probe rows required direct SQL. A `./milimo queue` (`list`, `cancel --stale`,
`retry`) would make this routine and auditable. The boot sweep covers the dangerous case
(missing/terminal jobs); artefacts whose jobs still exist would still run.

### G8 — Real end-to-end generation is unverified in this environment (P1, blocked)

Because of G5, no song was produced here. Upload → generate → separate → transcribe → DAW
must be re-run on a normal desktop session before claiming the pipeline is production-
verified. The queue/worker path is verified by tests and by the health probe, not by a
finished track.

## 5. Revalidation of the 2026-08 report

| Old item | Current state | Evidence |
|---|---|---|
| 1. Real MiniMax inference | ✅ implemented; **blocked here by G5** | `minimax_provider.py` calls `mlx_audio.music.generate` with weights present |
| 2. "Ask Producer" hardcoded | ✅ real agentic flow | `LLMService.produce_full_track` wired in `main.py` |
| 3. Reasoning text in lyrics | ✅ stripped | `llm_service.py` CoT envelope stripper |
| 4. Fixed 4 stems | ✅ dynamic per-instrument | `instrument_stems.py` + `stems_json.instrumental_parts` |
| 5. Piano roll / notation broken | ✅ rewritten | full 0–127 range, persisted edits; notation uses `beat_grid_json` |
| 6. DAW master muted / no pan / fake meters | ✅ fixed | `StereoPannerNode`, `AnalyserNode` meters, `onError` fallbacks |
| 7. Hardcoded API keys / no `.env` | ✅ fixed | dotenv config + `.env.example`; key rotation still user-owned |
| 10. Event-loop blocking / render storm | ✅ largely fixed | executors/`to_thread` in provider and separator; SSE topics + coalescing |

## 6. Prioritised plan

Added as **Phase 11 — Runtime reliability** in the
[Application Remediation Plan](application-remediation-plan-2026-11.md).

1. **11.1–11.4 (done today)** worker isolation, UUID coercion, boot sweep, health liveness.
2. **11.5** `./milimo queue` operator surface (list/cancel stale/retry).
3. **11.6** `MILIMO_DEVICE=cpu` override + `doctor` Metal check (unblocks headless).
4. **11.7** `./milimo doctor` (interpreter, requirements, weights, DB head, disk, device).
5. **11.8** Re-run the full track workflow on a GPU-capable session and record timings.

## Related pages

- [Application Remediation Plan 2026-11](application-remediation-plan-2026-11.md)
- [Application Audit 2026-11](application-audit-2026-11.md)
- [Performance Audit 2026-11](performance-audit-2026-11.md)
- [Durable Task Queue](entities/durable-task-queue.md)
- [Production Gaps Report (source)](../devs/PRODUCTION_GAPS_REPORT.md)
