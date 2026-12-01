# Start Milimo Music

This is the short, verified path from a fresh checkout to a running studio. It covers
the native (non-Docker) install first, because that is the path the launcher is built
for, then the one-command Docker alternative.

> **What "started" means.** A process existing is not startup. The backend is up when
> `GET /health` returns `200` with `"status": "ok"` **and** `GET /` returns the SPA
> (`200 text/html`). `./milimo start` now waits for the first of those instead of
> sleeping for two seconds and guessing.

---

## 1. Prerequisites

| Requirement | Minimum | Check |
|---|---|---|
| Python | 3.10–3.12 (3.12 verified) | `python -V` |
| Node.js | 20.19 (26.x verified) | `node -v && npm -v` |
| FFmpeg | 6.0 with `libsndfile` | `ffmpeg -version` |
| Git submodules | `muscriptor` required | `git submodule status` |

The backend imports the MuScriptor package at startup. If the `muscriptor` submodule
is empty, startup fails with `ModuleNotFoundError: No module named 'muscriptor'` — the
fix is `git submodule update --init --recursive`, not a Python install.

```bash
git clone --recurse-submodules https://github.com/mainza-ai/milimomusic.git
cd milimomusic

# If you cloned without --recurse-submodules:
git submodule update --init --recursive
```

If you use Conda, create the environment before installing:

```bash
conda create -n milimomusic python=3.12 -y
conda activate milimomusic
```

If you don't use Conda, any Python 3.12 environment you control works — the launcher
does not require Conda.

## 2. Install

```bash
chmod +x milimo
./milimo install
```

That installs `backend/requirements.txt`, the editable `mulacover` package, the
frontend npm dependencies, and builds `frontend/dist` (which the backend serves).

The manual equivalent is:

```bash
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
python -m pip install -e mulacover

cd frontend && npm ci && npm run build && cd ..
```

> **`sqlmodel` must be ≥ 0.0.21.** `ondelete=` on `Field()` was added in 0.0.21. An
> environment left on 0.0.16 dies at import with
> `TypeError: Field() got an unexpected keyword argument 'ondelete'`. The requirements
> floor now encodes this, so `./milimo install` upgrades it.

### Apple Silicon (native MLX generation)

The app starts without MLX, but local MiniMax generation needs `mlx` and `mlx-audio`:

```bash
python -m pip install mlx "mlx-audio @ git+https://github.com/Blaizzy/mlx-audio.git@784b29e2691a93ca7483147d86f61859dfaa6296"
```

Confirm it is visible to the interpreter the launcher will use:

```bash
python -c "import mlx.core, mlx_audio; print('mlx ok')"
```

> **MPS is used, never MLX-on-CPU.** MLX inference on CPU is roughly two orders of
> magnitude slower (measured: 610 s for a 5 s clip on an M3 Max), so the platform does
> not do it. If Metal cannot be reached, generation records `dsp` provenance and uses the
> procedural fallback instead of pretending to be neural. On macOS, launch from Terminal
> or your desktop session — a restricted/headless process cannot reach
> `MTLCompilerService`, and no code change can fix that from inside it.

## 3. Diagnose (optional but recommended)

```bash
./milimo doctor
```

Reports the interpreter and its `sqlmodel`, whether `app.main` imports, the submodule,
torch/MLX/`mlx-audio`, the selected device and whether a Metal kernel can actually run,
cached weights, the database revision, FFmpeg, free disk and the running server. It exits
non-zero only for a blocking issue.

## 4. Start

```bash
./milimo start
```

The launcher:

1. **Probes each candidate interpreter** by actually importing `app.main`, and skips any
   environment that cannot (a stale Conda env is the usual cause). It prints a warning
   per skip and names the interpreter it chose.
2. **Starts uvicorn detached** with SIGHUP ignored and stdin/stdout redirected to
   `.milimo/logs/backend.log`.
3. **Polls `/health`** for up to 45 s and fails loudly, tailing the log, if the process
   exits or never answers.

Expected tail of a successful start:

```
🚀 Starting Milimo Music using /path/to/python...
   Backend started on 127.0.0.1:8000 (PID 4255), logging to .../.milimo/logs/backend.log
⏳ Waiting for http://127.0.0.1:8000/health ...
   ✅ Backend healthy
...
⚡ API Health: OK
   Provider: MiniMax Music 3 (Default)
```

Open **http://localhost:8000** for the studio and **http://localhost:8000/docs** for the
OpenAPI reference. Boot to healthy is around **3–6 s** on a warm disk (the launcher's
probe adds ~2 s).

### Choosing the interpreter explicitly

```bash
MILIMO_PYTHON=/path/to/python ./milimo start
```

An explicit `MILIMO_PYTHON` is validated, not silently replaced: if that interpreter
cannot import the app, the launcher stops and tells you, rather than falling back.

### Binding to the LAN

The default is loopback. Exposing the API is an explicit opt-in because it can spend
GPU time and write files:

```bash
MILIMO_HOST=0.0.0.0 MILIMO_AUTH_TOKEN=<secret> ./milimo start
# or, deliberately, on a trusted network:
MILIMO_HOST=0.0.0.0 MILIMO_ALLOW_ANONYMOUS=1 ./milimo start
```

`MILIMO_PORT` changes the port (default `8000`).

### Developer mode

```bash
./milimo start --dev
```

Adds the Vite dev server on `5173` for HMR. The backend still serves the built SPA on
`8000`; use `5173` while editing the UI.

## 5. Verify

```bash
# Health: must be 200 with "status":"ok"
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/health | python -m json.tool | head -5

# SPA: must be 200 text/html and reference a JS bundle
curl -s -o /dev/null -w "%{http_code} %{content_type}\n" http://127.0.0.1:8000/
curl -s http://127.0.0.1:8000/ | grep -o 'src="[^"]*"'

# API surface
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/docs
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/openapi.json
```

Prove the whole pipeline with a real track — submit, wait, then fetch and inspect every
artifact (duration, non-silence, distinct stems, MIDI notes, MusicXML, Range support,
manifest verdict, worker health). No mocks:

```bash
python scripts/verify_pipeline.py --duration-ms 8000
```

Verified output on macOS with Python 3.12 and a built frontend:

```
/health                 200 application/json   0.02 s
/                       200 text/html          1 896 bytes
/assets/index-*.js      200 text/javascript    589 KB
/docs                   200 text/html
/openapi.json           200 application/json
```

## 6. Operate

```bash
./milimo status     # PID, port, /health, active engine
./milimo stop       # stops only the PIDs it recorded
./milimo restart
./milimo build      # rebuild frontend/dist after UI changes
./milimo models     # installed/available models and the active one
tail -f .milimo/logs/backend.log
```

PIDs and logs live in `.milimo/` (git-ignored).

## 7. Docker instead

```bash
chmod +x docker-start.sh
./docker-start.sh            # auto-detects NVIDIA, else CPU profile
# or:
docker compose -f docker-compose.cpu.yml up -d --build
```

Then verify the same way: `curl -f http://localhost:8000/health` and open
http://localhost:8000. The container builds the SPA itself, so no local Node install is
needed.

## 8. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'muscriptor'` | submodule not checked out | `git submodule update --init --recursive` |
| `TypeError: Field() got an unexpected keyword argument 'ondelete'` | `sqlmodel < 0.0.21` | `./milimo install` (or `pip install -U "sqlmodel>=0.0.21"`) |
| `nohup: can't detach from console` | old launcher running without a TTY | update the repo; current `./milimo` uses a SIGHUP-ignoring subshell |
| Launcher says "Skipping … (cannot import app.main)" | that environment is incomplete/stale | expected; it will pick a working one. Repair with `./milimo install` or set `MILIMO_PYTHON` |
| `Port 8000 is still busy` | another server owns the port | stop it, or `MILIMO_PORT=8001 ./milimo start` |
| Blank page or stale UI | `frontend/dist` missing/old | `./milimo build`, then restart |
| `mlx-audio not available` warning | MLX audio package missing | install it for native generation (see §2); the app still starts |
| Generation completes with `quality: degraded` and "Metal unavailable" | this process cannot reach `MTLCompilerService` (headless/SSH/sandbox) | launch from Terminal/your desktop session; check `./milimo doctor`. MPS is used when reachable, never MLX-on-CPU |
| `MILIMO_DEVICE=mps` set but jobs still use CPU | MPS kernel probe failed | remove the override to let the probe decide, or run `./milimo doctor` to see the Metal error |
| Backend exits immediately | real traceback | `tail -50 .milimo/logs/backend.log` — the launcher prints it too |

For performance and memory knobs, see [`OPERATIONS.md`](OPERATIONS.md). For the video
pipeline, see [`VIDEO_DELIVERY.md`](VIDEO_DELIVERY.md).
