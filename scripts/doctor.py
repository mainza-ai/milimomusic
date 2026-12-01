#!/usr/bin/env python3
"""`./milimo doctor` — explain the environment before a job fails.

Checks the things that actually break a local install: the interpreter and its
packages, the submodule, model weights, the database revision, FFmpeg, the running
server, and — on macOS — whether the Metal compiler is reachable from **this**
session. Exits 1 only for a defect the user must fix; warnings are informational.

Cross-platform: no macOS-only calls except the device probe, which is guarded.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import sqlite3
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAILURES = 0
WARNINGS = 0


def line(status: str, label: str, detail: str = "") -> None:
    global FAILURES, WARNINGS
    if status == "FAIL":
        FAILURES += 1
    elif status == "WARN":
        WARNINGS += 1
    print(f"  [{status}] {label}" + (f": {detail}" if detail else ""))


def check_interpreter() -> None:
    print("Interpreter")
    line("OK", "python", f"{sys.version.split()[0]} ({sys.executable})")
    try:
        import sqlmodel

        version = getattr(sqlmodel, "__version__", "?")
        parts = tuple(int(p) for p in version.split(".")[:3] if p.isdigit())
        parts = (parts + (0, 0, 0))[:3]
        if parts >= (0, 0, 21):
            line("OK", "sqlmodel", version)
        else:
            line("FAIL", "sqlmodel", f"{version} < 0.0.21 (Field(ondelete=) cannot import)")
    except Exception as exc:
        line("FAIL", "sqlmodel", f"{type(exc).__name__}: {exc}")

    # The app import is the real gate; run it in a child so a hard failure here
    # does not take the doctor down with it.
    env = dict(os.environ)
    env["PYTHONPATH"] = ":".join([
        os.path.join(ROOT, "backend"),
        os.path.join(ROOT, "muscriptor"),
        os.path.join(ROOT, "heartlib"),
        os.path.join(ROOT, "mulacover", "src"),
        os.path.join(ROOT, "mulacover"),
        env.get("PYTHONPATH", ""),
    ])
    try:
        proc = subprocess.run(
            [sys.executable, "-c", "import app.main"],
            cwd=ROOT, env=env, capture_output=True, timeout=120,
        )
        if proc.returncode == 0:
            line("OK", "app import", "app.main imports cleanly")
        else:
            tail = (proc.stderr or b"").decode(errors="ignore").strip().splitlines()
            line("FAIL", "app import", tail[-1] if tail else f"exit {proc.returncode}")
    except subprocess.TimeoutExpired:
        line("FAIL", "app import", "timed out after 120s")


def check_submodule() -> None:
    print("Source tree")
    marker = os.path.join(ROOT, "muscriptor", "muscriptor", "__init__.py")
    if os.path.isfile(marker):
        line("OK", "muscriptor submodule", "present")
    else:
        line("FAIL", "muscriptor submodule", "missing — git submodule update --init --recursive")


def check_device() -> None:
    print("Device")
    line("OK", "platform", f"{platform.platform()} ({platform.machine()})")
    try:
        import torch

        line("OK", "torch", torch.__version__)
    except Exception as exc:
        line("WARN", "torch", f"not importable ({exc})")
        torch = None
    try:
        import mlx.core  # noqa: F401

        line("OK", "mlx", "importable")
    except Exception:
        line("WARN", "mlx", "not installed (needed for native MiniMax on Apple Silicon)")
    try:
        import mlx_audio  # noqa: F401

        line("OK", "mlx-audio", "importable")
    except Exception:
        line("WARN", "mlx-audio", "not installed (MiniMax MLX inference unavailable)")

    try:
        sys.path.insert(0, os.path.join(ROOT, "backend"))
        from app.core.device import mps_usable, torch_device

        device = torch_device()
        if device == "mps":
            line("OK", "selected device", "mps (Metal kernel probe passed)")
        elif device == "cuda":
            line("OK", "selected device", "cuda")
        else:
            line("WARN", "selected device", "cpu")
            if platform.system() == "Darwin":
                check_macos_metal(mps_usable)
    except Exception as exc:
        line("WARN", "device probe", f"{type(exc).__name__}: {exc}")


def check_macos_metal(mps_usable) -> None:
    mac_arm = platform.machine() == "arm64"
    if not mac_arm:
        return
    if mps_usable():
        return
    line(
        "WARN", "Metal",
        "MPS is present but the Metal compiler is unreachable from this session "
        "(MTLCompilerService/XPC). Generation will use the DSP fallback. "
        "Launch Milimo from Terminal/your desktop session for GPU inference.",
    )


def check_weights() -> None:
    print("Weights")
    cache = os.path.expanduser("~/.cache/huggingface/hub")
    patterns = {
        "MiniMax Music 3 (MLX)": "models--mlx-community--MiniMax-Music3-bf16",
        "MuScriptor (small)": "models--MuScriptor--muscriptor-small",
    }
    for label, prefix in patterns.items():
        matches = []
        if os.path.isdir(cache):
            matches = [d for d in os.listdir(cache) if d.startswith(prefix)]
        if matches:
            line("OK", label, "cached")
        else:
            line("WARN", label, "not cached (first use needs network)")


def check_database() -> None:
    print("Database")
    db_name = os.environ.get("MILIMO_DB_NAME", "jobs.db")
    candidate = db_name if os.path.isabs(db_name) else os.path.join(ROOT, "backend", db_name)
    if not os.path.isfile(candidate):
        line("WARN", "database", f"{candidate} does not exist yet (created on first boot)")
        return
    try:
        with sqlite3.connect(candidate) as conn:
            row = conn.execute("select version_num from alembic_version").fetchone()
        line("OK", "alembic revision", row[0] if row else "unversioned (legacy bootstrap)")
    except sqlite3.Error as exc:
        line("WARN", "database", f"{candidate}: {exc}")


def check_tools() -> None:
    print("Tools")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        try:
            out = subprocess.run([ffmpeg, "-version"], capture_output=True, timeout=15).stdout
            version = out.decode(errors="ignore").splitlines()[0] if out else "unknown"
            line("OK", "ffmpeg", version)
        except Exception as exc:
            line("WARN", "ffmpeg", str(exc))
    else:
        line("FAIL", "ffmpeg", "not on PATH (audio/video export will fail)")
    free_gb = shutil.disk_usage(ROOT).free / (1024 ** 3)
    line("OK" if free_gb > 2 else "WARN", "free disk", f"{free_gb:.1f} GB")


def check_server() -> None:
    print("Server")
    host = os.environ.get("MILIMO_HOST", "127.0.0.1")
    port = os.environ.get("MILIMO_PORT", "8000")
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{probe_host}:{port}/health"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            body = json.loads(response.read())
        worker = body.get("worker") or {}
        line("OK", "server", f"{url} -> {body.get('status')}")
        line("OK" if worker.get("running") else "FAIL", "generation worker",
             "running" if worker.get("running") else "not running")
        line("OK" if (body.get("queue_depth") or 0) == 0 else "WARN", "queue",
             str(body.get("queue_depth")))
    except (urllib.error.URLError, socket.timeout, ValueError) as exc:
        line("WARN", "server", f"{url} unreachable ({exc}); start it with ./milimo start")


def main() -> int:
    print("Milimo Music doctor\n")
    check_interpreter()
    check_submodule()
    check_device()
    check_weights()
    check_database()
    check_tools()
    check_server()
    print()
    if FAILURES:
        print(f"FAILED: {FAILURES} blocking issue(s), {WARNINGS} warning(s)")
        return 1
    print(f"PASS: no blocking issues ({WARNINGS} warning(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
