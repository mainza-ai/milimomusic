#!/usr/bin/env python3
"""Real end-to-end check of a running Milimo Music instance.

No mocks. It submits a track, waits for the pipeline, then fetches every artifact
over HTTP and inspects the bytes: duration, non-silence, distinct stems, MIDI note
count, MusicXML structure, Range support and the manifest verdict.

    python scripts/verify_pipeline.py                     # 8 s track on :8000
    python scripts/verify_pipeline.py --duration-ms 12000 --timeout 1200
    python scripts/verify_pipeline.py --base-url http://127.0.0.1:8001

Exit code 0 only when every check passes. Requires `soundfile` and (optionally)
`mido`; on a machine without them the relevant checks are reported as skipped
rather than silently passing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    print(("  ok   " if condition else "  FAIL ") + message)
    if not condition:
        FAILURES.append(message)


def http_get(url: str, *, headers: dict | None = None, timeout: int = 60):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        # HTTP header names are case-insensitive; normalise so checks are too.
        headers = {k.lower(): v for k, v in response.headers.items()}
        return response.status, headers, response.read()


def post_json(url: str, payload: dict):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as response:
        return response.status, json.loads(response.read())


def download(url: str, suffix: str) -> str:
    _, _, body = http_get(url)
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as fh:
        fh.write(body)
    return path


def wav_stats(path: str):
    import soundfile as sf

    data, rate = sf.read(path, dtype="float32", always_2d=True)
    rms = float((data.astype("float64") ** 2).mean() ** 0.5)
    peak = float(abs(data).max()) if data.size else 0.0
    return {
        "seconds": len(data) / rate,
        "rate": rate,
        "channels": data.shape[1],
        "rms": rms,
        "peak": peak,
        "bytes": os.path.getsize(path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--duration-ms", type=int, default=8000)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--prompt", default="warm analog synth arpeggio, intimate female vocal")
    parser.add_argument("--lyrics", default="[Verse]\nHold the light a little longer\n[Chorus]\nWe are still here")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")

    print(f"== submit ({args.duration_ms} ms) ==")
    status, submitted = post_json(f"{base}/generate/music", {
        "prompt": args.prompt,
        "lyrics": args.lyrics,
        "tags": "synthpop, dreamy",
        "duration_ms": args.duration_ms,
        "title": "verify_pipeline",
        "auto_generate_cover": False,
    })
    check(status == 202, f"POST /generate/music -> {status}")
    job_id = submitted.get("job_id")
    check(bool(job_id), f"job id: {job_id}")
    if not job_id:
        return 1

    print("== run ==")
    deadline = time.time() + args.timeout
    last = None
    while time.time() < deadline:
        try:
            _, _, body = http_get(f"{base}/jobs/{job_id}")
            job = json.loads(body)
        except urllib.error.HTTPError as exc:
            check(False, f"job endpoint -> {exc.code}")
            return 1
        state = job.get("status")
        if state != last:
            print(f"  {state} ({job.get('progress')})")
            last = state
        if state in ("completed", "failed", "cancelled", "interrupted"):
            break
        time.sleep(3)
    check(job.get("status") == "completed", f"terminal status: {job.get('status')}")

    if job.get("status") != "completed":
        print("error:", job.get("error_msg"))
        return 1

    print("== artifacts ==")
    for key in ("audio_path", "midi_path", "musicxml_path"):
        path = job.get(key)
        check(bool(path), f"{key} recorded: {path}")
        if path:
            code, headers, body = http_get(base + path)
            check(code == 200 and len(body) > 0, f"GET {path} -> {code}, {len(body)} B")

    audio_url = base + job["audio_path"]
    code, headers, _ = http_get(audio_url, headers={"Range": "bytes=0-1023"})
    check(code == 206 and "bytes" in (headers.get("content-range") or ""),
          f"Range request -> {code} {headers.get('content-range')}")

    audio_path = download(audio_url, ".wav")
    stats = wav_stats(audio_path)
    check(stats["seconds"] >= args.duration_ms / 1000 - 0.75,
          f"audio duration {stats['seconds']:.2f}s")
    check(stats["rms"] > 1e-4 and stats["peak"] > 0.01,
          f"audio is not silent (rms {stats['rms']:.4f}, peak {stats['peak']:.3f})")
    check(stats["channels"] in (1, 2), f"channels {stats['channels']}")

    print("== stems ==")
    stems = json.loads(job.get("stems_json") or "{}")
    stem_keys = [k for k in ("vocals", "instrumental", "drums", "bass", "other") if stems.get(k)]
    check(bool(stem_keys), f"stem URLs present: {stem_keys}")
    hashes = set()
    for key in stem_keys:
        path = stems[key]
        code, _, body = http_get(base + path)
        check(code == 200, f"GET {path} -> {code} ({len(body)} B)")
        if code == 200:
            local = download(base + path, ".wav")
            stem_stats = wav_stats(local)
            check(stem_stats["rms"] > 1e-5, f"{key} is not silent (rms {stem_stats['rms']:.5f})")
            import hashlib
            hashes.add(hashlib.sha256(body).hexdigest())
            os.unlink(local)
    check(len(hashes) == len(stem_keys), "stems are distinct files")

    print("== transcription ==")
    notes = json.loads(job.get("notes_json") or "[]")
    check(len(notes) > 0, f"note events: {len(notes)}")
    midi_path = download(base + job["midi_path"], ".mid")
    try:
        import mido

        midi = mido.MidiFile(midi_path)
        count = sum(1 for track in midi.tracks for msg in track
                    if msg.type == "note_on" and msg.velocity > 0)
        check(count > 0, f"MIDI parses: {count} note_on, {midi.length:.2f}s")
    except ImportError:
        print("  skip  mido not installed")
    finally:
        os.unlink(midi_path)

    xml_path = download(base + job["musicxml_path"], ".musicxml")
    root = ET.parse(xml_path).getroot()
    check(len(root.findall(".//note")) > 0,
          f"MusicXML parses: {len(root.findall('.//note'))} notes, "
          f"{len(root.findall('.//part'))} parts")
    os.unlink(xml_path)

    print("== provenance ==")
    code, _, body = http_get(f"{base}/jobs/{job_id}/manifest.json")
    manifest = json.loads(body)
    check(code == 200, f"manifest -> {code}")
    check(manifest["job"].get("quality") == job.get("quality"),
          f"manifest quality agrees: {manifest['job'].get('quality')}")
    if job.get("used_fallback_synth"):
        check(job.get("quality") != "neural",
              f"fallback audio is not badged neural (quality={job.get('quality')})")
        check("dsp" == json.loads(job.get("provenance_json") or "{}")["generation"]["source"],
              "fallback provenance says dsp")
    check(len(manifest.get("artifacts") or []) >= 3,
          f"manifest artifacts: {len(manifest.get('artifacts') or [])}")
    check(all(a.get("kind") != "stem:stems_source" for a in manifest.get("artifacts") or []),
          "manifest excludes stem metadata")

    print("== health ==")
    _, _, health_body = http_get(f"{base}/health")
    health = json.loads(health_body)
    check(health.get("status") in ("ok", "degraded"), f"/health {health.get('status')}")
    check((health.get("worker") or {}).get("running") is True, "generation worker running")
    check(health.get("queue_depth") == 0, f"queue drained ({health.get('queue_depth')})")

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s)")
        for failure in FAILURES:
            print(" -", failure)
        return 1
    print(f"PASS: {job_id} — audio, stems, MIDI, MusicXML, manifest, health")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
