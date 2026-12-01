"""Device selection and provenance honesty (2026-12-01 live-run regressions)."""

from __future__ import annotations

import types

import pytest


def test_fallback_audio_is_labelled_dsp_not_model():
    """A procedural fallback must never be badged `neural`."""
    from app.core.provenance import compute_quality
    from app.providers.base import GeneratedAudioResult

    result = GeneratedAudioResult(
        audio_path="/audio/x.wav",
        duration_sec=10.0,
        used_fallback_synth=True,
        fallback_reason="mlx-audio unavailable",
    )

    assert result.source == "dsp"
    record = result.provenance()
    assert record["degraded"] is True
    assert compute_quality({"generation": record}) == "degraded"


def test_real_model_audio_stays_neural():
    from app.core.provenance import compute_quality
    from app.providers.base import GeneratedAudioResult

    result = GeneratedAudioResult(audio_path="/audio/x.wav", duration_sec=10.0)
    assert result.source == "model"
    assert compute_quality({"generation": result.provenance()}) == "neural"


def test_cpu_override_is_honoured(monkeypatch):
    from app.core import device

    monkeypatch.setenv("MILIMO_DEVICE", "cpu")
    device.reset_probe_cache()
    try:
        assert device.requested() == "cpu"
        assert device.torch_device() == "cpu"
        assert device.mps_usable() is False
    finally:
        device.reset_probe_cache()


def test_mps_probe_failure_selects_cpu(monkeypatch):
    """`is_available()` being true is not proof a Metal kernel can compile."""
    import torch

    from app.core import device

    monkeypatch.delenv("MILIMO_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(
        device.subprocess, "run",
        lambda *a, **k: types.SimpleNamespace(returncode=1, stdout=b"", stderr=b"boom"),
    )
    device.reset_probe_cache()
    try:
        assert device.mps_usable() is False
        assert device.torch_device() == "cpu"
    finally:
        device.reset_probe_cache()


def test_separator_uses_the_resolved_device(monkeypatch):
    from app.core import device
    from app.transcription import real_separator

    monkeypatch.setenv("MILIMO_DEVICE", "cpu")
    device.reset_probe_cache()
    try:
        assert real_separator._get_best_device() == "cpu"
    finally:
        device.reset_probe_cache()
