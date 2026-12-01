"""Stem indexing: separator output must become the exact files we advertise."""

from __future__ import annotations


def test_bare_separator_filenames_are_moved_and_indexed(tmp_path, monkeypatch):
    """audio_separator returns bare names; they still have to be moved + served."""
    from app.transcription import real_separator

    monkeypatch.setattr(real_separator, "get_repo_root", lambda: tmp_path / "repo")
    out_dir = tmp_path / "stems"
    out_dir.mkdir()

    vocals = out_dir / "job_(Vocals)_model_bs_roformer.wav"
    instrumental = out_dir / "job_(Instrumental)_model_bs_roformer.wav"
    vocals.write_bytes(b"RIFFvocals")
    instrumental.write_bytes(b"RIFFinstrumental")

    stems = real_separator._index_separated_stems(
        [vocals.name, instrumental.name], str(out_dir), "job"
    )

    assert stems["vocals"] == "/audio/stems/job_vocals.wav"
    assert stems["instrumental"] == "/audio/stems/job_instrumental.wav"
    assert (out_dir / "job_vocals.wav").read_bytes() == b"RIFFvocals"
    assert (out_dir / "job_instrumental.wav").read_bytes() == b"RIFFinstrumental"
    assert not vocals.exists(), "the model-suffixed source must be moved, not duplicated"


def test_a_missing_output_is_not_advertised(tmp_path, monkeypatch):
    from app.transcription import real_separator

    monkeypatch.setattr(real_separator, "get_repo_root", lambda: tmp_path / "repo")
    out_dir = tmp_path / "stems"
    out_dir.mkdir()

    stems = real_separator._index_separated_stems(
        ["job_(Vocals)_ghost.wav"], str(out_dir), "job"
    )

    assert stems == {}, "a URL to a file that does not exist must not reach the DB"


def test_manifest_does_not_list_stem_metadata_as_an_artifact(tmp_path, monkeypatch):
    """`stems_source` is a label, not a file; it must not appear as present:false."""
    import json

    from app.core.artifact_manifest import build_manifest

    audio = tmp_path / "job.wav"
    audio.write_bytes(b"RIFFmaster")
    vocals = tmp_path / "job_vocals.wav"
    vocals.write_bytes(b"RIFFvocals")

    class Job:
        id = "job-1"
        title = "probe"
        status = "completed"
        duration_ms = 1000
        audio_path = str(audio)
        midi_path = None
        musicxml_path = None
        mastered_path = None
        cover_image_path = None
        video_path = None
        quality = "degraded"
        used_fallback_synth = True
        fallback_reason = "test"
        stems_json = json.dumps({
            "stems_source": "htdemucs_4stem",
            "sources_available": ["htdemucs_4stem", "muscriptor"],
            "vocals": str(vocals),
        })

    manifest = build_manifest(Job())
    kinds = [a["kind"] for a in manifest["artifacts"]]

    assert "stem:vocals" in kinds
    assert "stem:stems_source" not in kinds
    assert "stem:sources_available" not in kinds
