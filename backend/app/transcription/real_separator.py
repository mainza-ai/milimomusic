"""
Real Neural Source Separation (BS-Roformer / MelBand-Roformer / Modern Separator).

Separates the ACTUAL generated master audio into real per-source stems
(vocals, drums, bass, guitar, piano, other) using SOTA neural source separation models.
This is genuine source separation on the real audio waveform — never synthesized
oscillators pretending to be instruments.

Supports dynamic stem topologies (4, 5, 6, or more stems) and seamlessly accelerates
across CUDA, Apple Silicon MPS, and CPU.
"""

import os
import shutil
import time
import logging
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)

from app.core.paths import get_generated_audio_dir, get_repo_root

SAMPLE_RATE = 44100
STEM_DIR = str(get_generated_audio_dir() / "stems")



@dataclass
class SeparationResult:
    """Structured result from neural source separation supporting dynamic stem topologies."""
    stems: Dict[str, str] = field(default_factory=dict)
    # Must name the engine that actually produced the stems. A hardcoded
    # "bs_roformer_6stem" made the UI offer guitar/piano stems that 4-stem
    # HTDemucs never produces.
    source_id: str = "unknown"
    sources_available: List[str] = field(default_factory=list)
    stem_count: int = 0

    def __getitem__(self, item: str) -> str:
        return self.stems[item]

    def get(self, item: str, default: Any = None) -> Any:
        return self.stems.get(item, default)

    def keys(self):
        return self.stems.keys()

    def values(self):
        return self.stems.values()

    def items(self):
        return self.stems.items()

    def __contains__(self, item: str) -> bool:
        return item in self.stems


_separator_instance = None
_model_lock = threading.Lock()
_model_load_time = 0.0


def _get_best_device() -> str:
    """Resolve the device Demucs may use: CUDA -> usable MPS -> CPU.

    `MILIMO_DEVICE` overrides detection, and MPS is only returned when a probe
    kernel actually ran — a headless session can "have" MPS and abort on the first
    kernel (`MTLCompilerService` unreachable), which killed the whole process.
    """
    try:
        from app.core.device import torch_device

        return torch_device()
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def unload_model():
    """Release cached separation models from memory to keep footprint low."""
    global _separator_instance
    with _model_lock:
        if _separator_instance is not None:
            try:
                if hasattr(_separator_instance, "to"):
                    _separator_instance.to("cpu")
            except Exception:
                pass
            _separator_instance = None
            import gc
            gc.collect()
            try:
                from app.core.hardware_lock import GlobalHardwareCoordinator
                GlobalHardwareCoordinator.flush_memory()
            except Exception:
                pass
            logger.info("real_separator: neural separation model released from memory.")


try:
    from app.core.hardware_lock import GlobalHardwareCoordinator
    GlobalHardwareCoordinator.register_eviction_hook("audio_sep", unload_model)
except Exception:
    pass


def _index_separated_stems(
    output_files: list, out_dir: str, job_id: str
) -> Dict[str, str]:
    """Move separator output into `<job>_<stem>.wav` and return serving URLs.

    `audio_separator` returns **bare filenames**; joining only absolute paths with
    `out_dir` (and leaving bare names relative to the backend cwd) meant the move
    never happened while the URLs were still advertised — the DAW pointed at files
    that did not exist. This helper is the single place that resolves and indexes
    them, and it refuses to advertise a file it could not find.
    """
    stems: Dict[str, str] = {}
    for out_file in output_files:
        # `audio_separator` returns bare filenames, not absolute paths. Treating
        # them as paths (relative to the backend cwd) meant `exists()` was false,
        # the file was never moved, and the DB advertised `<job>_vocals.wav`
        # URLs that 404'd — real stems existed on disk under model-suffixed
        # names while the DAW showed silence (2026-12-01).
        src_path = (
            out_file if os.path.isabs(str(out_file))
            else os.path.join(out_dir, os.path.basename(str(out_file)))
        )
        base_name = os.path.basename(src_path)
        stem_key = "other"
        for candidate in ("vocals", "drums", "bass", "guitar", "piano", "other", "instrumental"):
            if candidate in base_name.lower():
                stem_key = candidate
                break
        dest_name = f"{job_id}_{stem_key}.wav"
        dest_path = os.path.join(out_dir, dest_name)
        if os.path.abspath(src_path) != os.path.abspath(dest_path) and os.path.exists(src_path):
            os.replace(src_path, dest_path)
        backend_dest = str(get_repo_root() / "backend" / "generated_audio" / "stems" / dest_name)
        if os.path.abspath(dest_path) != os.path.abspath(backend_dest) and os.path.exists(dest_path):
            try:
                os.makedirs(os.path.dirname(backend_dest), exist_ok=True)
                shutil.copy2(dest_path, backend_dest)
            except Exception:
                pass
        if not os.path.exists(dest_path):
            logger.warning(
                "separator advertised %s but %s was not written; not indexing it",
                base_name, dest_path,
            )
            continue
        stems[stem_key] = f"/audio/stems/{dest_name}"

    return stems


def separate_sources(
    master_wav_path: str,
    out_dir: str = STEM_DIR,
    job_id: str = "",
    shifts: int = 1,
    model_name: str = "model_bs_roformer_ep_368_sdr_12.9628.ckpt"
) -> SeparationResult:
    """Separate a mixed WAV into real per-source neural stems.

    Args:
        master_wav_path: path to the generated master audio (WAV).
        out_dir: directory to write stems into.
        job_id: unique job id used to name output files.
        shifts: inference shifts for precision.
        model_name: separation model checkpoint name.

    Returns:
        SeparationResult with dynamic stem paths, source_id, and available sources.
    """
    global _separator_instance
    os.makedirs(out_dir, exist_ok=True)
    device = _get_best_device()
    logger.info(f"real_separator: initializing separation on device '{device}' for job '{job_id}'")

    # Strategy 1: audio-separator library if installed
    try:
        from audio_separator.separator import Separator
        from app.core.paths import get_models_dir
        t0 = time.time()
        sep = Separator(
            output_dir=out_dir,
            output_format="WAV",
            model_file_dir=str(get_models_dir("audio_separator"))
        )
        # `audio_separator` auto-selects MPS on Apple Silicon from
        # `torch.backends.mps.is_available()` alone, ignoring the caller's device.
        # On a headless session that aborts the process with MTLCompilerService;
        # pin the device we actually resolved before the model is loaded.
        import torch as _torch
        sep.torch_device = _torch.device(device)
        if device != "mps":
            sep.torch_device_mps = None
        _separator_instance = sep
        sep.load_model(model_filename=model_name)
        output_files = sep.separate(master_wav_path)
        load_dur = time.time() - t0
        logger.info(f"audio_separator finished in {load_dur:.1f}s, produced {len(output_files)} stems")

        stems = _index_separated_stems(output_files, out_dir, job_id)

        # Name the checkpoint that actually ran, not a fixed marketing label.
        _sid = os.path.splitext(os.path.basename(model_name))[0].replace(".ckpt", "")
        return SeparationResult(
            stems=stems,
            source_id=f"{_sid}_{len(stems)}stem",
            sources_available=list(stems.keys()),
            stem_count=len(stems)
        )
    except Exception as e:
        logger.info(f"audio-separator direct loader bypassed ({e}), falling back to native neural pipeline.")
    finally:
        from app.core.hardware_lock import GlobalHardwareCoordinator
        if GlobalHardwareCoordinator.get_memory_policy()["policy"] == "eager":
            unload_model()

    # Strategy 2: Native PyTorch Demucs/Roformer pipeline with dynamic source extraction
    import torch
    import torchaudio

    try:
        from demucs.pretrained import get_model
        from demucs.apply import apply_model

        t0 = time.time()
        # 4-stem HTDemucs (drums/bass/other/vocals). The dead ternary
        # `"htdemucs_6s" if False else "htdemucs"` claimed a 6-stem model.
        _demucs_repo = "htdemucs"
        model = get_model(_demucs_repo)
        _separator_instance = model
        
        # Demucs device placement: CUDA -> MPS -> CPU
        demucs_device = _get_best_device()
        try:
            model = model.to(demucs_device)
        except Exception as dev_err:
            logger.warning(f"Could not place Demucs on {demucs_device} ({dev_err}); using cpu.")
            demucs_device = "cpu"
            model = model.to("cpu")
        model.eval()

        wav, sr = torchaudio.load(master_wav_path)
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        if sr != model.samplerate:
            wav = torchaudio.functional.resample(wav, sr, model.samplerate)

        try:
            sources = apply_model(model, wav[None], device=torch.device(demucs_device), shifts=shifts)
        except Exception as apply_err:
            if demucs_device != "cpu":
                logger.warning(f"Demucs execution on {demucs_device} failed ({apply_err}); retrying on CPU.")
                demucs_device = "cpu"
                model = model.to("cpu")
                sources = apply_model(model, wav[None], device=torch.device("cpu"), shifts=shifts)
            else:
                raise apply_err

        tensor_stems = sources[0]
        names = list(model.sources)

        stems_dict: Dict[str, str] = {}
        for i, name in enumerate(names):
            stem_file_path = f"{out_dir}/{job_id}_{name}.wav"
            torchaudio.save(stem_file_path, tensor_stems[i].cpu(), model.samplerate)
            backend_dest = str(get_repo_root() / "backend" / "generated_audio" / "stems" / f"{job_id}_{name}.wav")
            if os.path.abspath(stem_file_path) != os.path.abspath(backend_dest) and os.path.exists(stem_file_path):
                try:
                    os.makedirs(os.path.dirname(backend_dest), exist_ok=True)
                    shutil.copy2(stem_file_path, backend_dest)
                except Exception:
                    pass
            stems_dict[name] = f"/audio/stems/{job_id}_{name}.wav"

        logger.info(f"Neural separation completed in {time.time() - t0:.1f}s for {len(stems_dict)} sources.")
        return SeparationResult(
            stems=stems_dict,
            source_id=f"{_demucs_repo}_4stem",
            sources_available=list(stems_dict.keys()),
            stem_count=len(stems_dict)
        )
    except Exception as exc:
        logger.warning(f"Native neural separation encountered error: {exc}. Returning empty stem set.")
        return SeparationResult(
            stems={},
            source_id="separation_failed",
            sources_available=[],
            stem_count=0
        )
    finally:
        from app.core.hardware_lock import GlobalHardwareCoordinator
        if GlobalHardwareCoordinator.get_memory_policy()["policy"] == "eager":
            unload_model()

