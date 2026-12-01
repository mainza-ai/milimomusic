"""Accelerator selection with an explicit override and a real usability probe.

`torch.backends.mps.is_available()` answers "is the backend compiled in?", not "can
this process compile a Metal kernel?". On a headless/SSH session the first MPS op
can abort the interpreter with `Unable to reach MTLCompilerService`, which no
`try/except` can catch. Selection therefore uses a **subprocess probe**: if a tiny
MPS kernel cannot run, the process is not killable by the attempt and the app falls
back to CPU honestly.

`MILIMO_DEVICE=cpu|cuda|mps` overrides detection entirely (useful for debugging and
for headless servers).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from typing import Optional

logger = logging.getLogger("milimo.device")

_PROBED: Optional[bool] = None

_PROBE_CODE = (
    "import torch;"
    "x = torch.ones(64, device='mps');"
    "assert float((x + x).sum().item()) == 128.0"
)


def requested() -> Optional[str]:
    """The explicit override, or None for auto-detection."""
    raw = (os.environ.get("MILIMO_DEVICE") or "").strip().lower()
    return raw if raw in ("cpu", "cuda", "mps") else None


def force_cpu() -> bool:
    return requested() == "cpu"


def mps_usable() -> bool:
    """Whether an MPS kernel can actually run in this session (cached, probed).

    The probe runs in a child process: a Metal abort kills the child, not the API.
    """
    global _PROBED
    if _PROBED is not None:
        return _PROBED
    if force_cpu():
        _PROBED = False
        return False
    try:
        import torch

        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            _PROBED = False
            return False
    except Exception:
        _PROBED = False
        return False

    try:
        proc = subprocess.run(
            [sys.executable, "-c", _PROBE_CODE],
            capture_output=True, timeout=45,
        )
        _PROBED = proc.returncode == 0
    except Exception as exc:  # subprocess/torch missing, timeout
        logger.warning("MPS probe could not run (%s); using CPU.", exc)
        _PROBED = False

    if not _PROBED:
        logger.warning(
            "MPS is reported available but cannot compile a kernel "
            "(Metal compiler unreachable); using CPU. Set MILIMO_DEVICE=mps to override."
        )
    return _PROBED


def torch_device() -> str:
    """`cuda` | `mps` | `cpu` for this process, honouring overrides and the probe."""
    override = requested()
    if override:
        return override
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "mps" if mps_usable() else "cpu"


def reset_probe_cache() -> None:
    """Test hook: forget the cached probe result."""
    global _PROBED
    _PROBED = None
