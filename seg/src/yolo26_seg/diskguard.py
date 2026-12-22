"""Refuse to start a long run when the disk is nearly full.

A run that fills the disk can leave a truncated ``last.pt`` that cannot be resumed.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

__all__ = ["require_free_disk"]


def require_free_disk(path: str = ".", need_gib: float = 20.0) -> float:
    """Abort unless at least ``need_gib`` GiB is free on ``path``'s filesystem."""
    # The path may not exist yet, so check the nearest existing parent.
    p = Path(path).resolve()
    while not p.exists() and p != p.parent:
        p = p.parent
    free = shutil.disk_usage(p).free / 1024**3
    if free < need_gib:
        sys.exit(
            f"REFUSING TO START: only {free:.1f} GiB free on the filesystem holding {p}, "
            f"need {need_gib:.0f} GiB.\n"
            "A run that fills the disk dies silently and leaves a truncated last.pt that "
            "cannot be resumed. Free space first."
        )
    print(f"disk: {free:.1f} GiB free")
    return free
