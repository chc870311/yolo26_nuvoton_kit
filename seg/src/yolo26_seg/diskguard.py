"""Refuse to start a long run when the disk is nearly full.

A training run that fills the disk dies mid-run with no error message in its log and can
leave ``weights/last.pt`` as a 0-byte file, so it cannot even be resumed.  Failing at the
start costs seconds; failing hours into a run loses the run.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

__all__ = ["require_free_disk"]


def require_free_disk(path: str = ".", need_gib: float = 20.0) -> float:
    """Abort unless at least ``need_gib`` GiB is free on ``path``'s filesystem.

    20 GiB by default: a 300-epoch run writes last.pt/best.pt every epoch (~19 MB each at
    320) plus plots and CSV, so the run itself needs well under 1 GiB -- the margin is for
    whatever else on the machine is growing while we train.
    """
    # Walk up to the nearest directory that exists.  The path handed in is usually an
    # ultralytics `project` dir that ultralytics itself has not created yet, and statvfs on
    # a missing path raises.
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
