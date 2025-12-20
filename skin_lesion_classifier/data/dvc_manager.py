from __future__ import annotations

import subprocess
from pathlib import Path


def dvc_repro_get_data(project_root: Path) -> None:
    completed = subprocess.run(
        ["dvc", "repro", "get_data", "-q"],
        cwd=str(project_root),
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        stdout = (completed.stdout or "").strip()
        raise RuntimeError("DVC repro failed.\n" f"STDOUT:\n{stdout}\n\n" f"STDERR:\n{stderr}\n")
