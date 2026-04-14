from __future__ import annotations

from pathlib import Path


def ensure_local_file(path: str | Path) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(f"Expected local file does not exist: {path}")
