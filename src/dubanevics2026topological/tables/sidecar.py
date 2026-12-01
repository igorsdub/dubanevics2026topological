"""Sidecar JSON of the released tables: values only, no byte hashes or machine paths.

A byte hash of a rebuilt file differs between platforms with identical scientific
values, and an absolute path names one machine, so neither belongs in a tracked table.
``public_view`` removes them; ``write_sidecar`` writes that view beside the table and
keeps the full record in an untracked ``.provenance/`` folder next to it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PROVENANCE_DIR = ".provenance"

# Keys whose whole value is a record of bytes, files or the machine of one run.
DROPPED_KEYS = frozenset(
    {
        "artifacts",
        "execution_context",
        "files",
        "input_dir",
        "label",
        "sha256",
    }
)
_HEX = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def _dropped(key: str, value: Any) -> bool:
    if key in DROPPED_KEYS or key.endswith(("_sha256", "_digest")):
        return True
    if isinstance(value, str):
        return bool(_HEX.fullmatch(value)) or value.startswith("/")
    return False


def public_view(value: Any) -> Any:
    """``value`` without byte hashes, commit hashes, file digests and absolute paths."""
    if isinstance(value, Mapping):
        return {
            key: public_view(item)
            for key, item in value.items()
            if not _dropped(str(key), item)
        }
    if isinstance(value, list | tuple):
        return [public_view(item) for item in value]
    return value


def write_sidecar(path: Path, payload: Mapping[str, Any]) -> list[Path]:
    """Write the public view to ``path`` and the full record to ``.provenance/<name>``."""
    path = Path(path)
    full = path.parent / PROVENANCE_DIR / path.name
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(json.dumps(dict(payload), indent=2) + "\n", encoding="utf-8")
    path.write_text(json.dumps(public_view(payload), indent=2) + "\n", encoding="utf-8")
    return [path, full]
