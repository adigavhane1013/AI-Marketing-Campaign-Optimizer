"""Persistent JSON cache keyed by asset content, model, prompt version, and timestamps."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional, Sequence

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache"


def compute_cache_key(
    asset_bytes: bytes,
    model: str,
    prompt_version: str,
    timestamps_ms: Optional[Sequence[int]] = None,
) -> str:
    h = hashlib.sha256()
    h.update(asset_bytes)
    h.update(model.encode("utf-8"))
    h.update(prompt_version.encode("utf-8"))
    if timestamps_ms:
        h.update(",".join(str(t) for t in timestamps_ms).encode("utf-8"))
    return h.hexdigest()


class PersistentCache:
    """Simple file-backed JSON cache."""

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir = cache_dir or DEFAULT_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> Optional[Any]:
        path = self.cache_dir / f"{key}.json"
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def set(self, key: str, value: Any) -> None:
        path = self.cache_dir / f"{key}.json"
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
