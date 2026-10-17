"""Append-only content-hashed artifact store (local filesystem backend)."""
from __future__ import annotations

import json
import os
from typing import Any

from ..util import canonical_json, sha256_bytes


class ArtifactStore:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)

    def put_json(self, rel: str, obj: Any) -> tuple[str, str]:
        data = json.dumps(obj, indent=2, sort_keys=True, default=str).encode()
        return self.put_bytes(rel, data)

    def put_bytes(self, rel: str, data: bytes) -> tuple[str, str]:
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            raise FileExistsError(f"artifact exists (append-only): {rel}")
        with open(path, "wb") as f:
            f.write(data)
        return rel, sha256_bytes(data)

    def get_json(self, rel: str) -> Any:
        with open(os.path.join(self.root, rel)) as f:
            return json.load(f)

    def verify(self, rel: str, sha: str) -> bool:
        with open(os.path.join(self.root, rel), "rb") as f:
            return sha256_bytes(f.read()) == sha
