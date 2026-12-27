"""Sources behind the names plug (src/closed_loop/names.py). Each is ``word -> list of numbers, or None``. Nothing online, no keys."""
from __future__ import annotations

import json
from pathlib import Path


class StoreSource:
    """Tokens already held in a JSON file {word: [numbers]}."""

    def __init__(self, path: str | Path) -> None:
        self.table = json.loads(Path(path).read_text())

    def __call__(self, word: str):
        return self.table.get(word)


class FileDropSource:
    """A person or a model session writes ``<folder>/<word>.json`` = {"tokens": [...]} following name_format.md."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)

    def __call__(self, word: str):
        p = self.folder / f"{word}.json"
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        return d.get("tokens") if isinstance(d, dict) else None
