"""Sources behind the names plug (src/closed_loop/names.py). Each is ``word -> list of numbers, or None``. Nothing online, no keys."""
from __future__ import annotations

import json
from pathlib import Path

from examples.closed_loop_draw.say_codec import encode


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


class SaySource:
    """``<folder>/<name>.json`` = {"say": "..."} following say_format.md; the words are turned into numbers here, outside the system."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)

    def __call__(self, name: str):
        p = self.folder / f"{name}.json"
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        return encode(d["say"]) if isinstance(d, dict) and d.get("say") is not None else None

    def verdict(self, name: str) -> tuple[bool, str]:
        """What the teacher thinks of a try: (was it right, the kind words for the person to read)."""
        try:
            d = json.loads((self.folder / f"{name}.json").read_text())
            return d.get("yes") is True, str(d.get("words") or "")
        except (OSError, ValueError, AttributeError):
            return False, ""
