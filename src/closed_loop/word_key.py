"""A key made from a sentence's words, so that sentences sharing words get keys that are close. Each word and each pair of neighbouring words gets a fixed
random vector drawn from a hash of itself: no word list, nothing learned, nothing about any task. The sum is scaled to length 1."""
from __future__ import annotations

import hashlib

import numpy as np


def _vector(piece: str, size: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(piece.encode()).digest()[:8], "little")
    return np.random.default_rng(seed).standard_normal(size)


def word_key(sentence: str, size: int) -> np.ndarray:
    words = [w for w in (w.strip("?.,!:") for w in sentence.lower().split()) if w]
    pieces = words + [f"{a} {b}" for a, b in zip(words, words[1:])] or [sentence.lower()]
    v = sum(_vector(p, size) for p in pieces)
    return v / np.linalg.norm(v)
