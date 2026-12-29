"""Real people's sketches -> our 14 strokes (70 numbers), so the teacher need not imagine a shape.

The sketches are from Google's "Quick, Draw!" set (CC BY 4.0), one ``<name>.ndjson`` a thing, in the simplified format; they are read as data only."""
import json
import re
from pathlib import Path

import numpy as np
LINES, LOOK = 14, 300      # LOOK: sketches read per thing before choosing the most usual one (a picked number)

def fit(drawing):
    """Cut the pen lines into at most 14 straight pieces, always splitting where the piece is furthest off."""
    pens = [np.array(p, float).T for p in drawing]
    pts = np.concatenate(pens); lo, hi = pts.min(0), pts.max(0)
    pens = [(p - (lo + hi) / 2) * (1.9 / max((hi - lo).max(), 1)) for p in pens]
    length = lambda p: float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    pens = sorted(pens, key=length, reverse=True)[:LINES]
    pieces = [(k, 0, len(p) - 1) for k, p in enumerate(pens)]
    def worst(piece):
        k, a, b = piece; p = pens[k]
        if b - a < 2: return 0.0, a
        v = p[b] - p[a]; w = p[a + 1:b] - p[a]
        t = np.clip(w @ v / (v @ v + 1e-12), 0, 1)
        d = np.linalg.norm(w - t[:, None] * v, axis=1); i = int(d.argmax())
        return float(d[i]), a + 1 + i
    while len(pieces) < LINES:
        off = [worst(q) for q in pieces]; j = int(np.argmax([o[0] for o in off]))
        if off[j][0] == 0: break
        k, a, b = pieces[j]; m = off[j][1]; pieces[j:j + 1] = [(k, a, m), (k, m, b)]
    out = np.zeros((LINES, 5), np.float32); out[:, 4] = -1
    for i, (k, a, b) in enumerate(pieces):
        out[i] = [*pens[k][a], *pens[k][b], 1]
    return out

def picture(tok):      # small blurred picture, only to compare sketches with each other
    g = np.linspace(-1.1, 1.1, 24); x, y = np.meshgrid(g, g); im = np.zeros((24, 24))
    for x0, y0, x1, y1, ink in tok:
        if ink < 0: continue
        vx, vy = x1 - x0, y1 - y0
        t = np.clip(((x - x0) * vx + (y - y0) * vy) / (vx * vx + vy * vy + 1e-12), 0, 1)
        im = np.maximum(im, np.exp(-((x - x0 - t * vx) ** 2 + (y - y0 - t * vy) ** 2) / 0.02))
    im = im - im.mean(); return im.ravel() / (np.linalg.norm(im) or 1)

def candidates(path, n: int = 8):
    """[(key, 70 numbers)]: of the most usual sketches, those that lose least when cut to 14 pieces."""
    got = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if d.get("recognized"):
                got.append((fit(d["drawing"]), d["drawing"], str(d.get("key_id"))))
            if len(got) == LOOK:
                break
    P = np.stack([picture(t) for t, _, _ in got])
    typical = np.argsort(-(P @ P.T).sum(1))[:60]      # the most usual 60 (picked)

    def lost(i):      # how much of the person's picture the 14 pieces no longer show
        pens = [np.array(q, float).T for q in got[i][1]]
        pts = np.concatenate(pens)
        lo, hi = pts.min(0), pts.max(0)
        k = 1.9 / max((hi - lo).max(), 1)
        full = [[*((q[j] - (lo + hi) / 2) * k), *((q[j + 1] - (lo + hi) / 2) * k), 1] for q in pens for j in range(len(q) - 1)]
        return 1 - float(picture(full) @ P[i])

    return [(got[i][2], got[i][0]) for i in sorted(typical, key=lost)[:n]]


def chosen(path, key: str):
    """The sketch someone picked by looking, or None."""
    with open(path) as f:
        for line in f:
            if key in line:
                d = json.loads(line)
                if str(d.get("key_id")) == key:
                    return fit(d["drawing"])
    return None


def find(folder, word: str):
    """The 70 numbers for ``word``, or None when the set has no file of exactly that name."""
    if folder is None or not re.fullmatch(r"[a-z]+( [a-z]+)*", word):
        return None
    path = Path(folder) / (word.replace(" ", "_") + ".ndjson")
    if not path.is_file():
        return None
    picks = Path(folder) / "picks.json"      # {name: key_id}, chosen by eye; without one, the first candidate
    key = json.loads(picks.read_text()).get(word) if picks.is_file() else None
    tok = chosen(path, key) if key else None
    return (candidates(path, 1)[0][1] if tok is None else tok).reshape(-1)
