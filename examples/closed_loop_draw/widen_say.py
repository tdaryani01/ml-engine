"""Moves every held sentence into a sentence memory of the width speech.py now has: read from the old one, write into the new one, nothing is learned again.
``--from old/words.npz --state dir``: writes <dir>/words.npz. Run with the window stopped."""
from __future__ import annotations

import argparse, json, os
from pathlib import Path

import numpy as np

from examples.closed_loop_draw import memory_run as M
from examples.closed_loop_draw.say_codec import decode
from examples.closed_loop_draw.speech import D_KEY, SEED, WIDTH, Speech
from src.closed_loop.memory import MemoryModel


def load(memory: MemoryModel, z, name: str) -> None:
    memory.W[...], memory.P[...], memory.S[...] = z[name + "_W"], z[name + "_P"], z[name + "_S"]
    memory.writes, memory.covered = int(z[name + "_writes"]), int(z[name + "_covered"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="old", required=True)
    ap.add_argument("--state", required=True)
    a = ap.parse_args()
    state, z = Path(a.state), np.load(a.old)
    new = Speech(70, 1)
    was = {n: MemoryModel(D_KEY, 70, width=z[n + "_P"].shape[0], scale=M.EXACT_SCALE, seed=0, exact=True) for n in ("tokens", "result")}
    was["project"] = MemoryModel(D_KEY, z["project_W"].shape[0], width=z["project_P"].shape[0], scale=new.proj_scale, seed=SEED + 1, dtype=np.float32, exact=True)
    for n, m in was.items():
        load(m, z, n)
    new.project = MemoryModel(D_KEY, z["project_W"].shape[0], width=WIDTH, scale=new.proj_scale, seed=SEED + 1, dtype=np.float32, exact=True)
    held = []
    for word, label in json.loads((state / "labels.json").read_text()).items():
        v = new.names.vector(label)
        if not word.startswith("say:") or not was["tokens"].covers(v):
            continue
        key = new.key(word[4:])
        tokens, result, moved = was["tokens"].read(v), was["result"].read(v), was["project"].read(key)
        new.names.write(label, tokens, result)
        new.project.write(key, moved)
        held.append((label, key, tokens, result, moved))
    said = sum(decode(new.names.read(l)[0]) == decode(t) and decode(new.names.read(l)[1]) == decode(r) for l, _, t, r, _ in held)
    worst = max(float(np.abs(new.project.read(k) - m).max()) for _, k, _, _, m in held)
    print(f"{len(held)} sentences of {int(z['tokens_covered'])} moved to width {WIDTH}: {said} read back the same words; weights differ by at most {worst:.4f}")
    if len(held) != int(z["tokens_covered"]) or said != len(held):
        print("NOT written")
        return 1
    out = {}
    for n, m in (("tokens", new.names.tokens), ("result", new.names.result), ("project", new.project)):
        out.update({n + "_W": m.W, n + "_P": m.P, n + "_S": m.S, n + "_writes": m.writes, n + "_covered": m.covered})
    np.savez(state / "words.tmp.npz", **out)
    os.replace(state / "words.tmp.npz", state / "words.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
