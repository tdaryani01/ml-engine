"""One-time carry-over: every sentence already taught is learned again under the word key, from the teacher's numbers kept for it, then every one is checked.
Reads <state>/reply.npz and labels.json, writes <state>/words.npz; reply.npz is left as it is. Run with the window stopped.

    python -m examples.closed_loop_draw.migrate_say --state dir"""
from __future__ import annotations

import argparse, json, os
from pathlib import Path

import numpy as np

from examples.closed_loop_draw.say_codec import decode
from examples.closed_loop_draw.speech import Speech


def main() -> int:
    state = Path(_args().state)
    old = np.load(state / "reply.npz")
    sp = Speech(70, int(json.loads((state / "stall_gap.json").read_text())))
    for name, m in (("tokens", sp.names.tokens), ("result", sp.names.result)):
        m.W[...], m.P[...], m.S[...] = old[name + "_W"], old[name + "_P"], old[name + "_S"]
        m.writes, m.covered = int(old[name + "_writes"]), int(old[name + "_covered"])
    words = json.loads((state / "labels.json").read_text())
    taught = []
    for key, label in words.items():
        kept = sp.names.read(label) if key.startswith("say:") else None
        if kept is None:
            continue
        sentence, tokens, result = key[4:], kept[0], kept[1]
        steps = sp.token_steps(sentence, tokens)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                net, out, _ = done.value
                break
        sp.store(sentence, label, tokens, net, out)
        taught.append((sentence, decode(tokens), decode(result)))
    now = {s: decode(sp.start(s).forward(sp.key(s))) for s, _, _ in taught}      # from memory alone, after all of them are in
    print(f"{len(taught)} sentences carried over; from memory alone: {sum(now[s] == t for s, t, _ in taught)} say the teacher's words, "
          f"{sum(now[s] == r for s, _, r in taught)} say what they said before")
    for s, t, r in taught:
        if now[s] != t or now[s] != r:
            print(f"  differs: {s!r}: teacher {t!r}, before {r!r}, now {now[s]!r}")
    out = {}
    for name, m in (("tokens", sp.names.tokens), ("result", sp.names.result), ("project", sp.project)):
        out.update({name + "_W": m.W, name + "_P": m.P, name + "_S": m.S, name + "_writes": m.writes, name + "_covered": m.covered})
    np.savez(state / "words.tmp.npz", **out)
    os.replace(state / "words.tmp.npz", state / "words.npz")
    return 0


def _args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    return ap.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
