"""Re-ask every sentence a copy of the window's memories holds, practising from memory as the window does, and store nothing. argv: state dir, part, parts."""
import json
import sys
from pathlib import Path

from examples.closed_loop_draw import fresh_window as F
from examples.closed_loop_draw.names_run import System
from examples.closed_loop_draw.names_window import WIDTH, Talk
from examples.closed_loop_draw.say_codec import decode
from examples.closed_loop_draw.speech import Speech

F.bootstrap_im2col_gemm_runtime()
state, part, parts = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
spec, gap = json.loads((state / "session.json").read_text()), json.loads((state / "stall_gap.json").read_text())
system = System(spec, state, gap, name_width=WIDTH)
speech = Speech(system.n_tok, gap)
reader = type("Reader", (), {"state": state, "_parts": Talk._parts})()
Talk._load(reader, speech, "words")
held = [(w[4:], i) for w, i in system.labels.words.items() if w.startswith("say:") and speech.names.taught(i)]
n = right = 0
for sentence, label in held[part::parts]:
    tokens, _ = speech.names.read(label)
    steps = speech.token_steps(sentence, tokens)
    try:
        while True:
            next(steps)
    except StopIteration as done:
        out = done.value[1]
    n += 1
    right += decode(out) == decode(tokens)
    if decode(out) != decode(tokens):
        print("MISS", repr(sentence), "taught", repr(decode(tokens)), "said", repr(decode(out)), flush=True)
    if n % 50 == 0:
        print("so far", right, "of", n, flush=True)
print("DONE", right, "of", n, "held in all", len(held), flush=True)
