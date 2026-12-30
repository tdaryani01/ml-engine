"""Types linking-fact lessons into the running names window (Tk send), one sentence at a time. Changes nothing in the window."""
import sys, time, tkinter as tk
from pathlib import Path

D = Path(__file__).parent
import json
LIST = json.loads((D / "more.json").read_text())
LOG = "log_more.tsv"

import os, subprocess, threading


def watchdog():
    """It once hung for good while talking to the window. No new line logged for 20 minutes: die, and the unit starts it again."""
    start = time.time()
    while True:
        time.sleep(30)
        last = max(start, (D / LOG).stat().st_mtime if (D / LOG).exists() else 0)
        if time.time() - last > 1200:
            print("watchdog: nothing typed for 20 minutes, restarting", flush=True)
            os._exit(3)


threading.Thread(target=watchdog, daemon=True).start()
import faulthandler, signal; faulthandler.register(signal.SIGUSR1, all_threads=True)      # kill -USR1 shows where it is
r = tk.Tk(); r.withdraw()
mine = r.tk.call("tk", "appname")


def find():
    for a in sorted(r.winfo_interps()):      # the window is plain "tk": ask it first; a dead name left behind can hang a send
        if a != mine:
            try:
                if r.send(a, "wm title .").startswith("NAMES"):
                    return a
            except tk.TclError:
                pass
    raise SystemExit("the names window is not there")


app = find()


def ask(*words):
    """One command to the window with a time limit. An action (insert, invoke, delete) is never repeated: what it did is read back afterwards."""
    for _ in range(60):      # the window can be deaf for minutes while it saves its large memory
        try:
            p = subprocess.run([sys.executable, str(D / "send1.py"), *[str(w) for w in words]], capture_output=True, text=True, timeout=15)
            if p.returncode == 0:
                return p.stdout
        except subprocess.TimeoutExpired:
            pass
        if len(words) > 1 and words[1] in ("insert", "invoke", "delete"):
            print("no reply from the window to", words[1], flush=True)
            return ""
        time.sleep(3)
    raise SystemExit("the window does not answer")


def walk(w="."):
    yield w
    for c in r.tk.splitlist(ask("winfo", "children", w)):
        yield from walk(str(c))


paths = {}
for w in walk():
    paths.setdefault(ask("winfo", "class", w), w)
entry, button, chat = paths["Entry"], paths["Button"], paths["Text"]
CHATLOG = Path("~/pilot_tmp/draw/window_state_2026-12-27_names/chat.log")
N_STATE = CHATLOG.parent      # the same lines; the whole chat box is too big to fetch
text = lambda: CHATLOG.read_text().replace("\t", ": ").splitlines()
free = lambda: str(ask(entry, "cget", "-state")) == "normal" and str(ask(entry, "get")) == ""
idle = lambda: free() and not time.sleep(3) and free()      # Tk may hand back an object, not a str


def log(*f):
    with (D / LOG).open("a") as out:
        out.write("\t".join(str(x) for x in (time.strftime("%H:%M:%S"), *f)) + "\n")


done = {l.split("\t")[1] for l in (D / LOG).read_text().splitlines()} if (D / LOG).exists() else set()
results, gave_up, stopped = [], 0, "finished the whole plan"
try:
    FIRST = [(f"n{i}", k, s) for i, (k, s) in enumerate(json.loads((D / "first.json").read_text()))]
    # mixed: what is still to do from each list is spread evenly through the run, so it is never all drawings in a row; each list keeps its own order
    PLAY = [(f"g{i}", "game", "practise the number game") for i in range(20)]
    todo = []
    for part in (FIRST, [(n, k, s) for n, (k, s) in enumerate(LIST)], PLAY):
        left = [x for x in part if str(x[0]) not in done]
        todo += [((i + 0.5) / len(left), x) for i, x in enumerate(left)]
    for n, kind, sentence in [x for _, x in sorted(todo, key=lambda t: t[0])]:
        game = N_STATE / "game_on"      # a person is playing: wait, unless they walked away ten minutes ago
        while game.exists() and time.time() - game.stat().st_mtime < 600:
            time.sleep(10)
            (D / LOG).touch()      # waiting is not hanging
        import numpy as np      # stop before a memory is full: a full one reads garbage. 3900 of 4096 and 960 of 1024 are picked limits
        N = CHATLOG.parent
        used = int(np.load(N / "words.npz")["tokens_covered"]), int(sum(np.load(N / "skills.npz").get(k, 0) for k in ("covered", "more_covered")))
        if used[0] >= 3900 or used[1] >= 3900:
            stopped = f"stopped before a memory filled: sentences {used[0]} of 4096, skills {used[1]} of 4096"
            break
        stuck = 0
        while not idle():
            time.sleep(5)
            left = str(ask(entry, "get"))
            stuck = stuck + 5 if left and str(ask(entry, "cget", "-state")) == "normal" else 0
            if stuck >= 60 and left in {s for _, s in LIST}:      # a line of ours left unsent: clear it (never anyone else's typing)
                ask(entry, "delete", "0", "end")
        before = len(text())
        ask(entry, "insert", "0", sentence)
        ask(button, "invoke")
        t0 = waiting_since = time.time()
        pressed = False
        while True:
            time.sleep(3)
            if idle():
                break
            if str(ask(button, "cget", "-text")) != "Stop":
                waiting_since = time.time()
                if time.time() - t0 > 1500:
                    stopped = f"stopped at \"{sentence}\": still processing after 25 minutes"
                    raise SystemExit
            elif time.time() - waiting_since > 900:
                ask(button, "invoke")      # the window's own Stop: nothing is stored
                pressed = True
        new = text()[before:]
        said = [l.split(": ", 1)[1] for l in new if l.startswith("System says: ")]
        bad = [l for l in new if any(k in l for k in ("refused", "doesn't know", "Something broke", "stopped waiting", "I am still on"))]
        status = "failed" if bad else "ok" if any(("Learned " in l or "Done with " in l or "Tries so far" in l or "Worked out" in l) for l in new) else "unclear"
        asked = any("asking the teacher" in l for l in new)
        log(n, kind, sentence, status, "teacher" if asked else "memory", " / ".join(said), bad[0] if bad else "", round(time.time() - t0))
        gave_up = gave_up + 1 if pressed else 0
        if gave_up >= 3:
            stopped = f"stopped at \"{sentence}\": the teacher did not answer three times in a row"
            break
except SystemExit:
    if stopped == "finished the whole plan":
        stopped = "the window is gone"
except Exception as e:
    stopped = f"stopped: {type(e).__name__}: {e}"

print(stopped, "| typed", len((D / LOG).read_text().splitlines()), "of", len(LIST), flush=True)
