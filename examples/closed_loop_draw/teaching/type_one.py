import subprocess, sys, time
SEND = "~/pilot_tmp/steps_lessons_2026-12-28/send1.py"
def ask(*w): return subprocess.run([sys.executable, SEND, *map(str, w)], capture_output=True, text=True, timeout=30).stdout
def walk(w="."):
    yield w
    for c in ask("winfo", "children", w).split(): yield from walk(c)
paths = {}
for w in walk(): paths.setdefault(ask("winfo", "class", w), w)
entry, button = paths["Entry"], paths["Button"]
from pathlib import Path
CHAT = Path("~/pilot_tmp/draw/window_state_2026-12-27_names/chat.log")
start = len(CHAT.read_text(errors="replace"))
for _ in range(150):
    if f"You\t{sys.argv[1]}" in CHAT.read_text(errors="replace")[start:]: print("it is in the window"); break
    if ask(entry, "cget", "-state").strip() == "normal":
        ask(entry, "delete", "0", "end"); ask(entry, "insert", "0", sys.argv[1]); ask(button, "invoke")
    time.sleep(2)
else: raise SystemExit("could not get it into the window")
