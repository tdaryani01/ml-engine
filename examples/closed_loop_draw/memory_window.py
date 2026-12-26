"""The memory window: every round two copies of the same blank network learn the next drawing of the list, one with the memory on and one with it off, until each
reaches the target or 80 boundaries. Only the memory model and the reader (W_read and its Adam state) carry over from round to round; they are saved in
<state>/memory.npz after every round, so a restart goes on from there. Each finished round is a line of <state>/rounds.log and <state>/trace.jsonl.

    python -m examples.closed_loop_draw.memory_window --session session.json --rounds rounds.json --state DIR [--headless --count N]

``rounds.json`` is from memory_rounds.py. Its group (new, seen again, moved) labels the lines here; neither the memory model nor the network reads it."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from examples.closed_loop_draw import fresh_window as F
from examples.closed_loop_draw import memory_run as M
from src.closed_loop.memory import MemoryModel
from utils.conv_dispatch import bootstrap_im2col_gemm_runtime

ARMS = ("memory", "off")
SEED = 1      # the one blank copy of every round
GROUP = {"new": "new drawing", "seen": "seen before", "near": "moved about 1 px"}


class Round:
    def __init__(self, run: "Runner", n: int) -> None:
        r = run.rounds[n - 1]
        self.n, self.group, self.picture_seed = n, r["group"], r["seed"]
        self.target = M.drawing(r["seed"], r.get("move", 0.0), r.get("move_seed", 0))
        self.s = {arm: F.make_session(run.spec, dict(M.CHANGES, memory_tokens=int(arm == "memory")), SEED, self.target) for arm in ARMS}
        s = self.s["memory"]
        actor = s.app.actor
        self.task = actor._target_features(s._goal(s.train_command))[0].astype(np.float64)
        if run.reader is not None:
            M.put_reader(actor, run.reader)
        actor.memory_code = run.memory.read(self.task)      # None until something is remembered: then no token
        self.fit = {arm: [float(self.s[arm].fit())] for arm in ARMS}
        self.canvas = {arm: np.array(self.s[arm].canvas(), copy=True) for arm in ARMS}
        self.k, self.t0 = 0, time.time()

    def reached(self, arm: str) -> int | None:
        return next((i for i, v in enumerate(self.fit[arm]) if v <= F.TARGET), None)

    @property
    def done(self) -> bool:
        return self.k >= F.BOUNDARIES or all(self.reached(a) is not None for a in ARMS)

    def boundary(self) -> None:
        self.k += 1
        for arm in ARMS:
            if self.reached(arm) is None:
                self.s[arm].train(F.STEPS)
                self.fit[arm].append(float(self.s[arm].fit()))
                self.canvas[arm] = np.array(self.s[arm].canvas(), copy=True)


class Runner:
    def __init__(self, a: argparse.Namespace) -> None:
        self.spec = json.loads(Path(a.session).read_text())
        self.rounds = json.loads(Path(a.rounds).read_text())
        self.state = Path(a.state)
        self.state.mkdir(parents=True, exist_ok=True)
        cl = self.spec["cfg"]["closed_loop"]
        C, H, W = (int(x) for x in cl["canvas"])
        d_code = int(cl["max_steps"]) * (int(self.spec["cfg"]["mhsa"]["action_dim"]) + int(bool(cl.get("stroke_ink"))))
        pool = int(cl.get("target_pool", 7))
        self.memory = MemoryModel(C * pool * pool, d_code, width=M.MEMORY_WIDTH, scale=M.MEMORY_SCALE, seed=SEED)
        self.reader: dict | None = None
        self.n, self.hits, self.total = 0, {a_: 0 for a_ in ARMS}, 0
        saved = self.state / "memory.npz"
        if saved.exists():
            z = np.load(saved)
            self.n, self.memory.writes = int(z["n"]), int(z["writes"])
            self.memory.W[...] = z["memory_W"]
            self.reader = {k: (int(z[k]) if k == "_t" else z[k]) for k in M.READER}
            for line in (self.state / "trace.jsonl").read_text().splitlines():
                r = json.loads(line)
                if r["round"] <= self.n:
                    self.total += 1
                    for arm in ARMS:
                        self.hits[arm] += r[arm]["reached_at"] is not None
        self.round: Round | None = None

    def start(self) -> bool:
        if self.n >= len(self.rounds):
            return False
        self.round = Round(self, self.n + 1)
        return True

    def finish(self) -> str:
        rd = self.round
        s = rd.s["memory"]
        self.memory.write(rd.task, M.end_output(s))
        self.reader = M.get_reader(s.app.actor)
        self.n, self.total = rd.n, self.total + 1
        rec = dict(round=rd.n, group=rd.group, picture_seed=rd.picture_seed, secs=round(time.time() - rd.t0, 1), reader_steps=self.reader["_t"])
        parts = []
        for arm in ARMS:
            f, at = rd.fit[arm], rd.reached(arm)
            rec[arm] = dict(fits=f, best=min(f), reached_at=at)
            self.hits[arm] += at is not None
            parts.append(f"memory {'on' if arm == 'memory' else 'off'}: best {min(f) / F.TARGET:.2f}x, " + (f"reached at boundary {at}" if at is not None else "not reached"))
        line = f"round {rd.n} ({GROUP[rd.group]}) | " + " | ".join(parts) + f" | reached so far on {self.hits['memory']} off {self.hits['off']} of {self.total} | {rec['secs']:.0f}s"
        with (self.state / "trace.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        with (self.state / "rounds.log").open("a") as f:
            f.write(line + "\n")
        tmp = self.state / "memory.tmp.npz"
        np.savez(tmp, n=self.n, writes=self.memory.writes, memory_W=self.memory.W, **self.reader)
        tmp.replace(self.state / "memory.npz")
        print(line, flush=True)
        for x in rd.s.values():
            x.close()
        self.round = None
        return line


def window(run: Runner) -> None:
    import tkinter as tk

    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    root = tk.Tk()
    root.title("MEMORY: the same blank network with and without memory. Left target, middle memory on, right memory off")
    fig = Figure(figsize=(9.6, 4.2), dpi=100)
    axes = [fig.add_subplot(1, 3, i) for i in (1, 2, 3)]
    ims = []
    for ax, title in zip(axes, ("Target", "Memory on", "Memory off")):
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ims.append(ax.imshow(np.zeros((28, 28)), cmap="gray", vmin=0, vmax=1, interpolation="nearest"))
    head = tk.StringVar(value="starting")
    last = tk.StringVar(value="")
    tk.Label(root, textvariable=head, font=("TkDefaultFont", 12, "bold")).pack(pady=(6, 0))
    tk.Label(root, textvariable=last).pack()
    view = FigureCanvasTkAgg(fig, master=root)
    view.get_tk_widget().pack(fill="both", expand=True)

    def show() -> None:
        rd = run.round
        head.set(f"round {rd.n} ({GROUP[rd.group]}), boundary {rd.k} of {F.BOUNDARIES}   |   reached so far: on {run.hits['memory']}, off {run.hits['off']}, of {run.total}")
        ims[0].set_data(np.clip(rd.target[0, 0], 0, 1))
        for ax, im, arm in zip(axes[1:], ims[1:], ARMS):
            im.set_data(np.clip(np.asarray(rd.canvas[arm]).reshape(-1, 28, 28)[0], 0, 1))
            at = rd.reached(arm)
            ax.set_xlabel(f"now {rd.fit[arm][-1] / F.TARGET:.2f}x target\nbest {min(rd.fit[arm]) / F.TARGET:.2f}x" + (f"\nREACHED at boundary {at}" if at is not None else "\n "), fontsize=9)
        fig.tight_layout()
        view.draw()

    def tick() -> None:
        if run.round is None:
            if not run.start():
                head.set("the drawing list is finished")
                return
        elif run.round.done:
            last.set(run.finish())
            root.after(100, tick)
            return
        else:
            run.round.boundary()
        show()
        root.after(2000 if run.round.done else 10, tick)

    root.after(200, tick)
    root.mainloop()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--rounds", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--count", type=int, default=0, help="headless: stop after this many rounds (0 = the whole list)")
    a = ap.parse_args()
    bootstrap_im2col_gemm_runtime()
    run = Runner(a)
    if not a.headless:
        window(run)
        return 0
    n = 0
    while (not a.count or n < a.count) and run.start():
        while not run.round.done:
            run.round.boundary()
        run.finish()
        n += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
