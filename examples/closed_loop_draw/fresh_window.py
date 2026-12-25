"""A window that runs the louder-number test as it was tested: every round a FRESH model on the next drawing of the list, rate x1, no moves, until the fit reaches
the target or 80 boundaries (a boundary = 10 training steps). Two models learn each drawing from the same seed: the one with the changes, and the plain one
(today's code). Nothing is carried from round to round. Every finished round is one line of <state>/trace.jsonl and of <state>/rounds.log; a restart goes on
after the last finished round.

    python fresh_window.py --session session.json --seeds picture_seeds_200.txt --state DIR [--headless --rounds N]

``session.json`` = {"cfg": the session config, "shape": train command, "val": val command}."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from examples.closed_loop_draw.session import build_brain_session
from utils.conv_dispatch import bootstrap_im2col_gemm_runtime

TARGET = 0.00075
BOUNDARIES = 80
STEPS = 10
RATE = 0.0005
SEED_BASE = 7000
CHANGES = dict(stroke_number_amp=3.0, own_stroke_memory=True, learn_stroke_path=True, erase_on_full=True, continuity_weight=0.0)
ARMS = ("new", "plain")


def drawing(seed: int, H: int, W: int, C: int) -> np.ndarray:
    """The window's random drawing (interactive.DrawInteractiveApp._random_target): one to three strokes of 2-3 px."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.zeros((H, W), dtype=np.float32)
    for _ in range(int(rng.integers(1, 4))):
        pts = rng.uniform(3, [H - 3, W - 3], size=(int(rng.integers(2, 4)), 2))
        for a, b in zip(pts[:-1], pts[1:]):
            d = b - a
            t = np.clip(((yy - a[0]) * d[0] + (xx - a[1]) * d[1]) / max(float(d @ d), 1e-6), 0.0, 1.0)
            dist = np.hypot(yy - (a[0] + t * d[0]), xx - (a[1] + t * d[1]))
            img = np.maximum(img, np.clip(1.6 - dist, 0.0, 1.0).astype(np.float32))
    return np.repeat(img[None, None, :, :], C, axis=1)


def make_session(spec: dict, changes: dict, seed: int, target: np.ndarray):
    cfg = json.loads(json.dumps(spec["cfg"]))
    cfg["closed_loop"].update(changes)
    s = build_brain_session(cfg, seed, int(spec["shape"]), int(spec["val"]), target)
    for name, value in (("set_weight_decay", 0.0), ("set_l1", 0.0), ("set_dropout", 0.0), ("set_input_clip", None)):
        getattr(s, name)(value)
    s.set_lr(RATE)
    return s


class Round:
    def __init__(self, spec: dict, n: int, picture_seed: int) -> None:
        C, H, W = (int(x) for x in spec["cfg"]["closed_loop"]["canvas"])
        self.n, self.picture_seed, self.seed = n, picture_seed, SEED_BASE + n
        self.target = drawing(picture_seed, H, W, C)
        self.name = "mine_" + hashlib.sha256(np.ascontiguousarray(self.target).tobytes()).hexdigest()[:8]
        self.s = {arm: make_session(spec, CHANGES if arm == "new" else {}, self.seed, self.target) for arm in ARMS}
        self.fit = {arm: [float(self.s[arm].fit())] for arm in ARMS}
        self.canvas = {arm: np.array(self.s[arm].canvas(), copy=True) for arm in ARMS}
        self.k, self.t0 = 0, time.time()

    def reached(self, arm: str) -> int | None:
        return next((i for i, v in enumerate(self.fit[arm]) if v <= TARGET), None)

    @property
    def done(self) -> bool:
        return self.k >= BOUNDARIES or all(self.reached(a) is not None for a in ARMS)

    def boundary(self) -> None:
        self.k += 1
        for arm in ARMS:
            if self.reached(arm) is None:      # a model that reached the target stops there
                self.s[arm].train(STEPS)
                self.fit[arm].append(float(self.s[arm].fit()))
                self.canvas[arm] = np.array(self.s[arm].canvas(), copy=True)

    def record(self) -> dict:
        r = dict(round=self.n, drawing=self.name, picture_seed=self.picture_seed, model_seed=self.seed, target=TARGET, secs=round(time.time() - self.t0, 1))
        for arm in ARMS:
            f = self.fit[arm]
            r[arm] = dict(fits=f, best=min(f), best_at=int(np.argmin(f)), reached_at=self.reached(arm), boundaries=len(f) - 1)
        return r

    def close(self) -> None:
        for s in self.s.values():
            s.close()


class Runner:
    def __init__(self, a: argparse.Namespace) -> None:
        self.spec = json.loads(Path(a.session).read_text())
        self.seeds = [int(x) for x in Path(a.seeds).read_text().split()]
        self.state = Path(a.state)
        (self.state / "drawings").mkdir(parents=True, exist_ok=True)
        (self.state / "canvases").mkdir(exist_ok=True)
        self.trace = self.state / "trace.jsonl"
        done = [json.loads(x) for x in self.trace.read_text().splitlines()] if self.trace.exists() else []
        self.n = done[-1]["round"] if done else 0
        self.total = len(done)
        self.hits = {arm: sum(r[arm]["reached_at"] is not None for r in done) for arm in ARMS}
        self.round: Round | None = None

    def start(self) -> bool:
        if self.n >= len(self.seeds):
            return False
        self.n += 1
        self.round = Round(self.spec, self.n, self.seeds[self.n - 1])
        np.save(self.state / "drawings" / f"{self.round.name}.npy", self.round.target)
        return True

    def finish(self) -> str:
        rd = self.round
        r = rd.record()
        np.savez(self.state / "canvases" / f"round_{rd.n}.npz", target=rd.target, **rd.canvas)
        with self.trace.open("a") as f:
            f.write(json.dumps(r) + "\n")
        self.total += 1
        parts = []
        for arm in ARMS:
            self.hits[arm] += r[arm]["reached_at"] is not None
            at = r[arm]["reached_at"]
            parts.append(f"{arm}: best {r[arm]['best'] / TARGET:.2f}x target, " + (f"reached at boundary {at}" if at is not None else "not reached"))
        line = f"round {rd.n} {rd.name} | " + " | ".join(parts) + f" | reached so far new {self.hits['new']} plain {self.hits['plain']} of {self.total} | {r['secs']:.0f}s"
        with (self.state / "rounds.log").open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)
        rd.close()
        self.round = None
        return line


def window(run: Runner) -> None:
    import tkinter as tk

    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    root = tk.Tk()
    erase = "" if CHANGES["erase_on_full"] else ", ERASE OFF"
    if CHANGES.get("move_on_full"):
        erase = ", MOVE DON'T FADE + SHORT ADAM"
    root.title(f"LOUDER STROKE NUMBER + FIXES{erase}: fresh model each round, no kicks. Left target, middle new code, right plain")
    fig = Figure(figsize=(9.6, 4.2), dpi=100)
    axes = [fig.add_subplot(1, 3, i) for i in (1, 2, 3)]
    ims = []
    for ax, title in zip(axes, ("Target", "New code", "Plain (today's code)")):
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
        head.set(f"round {rd.n}, boundary {rd.k} of {BOUNDARIES}   |   reached so far: new {run.hits['new']}, plain {run.hits['plain']}, of {run.total}")
        ims[0].set_data(np.clip(rd.target[0, 0], 0, 1))
        for ax, im, arm in zip(axes[1:], ims[1:], ARMS):
            im.set_data(np.clip(rd.canvas[arm][0, 0] if rd.canvas[arm].ndim == 4 else rd.canvas[arm].reshape(28, 28), 0, 1))
            at = rd.reached(arm)
            ax.set_xlabel(f"now {rd.fit[arm][-1] / TARGET:.2f}x target\nbest {min(rd.fit[arm]) / TARGET:.2f}x" + (f"\nREACHED at boundary {at}" if at is not None else "\n "), fontsize=9)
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
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--rounds", type=int, default=0, help="headless: stop after this many rounds (0 = the whole list)")
    ap.add_argument("--erase-off", action="store_true", help="the new-code model runs without erase_on_full; everything else as usual")
    ap.add_argument("--move-dont-fade", action="store_true", help="the new-code model runs with erase_on_full off, move_on_full on and Adam beta2 0.95")
    a = ap.parse_args()
    if a.move_dont_fade:
        CHANGES.update(erase_on_full=False, move_on_full=True, adam_beta2=0.95)
    if a.erase_off:
        CHANGES["erase_on_full"] = False
    bootstrap_im2col_gemm_runtime()
    run = Runner(a)
    if not a.headless:
        window(run)
        return 0
    n = 0
    while (not a.rounds or n < a.rounds) and run.start():
        while not run.round.done:
            run.round.boundary()
        run.finish()
        n += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
