"""Offline test of names (no window): asked by name, no picture. python -m examples.closed_loop_draw.names_run --memory-test <dir> --windows <trace.jsonl ...> --out <dir>"""
from __future__ import annotations

import argparse, copy, json
from pathlib import Path

import numpy as np

from examples.closed_loop_draw import fresh_window as F
from examples.closed_loop_draw import memory_run as M
from examples.closed_loop_draw import memory_weights as MW
from examples.closed_loop_draw.goal import TokenGoal
from examples.closed_loop_draw.name_sources import FileDropSource, StoreSource
from examples.closed_loop_draw.stroke_path import TokenPathFeedback
from src.closed_loop.memory import MemoryModel
from src.closed_loop.names import Labels, NameMemory, Plug

SEED, NAME_ROW, BANK_INIT = 1, 0, 0.02      # the window's blank copy; an unused command row; ConditioningBank's own init scale
PROJ_WIDTH, PROJ_SCALE = 1024, 0.5


def stall_gap(traces: list[str]) -> int:
    """The longest any run that did reach ever went without a new best, over the given window records."""
    worst = 0
    for path in traces:
        for line in open(path):
            r = json.loads(line)
            for arm in ("memory", "off"):
                if r[arm]["reached_at"] is None:
                    continue
                best, stall = r[arm]["fits"][0], 0
                for v in r[arm]["fits"][1:]:
                    if v < best:
                        best, stall = v, 0
                    else:
                        stall += 1
                        worst = max(worst, stall)
    return worst


class System:
    def __init__(self, spec: dict, out: Path, gap: int, *, name_width: int = M.EXACT_WIDTH) -> None:
        self.spec, self.gap = spec, gap
        cl = spec["cfg"]["closed_loop"]
        C, H, W = (int(x) for x in cl["canvas"])
        self.n_tok = int(cl["max_steps"]) * (int(spec["cfg"]["mhsa"]["action_dim"]) + 1)
        d_task = C * int(cl.get("target_pool", 7)) ** 2
        self.names = NameMemory(self.n_tok, width=name_width, scale=M.EXACT_SCALE, d_key=d_task)
        self.pictures = M.make_memory(d_task, self.n_tok, seed=SEED, exact=True)
        self.project: MemoryModel | None = None
        self.labels = Labels(out / "labels.json")
        self.blank_image = np.zeros((1, C, H, W), np.float32)

    def session(self, image=None):
        return F.make_session(self.spec, dict(M.CHANGES, memory_tokens=0), SEED, self.blank_image[0:1] if image is None else image)

    def start_from(self, s, code):
        blank = s.fork()
        if code is not None and self.project is not None:
            MW.start_from(s, blank, self.project.read(code))
        return blank

    def store_weights(self, s, blank, code):
        moved = MW.change(blank, s.fork())
        if self.project is None:
            self.project = MemoryModel(self.n_tok, moved.size, width=PROJ_WIDTH, scale=PROJ_SCALE, seed=SEED + 1, dtype=np.float32, exact=True)
        self.project.write(code, moved)

    # -- pictures, as the window does them ---------------------------------
    def picture(self, image, *, train: bool):
        s = self.session(image)
        task = s.app.actor._target_features(s._goal(s.train_command))[0].astype(np.float64)
        blank = self.start_from(s, self.pictures.read(task))
        fits = [s.fit() / F.TARGET]
        if train:
            while len(fits) <= F.BOUNDARIES and fits[-1] > 1.0:
                s.train(F.STEPS); fits.append(s.fit() / F.TARGET)
            out = M.end_output(s)
            self.pictures.write(task, out)
            self.store_weights(s, blank, out)
        s.close()
        return fits

    # -- a round by name: no picture anywhere ------------------------------
    def token_steps(self, label: int, tokens: np.ndarray, code, *, others: dict | None = None):
        """A round by name, one boundary per step: yields (curve, canvas) and returns the same as ``token_round``."""
        s = self.session()      # its picture is blank and is never read: every goal below is a TokenGoal
        actor = s.app.actor
        row = actor.conditioning.embeddings[NAME_ROW]
        row[...] = np.random.default_rng(2_000_003 + label).standard_normal(row.shape) * BANK_INIT      # the name, in the command slot
        blank = self.start_from(s, code)
        T = int(self.spec["cfg"]["closed_loop"]["max_steps"])
        y = np.asarray(tokens, np.float32).reshape(T, -1)
        ids = np.full(s.app.batch_size, NAME_ROW, dtype=np.int64)
        goal, one = TokenGoal(ids, np.repeat(y[None], len(ids), axis=0)), TokenGoal(ids[:1], y[None])
        s.app.trainer.feedback = TokenPathFeedback(s.app.encoder)

        def read():
            with s._evaluating():
                res = s.app.trainer.rollout_eval(goal=one)
            assert actor._goal_feat is None
            return np.concatenate([np.asarray(a, np.float32)[0] for a in res.actions]), res.extras["frames"][-1][0, 0]

        dist = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
        out, canvas = read()
        curve, canvases = [dist(out, tokens)], [canvas]
        self.strokes = out      # what it draws now, for showing at any size
        other = [min((dist(out, o) for o in others.values()), default=None) if others else None]
        best, stall = curve[0], 0
        yield curve, canvas
        while len(curve) <= F.BOUNDARIES and stall < self.gap:
            for _ in range(F.STEPS):
                s.app.trainer.rollout_train(goal=goal, lr=s.lr, apply_updates=True)
            out, canvas = read()
            self.strokes = out
            curve.append(dist(out, tokens)); canvases.append(canvas)
            other.append(min(dist(out, o) for o in others.values()) if others else None)
            if curve[-1] < best:
                best, stall = curve[-1], 0
            else:
                stall += 1
            yield curve, canvas
        return s, blank, out, curve, other, canvases

    def token_round(self, label: int, tokens: np.ndarray, code, *, others: dict | None = None):
        steps = self.token_steps(label, tokens, code, others=others)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def ask(self, word: str, plug: Plug, others: dict | None = None):
        """The loop. Returns a record; None for the round when the name is unknown and the plug has no answer."""
        label = self.labels.label(word)
        kept = self.names.read(label)
        if kept is None:
            tokens = plug.ask(word)
            if tokens is None:
                return dict(word=word, asked=True, ran=False, refused=plug.refused)
            code, asked = None, True
        else:
            tokens, code, asked = kept[0], kept[1], False
        s, blank, out, curve, other, canvases = self.token_round(label, tokens, code, others=others)
        self.names.write(label, tokens, out)      # latest replaces; nothing is chosen by how the round went
        self.store_weights(s, blank, out)
        s.close()
        return dict(word=word, asked=asked, ran=True, curve=curve, other=other, canvas_start=canvases[0], canvas_end=canvases[-1], tokens=tokens)

    def reteach(self, word: str, tokens: np.ndarray):
        label = self.labels.label(word)
        s, blank, out, curve, _, canvases = self.token_round(label, tokens, None)
        self.names.write(label, tokens, out)
        self.store_weights(s, blank, out)
        s.close()
        return curve


def pixel(sysm: System, image, canvas) -> float:
    s = sysm.session(image)
    g = s._goal(s.train_command)
    v = float(s.app.trainer.loss_fn.step_loss(np.repeat(canvas[None, None], len(g.target), axis=0), g, int(sysm.spec["cfg"]["closed_loop"]["max_steps"]) - 1)) / F.TARGET
    s.close()
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory-test", required=True, help="folder with session.json and changes/*.npz (solved rounds)")
    ap.add_argument("--windows", nargs="+", required=True, help="window trace.jsonl files the end-of-round rule is measured from")
    ap.add_argument("--drop", required=True, help="the file-drop folder")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D, out = Path(a.memory_test), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "labels.json").unlink(missing_ok=True)
    F.bootstrap_im2col_gemm_runtime()
    spec = json.loads((D / "session.json").read_text())
    gap = stall_gap(a.windows)
    say = lambda *x: print(*x, flush=True)
    say(f"a teaching round ends after {gap} boundaries without a new best (longest such stretch in a run that did reach), or at {F.BOUNDARIES}")

    Z = {n: np.load(D / "changes" / f"{n}.npz") for n in range(1, 211)}
    solved = [n for n in Z if Z[n]["fits"][-1] <= 1.0]
    words = [f"word{i}" for i in range(1, 7)]
    source_round = dict(zip(words, solved[:6]))
    image = {w: M.drawing(int(Z[n]["seed"])) for w, n in source_round.items()}
    store = {w: Z[n]["out"].astype(float).tolist() for w, n in source_round.items()}
    (out / "store.json").write_text(json.dumps(store))
    toks = {w: np.asarray(v, np.float32) for w, v in store.items()}
    system = System(spec, out, gap)

    # pictures first, the six the names' tokens came from (the closest possible clash) and two more
    pics = {**image, **{f"pic{i}": M.drawing(int(Z[n]["seed"])) for i, n in enumerate(solved[6:8], 1)}}
    for w, im in pics.items():
        system.picture(im, train=True)
    before = {w: system.picture(im, train=False)[0] for w, im in pics.items()}
    say("pictures stored; start fit from picture memory (x target):", {w: round(v, 2) for w, v in before.items()})

    plug = Plug(StoreSource(out / "store.json"), system.n_tok)
    kept_canvas = {}

    def show(tag, r, w):
        others = {k: v for k, v in toks.items() if k != w}
        c = r["curve"]
        say(f"{tag} {w}: asked the plug {r['asked']} | distance to its own tokens start {c[0]:.4f}, at 5/10/20 " + "/".join(f"{c[min(k, len(c) - 1)]:.4f}" for k in (5, 10, 20))
            + f", end {c[-1]:.4f} after {len(c) - 1} boundaries | nearest other name's tokens start {r['other'][0]:.3f}, end {r['other'][-1]:.3f}"
            + f" | pixel against its picture (eyes only) start {pixel(system, image[w], r['canvas_start']):.2f}x, end {pixel(system, image[w], r['canvas_end']):.2f}x")

    for w in words:
        r = system.ask(w, plug, {k: v for k, v in toks.items() if k != w}); show("TEACH", r, w)
    for w in words:
        r = system.ask(w, plug, {k: v for k, v in toks.items() if k != w}); show("RECALL", r, w)
    after = {w: system.picture(im, train=False)[0] for w, im in pics.items()}
    say("picture memory after all the name rounds, start fit:", {w: round(v, 2) for w, v in after.items()})

    n0 = (system.names.tokens.writes, system.names.result.writes, system.project.writes, system.pictures.writes)
    r = system.ask("never", plug)
    say("a name never taught, source says 'I don't know':", r, "| nothing written:", n0 == (system.names.tokens.writes, system.names.result.writes, system.project.writes, system.pictures.writes))
    bad = Plug(lambda w: [2.0] * system.n_tok, system.n_tok)
    say("tokens out of range:", system.ask("never2", bad))

    read_all = lambda: {w: system.names.read(system.labels.label(w)) for w in words}
    held = read_all()
    new_tokens = Z[solved[8]]["out"].astype(np.float32)
    system.reteach("word1", new_tokens)
    now = read_all()
    say("re-taught word1: it now holds the new tokens:", float(np.abs(now["word1"][0] - new_tokens).max()) < 1e-3,
        "| largest change in the other names' tokens / results:", max(float(np.abs(now[w][0] - held[w][0]).max()) for w in words[1:]), "/", max(float(np.abs(now[w][1] - held[w][1]).max()) for w in words[1:]))

    from examples.closed_loop_draw.env import require_scorable
    s = system.session()
    for label, goal in (("no goal", None), ("a goal with no picture and no tokens", type("G", (), {"target": None, "command_ids": np.zeros(1)})())):
        try:
            s.app.trainer.loss_fn.step_loss(np.zeros_like(system.blank_image), goal, 13); say("guard did NOT fire:", label)
        except ValueError as e:
            say("guard fired,", label, "->", e)
    s.close()

    drop = Plug(FileDropSource(a.drop), system.n_tok)
    r = system.ask("circle", drop)
    if not r["ran"]:
        say("circle from the file drop: refused or unknown:", r)
    else:
        c = r["curve"]
        say(f"TEACH circle (file drop): accepted | distance start {c[0]:.4f}, end {c[-1]:.4f} after {len(c) - 1} boundaries")
        r2 = system.ask("circle", drop)
        say(f"RECALL circle: start {r2['curve'][0]:.4f}, end {r2['curve'][-1]:.4f}")
        sx = system.session(); env = sx.app.env; env.reset(1)
        for row in r["tokens"].reshape(14, 5):
            written = env.step(row[None, :])
        np.savez(out / "circle.npz", written=written[0, 0], built=r["canvas_end"], recalled=r2["canvas_start"])
        sx.close()
    say("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
