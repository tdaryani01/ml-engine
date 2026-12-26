"""The memory-token test on copies (no window): every round the network is rebuilt as the same blank copy; only its reader (W_read and its Adam state) and the
memory model carry over. One stream per arm and per starting seed, in order, one JSON line per round.

    python memory_run.py --session session.json --rounds rounds.json --arm ARM --seed S --out FILE

``rounds.json`` is the list of drawings the test runs, in order: [{"seed": picture seed, "move": J, "move_seed": n, "group": label}]. ``group``, and the "least
similar task" of the far arm, are kept by this script to run and score the test; neither the memory model nor the network can read them.

Arms: blank (no slot), empty (a zero code), random (a new random code each round, as long and as strong as the memory's), far (the memory asked with the least similar task it
has been fed), real (the memory asked with this round's task).

With ``--route weights`` no arm has a token: the code goes through the network's own projection into starting weights (memory_weights.py), and the arms are
blank, random, far and real (a code of zero would be blank).

The task is the pooled target the goal adapter gets. The end output is what the network itself puts out at the end of the round: the actions of one pass without
dropout or update (the pass the fit is read from), flattened; not what the environment renders from them."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from examples.closed_loop_draw import fresh_window as F
from examples.closed_loop_draw.goal import DrawGoal
from src.closed_loop.memory import MemoryModel
from utils.conv_dispatch import bootstrap_im2col_gemm_runtime

EXACT_WIDTH, EXACT_SCALE = 4096, 1.0      # --memory-exact: distinct drawings must stay below the width (the window's list has about 2000); a moved drawing reads best here (error 0.27; 1024: 0.33)
MEMORY_WIDTH, MEMORY_SCALE = 1024, 2.0      # measured on the actions of 210 blank rounds, see the PR: own recall 106/210, a drawing moved by one pixel finds its source 85/210
CHANGES = dict(F.CHANGES, erase_on_full=False, move_on_full=True, adam_beta2=0.95)      # the move-don't-fade settings
ARMS = ("blank", "empty", "random", "far", "real")
READER = ("W", "_mW", "_vW", "_t")


def drawing(seed: int, move: float = 0.0, move_seed: int = 0) -> np.ndarray:
    """``fresh_window.drawing``; with ``move`` > 0 every point of it is moved by move x a normal draw (as the fork's near.py)."""
    if not move:
        return F.drawing(seed, 28, 28, 1)
    H = W = 28
    rng, jr = np.random.default_rng(seed), np.random.default_rng(move_seed)
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.zeros((H, W), dtype=np.float32)
    for _ in range(int(rng.integers(1, 4))):
        pts = rng.uniform(3, [H - 3, W - 3], size=(int(rng.integers(2, 4)), 2))
        pts = np.clip(pts + move * jr.standard_normal(pts.shape), 2, 25)
        for a, b in zip(pts[:-1], pts[1:]):
            d = b - a
            t = np.clip(((yy - a[0]) * d[0] + (xx - a[1]) * d[1]) / max(float(d @ d), 1e-6), 0.0, 1.0)
            img = np.maximum(img, np.clip(1.6 - np.hypot(yy - (a[0] + t * d[0]), xx - (a[1] + t * d[1])), 0.0, 1.0).astype(np.float32))
    return img[None, None]


def get_reader(actor) -> dict:
    return {n: (actor.reader._t if n == "_t" else np.array(getattr(actor.reader, n), copy=True)) for n in READER}


def put_reader(actor, saved: dict) -> None:
    for n in READER:
        if n == "_t":
            actor.reader._t = saved[n]
        else:
            getattr(actor.reader, n)[...] = saved[n]


def make_memory(d_task: int, d_out: int, *, seed: int, exact: bool) -> MemoryModel:
    width, scale = (EXACT_WIDTH, EXACT_SCALE) if exact else (MEMORY_WIDTH, MEMORY_SCALE)
    return MemoryModel(d_task, d_out, width=width, scale=scale, seed=seed, exact=exact)


def end_output(s) -> np.ndarray:
    c = s.train_command
    with s._evaluating():
        actions = s.app.trainer.rollout_eval(goal=DrawGoal(command_ids=s._ids[c][:1], target=s._target[c][:1])).actions
    return np.concatenate([np.asarray(a, dtype=np.float32)[0] for a in actions])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--rounds", required=True)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--route", choices=("token", "weights"), default="token")
    ap.add_argument("--memory-exact", action="store_true", help="the memory's write leaves earlier pairs exact (memory.py)")
    a = ap.parse_args()
    from examples.closed_loop_draw import memory_weights as MW
    weights = a.route == "weights"
    if weights and a.arm == "empty":
        ap.error("the weights route has no empty arm")
    project = None
    bootstrap_im2col_gemm_runtime()
    spec = json.loads(Path(a.session).read_text())
    changes = dict(CHANGES, memory_tokens=0 if a.arm == "blank" or weights else 1)
    memory: MemoryModel | None = None
    fed: list[np.ndarray] = []      # for the far arm's question only; this script's, not the memory's
    reader: dict | None = None
    noise = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.write_text("")
    for k, r in enumerate(json.loads(Path(a.rounds).read_text()), 1):
        target = drawing(r["seed"], r.get("move", 0.0), r.get("move_seed", 0))
        s = F.make_session(spec, changes, a.seed, target)      # the same blank copy every round
        actor = s.app.actor
        task = actor._target_features(s._goal(s.train_command))[0].astype(np.float64)
        d_code = int(spec["cfg"]["closed_loop"]["max_steps"]) * int(actor.action_dim)
        if memory is None:
            memory = make_memory(task.size, d_code, seed=a.seed, exact=a.memory_exact)
        if actor.reader is not None:
            if reader is not None:
                put_reader(actor, reader)
            code = None
            if memory.writes:      # nothing remembered yet: no token
                if a.arm == "real":
                    code = memory.read(task)
                elif a.arm == "far":
                    code = memory.read(max(fed, key=lambda q: float(((q - task) ** 2).sum())))
                elif a.arm == "random":
                    code = noise.uniform(-1.0, 1.0, d_code).astype(np.float32)
                    code *= np.float32(np.linalg.norm(memory.read(task)) / np.linalg.norm(code))      # as strong as a real code, or it is a different test
                else:
                    code = np.zeros(d_code, dtype=np.float32)
            actor.memory_code = code
        if weights:
            blank = s.fork()
            code = None
            if a.arm != "blank" and memory.writes:
                if a.arm == "real":
                    code = memory.read(task)
                elif a.arm == "far":
                    code = memory.read(max(fed, key=lambda q: float(((q - task) ** 2).sum())))
                else:
                    code = noise.uniform(-1.0, 1.0, d_code).astype(np.float32)
                    code *= np.float32(np.linalg.norm(memory.read(task)) / np.linalg.norm(code))
                MW.start_from(s, blank, project.read(code))
        fits = [float(s.fit()) / F.TARGET]
        while fits[-1] > 1.0 and len(fits) <= F.BOUNDARIES:
            s.train(F.STEPS)
            fits.append(float(s.fit()) / F.TARGET)
        out_now = end_output(s)
        memory.write(task, out_now)
        if weights and a.arm != "blank":
            moved = MW.change(blank, s.fork())
            if project is None:
                project = MW.projection(d_code, moved.size, seed=a.seed + 1)
            project.write(out_now, moved)
        fed.append(task)
        line = dict(k=k, arm=a.arm, seed=a.seed, group=r.get("group"), picture_seed=r["seed"], move=r.get("move", 0.0),
                    reached_at=next((i for i, v in enumerate(fits) if v <= 1.0), None), fits=fits)
        if actor.reader is not None:
            reader = get_reader(actor)
            line.update(reader_steps=reader["_t"], reader_size=float(np.linalg.norm(reader["W"])))
        with out.open("a") as f:
            f.write(json.dumps(line) + "\n")
        s.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
