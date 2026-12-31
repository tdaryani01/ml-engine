"""The math world the loop plays in: two kinds of problem, the frozen weights, and her held skills. Everything about numbers lives here."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
from src.closed_loop import skills as S
from gru import GruActor

PLACES, GUESSES, HIDDEN = 7, 10, 128      # GUESSES: the game's limit; set to None for no limit
SAFETY = 10000      # with no limit, only so that a run cannot hang: not a rule of the game, and counted when hit
WEIGHTS = 2 ** np.arange(PLACES - 1, -1, -1)
KEPT = [{2, 7}, {3, 5}, {6, 4}, {8, 3}, {9, 6}]      # the owner's five sums: never practised or tested
KIND = {"number game": 1, "take-away": 2}
UNSEEN = ((20, 80), (0, 100))
EXCLUDED = {"guess": "halving found earlier with our code", "root": "person-written steps", "name-it": "three inputs, tries candidates",
            "column": "three inputs", "less": "three inputs"}


def bits(n):
    return ((np.asarray(n)[:, None] & WEIGHTS) > 0).astype(np.float32)


def held_skills(path):
    """(memory, {name: number of inputs}) for every held skill a sentence can reach, minus the excluded ones."""
    memory = S.SkillMemory()
    memory.load(path)
    pool = {}
    for name, cells in memory.shapes():
        holes = len({c for c in cells if c >= S.HOLE})
        if name not in EXCLUDED and holes in (1, 2):
            pool[name] = holes
    return memory, dict(sorted(pool.items()))


CHECKED = {"add calls": 0, "subtract calls": 0, "refused": 0}


def _kept(skill, x, y):
    """Would this call work out one of the five kept-back pairs, as a sum or as its take-away, in either order?"""
    return ({x, y} if skill == "add" else {min(x, y), abs(x - y)}) in KEPT


_frame = S._frame


def _guarded_frame(skill, inputs, out=S.NO_SLOT):
    """Every add and subtract a run starts, at any depth (multiply adds, divide subtracts), is checked first."""
    if skill in ("add", "subtract"):
        texts = [inputs.get(0), inputs.get(1)]
        CHECKED[f"{skill} calls"] += 1
        if all(t is not None and str(t).isdigit() for t in texts) and _kept(skill, int(texts[0]), int(texts[1])):
            CHECKED["refused"] += 1
            raise S._Stop("a kept-back pair")
    return _frame(skill, inputs, out)


S._frame = _guarded_frame


def skill_runner(memory):
    def run(skill, texts):
        try:
            state = S.start(skill, list(texts))
        except S._Stop:
            return None
        rep = S.step_on(memory, state)
        return rep.get("value") if rep["state"] == "done" else None
    return run


class MathWorld:
    def __init__(self, weights_path, seed):
        self.actor = GruActor(4 + 7 + 7 + 7 + 2 + 7 + 7 + 1, 2, HIDDEN, seed=seed)
        saved, now = np.load(weights_path), self.actor.state_arrays()
        assert set(saved.files) == set(now)
        for k in now:
            now[k][...] = saved[k]
        self.rng = np.random.default_rng(1000 + seed)
        self.seed, self.n_cases, self.new_games, self.replays, self.used = seed, 0, 0, 0, set()
        self.stopped, self._turns = 0, {}

    def make(self, tag, a, b, secret):
        self.n_cases += 1
        return {"tag": tag, "a": int(a), "b": int(b), "secret": int(secret), "draw": self.seed * 10**7 + self.n_cases}

    def new_cases(self, tag, n):
        out = []
        while len(out) < n:
            if tag == "number game":
                lo, hi = sorted(int(x) for x in self.rng.integers(0, 101, 2))
                if hi - lo < 10 or (lo, hi) in UNSEEN:
                    continue
                out.append(self.make(tag, lo, hi, self.rng.integers(lo, hi + 1)))
            else:
                a = int(self.rng.integers(0, 101))
                b = int(self.rng.integers(0, a + 1))
                if {b, a - b} in KEPT:
                    continue
                out.append(self.make(tag, a, b, a - b))
        self.used |= {(c["tag"], c["a"], c["b"], c["secret"]) for c in out}
        return out

    def test_cases(self, tag, n, lo=None, hi=None):
        rng, out = np.random.default_rng(777), []
        while len(out) < n:
            if tag == "number game":
                a, b = lo, hi
                s = int(rng.integers(lo, hi + 1))
            else:
                a = int(rng.integers(0, 101))
                b = int(rng.integers(0, a + 1))
                s = a - b
                if {b, a - b} in KEPT or (tag, a, b, s) in self.used:
                    continue
            out.append(self.make(tag, a, b, s))
        return out

    def _say_number(self, obs_head, last, heard, noise, forced=None):
        """Seven places through the weights. ``forced``: the number to say on each row, or -1 to say the weights' own."""
        n = len(noise)
        saying = np.zeros((n, PLACES), np.float32)
        for pos in range(PLACES):
            obs = np.concatenate([obs_head, last, heard, saying, np.tile(np.eye(PLACES, dtype=np.float32)[pos], (n, 1)), np.zeros((n, 1), np.float32)], 1)
            z = self.actor.act(obs).astype(np.float64)
            self.actor._cache = []
            p1 = 1.0 / (1.0 + np.exp(np.clip(z[:, 0] - z[:, 1], -50, 50)))
            bit = (noise[:, pos] < p1).astype(np.float32)
            if forced is not None:
                bit = np.where(forced >= 0, (forced & WEIGHTS[pos]) > 0, bit).astype(np.float32)
            saying[:, pos] = bit
        return saying

    def play(self, cases, speak, replay=False):
        n = len(cases)
        if replay:
            self.replays += n
        else:
            self.new_games += n
        limit = SAFETY if GUESSES is None else GUESSES
        kind = np.array([KIND[c["tag"]] for c in cases])
        head = np.concatenate([np.eye(4, dtype=np.float32)[kind], bits([c["a"] for c in cases]), bits([c["b"] for c in cases])], 1)
        rngs = [np.random.default_rng(c["draw"]) for c in cases]      # one stream a case, seven draws a guess
        self.actor.reset(n, None, 0)
        last, heard = np.zeros((n, PLACES), np.float32), np.zeros((n, 2), np.float32)
        out = [{"case": c, "tag": c["tag"], "shown": [str(c["a"]), str(c["b"])], "turns": [], "cost": 0, "solved": False} for c in cases]
        histories = [[] for _ in cases]
        rows = np.arange(n)      # the games still going; only these are carried through the weights
        for turn in range(limit):
            if not len(rows):
                break
            noise = np.stack([rngs[i].random(PLACES) for i in rows])
            forced = np.full(len(rows), -1)
            for k, i in enumerate(rows):
                text = speak(out[i]["tag"], out[i]["shown"], histories[i])
                if text is not None and text.isdigit() and int(text) < 2 ** PLACES:
                    forced[k] = int(text)
            h = self.actor.h.copy()
            own_bits = self._say_number(head[rows], last[rows], heard[rows], noise)      # what the weights would say here
            own = (own_bits @ WEIGHTS).astype(int)
            said = own_bits
            if (forced >= 0).any():
                self.actor.h = h
                said = self._say_number(head[rows], last[rows], heard[rows], noise, forced)
            number = (said @ WEIGHTS).astype(int)
            going = np.ones(len(rows), bool)
            for k, i in enumerate(rows):
                g = out[i]
                t, p = cases[i]["secret"], int(number[k])
                word = "right" if p == t else "higher" if t > p else "lower"
                key = (p, word, forced[k] >= 0, int(own[k]))
                made = self._turns.get(key)
                if made is None:      # the same choice is kept once, however often it happens
                    made = self._turns[key] = (str(p), word, "hypothesis" if key[2] else "weights", str(key[3]))
                g["turns"].append(made)
                histories[i].append(made[:2])
                if p == t:
                    g["solved"] = True
                    going[k] = False
                else:
                    g["cost"] += 1
                    heard[i] = (t > p, t < p)
                    last[i] = said[k]
            rows, self.actor.h = rows[going], self.actor.h[going]
        if GUESSES is None:
            self.stopped += len(rows)
        return out
