"""Guess the number (0..50). The system is given the rules only: where the number can still be after "higher" or "lower". Where to guess it is
never told; it learns that from how many tries its own games took.

What it learned sits in an exact ``MemoryModel``: asked with how many numbers are still possible, it gives back, for each place it could guess, the
tries it expects to need from there. Nothing here knows about halving."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.closed_loop.memory import MemoryModel

LOW, HIGH = 0, 50
N = HIGH - LOW + 1
WIDTH = 128      # memory size; it only ever holds one entry for each count 1..N


class Guesser:
    def __init__(self, path: str | Path | None = None, seed: int = 0) -> None:
        self.path = Path(path) if path else None
        self.rng = np.random.default_rng(seed)
        self.memory = MemoryModel(N, 2 * N, width=WIDTH, scale=1.0, seed=7, exact=True)      # out: expected tries, then times tried
        self.games = 0
        if self.path and self.path.exists():
            z = np.load(self.path)
            for k in ("W", "P", "S"):
                getattr(self.memory, k)[...] = z[k]
            self.memory.writes, self.memory.covered, self.games = int(z["writes"]), int(z["covered"]), int(z["games"])

    def save(self) -> None:
        if self.path:
            tmp = self.path.with_suffix(".tmp.npz")
            np.savez(tmp, W=self.memory.W, P=self.memory.P, S=self.memory.S, writes=self.memory.writes, covered=self.memory.covered, games=self.games)
            tmp.replace(self.path)

    def _recall(self, left: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = np.zeros(N)
        key[left - 1] = 1.0
        kept = self.memory.read(key) if self.memory.writes and self.memory.covers(key) else np.zeros(2 * N)
        kept = np.asarray(kept, np.float64)
        return key, kept[:N].copy(), np.rint(kept[N:]).copy()

    def place(self, left: int) -> int:
        """Which of the ``left`` numbers still possible to guess (0 = the lowest): an untried place first, else the one expected to finish soonest."""
        _, tries, times = self._recall(left)
        open_ = np.flatnonzero(times[:left] == 0)
        if len(open_):
            return int(self.rng.choice(open_))
        best = np.flatnonzero(tries[:left] <= tries[:left].min() + 1e-9)
        return int(self.rng.choice(best))

    def learn(self, left: int, place: int, after: int) -> None:
        """A guess was made; ``after`` numbers are still possible (0 = it was right). The estimate for that place moves toward 1 + the best from there."""
        rest = 0.0
        if after:
            _, tries, times = self._recall(after)
            seen = tries[:after][times[:after] > 0]
            rest = float(seen.min()) if len(seen) else 0.0      # never met: hopeful, so it gets tried
        key, tries, times = self._recall(left)
        times[place] += 1
        tries[place] += (1.0 + rest - tries[place]) / times[place] ** 0.7      # newer games count more, since later counts get better known
        self.memory.write(key, np.concatenate([tries, times]))

    @staticmethod
    def narrowed(low: int, high: int, guess: int, answer: str) -> tuple[int, int]:
        return (guess + 1, high) if answer == "higher" else (low, guess - 1)

    def play(self, secret: int, *, learn: bool = True) -> list[int]:
        low, high, made = LOW, HIGH, []
        while True:
            left = high - low + 1
            place = self.place(left)
            guess = low + place
            made.append(guess)
            if guess != secret:
                low, high = self.narrowed(low, high, guess, "higher" if secret > guess else "lower")
            if learn:
                self.learn(left, place, 0 if guess == secret else high - low + 1)
            if guess == secret:
                self.games += int(learn)
                return made

    def why(self, low: int, high: int, place: int) -> str:
        """In words, what the choice of ``low + place`` rested on: what it expects from there, and the other places it compared."""
        left = high - low + 1
        if left == 1:
            return "only one number is left"
        _, tries, times = self._recall(left)
        if times[place] == 0:
            return f"never tried this spot with {left} numbers left, so trying it to find out"
        others = [i for i in np.argsort(tries[:left], kind="stable") if times[i] > 0 and i != place][:2]
        text = f"from here it expects {tries[place]:.1f} more tries (tried {int(times[place])} times)"
        if others:
            text += "; next best " + ", ".join(f"{low + i} at {tries[i]:.1f}" for i in others)
        return text

    def show(self, secret: int) -> list[str]:
        """One game played for the person watching, without learning: each guess, why, and what came back."""
        low, high, lines = LOW, HIGH, []
        while True:
            place = self.place(high - low + 1)
            guess = low + place
            answer = "yes" if guess == secret else "higher" if secret > guess else "lower"
            lines.append(f"  Guess {len(lines) + 1}: {guess}  (it can be {low} to {high}; {self.why(low, high, place)})  -> {answer}")
            if guess == secret:
                return lines
            low, high = self.narrowed(low, high, guess, answer)

    def measure(self) -> tuple[float, int]:
        """Every secret once, without learning: (average tries, worst)."""
        state = self.rng.bit_generator.state
        counts = [len(self.play(s, learn=False)) for s in range(LOW, HIGH + 1)]
        self.rng.bit_generator.state = state
        return float(np.mean(counts)), max(counts)
