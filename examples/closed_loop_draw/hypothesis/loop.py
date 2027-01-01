"""The hypothesis loop (design v4 of 2026-12-31). The same code for every task: it sees only text.

A task gives it: a tag, the things shown, what she said, what came back, and what a game cost. It never reads what any of those mean.
A hypothesis maps a situation (tag, the last answer words) to ONE way of filling it: a text she said, a copy of something she can notice, or one held
skill on things she can notice. Where it has no entry, the weights play."""
import hashlib, math, itertools
from collections import Counter
import numpy as np

# picked numbers
SMALL = 512      # not a setting of the learner: texts that are numbers below this are looked up in a table, the rest one by one
WARMUP, REPLAY, MAX_ENTRIES, KEEP_SHARE = 400, 50, 6, 0.5
ALPHA, GAIN, MIN_CHECK, MAX_CHECK, MIN_FIT, BUDGET, MORE = 0.05, 0.25, 100, 400, 3, 3000, 200
RHO2 = 0.1      # tunes where the confidence bound is tightest


FRONT_PIECES, BACK_PIECES = 9, 3      # picked: how many places of her record of this game can be named, from its start and from its end


def noticed(shown, history):
    """What she can notice about a choice: the things shown, and each thing SHE said in this game, by its place. Nothing is worked out from them."""
    out = {f"shown{i}": s for i, s in enumerate(shown)}
    for k in range(min(len(history), FRONT_PIECES)):
        out[f"said{k + 1}"] = history[k][0]
    for k in range(min(len(history), BACK_PIECES)):
        out["last" if k == 0 else f"last{k + 1}"] = history[-1 - k][0]
    return out


def situation(tag, history, depth):
    return (tag, tuple(w for _, w in history[-depth:]))


class Fillers:
    """The ways a blank can be filled. ``run(skill, texts)`` runs ONE held skill and gives its text or None. An input is a thing she can notice, or a
    filler that already holds (so a second step can be built on a first one, one at a time)."""
    def __init__(self, pool, run):
        self.pool, self.run, self.seen, self.scorings = pool, run, {}, 0      # pool: {skill name: number of inputs}
        self.texts, self.ids, self.tables = [], {}, {}
        for n in range(SMALL):
            self.id(str(n))      # so a number's id is the number

    def value(self, f, values):
        if f[0] == "say":
            return f[1]
        if f[0] == "copy":
            return values.get(f[1])
        _, skill, names = f
        texts = []
        for n in names:
            t = values.get(n) if isinstance(n, str) else self.value(n, values)
            if t is None:
                return None
            texts.append(t)
        key = (skill, tuple(texts))
        if key not in self.seen:
            self.seen[key] = self.run(skill, key[1])
        return self.seen[key]

    def id(self, text):
        if text not in self.ids:
            self.ids[text] = len(self.texts)
            self.texts.append(text)
        return self.ids[text]

    def _skill_id(self, skill, ids):
        key = (skill, tuple(self.texts[i] for i in ids))
        if key not in self.seen:
            self.seen[key] = self.run(skill, key[1])
        return -1 if self.seen[key] is None else self.id(self.seen[key])

    def column(self, f, rows):
        """``value`` for every recorded choice of ``rows`` at once, as text ids (-1: gives nothing)."""
        if f[0] == "say":
            return np.full(rows.n, self.id(f[1]), np.int32)
        if f[0] == "copy":
            return rows.col(f[1])
        if f in rows.cache:
            return rows.cache[f]
        _, skill, names = f
        cols = [rows.col(n) if isinstance(n, str) else self.column(n, rows) for n in names]
        out = np.full(rows.n, -1, np.int32)
        ok = cols[0] >= 0
        for c in cols[1:]:
            ok &= c >= 0
        small = ok.copy()
        for c in cols:
            small &= c < SMALL
        if small.any():
            table = self.tables.get(skill)
            if table is None:
                table = self.tables[skill] = np.full(SMALL ** len(cols), -3, np.int32)
            at = cols[0][small].astype(np.int64)
            for c in cols[1:]:
                at = at * SMALL + c[small]
            got = table[at]
            if (got == -3).any():
                for k in np.unique(at[got == -3]):
                    table[k] = self._skill_id(skill, [int(k)] if len(cols) == 1 else [int(k) // SMALL, int(k) % SMALL])
                got = table[at]
            out[small] = got
        for i in np.flatnonzero(ok & ~small):
            out[i] = self._skill_id(skill, [int(c[i]) for c in cols])
        if not isinstance(names[0], str) or not isinstance(names[-1], str):
            rows.cache[f] = out
        return out

    def all_for(self, said_texts, names):
        yield from (("say", t) for t in said_texts)
        yield from (("copy", n) for n in names if isinstance(n, str))
        for skill, arity in self.pool.items():
            for combo in itertools.product(names, repeat=arity):
                yield ("do", skill, combo)


def show(f):
    if f[0] == "say":
        return f'say "{f[1]}"'
    if f[0] == "copy":
        return f"say {f[1]}"
    return f"{f[1]}({', '.join(n if isinstance(n, str) else show(n) for n in f[2])})"


def entry_for(hyp, tag, history):
    """(depth, key) of the deepest entry that speaks here, or None."""
    for depth in sorted({d for d, _ in hyp}, reverse=True):
        if depth > 1 and len(history) < depth:
            continue
        key = situation(tag, history, depth)
        if (depth, key) in hyp:
            return depth, key
    return None


def speaker(hyp, fillers):
    def speak(tag, shown, history):
        e = entry_for(hyp, tag, history)
        return None if e is None else fillers.value(hyp[e], noticed(shown, history))
    return speak


def split(games):
    """Games that went better than the middle cost, and the rest."""
    costs = sorted(g["cost"] for g in games)
    mid = costs[len(costs) // 2]
    return [g for g in games if g["cost"] < mid], [g for g in games if g["cost"] >= mid]


NAMES = ["shown0", "shown1"] + [f"said{k}" for k in range(1, FRONT_PIECES + 1)] + ["last" if k == 1 else f"last{k}" for k in range(1, BACK_PIECES + 1)]
SIDE_COLS = NAMES + ["said", "game", "turn", "words"]


class Side:
    """One part of her games, with every choice as a row."""
    def __init__(self, record):
        self.record, self.games, self.chunks, self.table = record, [], [], None

    def add(self, game):
        ids, words_of = self.record.fillers, self.record.words
        said = np.array([ids.id(t[0]) for t in game["turns"]], np.int64)
        n = len(said)
        t = np.arange(n)
        cols = {f"shown{i}": np.full(n, ids.id(x), np.int64) for i, x in enumerate(game["shown"])}
        for k in range(1, FRONT_PIECES + 1):
            cols[f"said{k}"] = np.where(t >= k, said[min(k - 1, n - 1)], -1)
        for k in range(1, BACK_PIECES + 1):
            cols["last" if k == 1 else f"last{k}"] = np.where(t >= k, said[np.maximum(t - k, 0)], -1)
        codes, code = np.zeros(n, np.int64), 0
        for i, turn in enumerate(game["turns"]):
            codes[i] = code      # the answer words BEFORE this choice, newest in the lowest two bits
            word = words_of.setdefault(turn[1], len(words_of) + 1)
            assert word < 4
            code = ((code << 2) | word) & ((1 << 60) - 1)
        cols.update(said=said, game=np.full(n, len(self.games), np.int64), turn=t, words=codes)
        self.chunks.append(np.stack([cols[c] for c in SIDE_COLS]))
        self.games.append(game)

    def columns(self):
        if self.chunks:
            self.table = np.concatenate(([self.table] if self.table is not None else []) + self.chunks, 1)
            self.chunks = []
        return dict(zip(SIDE_COLS, self.table))


class Record:
    """Her games, in three parts that stay apart: ideas are drawn from one, confirmed on a second, replayed on a third."""
    def __init__(self, fillers):
        self.fillers, self.words, self.n = fillers, {}, 0
        self.draw, self.confirm, self.replay = Side(self), Side(self), Side(self)

    def add(self, games):
        for g in games:
            [self.draw, self.draw, self.confirm, self.replay][self.n % 4].add(g)
            self.n += 1


class Rows:
    """The recorded choices of one situation in one half (good or bad) of one part."""
    def __init__(self, cols, index):
        self.cols, self.index, self.n, self.cache, self.made = cols, index, len(index), {}, {}

    def col(self, name):
        if name not in self.made:
            self.made[name] = self.cols[name][self.index].astype(np.int32) if name in self.cols else np.full(self.n, -1, np.int32)
        return self.made[name]


def key_mask(record, cols, key, depth):
    words = key[1]
    if not words:
        return cols["turn"] == 0
    code = 0
    for w in words:
        code = (code << 2) | record.words[w]
    return (cols["turn"] >= (depth if depth > 1 else 1)) & ((cols["words"] & ((1 << (2 * len(words))) - 1)) == code)


class Sides:
    def __init__(self, record):
        self.record, self.parts, self.kept = record, {}, {}
        for name, side in (("d", record.draw), ("c", record.confirm)):
            cols = side.columns()
            costs = sorted(g["cost"] for g in side.games)
            mid = costs[len(costs) // 2]
            good = np.array([g["cost"] < mid for g in side.games])[cols["game"]]
            self.parts[name] = (cols, good)

    def rows(self, name, good, key, depth):
        at = (name, good, key, depth)
        if at not in self.kept:
            cols, is_good = self.parts[name]
            self.kept[at] = Rows(cols, np.flatnonzero(key_mask(self.record, cols, key, depth) & (is_good if good else ~is_good)))
        return self.kept[at]


def share(fillers, f, rows):
    return int(np.count_nonzero(fillers.column(f, rows) == rows.col("said"))) / rows.n


def fit_at(sides, depth, key, hyp, fillers, ruled_out, above=None):
    """The best fitting filler for one situation that is not already held there or put aside: (score, depth, key, filler, games, numbers).
    Look-ups in games she played; nothing is played here. ``above``: it must fit better than this score."""
    good, bad = sides.rows("d", True, key, depth), sides.rows("d", False, key, depth)
    if good.n < MIN_FIT or not bad.n:
        return None
    g2, b2 = sides.rows("c", True, key, depth), sides.rows("c", False, key, depth)
    if not g2.n or not b2.n:
        return None
    said_ids, first, counts = np.unique(good.col("said"), return_index=True, return_counts=True)
    order = np.lexsort((first, -counts))[:3]
    said = [fillers.texts[said_ids[i]] for i in order if counts[i] >= MIN_FIT]
    names = sorted(n for n in NAMES if (good.col(n) >= 0).any())
    held = sorted({f for f in hyp.values() if f[0] == "do"}, key=repr)      # what already holds can be an input to a next step
    best = None
    for f in fillers.all_for(said, names + held):
        if hyp.get((depth, key)) == f or (depth, key, f) in ruled_out:
            continue
        fillers.scorings += 1
        hit = fillers.column(f, good) == good.col("said")
        n_hits = int(np.count_nonzero(hit))
        if n_hits < MIN_FIT:
            continue
        score = n_hits / good.n - share(fillers, f, bad)
        if score <= 0 or (above is not None and score <= above) or (best is not None and score <= best[0]):
            continue
        r_good, r_bad = share(fillers, f, g2), share(fillers, f, b2)
        if r_good > r_bad:
            games = [sides.record.draw.games[i] for i in good.cols["game"][good.index[np.flatnonzero(hit)[:3]]]]
            best = (score, depth, key, f, games, (n_hits, good.n, r_good, r_bad))
    return best


def score_of(sides, depth, key, f, fillers):
    good, bad = sides.rows("d", True, key, depth), sides.rows("d", False, key, depth)
    if not good.n or not bad.n:
        return 0.0
    return share(fillers, f, good) - share(fillers, f, bad)


def _key_of(record, tag, code, depth):
    names = {v: k for k, v in record.words.items()}
    return (tag, tuple(names[(code >> (2 * i)) & 3] for i in range(depth - 1, -1, -1)))


def situations(record, tag, depth, within=None):
    """The situations of this depth she has met in the games ideas are drawn from; ``within``: only inside that shorter one."""
    cols = record.draw.columns()
    mask = cols["turn"] >= depth
    if within is not None:
        mask &= key_mask(record, cols, within, depth - 1)
    codes = np.unique(cols["words"][mask] & ((1 << (2 * depth)) - 1))
    return [_key_of(record, tag, int(c), depth) for c in codes]


def propose(record, tag, hyp, fillers, ruled_out):
    """A first entry, or one for a hole, or a split of a held one."""
    sides = Sides(record)
    keys = [(1, k) for k in sorted([(tag, ())] + situations(record, tag, 1), key=repr)]
    for depth, key in list(hyp):
        if key[1]:
            keys += [(depth + 1, k) for k in sorted(situations(record, tag, depth + 1, key), key=repr)]
        elif depth == 1:
            keys += []      # the first choice of a game has nothing before it to split on
    best = None
    for depth, key in keys:
        if (depth, key) in hyp:
            continue
        found = fit_at(sides, depth, key, hyp, fillers, ruled_out, None if best is None else best[0])
        best = found or best
    return best


def build_on(record, poor, hyp, fillers, ruled_out):
    """The first choice in a poor game that the HYPOTHESIS made and where it parted from what her good games did: something else she did there fits
    her good games better than the held entry. Change that entry, or split it. Returns (found, game, choice number) or None."""
    sides, seen, done = Sides(record), set(), {}
    for g in poor:
        history = []
        for turn, (said, word, who, *_) in enumerate(g["turns"]):
            e = entry_for(hyp, g["tag"], history) if who == "hypothesis" else None
            if e is not None and (e, len(history)) not in seen:
                seen.add((e, len(history)))
                depth, key = e
                deep = situation(g["tag"], history, depth + 1) if len(history) >= depth + 1 else None
                if (e, deep) not in done:
                    now = score_of(sides, depth, key, hyp[e], fillers)
                    found = fit_at(sides, depth, key, hyp, fillers, ruled_out, now)
                    if found is None and deep is not None and (depth + 1, deep) not in hyp:
                        found = fit_at(sides, depth + 1, deep, hyp, fillers, ruled_out, score_of(sides, depth + 1, deep, hyp[e], fillers))
                    done[(e, deep)] = found
                if done[(e, deep)] is not None:
                    return done[(e, deep)], g, turn + 1
            history.append((said, word))
    return None


def brief(turns, n=2):
    """A long game in short: its first and last choices."""
    if len(turns) <= 2 * n + 2:
        return str([t[:n + 1] for t in turns])
    return f"{[t[:n + 1] for t in turns[:n + 2]]} ... {len(turns) - 2 * n - 2} more ... {[t[:n + 1] for t in turns[-n:]]}"


def bound(diffs, alpha):
    """Mean of the gains and a radius that stays usable when looked at after every game."""
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / n
    v = n * var * RHO2 + 1
    return mean, math.sqrt(2 * v / (n * n * RHO2) * math.log(math.sqrt(v) / alpha))


def decide(diffs, alpha):
    """"accept", "give up" (no useful gain to be had), or "play on"."""
    if len(diffs) < MIN_CHECK:
        return "play on"
    mean, r = bound(diffs, alpha)
    if mean - r > 0:
        return "accept"
    if mean + r < GAIN:
        return "give up"
    return "play on"


class Learner:
    """One held hypothesis for one tag."""
    def __init__(self, tag, world, fillers, say):
        self.tag, self.world, self.fillers, self.say = tag, world, fillers, say
        self.hyp, self.ruled_out, self.record, self.tries, self.new, self.since = {}, set(), Record(fillers), 0, 0, 0
        self.poor, self.builds, self.held_up, self.to_new = [], 0, 0, 0
        self.done = False

    def play(self, n, hyp):
        cases = self.world.new_cases(self.tag, n)
        self.new += n
        return cases, self.world.play(cases, speaker(hyp, self.fillers))

    def warm_up(self):
        _, games = self.play(WARMUP, {})
        self.record.add(games)
        self.new = 0
        costs = Counter(g["cost"] for g in games)
        c = sorted(g["cost"] for g in games)
        self.say(f"[{self.tag}] warm-up {len(games)} games. wrong guesses: fewest {c[0]}, a quarter under {c[len(c) // 4]}, middle {c[len(c) // 2]}, three quarters under {c[3 * len(c) // 4]}, most {c[-1]}; "
                 f"solved {sum(g['solved'] for g in games)}; different games {len({tuple((t[0], t[1]) for t in g['turns']) for g in games})}")

    def step(self):
        """One idea: suppose, replay, check, keep or put aside."""
        if self.new >= BUDGET:
            self.done = True
            self.say(f"[{self.tag}] the new-game budget is used up ({self.new})")
            return
        built = build_on(self.record, self.poor, self.hyp, self.fillers, self.ruled_out) if self.hyp and self.poor else None
        found, why = (built[0], f"BUILT ON: choice {built[2]} of a poor game (cost {built[1]['cost']}, shown {built[1]['shown']}: {brief(built[1]['turns'])})") if built else \
            (propose(self.record, self.tag, self.hyp, self.fillers, self.ruled_out), "")
        if found is None:
            self.say(f"[{self.tag}] nothing in her record fits a new entry; {MORE} more games")
            _, games = self.play(MORE, self.hyp)
            self.record.add(games)
            self.since += MORE
            if self.since >= MORE:
                self.ruled_out, self.since = set(), 0
            return
        score, depth, key, f, hits, stats = found
        if (depth, key) not in self.hyp and len(self.hyp) >= MAX_ENTRIES:
            self.ruled_out.add((depth, key, f))
            return
        trial = {**self.hyp, (depth, key): f}
        self.tries += 1
        held = self.hyp.get((depth, key))
        kind = "change of an entry" if held else "split of an entry" if depth > 1 else "new entry" if not self.hyp else "filling a hole"
        self.builds += bool(self.hyp)
        what = f"idea {self.tries} ({kind}): in situation tag={key[0]!r} last answers={list(key[1])}: {show(f)}" + (f"\n    {why}" if why else "")
        examples = "; ".join(f"shown {g['shown']}: {brief(g['turns'], 1)}" for g in hits)
        self.say(f"[{self.tag}] {what}\n    drawn from {stats[0]} of {stats[1]} good cases (on the other half: good {stats[2]:.2f}, bad {stats[3]:.2f}), e.g. {examples}")
        # replay: finished games not used for drawing, with and without the change, the same draws
        cases = [g["case"] for g in self.record.replay.games][-REPLAY:]      # never games an idea is drawn from or confirmed on
        before = self.world.play(cases, speaker(self.hyp, self.fillers), replay=True)
        after = self.world.play(cases, speaker(trial, self.fillers), replay=True)
        gain = sum(b["cost"] - a["cost"] for a, b in zip(after, before)) / len(cases)
        if gain <= 0:
            self.ruled_out.add((depth, key, f))
            self.say(f"    put aside: in replay of {len(cases)} remembered games it gained {gain:+.2f}")
            return
        # check in new games
        self.to_new += 1
        alpha = ALPHA / (self.tries * (self.tries + 1))
        diffs, verdict, spoke, total, kept_games = [], "play on", 0, 0, []
        while verdict == "play on" and len(diffs) < MAX_CHECK:
            cases, with_it = self.play(MIN_CHECK, trial)
            without = self.world.play(cases, speaker(self.hyp, self.fillers), replay=True)
            for a, b in zip(with_it, without):
                diffs.append(b["cost"] - a["cost"])
                kept_games.append(a)
                spoke += sum(t[2] == "hypothesis" for t in a["turns"])
                total += len(a["turns"])
                verdict = decide(diffs, alpha)
                if verdict != "play on":
                    break
        self.record.add(kept_games)
        self.since += len(kept_games)
        mean, r = bound(diffs, alpha)
        record = f"{len(diffs)} new games, gain {mean:+.2f} (bound {mean - r:+.2f} to {mean + r:+.2f}), replay gain {gain:+.2f}"
        if verdict == "accept":
            self.hyp, self.held_up = trial, self.held_up + 1
            self.poor = split(kept_games)[1]      # build on it from the games it was checked in
            self.say(f"    HELD UP: {record}; the hypothesis made {spoke} of {total} choices")
        else:
            self.ruled_out.add((depth, key, f))
            self.say(f"    put aside ({'no useful gain' if verdict == 'give up' else 'not shown in ' + str(MAX_CHECK) + ' games'}): {record}")
