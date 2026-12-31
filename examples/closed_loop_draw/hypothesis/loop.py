"""The hypothesis loop (design v4 of 2026-12-31). The same code for every task: it sees only text.

A task gives it: a tag, the things shown, what she said, what came back, and what a game cost. It never reads what any of those mean.
A hypothesis maps a situation (tag, the last answer words) to ONE way of filling it: a text she said, a copy of something she can notice, or one held
skill on things she can notice. Where it has no entry, the weights play."""
import hashlib, math, itertools
from collections import Counter

# picked numbers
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


def choices(games, want_key, depth):
    for g in games:
        history = []
        for said, word, *_ in g["turns"]:
            if (depth == 1 or len(history) >= depth) and situation(g["tag"], history, depth) == want_key:
                yield g, noticed(g["shown"], history), said
            history.append((said, word))


def split(games):
    """Games that went well and games that went badly, by the middle cost."""
    costs = sorted(g["cost"] for g in games)
    mid = costs[len(costs) // 2]
    good, bad = [g for g in games if g["cost"] < mid], [g for g in games if g["cost"] > mid]
    if not good:      # the middle cost is the lowest one: well = that, badly = the rest
        good, bad = [g for g in games if g["cost"] <= mid], [g for g in games if g["cost"] > mid]
    return good, bad


class Record:
    """Her games, in three parts that stay apart: ideas are drawn from one, confirmed on a second, replayed on a third."""
    def __init__(self):
        self.draw, self.confirm, self.replay, self.n = [], [], [], 0

    def add(self, games):
        for g in games:
            [self.draw, self.draw, self.confirm, self.replay][self.n % 4].append(g)
            self.n += 1


class Sides:
    def __init__(self, record):
        (self.dg, self.db), (self.cg, self.cb) = split(record.draw), split(record.confirm)


def fit_at(sides, depth, key, hyp, fillers, ruled_out, above=None):
    """The best fitting filler for one situation that is not already held there or put aside: (score, depth, key, filler, games, numbers).
    Look-ups in games she played; nothing is played here. ``above``: it must fit better than this score."""
    good, bad = list(choices(sides.dg, key, depth)), list(choices(sides.db, key, depth))
    if len(good) < MIN_FIT or not bad:
        return None
    g2, b2 = list(choices(sides.cg, key, depth)), list(choices(sides.cb, key, depth))
    if not g2 or not b2:
        return None
    said = [t for t, n in Counter(s for _, _, s in good).most_common(3) if n >= MIN_FIT]
    names = sorted(set().union(*(v.keys() for _, v, _ in good)))
    held = sorted({f for f in hyp.values() if f[0] == "do"}, key=repr)      # what already holds can be an input to a next step
    best = None
    for f in fillers.all_for(said, names + held):
        if hyp.get((depth, key)) == f or (depth, key, f) in ruled_out:
            continue
        fillers.scorings += 1
        hits = [g for g, v, s in good if fillers.value(f, v) == s]
        if len(hits) < MIN_FIT:
            continue
        score = len(hits) / len(good) - sum(fillers.value(f, v) == s for _, v, s in bad) / len(bad)
        if score <= 0 or (above is not None and score <= above) or (best is not None and score <= best[0]):
            continue
        r_good = sum(fillers.value(f, v) == s for _, v, s in g2) / len(g2)
        r_bad = sum(fillers.value(f, v) == s for _, v, s in b2) / len(b2)
        if r_good > r_bad:
            best = (score, depth, key, f, hits[:3], (len(hits), len(good), r_good, r_bad))
    return best


def score_of(sides, depth, key, f, fillers):
    good, bad = list(choices(sides.dg, key, depth)), list(choices(sides.db, key, depth))
    if not good or not bad:
        return 0.0
    return sum(fillers.value(f, v) == s for _, v, s in good) / len(good) - sum(fillers.value(f, v) == s for _, v, s in bad) / len(bad)


def deeper(games, depth, key):
    """The situations one word longer inside a situation."""
    out = set()
    for g in games:
        for h in _histories(g):
            if len(h) >= depth + 1 and situation(g["tag"], h, depth) == key:
                out.add(situation(g["tag"], h, depth + 1))
    return sorted(out, key=repr)


def propose(record, hyp, fillers, ruled_out):
    """A first entry, or one for a hole, or a split of a held one."""
    sides = Sides(record)
    keys = [(1, k) for k in sorted({situation(g["tag"], h, 1) for g in record.draw for h in _histories(g)}, key=repr)]
    for depth, key in list(hyp):
        keys += [(depth + 1, k) for k in deeper(record.draw, depth, key)]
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
    sides, seen = Sides(record), set()
    for g in poor:
        history = []
        for turn, (said, word, who, *_) in enumerate(g["turns"]):
            e = entry_for(hyp, g["tag"], history) if who == "hypothesis" else None
            if e is not None and (e, len(history)) not in seen:
                seen.add((e, len(history)))
                depth, key = e
                now = score_of(sides, depth, key, hyp[e], fillers)
                found = fit_at(sides, depth, key, hyp, fillers, ruled_out, now)
                if found is None and len(history) >= depth + 1:
                    deep = situation(g["tag"], history, depth + 1)
                    if (depth + 1, deep) not in hyp:
                        found = fit_at(sides, depth + 1, deep, hyp, fillers, ruled_out, score_of(sides, depth + 1, deep, hyp[e], fillers))
                if found is not None:
                    return found, g, turn + 1
            history.append((said, word))
    return None


def _histories(g):
    history = []
    for said, word, *_ in g["turns"]:
        yield list(history)
        history.append((said, word))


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
        self.hyp, self.ruled_out, self.record, self.tries, self.new, self.since = {}, set(), Record(), 0, 0, 0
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
        self.say(f"[{self.tag}] warm-up {len(games)} games. cost counts {dict(sorted(costs.items()))}; different games {len({tuple((t[0], t[1]) for t in g['turns']) for g in games})}")

    def step(self):
        """One idea: suppose, replay, check, keep or put aside."""
        if self.new >= BUDGET:
            self.done = True
            self.say(f"[{self.tag}] the new-game budget is used up ({self.new})")
            return
        built = build_on(self.record, self.poor, self.hyp, self.fillers, self.ruled_out) if self.hyp and self.poor else None
        found, why = (built[0], f"BUILT ON: choice {built[2]} of a poor game (cost {built[1]['cost']}, shown {built[1]['shown']}: {[t[:3] for t in built[1]['turns']]})") if built else \
            (propose(self.record, self.hyp, self.fillers, self.ruled_out), "")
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
        examples = "; ".join(f"shown {g['shown']}: {[t[:2] for t in g['turns']]}" for g in hits)
        self.say(f"[{self.tag}] {what}\n    drawn from {stats[0]} of {stats[1]} good cases (on the other half: good {stats[2]:.2f}, bad {stats[3]:.2f}), e.g. {examples}")
        # replay: finished games not used for drawing, with and without the change, the same draws
        cases = [g["case"] for g in self.record.replay][-REPLAY:]      # never games an idea is drawn from or confirmed on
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
