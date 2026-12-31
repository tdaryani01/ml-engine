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


def noticed(shown, history):
    """What she can notice about a choice: the things shown, and what she herself said last."""
    out = {f"shown{i}": s for i, s in enumerate(shown)}
    if history:
        out["last"] = history[-1][0]
    return out


def situation(tag, history, depth):
    return (tag, tuple(w for _, w in history[-depth:]))


class Fillers:
    """The ways a blank can be filled. ``run(skill, texts)`` runs ONE held skill and gives its text or None."""
    def __init__(self, pool, run):
        self.pool, self.run, self.seen = pool, run, {}      # pool: {skill name: number of inputs}

    def value(self, f, values):
        if f[0] == "say":
            return f[1]
        if f[0] == "copy":
            return values.get(f[1])
        _, skill, names = f
        if any(n not in values for n in names):
            return None
        key = (skill, tuple(values[n] for n in names))
        if key not in self.seen:
            self.seen[key] = self.run(skill, key[1])
        return self.seen[key]

    def all_for(self, said_texts, names):
        yield from (("say", t) for t in said_texts)
        yield from (("copy", n) for n in names)
        for skill, arity in self.pool.items():
            for combo in itertools.product(names, repeat=arity):
                yield ("do", skill, combo)


def show(f):
    if f[0] == "say":
        return f'say "{f[1]}"'
    if f[0] == "copy":
        return f"say {f[1]}"
    return f"{f[1]}({', '.join(f[2])})"


def lookup(hyp, tag, history):
    for depth in (2, 1):
        key = situation(tag, history, depth)
        if (depth, key) in hyp:
            return hyp[(depth, key)]
    return None


def speaker(hyp, fillers):
    def speak(tag, shown, history):
        f = lookup(hyp, tag, history)
        return None if f is None else fillers.value(f, noticed(shown, history))
    return speak


def choices(games, want_key, depth):
    for g in games:
        history = []
        for said, word, *_ in g["turns"]:
            if situation(g["tag"], history, depth) == want_key:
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


def propose(games, hyp, fillers, ruled_out):
    """The best fitting entry the record suggests and that is not already held or put aside. Look-ups in games she played; nothing is played here."""
    draw, confirm = games[0::2], games[1::2]
    (dg, db), (cg, cb) = split(draw), split(confirm)
    depth1 = sorted({situation(g["tag"], h, 1) for g in draw for h in (_histories(g))}, key=repr)
    depth2 = sorted({situation(g["tag"], h, 2) for g in draw for h in (_histories(g)) if len(h) >= 2 and (1, situation(g["tag"], h, 1)) in hyp}, key=repr)
    best = None
    for depth, key in [(1, k) for k in depth1] + [(2, k) for k in depth2]:
        good, bad = list(choices(dg, key, depth)), list(choices(db, key, depth))
        if len(good) < MIN_FIT or not bad:
            continue
        said = [t for t, n in Counter(s for _, _, s in good).most_common(3) if n >= MIN_FIT]
        names = sorted(set().union(*(v.keys() for _, v, _ in good)))
        for f in fillers.all_for(said, names):
            if hyp.get((depth, key)) == f or (depth, key, f) in ruled_out:
                continue
            hits = [g for g, v, s in good if fillers.value(f, v) == s]
            if len(hits) < MIN_FIT:
                continue
            score = len(hits) / len(good) - sum(fillers.value(f, v) == s for _, v, s in bad) / len(bad)
            if score <= 0 or (best is not None and score <= best[0]):
                continue
            g2, b2 = list(choices(cg, key, depth)), list(choices(cb, key, depth))
            if not g2 or not b2:
                continue
            r_good = sum(fillers.value(f, v) == s for _, v, s in g2) / len(g2)
            r_bad = sum(fillers.value(f, v) == s for _, v, s in b2) / len(b2)
            if r_good > r_bad:
                best = (score, depth, key, f, hits[:3], (len(hits), len(good), r_good, r_bad))
    return best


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
        self.hyp, self.ruled_out, self.games, self.tries, self.new, self.since = {}, set(), [], 0, 0, 0
        self.done = False

    def play(self, n, hyp):
        cases = self.world.new_cases(self.tag, n)
        self.new += n
        return cases, self.world.play(cases, speaker(hyp, self.fillers))

    def warm_up(self):
        _, games = self.play(WARMUP, {})
        self.games += games
        self.new = 0
        costs = Counter(g["cost"] for g in games)
        self.say(f"[{self.tag}] warm-up {len(games)} games. cost counts {dict(sorted(costs.items()))}; different games {len({tuple((t[0], t[1]) for t in g['turns']) for g in games})}")

    def step(self):
        """One idea: suppose, replay, check, keep or put aside."""
        if self.new >= BUDGET:
            self.done = True
            self.say(f"[{self.tag}] the new-game budget is used up ({self.new})")
            return
        found = propose(self.games, self.hyp, self.fillers, self.ruled_out)
        if found is None:
            self.say(f"[{self.tag}] nothing in her record fits a new entry; {MORE} more games")
            _, games = self.play(MORE, self.hyp)
            self.games += games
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
        what = f"idea {self.tries}: in situation tag={key[0]!r} last answers={list(key[1])}: {show(f)}"
        examples = "; ".join(f"shown {g['shown']}: {[t[:2] for t in g['turns']]}" for g in hits)
        self.say(f"[{self.tag}] {what}\n    drawn from {stats[0]} of {stats[1]} good cases (on the other half: good {stats[2]:.2f}, bad {stats[3]:.2f}), e.g. {examples}")
        # replay: finished games not used for drawing, with and without the change, the same draws
        cases = [g["case"] for g in self.games[1::2]][-REPLAY:]
        before = self.world.play(cases, speaker(self.hyp, self.fillers), replay=True)
        after = self.world.play(cases, speaker(trial, self.fillers), replay=True)
        gain = sum(b["cost"] - a["cost"] for a, b in zip(after, before)) / len(cases)
        if gain <= 0:
            self.ruled_out.add((depth, key, f))
            self.say(f"    put aside: in replay of {len(cases)} remembered games it gained {gain:+.2f}")
            return
        # check in new games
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
        self.games += kept_games
        self.since += len(kept_games)
        mean, r = bound(diffs, alpha)
        record = f"{len(diffs)} new games, gain {mean:+.2f} (bound {mean - r:+.2f} to {mean + r:+.2f}), replay gain {gain:+.2f}"
        if verdict == "accept":
            self.hyp = trial
            self.say(f"    HELD UP: {record}; the hypothesis made {spoke} of {total} choices")
        else:
            self.ruled_out.add((depth, key, f))
            self.say(f"    put aside ({'no useful gain' if verdict == 'give up' else 'not shown in ' + str(MAX_CHECK) + ' games'}): {record}")
