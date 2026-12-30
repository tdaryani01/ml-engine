"""Names window: type "draw a <name>"; watch it look the name up, ask the source if it does not know it, and draw. Anything else typed is something to
answer: the whole sentence is the label, and the source teaches what to say to it. What the system then says is read by the same "draw a <name>" reader,
so it can ask itself for a drawing. Only what a person typed is ever answered: what it says is never heard again, so it cannot talk in a circle.

    python -m examples.closed_loop_draw.names_window --session s.json --windows trace.jsonl [...] --state dir

A sentence it was never taught that fits the shape of a skill it holds is worked out by running the skill (src/closed_loop/skills.py); a fact the run
needs and does not have is asked through the same drop folder, and the run goes on from where it stopped.

The source is the file drop in ``<state>/drop``: the window writes ``<name>.question.txt``; whoever answers writes ``<name>.json`` ({"tokens": [...]}) a sentence is answered with {"say": "..."} instead, or either with {"dont_know": true}."""
from __future__ import annotations

import argparse, json, os, re, shutil, time
from pathlib import Path

import numpy as np

from examples.closed_loop_draw import alike as A
from examples.closed_loop_draw import fresh_window as F
from examples.closed_loop_draw import memory_run as M
from examples.closed_loop_draw import number_game as G
from examples.closed_loop_draw import game_rule as R
from examples.closed_loop_draw import sketches as K
from examples.closed_loop_draw.env import SoftCanvasEnv
from examples.closed_loop_draw.name_sources import FileDropSource, SaySource
from examples.closed_loop_draw.names_run import System, stall_gap
from examples.closed_loop_draw.say_codec import decode, encode
from examples.closed_loop_draw.skill_codec import assemble, assemble_shapes
from src.closed_loop.word_company import WordCompany
from examples.closed_loop_draw.speech import Speech
from src.closed_loop import compose as C
from src.closed_loop import nudge as N
from src.closed_loop import skills as S
from src.closed_loop.found import Found
from src.closed_loop.names import Plug

SHOWN = 256      # pixels a side of the pictures on screen; the network's own canvas stays as it was trained
SHOWN_SIGMA = 0.025      # line width on screen only (picked by eye); the network's canvas keeps the session's
WIDTH = 1024      # names typed by hand: room for 1024; the matrices then save in about 0.4 GB
REQUEST = re.compile(r"^\s*(?:please\s+)?draw\s+(?:(?:me|us)\s+)?(?:(?:a|an|the)\s+)?([a-z0-9][a-z0-9 \-]{0,39}?)\s*(?:please)?\s*[.!?]*\s*$", re.I)


REDRAW = re.compile(r"^\s*redraw\s+(?:(?:a|an|the)\s+)?([a-z][a-z ]*?)\s*[.!]?\s*$", re.IGNORECASE)


PLAY = re.compile(r"^\s*(?:play |let's play )?(?:guess (?:my|a|the) number|the number game)(?:\s+between (\d{1,6}) and (\d{1,6}))?\s*[.!]?\s*$", re.IGNORECASE)
PRACTISE = re.compile(r"^\s*practi[cs]e (?:the )?number game\s*[.!]?\s*$", re.IGNORECASE)
PRACTICE_GAMES = 500      # picked: games against itself per "practise"


ROOT = re.compile(r"^\s*(?:(?:what is |find )?the (square|cube) root of|what number times itself is)\s+(\d{1,7})\s*[?.!]?\s*$", re.IGNORECASE)
ROOT_TRIES = 50      # picked: a way that has not found it by then is given up
MORE = 3072      # picked: room added beside the first 1024 of each skill-style memory
FOR_HINTS = "what to use when told too big or too small"


SAME = re.compile(r"^what (?:means the same as (\w+)|does (\w+) mean)\??$")
SUBJECT = re.compile(r"^what (?:kind of thing is (\w+)|is (\w+) (?:usually|like)|does (\w+) mean)\??$")


def read_name(sentence: str) -> str | None:
    """Only "draw [a|an|the] <name>". The name is the rest of the sentence, lower case, as one exact label."""
    m = REQUEST.match(sentence)
    return " ".join(m.group(1).lower().split()) if m else None


LIKE_QUESTIONS = (("goes", re.compile(r"what goes with (\w+)\??")), ("used", re.compile(r"what is (\w+) like\??")))      # picked: the two forms it answers itself
LIKE_NAMED = 3      # picked: how many nearest words it names
ALIKE = re.compile(r"what is (?:like (?:a |an )?(\w+)|(?:a |an )?(\w+) like)\??")
GUESS_GAPS = False      # a try from the nearest word for a missing fact: measured no better than a random word, so it asks instead


class Talk:
    """The loop with its plain-language lines; no screen code, so it can be run without one."""

    def __init__(self, spec: dict, state: Path, gap: int, say) -> None:
        self.state, self.drop, self.say = state, state / "drop", say
        self.drop.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(__file__).with_name("name_format.md"), self.drop / "FORMAT.md")
        shutil.copy(Path(__file__).with_name("say_format.md"), self.drop / "SAY.md")
        shutil.copy(Path(__file__).with_name("skills") / "add.skill.json", self.drop / "add.skill.json")      # for the teacher to answer with
        self.system = System(spec, state, gap, name_width=WIDTH)
        self.plug = Plug(FileDropSource(self.drop), self.system.n_tok)
        self.speech = Speech(self.system.n_tok, gap)      # words have their own network and memories; nothing is drawn for them
        self.tried: str | None = None      # its own try at the sentence being asked about
        self.saying = self.taught_words = ""      # what it would say now, and the teacher's words (for the person only)
        self.say_plug = Plug(SaySource(self.drop), self.system.n_tok)
        self.say_source = self.say_plug.source
        self._load(self.system, "names")
        self._load(self.speech, "words")
        self.skills = S.SkillMemory()      # skill lines, shapes and the facts skills recall: apart from the sentence memory
        self.skills.load(state / "skills.npz")
        self.skills.grow(MORE)
        self.found = self.skills.found = Found()      # what it worked out itself: apart from everything taught
        self.found.load(state / "found.npz")
        self.found.grow(MORE)
        self.paths = S.SkillMemory()      # nudged paths kept word for word, until a second one like it shows which words are blanks
        self.paths.load(state / "paths.npz")
        self.paths.grow(MORE)
        self.path: list = []      # [(small question, reply)] of the sentence being nudged
        self.nudges = 0
        self.company = WordCompany()      # likeness: a statistic over stored sentences, apart from the exact memories
        if not self.company.load(state / "company.npz"):
            for sentence, reply in self.held():
                self.company.add(sentence, reply)
        self.run: dict | None = None      # the skill run in hand
        self.guess: tuple[str, str] | None = None      # (word it came from, reply) offered for the fact being asked about
        self.asked: dict = {}
        self.choices: list = []
        self.told = self.run_number = 0
        self.unknown: list[str] = []      # words of typed sentences whose meaning it has not asked about yet
        self.kind, self.ask_name = "draw", ""
        self.word: str | None = None
        self.waiting = False
        self.started = self.teaching = False
        self.steps = None
        self.canvas = self.teacher = None
        self.sketches: Path | None = None      # folder of people's sketches, one file a thing
        self.guesser = G.Guesser(state / "game_guess.npz")
        self.game: tuple | None = None      # (lowest, highest, place guessed, guesses made) while a person holds the number
        self.last_practice: float | None = None      # average of the round before: unchanged means it has stopped learning
        self.game_on = state / "game_on"      # tells whoever types lessons to wait
        self.game_on.unlink(missing_ok=True)

    # -- kept across restarts: the matrices only, plus the word <-> label table beside the plug
    def _parts(self, system):
        m = [("tokens", system.names.tokens), ("result", system.names.result)]
        return m + ([("project", system.project)] if system.project is not None else [])

    def _load(self, system, stem: str) -> None:
        p = self.state / f"{stem}.npz"
        if not p.exists():
            return
        from src.closed_loop.memory import MemoryModel
        from examples.closed_loop_draw import names_run as R
        z = np.load(p)
        if "project_W" in z:
            system.project = MemoryModel(getattr(system, "key_size", system.n_tok), z["project_W"].shape[0], width=z["project_P"].shape[0], scale=getattr(system, "proj_scale", R.PROJ_SCALE), seed=R.SEED + 1, dtype=np.float32, exact=True)
        for name, m in self._parts(system):
            m.W[...], m.P[...], m.S[...] = z[name + "_W"], z[name + "_P"], z[name + "_S"]
            m.writes, m.covered = int(z[name + "_writes"]), int(z[name + "_covered"])

    def _save(self, system, stem: str) -> None:
        out = {}
        for name, m in self._parts(system):
            out.update({name + "_W": m.W, name + "_P": m.P, name + "_S": m.S, name + "_writes": m.writes, name + "_covered": m.covered})
        tmp = self.state / f"{stem}.tmp.npz"
        np.savez(tmp, **out)
        os.replace(tmp, self.state / f"{stem}.npz")

    # -- words ------------------------------------------------------------------------------------------------------------------------------
    def _known(self, sentence: str) -> bool:
        label = self.system.labels.words.get("say:" + sentence)
        return label is not None and self.speech.names.read(label) is not None

    def _note_words(self, sentence: str) -> None:
        """Every word with a letter in it (numbers are not asked about), once; the list of what is known is the memory itself."""
        for w in S.words(sentence):
            if any(c.isalpha() for c in w):
                self.unknown += [q for q in (f"what does {w} mean?", f"what means the same as {w}?", f"what is the opposite of {w}?") if q not in self.unknown and self._lookup(q) is None]

    # -- likeness -----------------------------------------------------------------------------------------------------------------------------
    def held(self) -> list[tuple[str, str]]:
        """Every sentence the memory holds with what it says to it, in the order first heard."""
        out = []
        for key, label in sorted(self.system.labels.words.items(), key=lambda kv: kv[1]):
            kept = self.speech.names.read(label) if key.startswith("say:") else None
            if kept is not None:
                out.append((key[4:], decode(kept[1])))
        return out

    def _company_add(self, sentence: str, reply: str) -> None:
        """Only a newly taught sentence counts: practising a held one again adds nothing."""
        self.company.add(sentence, reply)
        self.company.save(self.state / "company.npz")
        self.found.changed("fact", sentence)      # taught in a sentence: what relied on it, or on not having it, is out of date
        self._found_save()

    def _found_save(self) -> None:
        for why in self.found.refused:
            self.say("System", f"Not saved: {why}")
        self.found.refused.clear()
        if self.found.dirty:
            self.found.save(self.state / "found.npz")

    def _like(self, sentence: str) -> bool:
        """A question about a word's company that is not held whole and that it can answer by itself. No teacher, nothing stored."""
        if self._known(sentence):
            return False
        asked = ALIKE.fullmatch(sentence)
        word = asked and (asked[1] or asked[2])
        found = A.alike(word, A.properties(self.held())) if asked else []
        if found:
            self.kind, self.word = "say", sentence
            self.teacher, self.canvas, self.taught_words = None, None, ""
            for other, shared in found:
                self.say("System", f"  {word} and {other} are both: {', '.join(shared)}")
            self.saying = ", ".join(other for other, _ in found)
            self.say("System says", self.saying)
            return True
        for kind, form in LIKE_QUESTIONS:
            m = form.fullmatch(sentence)
            near = self.company.nearest(m[1], kind, LIKE_NAMED) if m else []
            if near:
                self.kind, self.word = "say", sentence
                self.teacher, self.canvas, self.taught_words = None, None, ""
                self.saying = ", ".join(w for w, _ in near)
                self.say("System", f"From the company words keep ({'what it goes with' if kind == 'goes' else 'what is used like it'}), not from anything I was told.")
                self.say("System says", self.saying)
                return True
        return False

    # -- nudges: the teacher asks something smaller instead of answering ----------------------------------------------------------------------
    def _lookup(self, sentence: str) -> str | None:
        """What she already has for a sentence: taught, told while working, worked out by a skill, or worked out by nudges."""
        def plain(q):
            if self._known(q):
                return self._reply(q)
            told = self.skills.fact(q)
            return told if told is not None else self.found.get(q)
        reply = plain(sentence)
        if reply is None:
            for q, path in N.held(self.paths, plain):
                if S.words(q) == S.words(sentence):
                    return path[-1][1]
        return reply

    def _nudged(self) -> bool:
        """A nudge, or yes to what the nudges reached. False: any other answer."""
        answer = self.drop / f"{self.ask_name}.json"
        try:
            d = json.loads(answer.read_text())
        except (OSError, ValueError):
            return False
        if self.kind != "say" or not isinstance(d, dict):
            return False
        small = d.get("nudge")
        if small is None and not (d.get("yes") is True and self.path):
            return False
        answer.rename(answer.with_suffix(f".used_{int(time.time())}"))
        (self.drop / f"{self.ask_name}.question.txt").unlink(missing_ok=True)
        if small is not None:
            small = " ".join(str(small).lower().split())
            reply = self._lookup(small)
            self.nudges += 1
            self.say("Teacher", f"think: {small}")
            if reply is None:
                self.say("System", "I don't remember that one.")
            else:
                self.path.append((small, reply))
                self.say("System", f"  I remember: {small} -> {reply}")
            how = "".join(f"You asked: {s} -> {r}\n" for s, r in self.path)
            if self.path:
                how += f"It tries: {self.path[-1][1]}\n"
                self.say("System tries", self.path[-1][1])
            more = 'or {"nudge": "a smaller question"}, ' if self.nudges < N.MAX_NUDGES else ""
            self._ask(f"what do you say when you hear: {self.word}", how + f'Answer {{"yes": true}} if that try is right, {more}or {{"say": "..."}}, as {self.ask_name}.json')
            return True
        self.waiting = False
        answer_said = self.path[-1][1]
        self.say("Teacher", str(d.get("words") or "yes"))
        self._keep_path()
        self.say("System says", answer_said)
        return True

    def _keep_path(self) -> None:
        """Keep how it got there, never the sentence with its answer."""
        skill = None
        for q, path in N.held(self.paths, self._lookup):
            skill = N.generalize(q, path, self.word, self.path)
            if skill is not None:
                break
        memory, skill, said = (self.skills, skill, "Two like this now: I kept the way to work it out") if skill else (self.paths, N.literal(self.word, self.path), "I kept the steps I took")
        try:
            lines, shapes = assemble({"slots": skill["slots"], "lines": skill["lines"]}), assemble_shapes(skill, skill["skill"])
        except ValueError as e:
            self.say("System", f"I could not keep those steps: {e}.")
            return
        if memory.learn(skill["skill"], lines) and all([memory.learn_shape(row) for row in shapes]):
            memory.save(self.state / ("skills.npz" if memory is self.skills else "paths.npz"))
            self.say("System", f"{said}: {skill['shapes'][0]}")
        else:
            self.say("System", f"Not saved: {memory.refused[-1] if memory.refused else 'no room'}")

    def _learn_to_say(self, sentence: str, reply: str) -> None:
        """Two taught replies of the same make: keep how to build them, as a skill."""
        if S.match(self.skills, sentence):
            return
        skill = C.learn(sentence, reply, dict(self.held()))
        if skill is None:
            return
        lines, shapes = assemble({"slots": skill["slots"], "lines": skill["lines"]}), assemble_shapes(skill, skill["skill"])
        if self.skills.learn(skill["skill"], lines) and all([self.skills.learn_shape(row) for row in shapes]):
            self.skills.save(self.state / "skills.npz")
            self.say("System", f"Two sentences of one make: I kept how to build it for {skill['shapes'][0]}")
        else:
            self.say("System", f"Not saved: {self.skills.refused[-1] if self.skills.refused else 'no room'}")

    # -- skills -------------------------------------------------------------------------------------------------------------------------------
    def _route(self, sentence: str) -> bool:
        """A sentence not known whole that fits a shape goes to its skill. Known sentences and sentences that fit nothing go on as before."""
        label = self.system.labels.words.get("say:" + sentence)
        if label is not None and self.speech.names.read(label) is not None:
            return False
        fits = S.match(self.skills, sentence)
        if not fits:
            reply = self.found.get(sentence)      # nothing taught answers or fits
            if reply is None:
                return False
            self.kind, self.word, self.saying = "say", sentence, reply
            self.teacher, self.canvas, self.taught_words = None, None, ""
            self.say("System", "I worked this out before.")
            self.say("System says", reply)
            return True
        self.kind, self.word = "say", sentence
        self.teacher, self.canvas = None, None
        self.saying = self.taught_words = ""
        if len(fits) == 1:
            self._start_run(*fits[0])
            return True
        self.choices = fits
        names = sorted({skill for skill, _ in fits})
        self._put_question("choose", f"which skill is meant by: {sentence}",
                           f"These fit it equally: {', '.join(names)}. Answer {{\"use\": \"<one of them>\"}} as %s.json in this folder.",
                           f"More than one skill fits ({', '.join(names)}). I am asking the teacher which.")
        return True

    def _put_question(self, kind: str, question: str, how: str, shown: str) -> None:
        self.run_number += 1
        self.kind, self.ask_name = kind, f"skill-{int(time.time())}-{self.run_number}"
        (self.drop / f"{self.ask_name}.question.txt").write_text(f"{question}\n{how.replace('%s', self.ask_name)}\n")
        self.say("System", shown)
        self.waiting = True

    def _start_run(self, skill: str, inputs: dict) -> None:
        self.kind = "say"
        self.say("System", f"This fits my skill \"{skill}\" with {', '.join(inputs.values()) or 'nothing'}. Working it out.")
        self.run, self.told = S.start(skill, inputs), 0
        self.found.use(self.run, "fact", self.word)      # it was not taught the answer itself
        self.found.use(self.run, "shapes", "")
        self._run_on()

    def _reply(self, sentence: str) -> str:
        return decode(self.speech.names.read(self.system.labels.words["say:" + sentence])[1])

    def _guess(self, r: dict) -> tuple[str, str] | None:
        """A fact is missing about one word: (the nearest word by company that has that fact, its reply). A try only; the teacher decides."""
        found = S.gap(self.skills, r)
        if found is None:
            return None
        text, word = found
        have = {}
        for w in self.company.sums:
            q = S.filled(text, w)
            reply = None if w == word else self.skills.fact(q) if not self._known(q) else self._reply(q)
            if reply is not None:
                have[w] = reply
        near = self.company.nearest(word, "goes", 1, among=have)
        return (near[0][0], have[near[0][0]]) if near else None

    def _run_on(self) -> None:
        r = S.step_on(self.skills, self.run)
        while r["state"] == "ask":      # told it in a sentence (the sentence memory holds it, no copy is made), or worked out before
            q = r["question"]
            known = self._known(q)
            reply = self._reply(q) if known else self.found.get(q) if q != self.word else None
            if reply is None:
                break
            if not known:
                self.run.setdefault("found", []).append(q)
            if S.answer(self.run, r, lambda _: S.pack_text(reply)):
                break
            self.run.setdefault("held", []).append(r["question"])
            r = S.step_on(self.skills, self.run)
        for sentence, reply, heard in self.run["recalls"][self.told:]:
            how = "I worked out before" if sentence in self.run.get("found", ()) else "the teacher told me" if heard and sentence not in self.run.get("held", ()) else "I remember"
            self.say("System", f"  {how}: {sentence} -> {reply}")
        self.told = len(self.run["recalls"])
        if r["state"] == "ask":
            self.asked, self.guess = r, self._guess(r) if GUESS_GAPS else None
            if r["question"] == self.word:
                self.say("System", "I looked and could not show it either way.")
            tries = ""
            if self.guess is not None:
                self.say("System tries", f"{r['question']} -> {self.guess[1]} (as for {self.guess[0]})")
                tries = f"It tries: {self.guess[1]}\nIf that is right answer {{\"yes\": true}}, otherwise say what is right.\n"
            self._put_question("fact", f"what do you say when you hear: {r['question']}",
                               tries + f"Skill \"{r['skill']}\" needs this at line {r['line']}. Its reply must have the shape: {r['shape']}\n"
                               f"Answer {{\"say\": \"...\"}} or {{\"dont_know\": true}} as %s.json in this folder.",
                               f"My skill \"{r['skill']}\" needs: {r['question']}. I don't know it, so I am asking the teacher.")
            return
        done, self.run_recalls, self.run = self.run, self.run["recalls"], None
        if r["state"] == "failed":
            self.say("System", f"I stopped the skill \"{r['skill']}\" at line {r['line']}: {r['reason']}. Slots: {[v for v in r['slots'] if v]}. Nothing was stored.")
            return
        for why in r["not_written"]:
            self.say("System", f"Not saved: {why}")
        if r["learned"]:
            self.skills.save(self.state / "skills.npz")
            for sentence, reply, heard in self.run_recalls:
                if heard and sentence not in done.get("held", ()) and not self._known(sentence):
                    self._company_add(sentence, reply)
        answer = r["value"] or ""
        if answer and self.word not in done["heard"] and self.skills.fact(self.word) is None and not self._known(self.word):
            self.found.put(self.word, answer, done)
        self._found_save()
        self.say("System", f"Worked out in {r['steps']} steps.")
        self.saying = answer
        self.say("System says", answer)
        name = read_name(answer)
        if name is not None:
            self.say("System", "What I said is something I can do.")
            self._draw(name)

    def _learn_skill(self, d: dict) -> None:
        """The teacher's answer was a skill (lines and/or shapes) instead of a reply: keep it, then try the sentence on it."""
        sentence, before = self.word, len(self.skills.refused)
        try:
            name = str(d["skill"])
            lines = assemble({"slots": d["slots"], "lines": d["lines"]}) if d.get("lines") else []
            shapes = assemble_shapes(d, name)
        except (KeyError, ValueError, TypeError, IndexError) as e:
            self.say("System", f"I could not read that skill: {type(e).__name__}: {e}. Nothing was stored.")
            return
        if lines and self.skills.learn(name, lines):
            self.say("System", f"The teacher gave me the skill \"{name}\": {len(lines)} lines.")
        kept = sum(self.skills.learn_shape(row) for row in shapes) if self.skills.line(name, 0) is not None else 0
        if kept:
            self.say("System", f"Sentences like {', '.join(d['shapes'])} go to \"{name}\".")
        for why in self.skills.refused[before:]:
            self.say("System", f"Not saved: {why}")
        self.skills.save(self.state / "skills.npz")
        if not self._route(sentence):
            self.say("System", f"I kept what I was given, but \"{sentence}\" does not fit any of its shapes.")

    def _skill_answer(self) -> bool:
        """An answer to a question of a skill run, or a skill given as the answer. False: an ordinary answer."""
        answer = self.drop / f"{self.ask_name}.json"
        try:
            d = json.loads(answer.read_text())
        except (OSError, ValueError):
            d = None
        gave_skill = self.kind == "say" and isinstance(d, dict) and "skill" in d
        if self.kind not in ("fact", "choose") and not gave_skill:
            return False
        kind, self.waiting = self.kind, False
        (self.drop / f"{self.ask_name}.question.txt").unlink(missing_ok=True)
        answer.rename(answer.with_suffix(f".used_{int(time.time())}"))
        if gave_skill:
            self._learn_skill(d)
        elif kind == "choose":
            picked = [f for f in self.choices if isinstance(d, dict) and f[0] == d.get("use")]
            if len(picked) == 1:
                self._start_run(*picked[0])
            else:
                self.say("System", "I was not told which skill to use. I did nothing.")
        else:
            said = d.get("say") if isinstance(d, dict) else None
            if isinstance(d, dict) and d.get("yes") and self.guess is not None:
                said = self.guess[1]
            why = S.answer(self.run, self.asked, lambda _: None if said is None else S.pack_text(" ".join(str(said).lower().split())))
            if why:
                self.run = None
                self.say("System", f"I have no usable answer ({why}), so I stopped the skill. Nothing was stored.")
            else:
                self._run_on()
        return True

    def taught(self) -> list[str]:
        return [w for w, i in self.system.labels.words.items() if not w.startswith("say:") and self.system.names.taught(i)]

    @property
    def busy(self) -> bool:
        return self.waiting or self.steps is not None

    def heard(self, sentence: str) -> None:
        self.say("You", sentence)
        if sentence.strip().lower() == "stop" and self.waiting:
            self.waiting, self.run = False, None
            self.unknown.clear()
            (self.drop / f"{self.ask_name}.question.txt").unlink(missing_ok=True)
            self.say("System", f"I stopped waiting for \"{self.word}\". Nothing was stored.")
            return
        if self.busy:
            self.say("System", f"I am still on \"{self.word}\". Ask again when it is finished" + (", or type stop." if self.waiting else "."))
            return
        if not sentence.strip():
            return
        if self._game(sentence):
            return
        root = ROOT.match(sentence)
        if root:
            power = 3 if (root.group(1) or "").lower() == "cube" else 2
            if power == 2 and self.skills.line("root", 0) is not None:
                self._by_root(int(root.group(2)))
                return
            self._solve(int(root.group(2)), power)
            return
        redo = REDRAW.match(sentence)
        if redo:
            self._draw(" ".join(redo.group(1).lower().split()), again=True)
            return
        word = read_name(sentence)
        if word is None:
            said = " ".join(sentence.lower().split())
            if self._like(said):
                return
            self._note_words(said)
            if not self._route(said):
                self._answer(said)
        else:
            self._draw(word)

    def _game(self, sentence: str) -> bool:
        answer = sentence.strip().lower().rstrip(".!")
        if self.game and answer in ("higher", "lower", "yes", "stop"):
            low, high, place, made = self.game
            left, guess = high - low + 1, low + place
            if answer == "stop":
                self._end_game("We stopped the game.")
            elif answer == "yes":
                if not self._has_rule():
                    self.guesser.learn(left, place, 0)
                    self.guesser.games += 1
                    self.guesser.save()
                self._end_game(f"Got it: {guess}, in {made} tries.")
            else:
                low, high = G.Guesser.narrowed(low, high, guess, answer)
                if low > high:
                    self._end_game("No number is left that fits those answers. Let us start again.")
                else:
                    if not self._has_rule():
                        self.guesser.learn(left, place, high - low + 1)
                    self._guess(low, high, made + 1)
            return True
        if PRACTISE.match(sentence):
            rng = np.random.default_rng(self.guesser.games)
            self.guesser.rng = np.random.default_rng(self.guesser.games + 1)
            for _ in range(PRACTICE_GAMES):
                self.guesser.play(int(rng.integers(G.LOW, G.HIGH + 1)))
            self.guesser.save()
            average, worst = self.guesser.measure()
            secret = int(rng.integers(G.LOW, G.HIGH + 1))
            self.say("System", f"A game to show you, the number is {secret} (it is not told):")
            for line in self.guesser.show(secret):
                self.say("System", line)
            opening = G.LOW + self.guesser.place(G.N)
            self.say("System", f"Worked out from {self.guesser.games} games: {average:.2f} tries on average, {worst} at worst. I open with {opening}.")
            if self._has_rule():
                self._show_rule()
                self._ask_about("guess", ("what is the name of my skill guess?", "what is my skill guess good for?"))
            elif self.last_practice == round(average, 4):      # no longer improving (the first guess may still swap between equals)
                self._find_rule(average)
            self.last_practice = round(average, 4)
            return True
        play = PLAY.match(sentence)
        if play:
            low, high = (int(play.group(1)), int(play.group(2))) if play.group(1) else (G.LOW, G.HIGH)
            if low >= high or (not self._has_rule() and (low, high) != (G.LOW, G.HIGH)):
                self.say("System", f"I only know {G.LOW} to {G.HIGH} so far.")
                return True
            self.say("System", f"Think of a number from {low} to {high}. After each guess say higher, lower or yes.")
            self._guess(low, high, 1)
            return True
        return False

    def _has_rule(self) -> bool:
        return self.skills.line("guess", 0) is not None

    def _by_rule(self, low: int, high: int) -> int | None:
        """The guess the saved skill gives, run by the skill machine like any other skill."""
        report = S.step_on(self.skills, S.start("guess", [str(low), str(high)]))
        got = report.get("value") if report["state"] == "done" else None
        return int(got) if got and got.isdigit() and low <= int(got) <= high else None

    def _find_rule(self, as_good_as: float) -> None:
        self.say("System", "My practice has stopped changing. Looking for a rule that does as well, using what I can already do.")
        self.sums, started = {}, time.time()
        found = R.search(as_good_as, G.LOW, G.HIGH, learned=self.guesser.place, calc=self._calc)      # every sum is done by its own skills
        if found is None:
            self.say("System", "I found no short rule yet.")
            return
        formula, average = found
        self.say("System", f"I tried the formulas with my own add, subtract and divide: {len(self.sums)} different sums, {time.time() - started:.0f} s.")
        skill = R.as_skill(formula)
        if not (self.skills.learn(skill["skill"], assemble({"slots": skill["slots"], "lines": skill["lines"]}))
                and all(self.skills.learn_shape(row) for row in assemble_shapes(skill, skill["skill"]))):
            self.say("System", "I found a rule but could not save it: " + "; ".join(self.skills.refused[-2:]))
            return
        self.skills.save(self.state / "skills.npz")
        self.say("System", f"I found one: guess {R.words(formula)}, {average:.2f} tries on average. I saved it as my own skill \"guess\".")
        self._show_rule()
        self._ask_about("guess", ("what is the name of my skill guess?", "what is my skill guess good for?"))

    def _calc(self, op: str, a: int, b: int) -> int | None:
        """One sum done by the system's own skill, run by the skill machine; the same sum is not worked twice within a search."""
        if (op, a, b) not in self.sums:
            report = S.step_on(self.skills, S.start(op, [str(a), str(b)]))
            first = str(report.get("value") or "").split(" ")[0] if report["state"] == "done" else ""
            self.sums[op, a, b] = int(first) if first.isdigit() else None
        return self.sums[op, a, b]

    def _hinted(self, skill: str, big_lowers_top: bool, target: int, power: int) -> tuple[list[str], str | None]:
        """One way of hunting the number: ``skill`` picks each try from the two ends. The only thing heard back is "too big" or "too small"."""
        low, high, tries = 0, target, []
        under = over = None      # the largest try heard as too small, the smallest heard as too big
        while len(tries) < ROOT_TRIES:
            x = self._calc(skill, low, high)
            if x is None or not low <= x <= high:
                return tries, f"it gave no number between {low} and {high}"
            if x ** power == target:      # the world answering, not the system
                return tries + [f"{x}  (it can be {low} to {high})  -> right"], None
            heard = "too big" if x ** power > target else "too small"
            if heard == "too big":
                over = x if over is None else min(over, x)
            else:
                under = x if under is None else max(under, x)
            tries.append(f"{x}  (it can be {low} to {high})  -> {heard}")
            if (heard == "too big") == big_lowers_top:
                high = x - 1
            else:
                low = x + 1
            if low > high:
                between = f"; it lies between {under} and {over}" if under is not None and over == under + 1 else ""
                return tries, f"no number was left to try{between}"
        return tries, f"still not there after {ROOT_TRIES} tries"

    def _solve(self, target: int, power: int = 2) -> None:
        self.sums = {}
        known = self.skills.fact(FOR_HINTS)
        two = []      # every skill it holds whose sentence takes two things
        for name, cells in self.skills.shapes():
            if sum(c >= 128 for c in cells) == 2 and name not in two:
                two.append(name)
        if known:
            self.say("System", f"Last time \"{known}\" worked for this kind of problem, so I start with it.")
            two = [known]
        else:
            self.say("System", f"I have no skill for this. I will try each skill of mine that takes two things as the way to pick my next try: {', '.join(two)}.")
        best, way_of, closest = None, {}, None
        for skill in two:
            results = [(self._hinted(skill, way, target, power), way) for way in (True, False)]      # which end "too big" moves is not told
            solved = [(len(t), way, t) for (t, why), way in results if why is None]
            if not solved:
                (tries, why), _ = max(results, key=lambda r: len(r[0][0]))
                if "it lies between" in (why or ""):
                    closest = why.split("; ")[1]
                    self.say("System", f"  {skill}: got as close as it can.")
                else:
                    self.say("System", f"  {skill}: no good ({why}).")
                continue
            n, way, tries = min(solved)
            way_of[skill] = way
            self.say("System", f"  {skill}: found it in {n} tries, taking \"too big\" to mean it is {'lower' if way else 'higher'}.")
            if best is None or n < best[0]:
                best = (n, skill, tries)
        if best is None:
            if closest:
                self.say("System", f"There is no whole number for it: {closest}.")
            else:
                self.say("System", f"None of my skills found a whole number for {target}.")
            return
        n, skill, tries = best
        for i, line in enumerate(tries, 1):
            self.say("System", f"  Try {i}: {line}")
        self.say("System says", tries[-1].split()[0])
        if not known and self.skills.teach(FOR_HINTS, skill):
            self.skills.save(self.state / "skills.npz")
            self.say("System", f"I will remember that \"{skill}\" is what to use when I am only told too big or too small.")
        if power == 2:
            self._make_root(target, int(tries[-1].split()[0]), skill, way_of[skill])

    def _make_root(self, target: int, answer: int, picker: str, big_lowers_top: bool) -> None:
        """What did the answer have to do with the number asked? Try each two-thing skill on the answer with itself; one that gives the number back
        can stand in for whoever was saying too big or too small."""
        if self.skills.line("root", 0) is not None:
            return
        checks = []
        for name, cells in self.skills.shapes():
            if sum(c >= 128 for c in cells) == 2 and name != picker and name not in checks and self._calc(name, answer, answer) == target:
                checks.append(name)
        others = ((3, 5), (12, 7), (20, 4))      # picked: pairs to tell apart skills that agree on this one
        if checks and all(self._calc(c, a, b) == self._calc(checks[0], a, b) for c in checks for a, b in others):
            checks = checks[:1]      # the same operation under several names
        if len(checks) != 1:
            why = f"several fit: {', '.join(checks)}" if checks else "none fits"
            self.say("System", f"Which of my skills turns {answer} into {target}? {why.capitalize()}, so I make no skill yet.")
            return
        self.say("System", f"I looked for how {answer} gives {target}: \"{checks[0]}\" of {answer} and {answer}. So I can check my own tries.")
        skill = R.check_skill(picker, checks[0], big_lowers_top)
        if not (self.skills.learn("root", assemble({"slots": skill["slots"], "lines": skill["lines"]}))
                and all(self.skills.learn_shape(row) for row in assemble_shapes(skill, "root"))):
            self.say("System", "I could not save it: " + "; ".join(self.skills.refused[-2:]))
            return
        self.skills.save(self.state / "skills.npz")
        self.say("System", f"I saved a new skill \"root\", made of \"{picker}\", \"{checks[0]}\", subtract and add.")
        self._ask_about("root", ("what is the name of my skill root?", "what kind of thing is my skill root?"))

    def _by_root(self, target: int) -> None:
        report = S.step_on(self.skills, S.start("root", [str(target)]))
        got = str(report.get("value") or "") if report["state"] == "done" else ""
        if got.startswith("between "):
            self.say("System", "I have a skill for this: \"root\".")
            self.say("System says", f"no whole number; {got}")
        elif got.isdigit() and int(got) ** 2 == target:
            self.say("System", "I have a skill for this: \"root\". I work it out myself, nobody has to tell me too big or too small.")
            self.say("System says", got)
        else:
            self.say("System", f"My skill \"root\" found no whole number that times itself is {target}.")
        self._ask_about("root", ("what is the name of my skill root?", "what kind of thing is my skill root?"))

    def _ask_about(self, skill: str, questions: tuple) -> None:
        """A rule it found has no name yet: ask what it is called and what it is for, ahead of the other questions."""
        new = [q for q in questions if self._lookup(q) is None and q not in self.unknown]
        self.unknown[:0] = new

    def _show_rule(self) -> None:
        """A game on a range it never practised, every guess from the saved skill."""
        low, high = 0, 1000
        secret = int(np.random.default_rng(self.guesser.games).integers(low, high + 1))
        self.say("System", f"Trying my skill on {low} to {high}, which I never practised. The number is {secret} (it is not told):")
        for n in range(1, 30):
            guess = self._by_rule(low, high)
            if guess is None:
                self.say("System", f"  My skill did not give a guess for {low} to {high}.")
                return
            answer = "yes" if guess == secret else "higher" if secret > guess else "lower"
            self.say("System", f"  Guess {n}: {guess}  (it can be {low} to {high})  -> {answer}")
            if guess == secret:
                return
            low, high = G.Guesser.narrowed(low, high, guess, answer)

    def _guess(self, low: int, high: int, made: int) -> None:
        if self._has_rule():
            guess = self._by_rule(low, high)
            if guess is None:
                self._end_game(f"My skill did not give a guess for {low} to {high}.")
                return
            place = guess - low
            self.say("System", f"  It can be {low} to {high}; my skill \"guess\" gives {guess}.")
        else:
            place = self.guesser.place(high - low + 1)
            self.say("System", f"  It can be {low} to {high}; {self.guesser.why(low, high, place)}.")
        self.game = (low, high, place, made)
        self.game_on.touch()
        self.say("System says", f"Guess {made}: {low + place}?")

    def _end_game(self, words: str) -> None:
        self.game = None
        self.game_on.unlink(missing_ok=True)
        self.say("System", words)

    def _draw(self, word: str, *, again: bool = False) -> None:
        self.kind, self.word, self.ask_name = "draw", word, word
        self.teacher, self.canvas = None, None
        self.say("System", f"Looking up \"{word}\".")
        label = self.system.labels.label(word)
        kept = self.system.names.read(label)
        if kept is None or again:      # again: forget nothing first, the new drawing replaces the old one when it is learned
            sketch = K.find(self.sketches, word)
            if sketch is not None:
                self.say("System", "I have a person's sketch of it. Learning to draw that, from a blank start.")
                self._begin(label, sketch, None, taught=True)
                return
            self._ask(f"what is {word}?", f"Answer by the rules in FORMAT.md, as {word}.json in this folder.")
        else:
            self.say("System", "I know it. Drawing it from memory; the first picture is what memory gives before any practice.")
            self._begin(label, kept[0], kept[1], taught=False)

    def _answer(self, sentence: str) -> None:
        self.kind, self.word = "say", sentence
        self.teacher, self.canvas = None, None
        self.saying = self.taught_words = ""
        self.path, self.nudges = [], 0
        label = self.system.labels.label("say:" + sentence)
        self.ask_name = f"say-{label}"
        kept = self.speech.names.read(label)
        self.tried = None
        fact = self.skills.fact(sentence) if kept is None else None
        if fact is not None:      # told while working something else out: it is not asked twice
            self.saying = fact
            self.say("System", f"  I remember: {sentence} -> {fact}")
            self.say("System says", fact)
            return
        if kept is None:
            for q, path in N.held(self.paths, self._lookup):      # asked before and worked out then: the same steps again, no teacher
                if S.words(q) == S.words(sentence):
                    for small, reply in path:
                        self.say("System", f"  I remember: {small} -> {reply}")
                    self.saying = path[-1][1]
                    self.say("System says", self.saying)
                    return
            how = f"Answer by the rules in SAY.md, as {self.ask_name}.json in this folder."
            tried = self._try(sentence)      # its own try comes first, then the teacher
            if tried:
                self.tried = self.saying = tried
                self.say("System tries", tried)
                how = f"It tries: {tried}\n" + how
            else:
                self.say("System", "I have no idea yet.")
                how = "It has no idea yet.\n" + how
            self._ask(f"what do you say when you hear: {sentence}", how)
        else:
            self.say("System", "I have heard this. Practising what I say from memory.")
            self._begin(label, kept[0], kept[1], taught=False)

    def _try(self, sentence: str) -> str | None:
        """A guess built from what it holds, or none. For a word it does not know: the word it has heard answered most alike. For anything else its
        network's letters are used only when they spell words it has met."""
        same = SAME.match(sentence)
        if same:
            word = same.group(1) or same.group(2)
            known = {w for q, _ in self.held() for m in [SUBJECT.match(q)] if m for w in m.groups() if w}
            near = self.company.nearest(word, "reply", 1, among=known)
            return near[0][0] if near else None
        guess = self.speech.guess(sentence)
        said = decode(guess) if guess is not None else ""
        pieces = [w for w in S.words(said) if any(c.isalpha() for c in w)]
        return said if pieces and all(w in self.company.sums for w in pieces) else None

    def _ask(self, question: str, how: str) -> None:
        (self.drop / f"{self.ask_name}.question.txt").write_text(f"{question}\n{how}\n")
        self.say("System", f"I don't know it. I am asking the teacher: \"{question}\"")
        self.waiting = True
        if not (self.drop / f"{self.ask_name}.json").exists():
            self.say("System", "Waiting for the teacher... (type stop to give up)")

    def _record_try(self, right: bool, answer: str) -> None:
        with (self.state / "tries.tsv").open("a") as f:
            f.write(f"{time.strftime('%F %T')}\t{self.word}\t{self.tried}\t{'yes' if right else 'no'}\t{answer}\n")
        rows = (self.state / "tries.tsv").read_text().splitlines()
        self.say("System", f"Tries so far: {sum(r.split(chr(9))[3] == 'yes' for r in rows)} right of {len(rows)}.")

    def _kept_try(self, answer: Path, kind_words: str) -> None:
        """The teacher said yes: the try is the reply, and nothing is taught from the teacher's text."""
        answer.rename(answer.with_suffix(f".used_{int(time.time())}"))
        (self.drop / f"{self.ask_name}.question.txt").unlink(missing_ok=True)
        self.waiting = False
        try:
            tokens = encode(self.tried)
        except ValueError as e:
            self.say("System", f"The teacher said yes, but that try cannot be kept: {e}. Nothing was stored.")
            return
        self.say("Teacher", kind_words or "yes")
        net = self.speech.start(self.word)
        label = self.system.labels.label("say:" + self.word)
        self.speech.store(self.word, label, tokens, net, net.forward(self.speech.key(self.word)))
        self._save(self.speech, "words")
        self._company_add(self.word, self.tried)
        self._record_try(True, self.tried)
        self.say("System says", self.tried)
        name = read_name(self.tried)
        if name is not None:
            self.say("System", "What I said is something I can do.")
            self._draw(name)

    def _begin(self, label: int, tokens, code, *, taught: bool) -> None:
        self.label, self.tokens, self.teaching = label, tokens, taught
        self.teacher = self._render(tokens) if self.kind == "draw" else None
        if self.kind == "say":
            self.taught_words = decode(tokens)
        self.steps = self.system.token_steps(label, tokens, code) if self.kind == "draw" else self.speech.token_steps(self.word, tokens)
        self.t0 = time.time()
        self.started = False      # no curve of this round yet

    def _render(self, tokens) -> np.ndarray:
        """Stroke numbers drawn large for the person watching only; the network never sees this picture."""
        if not hasattr(self, "_shown"):
            s = self.system.session()
            e = s.app.env
            self._shown = SoftCanvasEnv(height=SHOWN, width=SHOWN, sigma=SHOWN_SIGMA, action_scale=e.action_scale, stroke_ink=e.stroke_ink)
            s.close()
        self._shown.reset(1)
        for row in np.asarray(tokens, np.float32).reshape(14, 5):
            obs = self._shown.step(row[None, :])
        return np.array(obs[0, 0])

    def tick(self) -> bool:
        """One piece of work. True when the screen should be redrawn."""
        if not self.busy and self.unknown and not self.game:      # the sentence is dealt with: now the words in it (they wait while a game is on)
            question = self.unknown.pop(0)
            if self._lookup(question) is not None:
                return False
            self.say("System", f"I have not asked: {question}")
            if not self._route(question):      # her skills first, as for a typed sentence
                self._answer(question)
            return True
        if self.waiting:
            answer = self.drop / f"{self.ask_name}.json"
            if not answer.exists():
                return False
            time.sleep(0.5)      # let the writer finish
            if self._nudged() or self._skill_answer():
                return True
            right, kind_words = self.say_source.verdict(self.ask_name) if self.kind == "say" else (False, "")
            if right and self.tried:
                self._kept_try(answer, kind_words)
                return True
            plug = self.plug if self.kind == "draw" else self.say_plug
            tokens = plug.ask(self.ask_name)
            self.waiting = False
            (self.drop / f"{self.ask_name}.question.txt").unlink(missing_ok=True)
            if tokens is None:
                why = plug.refused
                self.say("System", f"I refused the teacher's answer: {why}. Nothing was stored." if why else "The teacher says it doesn't know. Nothing was stored.")
                answer.rename(answer.with_suffix(f".not_used_{int(time.time())}"))
                return True
            answer.rename(answer.with_suffix(f".used_{int(time.time())}"))
            if self.kind == "say" and self.tried is not None:
                if kind_words:
                    self.say("Teacher", kind_words)
                self._record_try(False, decode(tokens))
            if self.kind == "draw":
                self.say("System", "The teacher answered with 14 strokes. Learning to draw them, from a blank start.")
            else:
                self.say("Teacher (only for you)", decode(tokens))
                self.say("System", "Learning to say it, from a blank start.")
            self._begin(self.system.labels.label(self.word if self.kind == "draw" else "say:" + self.word), tokens, None, taught=True)
            return True
        if self.steps is None:
            return False
        try:
            curve, seen = next(self.steps)
            self.curve, self.started = curve, True
            if self.kind == "draw":
                self.canvas = self._render(self.system.strokes)
            else:
                self.saying = decode(seen)
            k = len(curve) - 1
            if k == 0:
                self.say("System", f"Start: {curve[0]:.3f} away from the teacher's numbers (0 = exactly the same).")
                if self.kind == "say":
                    self.say("System", f"From memory alone, before practice, I would say: {self.saying}" if not self.teaching else f"Before learning I would say: {self.saying}")
            elif k % 10 == 0:
                self.say("System", f"  boundary {k}: {curve[-1]:.4f} away." + (f"  I would say: {self.saying}" if self.kind == "say" else ""))
        except StopIteration as done:
            self.steps = None
            if self.kind == "draw":
                s, blank, out, curve, _, _ = done.value
                self.system.names.write(self.label, self.tokens, out)      # latest replaces; nothing is chosen by how the round went
                self.system.store_weights(s, blank, out)
                s.close()
                self._save(self.system, "names")
            else:
                net, out, curve = done.value
                self.speech.store(self.word, self.label, self.tokens, net, out)
                self._save(self.speech, "words")
                if self.teaching:
                    self._company_add(self.word, decode(out))
                    self._learn_to_say(self.word, decode(out))
            self.say("System", f"{'Learned' if self.teaching else 'Done with'} \"{self.word}\": {curve[0]:.3f} -> {curve[-1]:.4f} away, {len(curve) - 1} boundaries, {time.time() - self.t0:.0f} s. Saved.")
            if self.kind == "say":
                words = self.saying = decode(out)      # the system's own output, never the teacher's
                self.say("System says", words)
                name = read_name(words)
                if name is not None:
                    self.say("System", "What I said is something I can do.")
                    self._draw(name)
        return True


def window(talk: Talk, lines: list, log) -> None:
    import tkinter as tk

    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    root = tk.Tk()
    root.title("NAMES: type \"draw a ...\"  or say something")
    root.geometry("1200x560")
    left, right = tk.Frame(root), tk.Frame(root)
    left.pack(side="left", fill="both", expand=True, padx=6, pady=6)
    right.pack(side="right", fill="both", expand=True, padx=6, pady=6)
    bar = tk.Frame(left)      # packed first, at the bottom: the chat can never push it off the window
    bar.pack(side="bottom", fill="x", pady=(8, 0))
    status = tk.Label(bar, font=("TkDefaultFont", 12, "bold"), anchor="w", justify="left", padx=8, pady=6, wraplength=540)      # what it is doing, and whether he can type
    status.pack(side="top", fill="x", pady=(0, 6))
    button = tk.Button(bar, text="Send", font=("TkDefaultFont", 12))
    button.pack(side="right", padx=(6, 0))
    entry = tk.Entry(bar, font=("TkDefaultFont", 14), bg="#fffbe6", relief="solid", borderwidth=2)
    entry.pack(side="left", fill="x", expand=True, ipady=6)
    chat = tk.Text(left, wrap="word", width=52, height=8, state="disabled", font=("TkDefaultFont", 15), bg="white", padx=8, pady=6)
    for tag, colour, back in (("you", "#0b3d91", "#e3edff"), ("child", "#0f5b1e", "#e4f6e0"), ("teacher", "#8a3b00", "#ffeeda")):
        chat.tag_configure(tag, foreground=colour, background=back, lmargin1=6, lmargin2=24, spacing1=6, spacing3=6)
    chat.tag_configure("system", foreground="#6b6b6b", font=("TkDefaultFont", 11), lmargin1=24, lmargin2=36)      # the workings: small and grey
    chat.tag_configure("name", font=("TkDefaultFont", 15, "bold"))
    chat.pack(side="top", fill="both", expand=True)
    chat.bind("<ButtonRelease-1>", lambda _: entry.focus_set())
    names = tk.StringVar()
    tk.Label(right, textvariable=names, wraplength=520, justify="left", font=("TkDefaultFont", 11, "bold")).pack(anchor="w")
    words = tk.Label(right, wraplength=540, justify="left", anchor="w", font=("TkDefaultFont", 14))
    words.pack(anchor="w", fill="x", pady=(6, 0))
    fig = Figure(figsize=(5.8, 3.4), dpi=100)
    ims = []
    for i, title in enumerate(("What the network draws now", "What it is learning (only for you)")):
        ax = fig.add_subplot(1, 2, i + 1)
        ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
        ims.append(ax.imshow(np.zeros((SHOWN, SHOWN)), cmap="gray", vmin=0, vmax=1, interpolation="antialiased"))
    fig.tight_layout()
    view = FigureCanvasTkAgg(fig, master=right)
    view.get_tk_widget().pack(fill="both", expand=True)
    shown = [0]

    def show() -> None:
        chat.configure(state="normal")
        for who, text in lines[shown[0]:]:
            tag = "you" if who == "You" else "teacher" if who.startswith("Teacher") else "child" if who in ("System says", "System tries") else "system"
            chat.insert("end", f"{who}: {text}\n", tag)
            if tag != "system":
                chat.tag_add("name", f"end-{len(who) + len(text) + 4}c", f"end-{len(text) + 4}c")
        shown[0] = len(lines)
        chat.configure(state="disabled"); chat.see("end")
        names.set("Names taught: " + (", ".join(talk.taught()) or "none yet"))
        words.configure(text=f"It would say now:  {talk.saying}\nTeacher (only for you):  {talk.taught_words}" if talk.taught_words else "")
        blank = np.zeros((SHOWN, SHOWN))
        ims[0].set_data(np.clip(talk.canvas, 0, 1) if talk.canvas is not None else blank)
        ims[1].set_data(np.clip(talk.teacher, 0, 1) if talk.teacher is not None else blank)
        view.draw()

    def state(text: str, colour: str, *, typing: bool, press: str | None) -> None:
        """``press``: the button's word, or None when there is nothing to press."""
        status.configure(text=text, bg=colour)
        was = str(entry.cget("state"))
        entry.configure(state="normal" if typing else "disabled", disabledbackground="#d9d9d9")
        button.configure(text=press or "Send", state="normal" if press else "disabled")
        if typing and was == "disabled":
            entry.focus_set()

    def refresh() -> None:
        if talk.waiting:
            about = f"what is {talk.word}?" if talk.kind == "draw" else f"{talk.asked['question']}  (working out: {talk.word})" if talk.kind == "fact" else f"what to say to: {talk.word}"
            state(f"WAITING for the teacher: {about}  Typing is off. Press Stop to give up.", "#ffd59e", typing=False, press="Stop")
        elif talk.steps is not None:
            k = max(len(getattr(talk, "curve", [])) - 1, 0) if talk.started else 0
            state(f"PROCESSING: {('learning' if talk.teaching else 'drawing') if talk.kind == 'draw' else ('learning what to say to' if talk.teaching else 'practising the reply to')} \"{talk.word}\", boundary {k} of up to {F.BOUNDARIES}.  Please wait, typing is off.", "#a9d4ff", typing=False, press=None)
        else:
            state("READY. Type a request below and press Enter.", "#bfe8b0", typing=True, press="Send")

    def send(_=None) -> None:
        if talk.waiting:
            talk.heard("stop"); show(); refresh()
            return
        text = entry.get().strip()
        if not text or talk.steps is not None:
            return
        entry.delete(0, "end")
        state("PROCESSING...  Please wait, typing is off.", "#a9d4ff", typing=False, press=None)
        root.update_idletasks()      # on screen before the work starts
        talk.heard(text); show(); refresh()

    def tick() -> None:
        try:
            if talk.tick():
                show(); refresh()
        except Exception as e:      # said on screen, not lost: the window stays up
            talk.steps, talk.waiting, talk.run = None, False, None
            talk.say("System", f"Something broke: {type(e).__name__}: {e}"); show(); refresh()
            raise
        finally:
            root.after((20 if talk.kind == "draw" else 80) if talk.steps is not None else 500, tick)      # words learn in a moment: paced so they can be watched

    entry.bind("<Return>", send)
    entry.bind("<KP_Enter>", send)
    button.configure(command=send)
    root.after(200, entry.focus_force)
    show()
    refresh()
    root.after(300, tick)
    root.mainloop()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--windows", nargs="+", required=True, help="window trace.jsonl files the end-of-round rule is measured from")
    ap.add_argument("--state", required=True)
    ap.add_argument("--sketches", help="folder of <name>.ndjson sketches to learn drawings from")
    ap.add_argument("--say", action="append", help="no screen: type this, run until done or waiting, exit (repeatable)")
    a = ap.parse_args()
    F.bootstrap_im2col_gemm_runtime()
    state = Path(a.state)
    state.mkdir(parents=True, exist_ok=True)
    log = state / "chat.log"
    lines = [tuple(x.split("\t", 1)) for x in log.read_text().splitlines()] if log.exists() else []

    def say(who: str, text: str) -> None:
        lines.append((who, text))
        with log.open("a") as f:
            f.write(f"{who}\t{text}\n")
        print(f"{who}: {text}", flush=True)

    gap_file = state / "stall_gap.json"      # measured once, then fixed: the window records it came from can move or go
    if not gap_file.exists():
        gap_file.write_text(json.dumps(stall_gap(a.windows)))
    talk = Talk(json.loads(Path(a.session).read_text()), state, json.loads(gap_file.read_text()), say)
    talk.sketches = Path(a.sketches) if a.sketches else None
    if not lines:
        say("System", "Type a request like \"draw a circle\".")
    if a.say is None:
        window(talk, lines, log)
        return 0
    for sentence in a.say:
        talk.heard(sentence)
        while talk.steps is not None or (talk.waiting and (talk.drop / f"{talk.ask_name}.json").exists()):
            talk.tick()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
