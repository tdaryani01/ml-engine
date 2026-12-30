"""The way back, kept as facts in the same memory: what is heard is also filed under the word of the reply, numbered, so a skill can reach
"something that once had this word" by whole key. Which word is the thing and which the property is not said anywhere else.

A route is a list of steps (sentence form, direction): "f" asks the form about the current word, "b" takes any one thing that had the current word
as that form's reply. ``as_skill`` writes a route as ordinary skill lines."""
from __future__ import annotations

import re


def hear(memory, forms: list[str], form: int, subject: str, reply: str) -> bool:
    """Teach the sentence and its way back."""
    held = memory.fact(f"count {form} {reply}")
    k = 0 if held is None else int(held)
    return (memory.teach(forms[form].format(subject), reply) and memory.teach(f"link {form} {reply} {k}", subject)
            and memory.teach(f"count {form} {reply}", str(k + 1)))


def as_skill(forms: list[str], route: list[tuple[int, str]], asked: str, name: str) -> dict:
    """``asked``: the sentence pattern the skill answers, with {} where the word goes."""
    lines: list[list] = [["put", "x", "cur", "back"]]
    ends: list[int] = []      # lines that jump to "nothing"

    def on_empty(slot: str) -> None:
        ends.append(len(lines))
        lines.append(["if_empty", slot, 0])

    for form, way in route:
        if way == "f":
            lines.append(["quiet", forms[form].format("[cur]"), "[nxt]"])
        else:
            lines.append(["quiet", f"count {form} [cur]", "[n]"])
            on_empty("n")
            lines.append(["pick", "n", "k", "number"])
            lines.append(["quiet", f"link {form} [cur] [k]", "[nxt]"])
        lines += [["set", "cur", ""], ["put", "nxt", "cur", "back"]]
        on_empty("cur")
    lines.append(["stop", "cur"])
    for i in ends:
        lines[i][-1] = len(lines)
    lines += [["set", "cur", "nothing"], ["stop", "cur"]]
    return {"skill": name, "slots": ["x", "cur", "nxt", "n", "k"], "shapes": [asked.format("[x]")], "lines": lines}


def hear_words(memory, forms: list[str], form: int, subject: str, reply: list[str]) -> bool:
    """A reply of several words: the sentence once, and a way back from each word."""
    if not memory.teach(forms[form].format(subject), " ".join(reply)):
        return False
    for word in reply:
        held = memory.fact(f"count {form} {word}")
        k = 0 if held is None else int(held)
        if not (memory.teach(f"link {form} {word} {k}", subject) and memory.teach(f"count {form} {word}", str(k + 1))):
            return False
    return True


def as_word_skill(forms: list[str], route: list[tuple[int, str]], asked: str, name: str) -> dict:
    """As ``as_skill``, for replies of several words: a forward step takes one of them."""
    skill = as_skill(forms, route, asked, name)
    lines, out, moved = skill["lines"], [], {}
    for i, line in enumerate(lines):
        moved[i] = len(out)
        out.append(list(line))
        if line[0] == "quiet" and line[2] == "[nxt]" and not line[1].startswith("link "):      # several words came back: one of them
            out[-1][2] = "[n]"
            out.append(["pick", "n", "nxt", "word"])
    for line in out:
        if line[0] == "if_empty":
            line[-1] = moved[line[-1]]
    return {**skill, "lines": out}


USUALLY = 0      # the form number the ways back of "what is X usually?" are filed under: the one her "name it" skill reads


def file_back(memory, sentence: str, reply: str) -> bool | None:
    """A newly taught "what is X usually?": the fact and a way back from each word, each way filed once however often this is called.
    None: not that kind of sentence, or nothing new. False: the memory refused a write."""
    m = re.fullmatch(r"what is ([a-z]+) usually\?", sentence)
    words = [w for w in dict.fromkeys(re.findall(r"[a-z]+", reply.lower())) if w not in ("nothing", "yes", "no")]
    if m is None or not words:
        return None
    thing, changed = m[1], False
    if memory.fact(sentence) != " ".join(words):
        if not memory.teach(sentence, " ".join(words)):
            return False
        changed = True
    for word in words:
        n = int(memory.fact(f"count {USUALLY} {word}") or 0)
        if any(memory.fact(f"link {USUALLY} {word} {k}") == thing for k in range(n)):
            continue
        if not (memory.teach(f"link {USUALLY} {word} {n}", thing) and memory.teach(f"count {USUALLY} {word}", str(n + 1))):
            return False
        changed = True
    return True if changed else None
