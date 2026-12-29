"""After enough games, look for a short rule that plays as well as what was learned, and write it as a skill.

The rule may use only skills the system already has (add, subtract, divide), the two ends of the range and the numbers 1, 2, 3. Which formula
it is, is not given: every one is tried by playing it, and the shortest that does at least as well as the learned moves is taken. The formulas are
built from both ends, so nothing assumes that only the size of the range matters."""
from __future__ import annotations

ATOMS = ("low", "high", 1, 2, 3)
OPS = {"add": "+", "subtract": "-", "divide": "/"}


def in_python(op: str, a: int, b: int) -> int | None:
    """One operation on whole numbers of nought and up; None where there is no such answer. Stands in for the system's own skills in tests."""
    if op == "add":
        return a + b
    if op == "subtract":
        return a - b if a >= b else None
    return a // b if b else None


def value(e, low: int, high: int, calc=in_python) -> int | None:
    if e == "low":
        return low
    if e == "high":
        return high
    if isinstance(e, int):
        return e
    a, b = value(e[1], low, high, calc), value(e[2], low, high, calc)
    return None if a is None or b is None else calc(e[0], a, b)


def average(e, low: int, high: int, calc=in_python) -> float | None:
    """Average tries over every number in the range when guessing by ``e``; None if it ever guesses outside what is still possible."""
    total, todo = 0, [(low, high)]
    while todo:
        a, b = todo.pop()
        if a > b:
            continue
        g = value(e, a, b, calc)
        if g is None or not a <= g <= b:
            return None
        total += b - a + 1
        todo += [(a, g - 1), (g + 1, b)]
    return total / (high - low + 1)


def words(e) -> str:
    if not isinstance(e, tuple):
        return str(e)
    return f"({words(e[1])} {OPS[e[0]]} {words(e[2])})"


def search(as_good_as: float, low: int, high: int, learned=None, most: int = 2, calc=in_python):
    """(formula, its average) for the shortest formula that needs no more tries than ``as_good_as``, or None. Among equally short ones: fewer tries,
    then the one that more often guesses what was learned."""
    by_size = {0: list(ATOMS)}
    for size in range(1, most + 1):
        by_size[size] = [(op, a, b) for op in OPS for left in range(size) for a in by_size[left] for b in by_size[size - 1 - left]]
        fit = []
        for e in by_size[size]:
            got = average(e, low, high, calc)
            if got is not None and got <= as_good_as + 1e-9:
                same = sum(value(e, low, low + n - 1, calc) == low + learned(n) for n in range(2, high - low + 2)) if learned else 0
                fit.append((got, -same, len(fit), e))
        if fit:
            best = min(fit)
            return best[3], best[0]
    return None


def as_skill(e) -> dict:
    """The formula as skill lines the teacher's skills are written in, run by the same machine."""
    slots, lines = ["low", "high"], []

    def slot() -> str:
        slots.append(f"t{len(slots)}")
        return slots[-1]

    def put(node) -> str:
        if node in ("low", "high"):
            return node
        out = slot()
        if isinstance(node, int):
            lines.append(["set", out, str(node)])
            return out
        a, b = put(node[1]), put(node[2])
        lines.append(["do", node[0], [[a, 0], [b, 1]], out])
        if node[0] != "divide":
            return out
        first = slot()      # divide also says the remainder: the number is its first word
        lines.append(["take", out, first, "word", "front"])
        return first

    result = put(e)
    lines.append(["stop", result])
    return {"skill": "guess", "slots": slots, "shapes": ["guess between [low] and [high]"], "lines": lines}


def check_skill(picker: str, check: str, big_lowers_top: bool) -> dict:
    """A skill made of skills: try with ``picker``, turn the try into a number with ``check`` of itself, and narrow by which side of the asked
    number that lands. The order of steps is written here; which skills fill it, and which way "too big" points, were found by trying."""
    lower_top = [["do", "subtract", [["x", 0], ["one", 1]], "high"]]
    raise_bottom = [["do", "add", [["x", 0], ["one", 1]], "low"]]
    too_big, too_small = (lower_top, raise_bottom) if big_lowers_top else (raise_bottom, lower_top)
    lines = [["set", "low", "0"], ["set", "high", "0"], ["set", "one", "1"], ["do", "add", [["n", 0], ["high", 1]], "high"],
             ["do", picker, [["low", 0], ["high", 1]], "x"],      # line 4: the loop
             ["do", check, [["x", 0], ["x", 1]], "p"],
             ["if_equal", "p", "[n]", 0],      # 6: -> done
             ["do", "subtract", [["p", 0], ["n", 1]], "d"], ["take", "d", "sign", "char", "front"],
             ["if_equal", "sign", "-", 0]]      # 9: -> too small
    lines += [*too_big, ["if_equal", "one", "[one]", 0]]
    lines[9][-1] = len(lines)
    lines += [*too_small]
    check_at = len(lines)      # have the ends crossed? then there is no whole number, and it lies between them
    lines[check_at - len(too_small) - 1][-1] = check_at
    lines += [["do", "subtract", [["high", 0], ["low", 1]], "d"], ["take", "d", "sign", "char", "front"], ["if_equal", "sign", "-", check_at + 4],
              ["if_equal", "one", "[one]", 4], ["set", "r", "between "], ["put", "high", "r", "back"], ["set", "w", " and "], ["put", "w", "r", "back"],
              ["put", "low", "r", "back"], ["stop", "r"], ["stop", "x"]]
    lines[6][-1] = len(lines) - 1
    return {"skill": "root", "slots": ["n", "low", "high", "one", "x", "p", "d", "sign", "r", "w"], "shapes": ["find the square root of [n]"],
            "lines": lines}
