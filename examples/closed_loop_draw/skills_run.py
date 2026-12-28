"""The counts for skills step 1, on a memory of its own. Writes nothing but its own output."""
import json
import random
import sys
from pathlib import Path

from examples.closed_loop_draw.test_skills import COLUMNS, column_fact, drive, learned, teacher, unused_sum
from src.closed_loop import skills as S

out: dict = {}
m = learned("add")
out["memory items for add"] = m.model.covered
r, asked = drive(m, "add", ["47", "85"], teacher)
out["47+85, no facts first"] = {"answer": r["value"], "asked": asked, "moves": r["steps"]}

m, rng, asked_all = learned("add"), random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0), 0
sums = {}
for n in (2, 4, 8, 20):
    right, most = 0, 0
    for _ in range(100):
        x, y = unused_sum(rng, n, rng.randint(1, n))
        if rng.random() < 0.5:
            x, y = y, x
        r, asked = drive(m, "add", [x, y], teacher)
        right, asked_all, most = right + (r.get("value") == str(int(x) + int(y))), asked_all + len(asked), max(most, r.get("steps", 0))
    sums[f"{n} digits"] = f"{right}/100, longest run {most} moves"
runoff = [(str(10 ** k - 1), "1") for k in (1, 2, 3, 4, 8, 20)]
sums["carry off the front"] = f"{sum(drive(m, 'add', [x, y], teacher)[0].get('value') == str(int(x) + 1) for x, y in runoff)}/{len(runoff)}"
out["sums, facts asked as met"] = sums
out["column facts asked in all"] = asked_all
out["memory used after"] = f"{m.model.covered}/{m.model.width}"
out["refused"] = m.refused

full = learned("add", "reverse", "command", "pair", "forever", "grow")
for c in COLUMNS:
    full.teach(*column_fact(*c))
out["six skills + all 180 facts"] = {"used": f"{full.model.covered}/{full.model.width}", "refused": full.refused,
                                    "facts read back": sum(full.fact(column_fact(*c)[0]) == column_fact(*c)[1] for c in COLUMNS)}
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
