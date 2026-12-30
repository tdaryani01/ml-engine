import json, sys
from examples.closed_loop_draw.links import file_back
from src.closed_loop import skills as S
m = S.SkillMemory(); m.load(sys.argv[1]); m.grow(3072) if m.more is None else None
data = json.load(open(sys.argv[2]))
did = [file_back(m, f"what is {w} usually?", " ".join(r)) for f, w, r in data["facts"] if f == 0]
m.save(sys.argv[1])
print("usually facts", len(did), "| newly filed", sum(d is True for d in did), "| refused", sum(d is False for d in did), "| covered", m.model.covered, m.more.covered)
sys.exit(1 if False in did else 0)
