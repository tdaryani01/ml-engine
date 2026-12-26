"""The list of drawings for memory_run: in turn a new one, an earlier one again, and an earlier one with every point moved by about one pixel.

    python memory_rounds.py picture_seeds.txt N > rounds.json"""
import json
import sys

import numpy as np

seeds = list(dict.fromkeys(int(x) for x in open(sys.argv[1]).read().split()))      # the list repeats drawings: a "new" one must be new
rng = np.random.default_rng(0)
rounds, earlier = [], []
for k in range(int(sys.argv[2])):
    group = ("new", "seen", "near")[k % 3]
    if group == "new":
        earlier.append(seeds[len(earlier)])
        rounds.append(dict(seed=earlier[-1], group=group))
    else:
        seed = earlier[int(rng.integers(len(earlier)))]
        rounds.append(dict(seed=seed, group=group, **({} if group == "seen" else dict(move=1.0, move_seed=k))))
print(json.dumps(rounds))
