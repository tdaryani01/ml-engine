"""The fresh comparison model of a brain-window round, trained in its own process (fab52 2026-11-29). Run: ``python -m examples.closed_loop_draw.fresh_worker <state>/fresh/job_rNNNN.json``.
The job is written by the window (training-manager ``maze/fresh_background.py``): it carries the config, the seed, the commands and the drawing, so nothing here reads the window. Writes only its own result file."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np


def main(job_file: str) -> None:
    job = json.loads(Path(job_file).read_text())
    spec = job["session"]
    for sub in ("maze", "walker_tree", "src"):
        p = os.path.join(spec["tm_root"], sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    import draw_run
    import fresh_background as FB
    from examples.closed_loop_draw.session import build_brain_session
    from utils.conv_dispatch import bootstrap_im2col_gemm_runtime

    bootstrap_im2col_gemm_runtime()

    def make(sp: dict):
        target = np.load(sp["target_npy"]) if sp.get("target_npy") else None
        return build_brain_session(sp["cfg"], int(sp["seed"]), int(sp["shape"]), int(sp["val"]), target)

    FB.run_job(Path(job_file), make, draw_run)


if __name__ == "__main__":
    main(sys.argv[1])
