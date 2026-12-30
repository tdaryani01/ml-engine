#!/bin/bash
# ml-engine draw/live (skills, no-walks, found kept apart, nudging): the names window. Main laptop. Questions appear in the state folder's drop.
W=~/Projects/worktrees; N=~/pilot_tmp/draw/window_state_2026-12-27_names
cd $W/ml-view || exit 1
exec env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$W/contracts-main/src:$W/ml-view \
  ~/Projects/ml-engine/.venv/bin/python -u -m examples.closed_loop_draw.names_window --session $N/session.json --state $N --sketches <scratch-drive>/quickdraw_2026-12-29 --windows ~/pilot_tmp/draw/window_state_2026-12-26_memory_loose/trace.jsonl ~/pilot_tmp/draw/window_state_2026-12-26_memory_exact/trace.jsonl ~/pilot_tmp/draw/window_state_2026-12-26_memory_weights/trace.jsonl
