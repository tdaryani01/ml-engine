#!/bin/bash
D=<scratch-drive>/draw_giveup_2026-12-30; N=$HOME/pilot_tmp/draw/window_state_2026-12-27_names; W=$HOME/Projects/worktrees
L=$HOME/pilot_tmp/steps_lessons_2026-12-28; P=$HOME/Projects/ml-engine/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
quiet() { [ -z "$(find $N/drop -maxdepth 1 -name '*.question.txt')" ] && [ ! -e $N/game_on ] && [ $(( $(date +%s) - $(stat -c %Y $N/chat.log) )) -ge 10 ]; }
ok=
for i in $(seq 1 300); do
  systemctl --user kill -s STOP teach-more
  sleep 12; quiet && { ok=1; break; }
  systemctl --user kill -s CONT teach-more; sleep 4
done
[ "$ok" ] || { systemctl --user kill -s CONT teach-more; echo "no quiet moment, window unchanged"; exit 1; }
systemctl --user stop draw-names teach-more
mkdir -p $D/now && (cd $N && cp session.json labels.json stall_gap.json chat.log *.npz $D/now/) && cp $N/skills.npz $D/skills_before.npz
export PYTHONPATH=$W/contracts-main/src:$W/ml-links
cd $W/ml-links
if timeout 900 nice $P $D/install.py $D/now/skills.npz $D/real_facts.json > $D/install.log 2>&1; then
  grep "^ladder" $D/install.log
  cp $D/now/skills.npz $N/skills.npz
  git -C $W/ml-view merge -q --ff-only draw/links && echo "window code: $(git -C $W/ml-view log --oneline -1 | cut -c1-50)"
else
  echo "install failed, window unchanged"; tail -n 3 $D/install.log | cut -c1-200
fi
start() { systemd-run --user -q --unit=$1 --setenv=DISPLAY=:0 --setenv=XAUTHORITY=$(ls /run/user/1000/.mutter-Xwaylandauth.*|head -1) "${@:2}"; }
systemctl --user reset-failed draw-names teach-more 2>/dev/null
start draw-names /bin/bash $HOME/Projects/for-owner/resume_names.sh
sleep 60
start teach-more -p StandardOutput=append:$L/out_more.log -p StandardError=append:$L/out_more.log $P -u $L/more.py
sleep 60; echo "window $(systemctl --user is-active draw-names), typist $(systemctl --user is-active teach-more)"; grep -v boundary $N/chat.log | tail -n 3 | cut -c1-120; date +"up %T"
