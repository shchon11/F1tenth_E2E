#!/bin/bash
# 1대1 자료를 늘려(세션 64 -> 320) 상대 차 표현 검사를 다시: 기록 2개 더 + 상대 차 12 m 안 결정만
D=/data/pm-arch-review-2026-11-29
S=/home/shchon11/F1tenth_E2E/docs/pm/arch-review-2026-11-29/scripts
SRC=$D/src
TOOLS=$SRC/docs/research/plan-output-2026-11-01/tools
PY=/home/shchon11/F1tenth_E2E/.venv/bin/python
RUNS=/home/shchon11/f1sim_runs
until grep -q "chain4 done" $D/chain4.out 2>/dev/null; do sleep 10; done
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled F1SIM_RACELINE_CACHE_ONLY=1 PYTHONPATH=$SRC/f1sim F1SIM_SRC=$SRC/f1sim
for SD in 20261130 20261131; do
  NAME=race_ideal_$SD
  [ -e $D/$NAME.npz ] && continue
  AV=$(free -g | awk '/Mem:/{print $7}'); [ "$AV" -lt 4 ] && { echo "RAM low"; exit 1; }
  echo "$(date +%T) rec $NAME"
  F1SIM_EXAM_SAVE_SCAN=1 F1SIM_EXAM_SAVE_MEM=1 F1SIM_EXAM4_PER=6 F1SIM_EXAM_SEED=$SD systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 \
    timeout 3600 $PY -u -W ignore $TOOLS/rec_arch.py $RUNS/pick_rc42a_u950/state_latest.pt $D/$NAME.npz ideal 192 race4 90 999 > $D/$NAME.log 2>&1
  echo "$(date +%T) rec $NAME rc $?"
done
for N in race_ideal race_ideal_20261130 race_ideal_20261131; do
  NT=4 systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 $PY -u $S/build_ds.py $N race > $D/lab_$N.log 2>&1
  echo "$(date +%T) lab $N rc $?"
done
export RACE_RECS=race_ideal,race_ideal_20261130,race_ideal_20261131 RACE_NEAR=1
for MN in frozen_mlp:3 frozen_mem:3 same:3 mid:3 deep:1 deep:3 deep:10 bev:3 bev:10 tf:3; do
  M=${MN%%:*}; N=${MN##*:}; TAG=racex_${M}_n${N}
  [ -e $D/probe/$TAG.done ] && continue
  AV=$(free -g | awk '/Mem:/{print $7}'); [ "$AV" -lt 4 ] && { echo "RAM low"; exit 1; }
  echo "$(date +%T) start $TAG"
  systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 timeout 3600 $PY -u $S/probe_run.py race $M $N 8 $TAG > $D/probe/$TAG.log 2>&1
  rc=$?; echo "$(date +%T) end $TAG rc $rc"; [ $rc -eq 0 ] && touch $D/probe/$TAG.done
done
echo "$(date +%T) chain5 done"
