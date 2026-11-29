#!/bin/bash
# 새 채점 조건 real_sensors(실차 방식 + 실차 센서)로 기준 정책과 t7_next_full을 한 번씩: 이 PC 4070(PCI 1), 차 256대 = 128세션
REPO=/home/shchon11/F1tenth_E2E; S=$REPO/docs/pm/redesign-2026-11-29/scripts; O=/data/p1diag/exam_sens; mkdir -p $O
export PYTHONPATH=$REPO/f1sim F1SIM_SRC=$REPO/f1sim CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 F1SIM_RACELINE_CACHE_ONLY=1 \
       F1SIM_EXAM_ALL_BOXES=1 F1SIM_EXAM_SAVE_BOXVIS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for job in "scan31b_u475 /home/shchon11/f1sim_runs/pick_scan31b_u475/state_latest.pt" "hs43b_u900 /home/shchon11/f1sim_runs/pick_hs43b_u900/state_latest.pt" \
           "t7_u200 /data/p1diag/ck/t7_next_full/plan_u200.pt"; do
  set -- $job
  [ -s $O/$1_real_sensors${SUF:-}.npz ] && continue
  while [ $(free -m | awk '/Mem:/{print $7}') -lt 3500 ]; do sleep 30; done
  t0=$(date +%s)
  systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 nice -n 10 timeout 3600 $REPO/.venv/bin/python -u -W ignore \
    $S/p1_exam_sensors.py $2 $O/$1_real_sensors${SUF:-}.npz map 256 line3 120 60 > $O/$1_real_sensors${SUF:-}.log 2>&1
  echo "$1 $(( $(date +%s) - t0 )) s"
  $REPO/.venv/bin/python $S/p1_score.py $O/$1_real_sensors${SUF:-}.npz > $O/$1_real_sensors${SUF:-}.score.json 2>> $O/score_err.log
done
echo ALL DONE
