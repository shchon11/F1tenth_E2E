#!/bin/bash
# t7_next_full u200이 real_sensors에서 크게 무너진 까닭 가르기: 부분만 넣은 채점(64세션 = 차 128대), 이 PC 4070
REPO=/home/shchon11/F1tenth_E2E; S=$REPO/docs/pm/redesign-2026-11-29/scripts; O=/data/p1diag/exam_sens
export PYTHONPATH=$REPO/f1sim F1SIM_SRC=$REPO/f1sim CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 F1SIM_RACELINE_CACHE_ONLY=1 \
       F1SIM_EXAM_ALL_BOXES=1 F1SIM_EXAM_SAVE_BOXVIS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CK=/data/p1diag/ck/t7_next_full/plan_u200.pt
for parts in ${PARTS_LIST:-scan imu lidar}; do
  f=$O/t7_u200_part_$parts.npz
  [ -s $f ] && continue
  systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 env P1_SENSORS_PARTS=$parts nice -n 10 timeout 3600 \
    $REPO/.venv/bin/python -u -W ignore $S/p1_exam_sensors.py $CK $f map 128 line3 120 60 > ${f%.npz}.log 2>&1
  $REPO/.venv/bin/python $S/p1_score.py $f > ${f%.npz}.score.json 2>> $O/score_err.log
  echo "$parts done"
done
echo ALL DONE
