#!/bin/bash
# M5-D 시연 자료 한 묶음: fleet_demo.py(배운 정책을 학습 환경 그대로, 업데이트 없음)를 메모리 3 GB 상한으로 돌리며
# fleet_record.py로 결정마다의 내보내기를 모은다. 4070 금지: DEVICE=cpu(기본) 또는 DEVICE=cuda GPU=1(= 5060, CUDA 기본 순서).
#   NAME=demo_a SEED=1 ENVS=128 UPDATES=3 bash fleet_demo.sh    -> /data/tenth/fleetdev/<NAME>, 기록 /data/tenth/fleetdev/<NAME>_rec
set -e
R=${RUNS:-/data/tenth/fleetdev}; NAME=${NAME:-demo_a}; CK=${CKPT:-$HOME/f1sim_runs/pick_hs43b_u900/state_latest.pt}
T=/home/shchon11/F1tenth_E2E/docs/pm/sim-m5-2026-11-29/tools
cd /home/shchon11/F1tenth_E2E
GPU_ENV="CUDA_VISIBLE_DEVICES="
[ "${DEVICE:-cpu}" = "cuda" ] && GPU_ENV="CUDA_VISIBLE_DEVICES=${GPU:-1}"
mkdir -p $R/$NAME
python3 $T/fleet_record.py $R/$NAME $R/${NAME}_rec 100000 ${REP:-0} > $R/${NAME}_rec.log 2>&1 &
RP=$!
systemd-run --user --scope -q -p MemoryMax=${MEM:-3G} -p MemorySwapMax=0 env PYTHONPATH=f1sim $GPU_ENV OMP_NUM_THREADS=${THREADS:-3} \
  .venv/bin/python -u -W ignore $T/fleet_demo.py $CK $R $NAME --envs ${ENVS:-128} --updates ${UPDATES:-3} --device ${DEVICE:-cpu} \
  --seed ${SEED:-1} > $R/$NAME.log 2>&1 || echo "plan_rl 끝남(코드 $?)" >> $R/$NAME.log
kill $RP 2>/dev/null || true
cp $R/$NAME/live_fleet.json $R/${NAME}_rec/ 2>/dev/null || true
ls $R/${NAME}_rec | wc -l
