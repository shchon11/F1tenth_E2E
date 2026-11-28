#!/bin/bash
# 기억 사용 분석(2026-11-29) 기록: 감사 C와 같은 예선 시험(이상 실행, 상자 3개 줄 위, 120 s, 60 s에 치움, 세션 128개)을
# 이전 도구 exam_record.py 그대로 돌리되, 결정마다 GRU 입력 특징과 기억 상태(_mem.npz), 상자별 트랙 따라 앞 거리·보임(_boxvis.npz)을 더 남김.
# 학습 없음. 4070(CUDA_VISIBLE_DEVICES=0) 한 번에 하나, RAM 3.5 GB 상한.
OUT=/data/pm-memory-use-2026-11-29
TOOLS=/home/shchon11/F1tenth_E2E/docs/research/plan-output-2026-11-01/tools
PY=/home/shchon11/F1tenth_E2E/.venv/bin/python
RUNS=/home/shchon11/f1sim_runs
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled F1SIM_RACELINE_CACHE_ONLY=1 PYTHONPATH=/home/shchon11/F1tenth_E2E/f1sim
export F1SIM_EXAM_ALL_BOXES=1 F1SIM_EXAM_SAVE_MEM=1 F1SIM_EXAM_SAVE_BOXVIS=1
run() {  # name ckpt seed
  local NAME=$1 CK=$2 SEED=$3
  [ -e $OUT/$NAME.npz ] && { echo "$(date +%T) skip $NAME"; return; }
  local AV=$(free -g | awk '/Mem:/{print $7}')
  if [ "$AV" -lt 4 ]; then echo "$(date +%T) RAM available ${AV} GB < 4: stop"; exit 1; fi
  echo "$(date +%T) start $NAME (RAM avail ${AV} GB)"
  F1SIM_EXAM_SEED=$SEED systemd-run --user --scope -q -p MemoryMax=3500M -p MemorySwapMax=0 \
    timeout 3600 $PY -u -W ignore $TOOLS/exam_record.py $CK $OUT/$NAME.npz ideal 256 line3 120 60 > $OUT/$NAME.log 2>&1
  echo "$(date +%T) end $NAME rc $?"
}
run mem_scan31b_s1112 $RUNS/pick_scan31b_u475/state_latest.pt 20261112
run mem_hs43b_s1112   $RUNS/pick_hs43b_u900/state_latest.pt  20261112
run mem_scan31b_s1128 $RUNS/pick_scan31b_u475/state_latest.pt 20261128
run mem_hs43b_s1128   $RUNS/pick_hs43b_u900/state_latest.pt  20261128
echo "$(date +%T) all done"; touch $OUT/rec.done
