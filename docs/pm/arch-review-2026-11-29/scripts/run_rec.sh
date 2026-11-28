#!/bin/bash
# 구조 심사(2026-11-29) 기록: 학습 없음. 4070 한 번에 하나, RAM 4 GB 상한, 시작 전 available >= 4 GB 확인.
# 코드는 현재 커밋을 내보낸 사본(/data/pm-arch-review-2026-11-29/src) -- 작업 트리의 진행 중 수정과 무관.
#  R1 solo_ideal_s : hs43b u900, 이상 실행 + 학습 잡음(평균 + 첫 단계 조향·속도 표본), 줄 위 상자 3개, 120 s, 치우지 않음, 세션 64
#  R2 solo_map     : hs43b u900, 실차 방식(MAP + 동역학), 같은 배치, 결정적
#  R3 race_ideal   : rc42a u950, exam4 방식 1대1(상대 = exam4 기준 복사본, 페이스 4가지, 출발 2가지, 상자 유무), 90 s, 세션 64
OUT=/data/pm-arch-review-2026-11-29
SRC=$OUT/src
TOOLS=$SRC/docs/research/plan-output-2026-11-01/tools
PY=/home/shchon11/F1tenth_E2E/.venv/bin/python
RUNS=/home/shchon11/f1sim_runs
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled F1SIM_RACELINE_CACHE_ONLY=1 PYTHONPATH=$SRC/f1sim F1SIM_SRC=$SRC/f1sim
export F1SIM_EXAM_SAVE_SCAN=1 F1SIM_EXAM_SAVE_MEM=1 F1SIM_EXAM_SAVE_VALUE=1
run() {  # name ckpt mode count secs extra-env...
  local NAME=$1 CK=$2 MODE=$3 COUNT=$4 SECS=$5; shift 5
  [ -e $OUT/$NAME.npz ] && { echo "$(date +%T) skip $NAME"; return; }
  local AV=$(free -g | awk '/Mem:/{print $7}')
  if [ "$AV" -lt 4 ]; then echo "$(date +%T) RAM available ${AV} GB < 4: stop"; exit 1; fi
  local GU=$(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader | grep 4070 | awk -F', ' '{print $2}' | tr -dc 0-9)
  if [ "${GU:-0}" -gt 1500 ]; then echo "$(date +%T) 4070 in use (${GU} MiB): stop"; exit 1; fi
  echo "$(date +%T) start $NAME (RAM avail ${AV} GB, 4070 used ${GU} MiB)"
  env "$@" systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 \
    timeout 3600 $PY -u -W ignore $TOOLS/rec_arch.py $CK $OUT/$NAME.npz $MODE 128 $COUNT $SECS 999 > $OUT/$NAME.log 2>&1
  echo "$(date +%T) end $NAME rc $?"
}
run solo_ideal_s $RUNS/pick_hs43b_u900/state_latest.pt ideal line3 120 F1SIM_EXAM_ALL_BOXES=1 F1SIM_EXAM_SAVE_BOXVIS=1 F1SIM_EXAM_SAMPLE=1 F1SIM_EXAM_SEED=20261129
run solo_map     $RUNS/pick_hs43b_u900/state_latest.pt map   line3 120 F1SIM_EXAM_ALL_BOXES=1 F1SIM_EXAM_SAVE_BOXVIS=1 F1SIM_EXAM_SEED=20261129
run race_ideal   $RUNS/pick_rc42a_u950/state_latest.pt ideal race4 90  F1SIM_EXAM4_PER=4 F1SIM_EXAM_SEED=20261129
echo "$(date +%T) all done"; touch $OUT/rec.done
