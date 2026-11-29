#!/bin/bash
# 이 PC용 자동 채점기 (ACE에 접속할 수 없는 동안, 11-29): 실행 NAME(기본 p1a3cr, /data/p1runs/<NAME>)의 체크포인트가 EVERY update마다
# 생기면 IFAC 2026 대회 형식 시험(exam3 줄 위 상자 3개, 120 s, 60 s에 치움, 시드 20261112)을 두 조건으로:
#   real      실차 방식 = MAP 추종기 + 동역학 (exam_record mode map)
#   response  이상 실행 + 차의 응답(+ 속도 앞섬 0.141 s, 배율 1: exec_response_la.json; p1_exam.py)
#   real_sensors (11-30) 실차 방식 + 실차 센서(p1_a7의 sensors: 가린 빔 실측 구간 고정, 누락 0.5 %, 거리·입사각 잡음, IMU 진동;
#             p1_exam_sensors.py). 조건 목록은 CONDS로 바꿈
# scores.tsv 열은 ACE 채점기(ace_scorer.sh)와 같고 끝에 cars(차 수) 열. 기준선 줄(scan31b u475, hs43b u900 실차 방식)은
# p1_out/baseline_scores.jsonl에서(같은 채점기·같은 시험, ACE에서 128세션). 채점마다 대표 세션 그림 <run>/scenes/u<N>.png
# (실차 방식), u<N>_response.png (차의 응답).
# 자원(엄수): GPU는 5060(PCI 순서 0, 화면용) -- 시작 전 그 GPU의 빈 메모리가 GPU_FREE_MB 이상일 때만, nice 19; 4070(학습)은 안 씀.
# RAM: systemd-run 범위 MemoryMax=3G, 시작 전 free available >= 3.5 GB일 때만, 한 번에 하나. 학습 파일은 읽기만.
# 차 수: CARS(기본 256 = 128세션; 5060 메모리에 안 들어가면 128 = 64세션으로 줄여 cars 열에 남김)
# 띄우는 법: setsid nohup bash docs/pm/redesign-2026-11-29/runs/local_scorer.sh > /data/p1runs/p1a3cr.scorer.log 2>&1 < /dev/null &
REPO=/home/shchon11/F1tenth_E2E
PY=$REPO/.venv/bin/python
NAME=${NAME:-p1a3cr}; EVERY=${EVERY:-100}; CARS=${CARS:-256}; GPU_FREE_MB=${GPU_FREE_MB:-4500}
R=/data/p1runs/$NAME
O=/data/p1runs/$NAME.scores; mkdir -p $O $R/scenes
TSV=$R/scores.tsv
T=$REPO/docs/research/plan-output-2026-11-01/tools
S=$REPO/docs/pm/redesign-2026-11-29/scripts
RESP_CFG=$REPO/f1sim/f1sim/learn/configs/exec_response_la.json
export PYTHONPATH=$REPO/f1sim F1SIM_SRC=$REPO/f1sim CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
       F1SIM_RACELINE_CACHE_ONLY=1 F1SIM_EXAM_ALL_BOXES=1 F1SIM_EXAM_SAVE_BOXVIS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COLS="update\tcondition\tclean_streak_laps\tno_hard_session_share\trehit_ratio\tbest_lap_s\tv_empty_mps\tlap_empty_s\tlap_after_removal_s\tdnf_share\twall_hard_per_session\tbox_hard_per_session\tsessions\tcars"
fmt() {  # label cond json cars
  $PY -c '
import json, sys
u, cond, j, cars = sys.argv[1:5]
try:
    r = json.loads(j)
except Exception:
    print(f"{u}\t{cond}\tSCORE_ERROR"); sys.exit(0)
f = lambda x, p=3: "" if x is None else (f"{x:.{p}f}" if isinstance(x, float) else str(x))
print("\t".join([u, cond, f(r["streak"], 2), f(r["clean"]), f(r["rehit"], 1), f(r["best"]), f(r["v_empty"]), f(r["lap_empty"]),
                 f(r["lap_after_rm"]), f(r["dnf"]), f(r["wall_hard"]), f(r["box_hard"]), str(r["sessions"]), cars]))
' "$1" "$2" "$3" "$4"
}
if [ ! -s $TSV ]; then
  printf "$COLS\n" > $TSV
  # the baselines: same scorer, same exam, measured on ACE (128 sessions = 256 cars)
  while IFS= read -r line; do
    lab=$($PY -c 'import json,sys; print(json.loads(sys.argv[1])["label"])' "$line")
    case "$lab" in
      "scan31b 실차 방식") fmt "scan31b_u475" real "$line" 256 >> $TSV ;;
      "hs43b 실차 방식") fmt "hs43b_u900" real "$line" 256 >> $TSV ;;
    esac
  done < $S/../p1_out/baseline_scores.jsonl
fi
wait_room() {  # RAM >= 3.5 GB available and the 5060 has GPU_FREE_MB free
  while true; do
    av=$(free -m | awk '/Mem:/{print $7}')
    gf=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '$1==0{print $3-$2}')
    if [ "${av:-0}" -ge 3500 ] && [ "${gf:-0}" -ge $GPU_FREE_MB ]; then return; fi
    echo "$(date +%T) waiting: RAM available ${av} MB, 5060 free ${gf} MB"; sleep 60
  done
}
exam() {  # u cond ck
  local u=$1 cond=$2 ck=$3 f
  grep -q "^$u	$cond	" $TSV && return
  f=$O/u${u}_${cond}.npz
  local t0=$(date +%s)
  if [ -s $f ] && [ -s ${f%.npz}_boxvis.npz ]; then
    echo "$(date +%T) u$u $cond: record already there, scoring it"
  elif [ $cond = real ]; then
    wait_room; echo "$(date +%T) u$u $cond ($CARS cars) on the 5060"
    systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 nice -n 19 timeout 7200 \
      $PY -u -W ignore $T/exam_record.py $ck $f map $CARS line3 120 60 > ${f%.npz}.log 2>&1
  elif [ $cond = real_sensors ]; then                 # (11-30) 실차 방식 + 실차 센서(p1_a7의 sensors, 가린 구간 고정)
    wait_room; echo "$(date +%T) u$u $cond ($CARS cars) on the 5060"
    systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 nice -n 19 timeout 7200 \
      $PY -u -W ignore $S/p1_exam_sensors.py $ck $f map $CARS line3 120 60 > ${f%.npz}.log 2>&1
  else
    wait_room; echo "$(date +%T) u$u $cond ($CARS cars) on the 5060"
    systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 env P1_RESP=$RESP_CFG nice -n 19 timeout 7200 \
      $PY -u -W ignore $S/p1_exam.py $ck $f $CARS line3 120 60 > ${f%.npz}.log 2>&1
  fi
  echo "$(date +%T) u$u $cond done in $(( $(date +%s) - t0 )) s"
  if [ -s $f ]; then
    fmt $u $cond "$($PY $S/p1_score.py $f 2>>$O/score_err.log | tail -1)" $CARS >> $TSV
    local png=$R/scenes/u${u}.png; [ $cond = real ] || png=$R/scenes/u${u}_${cond}.png
    $PY $S/p1_scene_fig.py $f $png "$NAME u$u $cond" >> $O/fig.log 2>&1
  else
    printf "$u\t$cond\tFAILED (see %s)\n" "${f%.npz}.log" >> $TSV
  fi
}
echo "$(date +%T) local scorer for $NAME every $EVERY updates ($CARS cars, 5060)"
while true; do
  for ck in $(ls $R/plan_u*.pt 2>/dev/null | sort -V); do
    u=$(basename $ck .pt); u=${u#plan_u}
    [ $((u % EVERY)) -eq 0 ] || continue
    for cond in ${CONDS:-real response real_sensors}; do exam $u $cond $ck; done
  done
  sleep 300
done
