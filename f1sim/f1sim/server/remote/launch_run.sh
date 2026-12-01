#!/bin/bash
# TENTH 새 훈련 띄우기(12-01). 앱 서버(training.py / train_launch.py)가 이 파일을 실행할 PC의 한 곳에 두고(원격 ACE:
# 사용자 설정 remote.scripts, 예 /data1/shchon11_f1sim/pm/tenth) 환경 변수로 부른다. 원본: f1sim/f1sim/server/remote/launch_run.sh.
#   필수: NAME RECIPE WORLD CODE RUNS GPU ENVS ARGS(표준 학습 인자, library/training.yaml standard_args)
#   선택: QUESTION INIT UPDATES(1000) SAVE_EVERY(50) SEED(1) PY(python) ENV_SH(먼저 source) SCORER(채점기 스크립트) SCORER_MAPS SCORER_EVERY
#         SCORER_FALLBACK_GPU(채점기가 빈 GPU를 못 찾을 때 쓸 GPU; 비우면 채점기 기본값) CHECK_ARGS(0 = 인자 미리 검사 끔, 시험용)
#         RULES_SCORER(0 = 규칙 시험 채점기 안 띄움) RULES_EVERY(50)
#   (12-01) 이 파일 옆에 rules_scorer.sh가 있으면 규칙 시험 채점기(IFAC 2026 규칙 시험, 대회 차 물리 + 고친 저속 조향)도 함께 띄운다:
#   빈 GPU(학습 GPU 밖, < 2000 MiB) 우선, 없으면 학습 GPU(nice 19). 결과 <RUNS>/<이름>/rules_<차 표시>.tsv(허브·앱이 읽는 자리).
#   WORLD가 이름만이면 $CODE/f1sim/f1sim/learn/configs/ 안의 파일.
# 하는 일: 같은 이름이 있으면 거절 -> 인자 미리 검사(plan_rl --check-args: 구성(recipe)이 정하는 인자는 ARGS에서 빼고 "DROPPED <인자>",
# 다른 거절은 시작 전에 "FAIL 인자 검사: <까닭>") -> 질문을 로그 첫 줄에 -> setsid nohup nice -n 10 학습 -> pid 파일 -> 최대 GPU 메모리 기록기
# (<실행 폴더>/<이름>.gpu_mem.json, 다음 '예상 메모리'에 씀) -> 채점기(있으면, 기존 p1 실행과 같은 시험) -> "STARTED <이름> <pid>".
# 쓰는 곳은 RUNS 아래만. 다른 프로세스는 건드리지 않는다.
if [ "$1" = "__mem" ]; then
  # 최대 GPU 메모리 기록기: 학습 pid가 사는 동안 20 s마다 그 pid의 사용량(MiB)을 보고 가장 큰 값을 남김
  P=$2; OUT=$3; INFO=$4; max=0
  while kill -0 "$P" 2>/dev/null; do
    u=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v p="$P" '$1==p{print $2}')
    if [ -n "$u" ] && [ "$u" -gt "$max" ] 2>/dev/null; then
      max=$u
      printf '{%s, "max_mib": %s, "t": %s}\n' "$INFO" "$max" "$(date +%s)" > "$OUT.tmp" && mv "$OUT.tmp" "$OUT"
    fi
    sleep 20
  done
  exit 0
fi
set -e
[ -n "$ENV_SH" ] && source "$ENV_SH"
for v in NAME RECIPE WORLD CODE RUNS GPU ENVS; do
  [ -n "${!v}" ] || { echo "FAIL $v 없음"; exit 2; }
done
case "$NAME" in *[!0-9A-Za-z_-]*) echo "FAIL 이름에 쓸 수 없는 글자: $NAME"; exit 2;; esac
case "$RECIPE" in *[!0-9A-Za-z_.-]*) echo "FAIL 구성 이름: $RECIPE"; exit 2;; esac
PY=${PY:-python}
mkdir -p "$RUNS"
if [ -e "$RUNS/$NAME/progress.jsonl" ] || [ -e "$RUNS/$NAME.pid" ]; then
  echo "FAIL 같은 이름의 실행이 있음: $RUNS/$NAME"; exit 3
fi
case "$WORLD" in /*) ;; *) WORLD=$CODE/f1sim/f1sim/learn/configs/$WORLD ;; esac
[ -s "$WORLD" ] || { echo "FAIL 세계 파일 없음: $WORLD"; exit 4; }
[ -d "$CODE/f1sim" ] || { echo "FAIL 코드 사본 없음: $CODE"; exit 4; }
export PYTHONPATH=$CODE/f1sim CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
cd "$CODE"
EXTRA=""
[ -n "$INIT" ] && EXTRA="--init $INIT --init-critic --lr-warmup 10"
# (12-01) 인자 미리 검사: 표준 인자 가운데 구성이 정하는 것(예 p1_m2의 --plan-hit-share)은 구성에 맡긴다(ARGS에서 뺌). 학습 코드가
# 말하는 거절("--recipe R sets --X = v; the command line gave w (leave it to the recipe)")을 그대로 읽으므로 그 서버의 코드 사본 기준.
drop_flag() {   # drop_flag --x 인자들... -> --x(와 그 값)를 뺀 인자들
  local f=$1 out=()
  shift
  while [ $# -gt 0 ]; do
    if [ "$1" = "$f" ]; then
      shift
      case "${1:-}" in --*|"") ;; *) shift ;; esac
      continue
    fi
    case "$1" in "$f="*) shift; continue ;; esac
    out+=("$1")
    shift
  done
  echo "${out[*]}"
}
if [ "${CHECK_ARGS:-1}" != 0 ]; then
  ok=""
  for _ in 1 2 3 4 5 6 7 8; do
    # shellcheck disable=SC2086
    if why=$("$PY" -W ignore -m f1sim.learn.plan_rl --check-args --name "$NAME" --runs "$RUNS" --recipe "$RECIPE" --world "$WORLD" \
      --envs "$ENVS" --updates "${UPDATES:-1000}" --save-every "${SAVE_EVERY:-50}" --seed "${SEED:-1}" $ARGS $EXTRA 2>&1 >/dev/null); then
      ok=1; break
    fi
    why=$(printf '%s\n' "$why" | grep -v '^[[:space:]]*$' | tail -n 1)
    flag=$(printf '%s' "$why" | sed -n 's/.* sets \(--[A-Za-z0-9-]*\) = .*leave it to the recipe.*/\1/p')
    if [ -z "$flag" ]; then
      echo "FAIL 인자 검사: $why"; exit 5
    fi
    # shellcheck disable=SC2086
    ARGS=$(drop_flag "$flag" $ARGS)
    echo "DROPPED $flag"
  done
  [ -n "$ok" ] || { echo "FAIL 인자 검사: 구성과 겹치는 인자가 너무 많음"; exit 5; }
fi
LOG=$RUNS/$NAME.log
printf '%s\n' "${QUESTION:-질문: (없음)}" > "$LOG"
printf '%s\n' "${QUESTION:-질문: (없음)}" > "$RUNS/$NAME.question.txt"
echo "code: $(cat "$CODE/SYNCED" 2>/dev/null || echo "$CODE") world: $WORLD gpu: $GPU envs: $ENVS init: ${INIT:-none} by: tenth" >> "$LOG"
# shellcheck disable=SC2086
setsid nohup nice -n 10 "$PY" -u -W ignore -m f1sim.learn.plan_rl --name "$NAME" --runs "$RUNS" --recipe "$RECIPE" --world "$WORLD" \
  --envs "$ENVS" --updates "${UPDATES:-1000}" --save-every "${SAVE_EVERY:-50}" --seed "${SEED:-1}" $ARGS $EXTRA \
  >> "$LOG" 2>&1 < /dev/null &
P=$!
echo "$P" > "$RUNS/$NAME.pid"
INFO="\"name\": \"$NAME\", \"recipe\": \"$RECIPE\", \"envs\": $ENVS, \"gpu\": \"$GPU\""
setsid nohup nice -n 19 bash "$0" __mem "$P" "$RUNS/$NAME.gpu_mem.json" "$INFO" > /dev/null 2>&1 < /dev/null &
if [ -n "$SCORER" ] && [ -f "$SCORER" ]; then
  env NAME="$NAME" MAPS="${SCORER_MAPS:-ifac}" EVERY="${SCORER_EVERY:-50}" CODE="$CODE" TRAIN_GPUS="$GPU" \
    ${SCORER_FALLBACK_GPU:+FALLBACK_GPU="$SCORER_FALLBACK_GPU"} \
    setsid nohup nice -n 10 bash "$SCORER" > "$RUNS/$NAME.scorer.log" 2>&1 < /dev/null &
  echo $! > "$RUNS/$NAME.scorer.pid"
fi
RS=$(dirname "$0")/rules_scorer.sh
if [ "${RULES_SCORER:-1}" != 0 ] && [ -f "$RS" ]; then
  # (12-01) 학습의 WORLD·GPU·ENVS는 시험 설정이 아님(p2m2: 학습 세계·학습 GPU·1536대가 새어 들어가 시험이 멈춤) -> 지우고 넘김
  env -u WORLD -u GPU -u ENVS NAME="$NAME" RUNS="$RUNS" CODE="$CODE" PY="$PY" EVERY="${RULES_EVERY:-50}" TRAIN_GPUS="$GPU" FALLBACK_GPU="$GPU" \
    setsid nohup nice -n 10 bash "$RS" > "$RUNS/$NAME.rules_scorer.log" 2>&1 < /dev/null &
  echo $! > "$RUNS/$NAME.rules_scorer.pid"
fi
echo "STARTED $NAME $P"
