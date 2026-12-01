#!/bin/bash
# TENTH 규칙 시험 채점기(12-01): IFAC 2026 규칙 그대로의 예선 시험(exam_record rules_ifac2026: Q1 -> 완충 -> Q2 상자 2개 -> 완충 -> Q3
# 60 s, exam3 은행, 세션 128개 = 차 256대, 상한 600 s, 실차 방식)을 대회 차 물리(F1SIM_EXAM_CAR)로, 실행의 체크포인트마다(EVERY update)
# 한 번씩. 추종기(MODE)는 12-01 밤부터 계획 추종(track, plan_follow.PlanFollower: 학습 실행기와 같은 지연·속도 앞섬 상수, 차가 재는
# 바퀴 속도·자이로)이 기본, MAP(map)은 고를 수 있고 그때만 고친 저속 조향(F1SIM_EXAM_MAP_LOWV, LOWV)을 쓴다. 표의 차 표시가 추종기마다
# 달라(<CAR>_track / <CAR>_lowv05) 두 판의 줄이 섞이지 않는다. ACE의 docs/pm/rules-exam-2026-11-30/ace_rules_scorer.sh
# (+ rules_queue_lowk.sh의 조건)를 서버·실행에 묶이지 않게 일반화한 것. launch_run.sh가 같은 폴더에 있는 이 파일을 학습과 함께 띄운다.
#   필수: NAME RUNS CODE(실행의 코드 사본; 시험 도구가 없으면 이 파일 옆 exam_code/F1tenth_E2E -- 아래 capable)
#   선택: EXAM_CODE(시험 코드를 정함) PY(python) ENV_SH(먼저 source) EVERY(50) EXAM_ENVS(256) SECS(600) CAR(comp_car_map08x23; 비우면
#         기본 차) MODE(track | map; 기본 track) LOWV(MODE map일 때만, 0.5; 비우면 끔) TAG(결과 표의 차 표시; 기본 track이면
#         <CAR>_track, map이면 <CAR>_lowv<LOWV의 숫자만>, CAR가 비면 없음)
#         EXAM_WORLD(시험 세계를 정함; 기본 = 비움: 체크포인트마다 exam_record가 정함 -- 학습 세계가 대회장 하나이고 그 시험
#         은행이 이 기계에 있으면 그 대회장(IFAC 2026 실행은 IFAC 그대로, p3x 같은 다른 대회장 실행은 그 대회장), 대회장 여러 곳
#         (p1b·p2)이면 IFAC 2026 예선 세계 -- world_of.rules_world)
#         CKPTS(체크포인트 폴더; 기본 $RUNS/$NAME) OUT(표; 기본 $CKPTS/rules_<TAG>.tsv -- 허브·앱이 읽는 자리, 차 없으면 rules.tsv)
#         REC(기록 폴더; 기본 $RUNS/$NAME.rules_<TAG>) EXAM_GPU(고정) TRAIN_GPUS(빈 GPU 고를 때 뺄 학습 GPU) FALLBACK_GPU(빈 GPU가 없을 때;
#         기본 TRAIN_GPUS의 첫 번호, nice 19) CONC(한 번에 도는 시험 수, 기본 1) PIDFILE(학습 pid 파일; 기본 $RUNS/$NAME.pid, 비우면
#         안 봄) DONE(이 파일이 생기면 학습 끝으로 봄; 기본 $RUNS/$NAME.done) ONLY("이름:체크포인트" 하나만 채점하고 끝)
# (12-01) 시험 설정은 EXAM_ 이름만 읽는다: launch_run.sh의 WORLD(학습 세계)·GPU(학습 GPU)·ENVS(학습 차 수)가 환경으로 새어 들어와
# p2m2(10개 대회장 세계)의 시험이 그 세계·GPU 2·1536대로 잡혀 "rules_ifac2026: one map"에서 매번 멈췄다.
# (12-01 저녁, 레시피 p3_a) 같은 예선 형식(Q1 -> Q2 상자 2개 -> Q3, 세션 128개, 대회 차, 고친 저속 조향)을 학습한 대회장에서: EXAM_WORLD를
# 주지 않으면 exam_record가 체크포인트의 학습 세계로 정한다(위). 표 끝에 세 칸을 더 씀(box_rehit.py --tsv): Q2 상자 중 한 번이라도
# 닿은 것 / 만난 것(boxes_hit_met), 첫 지나감에 닿은 비율 %(first_pass_hit_pct), 닿은 다음 바퀴에 또 닿은 비율 %(next_lap_rehit_pct).
# 허브·앱은 머리 이름으로 칸을 읽으므로 앞 12칸은 그대로; 세 이름이 없는 옛 머리의 표는 머리 줄 끝에 붙여 고침
# (12-01 검토) 마지막 칸 exam_world: 시험한 대회장 이름(기록의 map, 예 korea26_scan+duct+smooth). 대회장 하나인 학습 세계의 시험 은행이
# 이 기계에 없으면 IFAC로 바꾸지 않고 그 체크포인트 줄을 FAILED: <까닭>으로 씀(전에는 로그 한 줄만 남기고 IFAC에서 시험).
# 시험 코드는 EXAM_WORLD를 주지 않으면 world_of.rules_world가 있어야 쓴다(c9ed9298~f042bd9d 사이 사본은 학습 세계로 시험해 대회장
# 여러 곳 실행이 다시 "one map"에서 멈춤)
# 끝: 학습이 끝나고(pid 없음 또는 DONE) 체크포인트가 모두 채점되면. 멈추기: <RUNS>/<NAME>.rules_scorer.pid의 PID에 kill(그 PID 하나;
# 돌던 시험은 그 프로세스 묶음이라 setsid로 띄운 경우 kill -- -<PID>로 함께). 쓰는 곳은 OUT·REC뿐.
set -u
[ -n "${ENV_SH:-}" ] && source "$ENV_SH"
for v in NAME RUNS CODE; do
  [ -n "${!v:-}" ] || { echo "FAIL $v 없음"; exit 2; }
done
PY=${PY:-python}
EVERY=${EVERY:-50}; EXAM_ENVS=${EXAM_ENVS:-256}; SECS=${SECS:-600}; CONC=${CONC:-1}
CAR=${CAR-comp_car_map08x23}; MODE=${MODE:-track}
case "$MODE" in
  track) [ -n "${LOWV:-}" ] && echo "$(date +%T) LOWV=$LOWV 무시: 고친 저속 조향은 MAP 추종기에만"; LOWV="";;
  map) LOWV=${LOWV-0.5};;
  *) echo "FAIL MODE는 track 또는 map: $MODE"; exit 2;;
esac
if [ -z "${TAG+x}" ]; then
  TAG=""
  if [ -n "$CAR" ]; then
    if [ "$MODE" = track ]; then TAG=${CAR}_track; else TAG=$CAR${LOWV:+_lowv$(printf '%s' "$LOWV" | tr -cd '0-9')}; fi
  fi
fi
case "$TAG" in ""|comp_car*) ;; *) echo "FAIL TAG는 comp_car로 시작해야 허브가 대회 차로 읽음: $TAG"; exit 2;; esac
EXAM_WORLD=${EXAM_WORLD:-}
capable() {   # 그 코드 사본에 이 시험의 도구가 다 있나: rules_ifac2026, (차) F1SIM_EXAM_CAR, (저속 조향) F1SIM_EXAM_MAP_LOWV, 채점기,
              # (MODE track) 차가 재는 값으로 따라가는 계획 추종기(command_dr, 12-01 밤 -- 그 전 사본의 track은 참 자세·옛 상수),
              # (EXAM_WORLD를 안 주면) 시험 세계를 정하는 world_of.rules_world
  local x=$1/docs/research/plan-output-2026-11-01/tools/exam_record.py
  [ -s "$x" ] && grep -q rules_ifac2026 "$x" && [ -s "$1/docs/research/plan-output-2026-11-01/tools/rules_ifac2026.py" ] \
    && [ -s "$1/docs/pm/rules-exam-2026-11-30/rules_score.py" ] && [ -s "$1/docs/pm/audit-2026-11-28/C_scripts/comp_metrics.py" ] \
    && { [ -z "$CAR" ] || grep -q F1SIM_EXAM_CAR "$x"; } && { [ -z "$LOWV" ] || grep -q F1SIM_EXAM_MAP_LOWV "$x"; } \
    && { [ "$MODE" != track ] || grep -q command_dr "$x"; } \
    && { [ -n "$EXAM_WORLD" ] || { grep -q rules_world "$x" \
         && grep -q "def rules_world" "$1/docs/research/plan-output-2026-11-01/tools/world_of.py" 2>/dev/null; }; }
}
# (12-01) 시험을 돌리는 코드: EXAM_CODE(주면 그것) -> 실행의 코드 사본(CODE: 학습과 같은 코드라 그 체크포인트를 읽음) -> 이 파일 옆의
# 시험 전용 사본(exam_code/F1tenth_E2E). 옛 코드 사본(예 ACE p1env_m)은 대회 차·저속 조향·rules_ifac2026을 몰라 시험이 조건 없이
# 돌거나 실패하므로 쓰지 않는다
XC=$(dirname "$0")/exam_code/F1tenth_E2E
if [ -z "${EXAM_CODE:-}" ]; then
  for c in "$CODE" "$XC"; do capable "$c" && { EXAM_CODE=$c; break; }; done
fi
[ -n "${EXAM_CODE:-}" ] && capable "$EXAM_CODE" || {
  echo "FAIL 시험 도구(rules_ifac2026 · F1SIM_EXAM_CAR$([ -z "$LOWV" ] || printf ' · F1SIM_EXAM_MAP_LOWV')$([ "$MODE" != track ] || printf ' · 계획 추종기(command_dr)') · rules_score.py · comp_metrics.py$([ -n "$EXAM_WORLD" ] || printf ' · world_of.rules_world'))가 있는 코드 사본 없음: $CODE, $XC"
  exit 4; }
# (12-01 저녁) EXAM_WORLD가 비면 체크포인트마다 exam_record가 정함: 학습 세계가 대회장 하나면 그 대회장(시험 은행이 이 기계에 없으면
# 실패 -- 12-01 검토), 대회장 여러 곳이면 시험 코드의 IFAC 2026 예선 세계 가운데 이 기계에 시험 은행이 있는 것(_d1 = 서버, 없으면
# 이 PC 경로판) -- 전에 이 파일의 ifac_world가 늘 주던 것
CKPTS=${CKPTS:-$RUNS/$NAME}
OUT=${OUT:-$CKPTS/rules${TAG:+_$TAG}.tsv}
REC=${REC:-$RUNS/$NAME.rules${TAG:+_$TAG}}
PIDFILE=${PIDFILE-$RUNS/$NAME.pid}; DONE=${DONE:-$RUNS/$NAME.done}
T=$EXAM_CODE/docs/research/plan-output-2026-11-01/tools
SCORE=${RULES_SCORE:-$EXAM_CODE/docs/pm/rules-exam-2026-11-30/rules_score.py}
for f in "$T/exam_record.py" "$SCORE" ${EXAM_WORLD:+"$EXAM_WORLD"}; do
  [ -s "$f" ] || { echo "FAIL 없음: $f"; exit 4; }
done
REHIT=$T/box_rehit.py                                   # (12-01) 표 끝 세 칸; 없는 옛 시험 코드면 "-"
echo "$(date +%T) 시험 코드: $EXAM_CODE ($(head -c 80 "$EXAM_CODE/SYNCED" 2>/dev/null | head -1)), 세계: ${EXAM_WORLD:-체크포인트의 학습 대회장(대회장 하나 + 시험 은행), 아니면 IFAC 2026}, 차 $EXAM_ENVS대"
mkdir -p "$REC" "$(dirname "$OUT")"
rm -f "$REC"/*.running                                  # 앞서 멈춘 채점기가 남긴 표지(이 실행의 채점기는 하나)
export PYTHONPATH=$EXAM_CODE/f1sim CUDA_DEVICE_ORDER=PCI_BUS_ID F1SIM_RACELINE_CACHE_ONLY=1
EXTRA_HEAD="boxes_hit_met\tfirst_pass_hit_pct\tnext_lap_rehit_pct\texam_world"
[ -s "$OUT" ] || printf "update\tsessions\tfull_autonomy_pct\tq1_pass_pct\tq1_time_med_s\tq2_pass_pct\tq2_time_med_s\tq2_box_contacts_per_session\tq3_best_lap_med_s\tq3_best_lap_min_s\tstages_3/2/1/0_pct\tunfinished\t$EXTRA_HEAD\n" > "$OUT"
# (12-01) 더한 칸 이름이 없는 옛 머리: 머리 줄 끝에 붙임(옛 줄은 그 칸이 비어 읽힘) -- 12칸 머리는 네 칸, 세 칸까지 있는 머리는 exam_world
( flock 9
  if ! head -n 1 "$OUT" | grep -q next_lap_rehit_pct; then sed -i "1s|\$|\t$EXTRA_HEAD|" "$OUT"
  elif ! head -n 1 "$OUT" | grep -q exam_world; then sed -i "1s|\$|\texam_world|" "$OUT"; fi ) 9>> "$OUT.lock"

pick_gpu() {   # -> "<GPU> <nice>": GPU가 정해졌으면 그것, 아니면 학습 GPU 밖의 빈 GPU(< 2000 MiB), 없으면 FALLBACK_GPU(nice 19)
  if [ -n "${EXAM_GPU:-}" ]; then echo "$EXAM_GPU 10"; return; fi
  local g fb
  g=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | \
      awk -F', ' -v t=" ${TRAIN_GPUS:-} " 'index(t, " "$1" ")==0 && $2<2000{print $1; exit}')
  fb=${FALLBACK_GPU:-${TRAIN_GPUS%% *}}
  if [ -n "$g" ]; then echo "$g 10"; else echo "${fb:-0} 19"; fi
}

exam() {   # 이름 체크포인트: 시험 한 판 -> 기록 $REC/<이름>.npz, 표에 한 줄
  local u=$1 ck=$2 g pr f line
  read -r g pr <<< "$(pick_gpu)"
  echo "$(date +%T) $u rules_ifac2026 ${TAG:-기본 차} ($MODE) on GPU $g (nice $pr)"
  f=$REC/$u.npz
  CUDA_VISIBLE_DEVICES=$g nice -n "$pr" env F1SIM_SRC="$EXAM_CODE/f1sim" ${EXAM_WORLD:+F1SIM_EXAM_WORLD="$EXAM_WORLD"} ${CAR:+F1SIM_EXAM_CAR=$CAR} \
    ${LOWV:+F1SIM_EXAM_MAP_LOWV=$LOWV} timeout 10800 "$PY" -u -W ignore "$T/exam_record.py" "$ck" "$f" "$MODE" "$EXAM_ENVS" rules_ifac2026 \
    "$SECS" 60 > "$REC/$u.log" 2>&1
  if [ -s "$f" ]; then
    line="$u	$("$PY" "$SCORE" --tsv "$f" "$u" 2>>"$REC/score_err.log" | cut -f2-)"
    # (12-01) Q2 상자: 닿은 것/만난 것, 첫 지나감에 닿음 %, 닿은 다음 바퀴에 또 닿음 %
    rh=$([ -s "$REHIT" ] && "$PY" "$REHIT" --tsv "$f" 2>>"$REC/score_err.log" | tail -n 1)
    # (12-01 검토) 시험한 대회장: 기록의 map
    ew=$("$PY" -c 'import sys, numpy as np; print(str(np.load(sys.argv[1], allow_pickle=True)["map"]))' "$f" 2>>"$REC/score_err.log")
    line="$line	${rh:-$(printf -- '-\t-\t-')}	${ew:--}"
  else
    # (12-01 검토) 까닭을 줄에: exam_record의 "[rules] FAIL ..." 줄, 없으면 로그의 마지막 줄(파이썬 오류 등)
    why=$(grep -a '^\[rules\] FAIL' "$REC/$u.log" 2>/dev/null | tail -n 1)
    [ -n "$why" ] || why=$(grep -a -v '^[[:space:]]*$' "$REC/$u.log" 2>/dev/null | tail -n 1)
    why=$(printf '%s' "$why" | tr '\t\r\n' '   ' | cut -c1-300)
    line=$(printf '%s\tFAILED: %s (see %s)' "$u" "${why:-no log}" "$REC/$u.log")
  fi
  ( flock 9; printf '%s\n' "$line" >> "$OUT" ) 9>> "$OUT.lock"
  echo "$(date +%T) $u done"
  rm -f "$REC/$u.running"
}

queue() {   # 이름 체크포인트: 아직 표에 없고 돌지 않으면 (CONC 안에서) 띄움
  local u=$1 ck=$2
  grep -q "^$u	" "$OUT" && return 0
  [ -e "$REC/$u.running" ] && return 0
  [ -s "$ck" ] || return 0
  [ $(( $(date +%s) - $(stat -c %Y "$ck") )) -ge 60 ] || return 0       # 쓰는 중일 수 있는 파일은 다음 차례에
  while [ "$(jobs -rp | wc -l)" -ge "$CONC" ]; do sleep 10; done
  touch "$REC/$u.running"
  exam "$u" "$ck" &
}

if [ -n "${ONLY:-}" ]; then
  queue "${ONLY%%:*}" "${ONLY#*:}"; wait; exit 0
fi
alive() {
  [ -e "$DONE" ] && return 1
  [ -z "$PIDFILE" ] && return 0
  kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null
}
echo "$(date +%T) rules scorer for $NAME every $EVERY updates -> $OUT (${TAG:-기본 차}, 추종기 $MODE, 한 번에 $CONC)"
while true; do
  running=1; alive || running=0
  for ck in $(ls "$CKPTS"/plan_u*.pt 2>/dev/null | sort -V -r); do      # 새 체크포인트부터: 목록에 최근 값이 먼저 뜨게
    u=$(basename "$ck" .pt); u=${u#plan_u}
    [ $((u % EVERY)) -eq 0 ] || continue
    queue "$u" "$ck"
  done
  if [ $running = 0 ]; then
    wait
    left=0
    for ck in $(ls "$CKPTS"/plan_u*.pt 2>/dev/null); do
      u=$(basename "$ck" .pt); u=${u#plan_u}
      [ $((u % EVERY)) -eq 0 ] || continue
      grep -q "^$u	" "$OUT" || left=1
    done
    [ $left = 0 ] && { echo "$(date +%T) training gone and every checkpoint scored: stop"; break; }
  fi
  sleep 120
done
