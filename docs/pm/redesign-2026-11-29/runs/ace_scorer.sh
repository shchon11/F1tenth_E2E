#!/bin/bash
# 자동 채점기 (ACE): 실행 NAME의 체크포인트가 EVERY update마다 생기면 IFAC 2026 대회 형식 시험(exam3 줄 위 상자 3개, 120 s,
# 60 s에 치움, 세션 128개 = 차 256대, 시드 20261112)을 두 조건으로 돌려 한 줄씩 scores.tsv에 씀:
#   실차 방식 = MAP 추종기 + 동역학(exam_record mode map, 기본 물리), 새 조건 = 이상 실행 + 차의 응답(p1_exam.py)
# 열: update, 조건, 무충돌 연속 바퀴, 한 번도 세게 안 닿은 세션, 재접촉 비, 최고 랩, 빈 구간 속도, 빈 구간 랩, 치운 뒤 랩, 완주 실패
# 학습 진행 기록의 감시 지표는 같은 폴더 monitor.tsv(채점 때마다 다시 씀).
# GPU: 학습 GPU(TRAIN_GPU)가 아닌 빈 GPU(사용 메모리 < 2 GB)가 있으면 거기서, 없으면 학습 GPU에서 nice 19.
# 띄우는 법(이 PC에서, 코드 사본을 맞춘 뒤): ssh shchon11@10.100.0.2 "ssh ACE 'NAME=p1a TRAIN_GPU=1 setsid nohup nice -n 10 bash /data1/shchon11_f1sim/pm/p1env/F1tenth_E2E/docs/pm/redesign-2026-11-29/runs/ace_scorer.sh > /data1/shchon11_f1sim/pm/p1runs/p1a.scorer.log 2>&1 < /dev/null &'"
B=/data1/shchon11_f1sim
source $B/env.sh
C=$B/pm/p1env/F1tenth_E2E
export PYTHONPATH=$C/f1sim CUDA_DEVICE_ORDER=PCI_BUS_ID F1SIM_RACELINE_CACHE_ONLY=1 F1SIM_EXAM_ALL_BOXES=1 F1SIM_EXAM_SAVE_BOXVIS=1
NAME=${NAME:-p1a}; EVERY=${EVERY:-100}; TRAIN_GPU=${TRAIN_GPU:-1}; ENVS=${ENVS:-256}
R=$B/pm/p1runs/$NAME
O=$B/pm/p1runs/$NAME.scores; mkdir -p $O
TSV=$B/pm/p1runs/$NAME/scores.tsv
T=$C/docs/research/plan-output-2026-11-01/tools
S=$C/docs/pm/redesign-2026-11-29/scripts
pick_gpu() {
  local g
  g=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v t=$TRAIN_GPU '$1!=t && $2<2000{print $1; exit}')
  if [ -n "$g" ]; then echo "$g 10"; else echo "$TRAIN_GPU 19"; fi
}
row() {  # u cond npz
  local j
  j=$(python $S/p1_score.py "$3" 2>>$O/score_err.log | tail -1)
  python -c '
import json, sys
u, cond, j = sys.argv[1:4]
try:
    r = json.loads(j)
except Exception:
    print(f"{u}\t{cond}\tSCORE_ERROR"); sys.exit(0)
f = lambda x, p=3: "" if x is None else (f"{x:.{p}f}" if isinstance(x, float) else str(x))
print("\t".join([u, cond, f(r["streak"], 2), f(r["clean"]), f(r["rehit"], 1), f(r["best"]), f(r["v_empty"]), f(r["lap_empty"]),
                 f(r["lap_after_rm"]), f(r["dnf"]), f(r["wall_hard"]), f(r["box_hard"]), str(r["sessions"])]))
' "$1" "$2" "$j" >> $TSV
}
export S
[ -s $TSV ] || printf "update\tcondition\tclean_streak_laps\tno_hard_session_share\trehit_ratio\tbest_lap_s\tv_empty_mps\tlap_empty_s\tlap_after_removal_s\tdnf_share\twall_hard_per_session\tbox_hard_per_session\tsessions\n" > $TSV
echo "$(date +%T) scorer for $NAME every $EVERY updates"
while true; do
  [ -s $R/progress.jsonl ] && python $S/p1_progress_tsv.py $R/progress.jsonl $R/monitor.tsv 2>/dev/null
  for ck in $(ls $R/plan_u*.pt 2>/dev/null | sort -V); do
    u=$(basename $ck .pt); u=${u#plan_u}
    [ $((u % EVERY)) -eq 0 ] || continue
    for cond in ${CONDS:-real response real_sensors}; do
      grep -q "^$u	$cond	" $TSV && continue
      read g pr <<< "$(pick_gpu)"
      echo "$(date +%T) u$u $cond on GPU $g (nice $pr)"
      if [ $cond = real ]; then
        CUDA_VISIBLE_DEVICES=$g nice -n $pr env F1SIM_SRC=$C/f1sim timeout 7200 python -u -W ignore $T/exam_record.py $ck $O/u${u}_real.npz map $ENVS line3 120 60 > $O/u${u}_real.log 2>&1
      elif [ $cond = real_sensors ]; then           # (11-30) 실차 방식 + 실차 센서
        CUDA_VISIBLE_DEVICES=$g nice -n $pr env F1SIM_SRC=$C/f1sim timeout 7200 python -u -W ignore $S/p1_exam_sensors.py $ck $O/u${u}_real_sensors.npz map $ENVS line3 120 60 > $O/u${u}_real_sensors.log 2>&1
      else
        CUDA_VISIBLE_DEVICES=$g nice -n $pr env F1SIM_SRC=$C/f1sim timeout 7200 python -u -W ignore $S/p1_exam.py $ck $O/u${u}_resp.npz $ENVS line3 120 60 > $O/u${u}_resp.log 2>&1
      fi
      f=$O/u${u}_$(case $cond in real) echo real;; real_sensors) echo real_sensors;; *) echo resp;; esac).npz
      if [ -s $f ]; then row $u $cond $f; else printf "$u\t$cond\tFAILED (see %s)\n" "${f%.npz}.log" >> $TSV; fi
    done
  done
  if [ -e $R.done ] || ! kill -0 $(cat $B/pm/p1runs/$NAME.pid 2>/dev/null) 2>/dev/null; then
    n=$(ls $R/plan_u*.pt 2>/dev/null | wc -l); done_all=1
    for ck in $(ls $R/plan_u*.pt 2>/dev/null); do u=$(basename $ck .pt); u=${u#plan_u}; [ $((u % EVERY)) -eq 0 ] || continue
      grep -q "^$u	response	" $TSV || done_all=0; done
    [ $done_all = 1 ] && { echo "$(date +%T) training gone and every checkpoint scored: stop"; break; }
  fi
  sleep 300
done
