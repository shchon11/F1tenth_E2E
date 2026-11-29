#!/bin/bash
# 실행 B(p1b) 자동 채점기 (ACE, p1env_b 사본): 체크포인트가 EVERY update마다 생기면 처음 보는 대회 지도마다 대회 형식 시험
# (줄 위 상자 3개, 120 s, 60 s에 치움, IFAC 차 256대 / 나머지 128대, 실차 방식 = MAP 추종기 + 동역학)을 돌려 scores.tsv에 한 줄씩:
#   ifac    IFAC 2026 (k26scan, exam3 묶음 = p1a 채점기와 같은 시험)
#   iccas25 ICCAS 2025 (compbench 개발용 묶음 realmaps_korea_2025_iccas)
#   icra26c ICRA 2026 Classic (compbench 개발용 묶음 realmaps_icra2026_classic; 보상 거리장 수리(plan_reward LAP_SHORT) 들어간 코드)
# 기준선(같은 채점기·같은 시험): BASELINES의 체크포인트를 BASELINE_MAPS 지도마다 한 번 (update 열 = 이름; IFAC 기준선은 p1_out에 있음)
# 열: update, 지도, 무충돌 연속 바퀴, 한 번도 세게 안 닿은 세션, 재접촉 비, 최고 랩, 빈 구간 속도, 빈 구간 랩, 치운 뒤 랩, 완주 실패, ...
# GPU: TRAIN_GPUS 밖의 빈 GPU(< 2 GB)가 있으면 거기서, 없으면 FALLBACK_GPU에서 nice 19 (그동안 그 GPU의 학습이 조금 느려짐)
# 띄우는 법(이 PC에서): ssh shchon11@10.100.0.2 "ssh ACE 'NAME=p1b setsid nohup nice -n 10 bash /data1/shchon11_f1sim/pm/p1env_b/F1tenth_E2E/docs/pm/redesign-2026-11-29/runs/ace_scorer_p1b.sh > /data1/shchon11_f1sim/pm/p1runs/p1b.scorer.log 2>&1 < /dev/null &'"
B=/data1/shchon11_f1sim
source $B/env.sh
C=$B/pm/p1env_b/F1tenth_E2E
D=$B/pm/p1b_data
export PYTHONPATH=$C/f1sim CUDA_DEVICE_ORDER=PCI_BUS_ID F1SIM_RACELINE_CACHE_ONLY=1 F1SIM_EXAM_ALL_BOXES=1 F1SIM_EXAM_SAVE_BOXVIS=1
NAME=${NAME:-p1b}; EVERY=${EVERY:-100}; TRAIN_GPUS=${TRAIN_GPUS:-"0 2"}; FALLBACK_GPU=${FALLBACK_GPU:-2}; ENVS=${ENVS:-256}
MAPS=${MAPS:-"ifac iccas25 icra26c ifac+sensors"}
BASELINES=${BASELINES:-"hs43b_u900:$B/runs/hs43b/plan_u900.pt scan31b_u475:$D/base_ckpt/scan31b_u475.pt"}
# the baselines on IFAC 2026 are in p1_out/baseline_scores.jsonl (this scorer, this exam): only the other maps here
BASELINE_MAPS=${BASELINE_MAPS:-"iccas25 icra26c"}
R=$B/pm/p1runs/$NAME
O=$B/pm/p1runs/$NAME.scores; mkdir -p $O
TSV=$R/scores.tsv; mkdir -p $R
T=$C/docs/research/plan-output-2026-11-01/tools
S=$C/docs/pm/redesign-2026-11-29/scripts
world_of_map() {
  case $1 in
    ifac) echo $C/f1sim/f1sim/learn/configs/plan_world_korea26scan_qual_d1.json ;;
    iccas25) echo $D/world_exam_iccas25.json ;;
    icra26c) echo $D/world_exam_icra26c.json ;;
  esac
}
envs_of_map() {  # cars: IFAC 256 (128 sessions, as p1a's scorer and p1_out baselines), the others 128 (64 sessions, as compbench)
  case $1 in ifac) echo $ENVS ;; *) echo ${ENVS_OTHER:-128} ;; esac
}
pick_gpu() {
  local g
  g=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v t=" $TRAIN_GPUS " 'index(t, " "$1" ")==0 && $2<2000{print $1; exit}')
  if [ -n "$g" ]; then echo "$g 10"; else echo "$FALLBACK_GPU 19"; fi
}
row() {  # u map npz
  local j
  j=$(python $S/p1_score.py "$3" 2>>$O/score_err.log | tail -1)
  python -c '
import json, sys
u, m, j = sys.argv[1:4]
try:
    r = json.loads(j)
except Exception:
    print(f"{u}\t{m}\tSCORE_ERROR"); sys.exit(0)
f = lambda x, p=3: "" if x is None else (f"{x:.{p}f}" if isinstance(x, float) else str(x))
print("\t".join([u, m, f(r["streak"], 2), f(r["clean"]), f(r["rehit"], 1), f(r["best"]), f(r["v_empty"]), f(r["lap_empty"]),
                 f(r["lap_after_rm"]), f(r["dnf"]), f(r["wall_hard"]), f(r["box_hard"]), str(r["sessions"])]))
' "$1" "$2" "$j" >> $TSV
}
exam() {  # label ckpt map
  local u=$1 ck=$2 m=$3 g pr f
  grep -q "^$u	$m	" $TSV && return
  [ -s "$ck" ] || return
  read g pr <<< "$(pick_gpu)"
  echo "$(date +%T) $u $m on GPU $g (nice $pr)"
  f=$O/${u}_${m}.npz
  local m0=${m%+sensors} tool=$T/exam_record.py
  [ "$m0" != "$m" ] && tool=$S/p1_exam_sensors.py          # (11-30) "<지도>+sensors" = 그 지도, 실차 방식 + 실차 센서
  CUDA_VISIBLE_DEVICES=$g nice -n $pr env F1SIM_SRC=$C/f1sim F1SIM_EXAM_WORLD=$(world_of_map $m0) timeout 7200 \
    python -u -W ignore $tool $ck $f map $(envs_of_map $m0) line3 120 60 > $O/${u}_${m}.log 2>&1
  if [ -s $f ]; then row $u $m $f; else printf "$u\t$m\tFAILED (see %s)\n" "${f%.npz}.log" >> $TSV; fi
}
[ -s $TSV ] || printf "update\tmap\tclean_streak_laps\tno_hard_session_share\trehit_ratio\tbest_lap_s\tv_empty_mps\tlap_empty_s\tlap_after_removal_s\tdnf_share\twall_hard_per_session\tbox_hard_per_session\tsessions\n" > $TSV
echo "$(date +%T) scorer for $NAME every $EVERY updates, maps: $MAPS"
while true; do
  [ -s $R/progress.jsonl ] && python $S/p1_progress_tsv.py $R/progress.jsonl $R/monitor.tsv 2>/dev/null
  for ck in $(ls $R/plan_u*.pt 2>/dev/null | sort -V); do
    u=$(basename $ck .pt); u=${u#plan_u}
    [ $((u % EVERY)) -eq 0 ] || continue
    for m in $MAPS; do exam $u $ck $m; done
  done
  for bl in $BASELINES; do                     # once per map (skipped once its row is in)
    for m in $BASELINE_MAPS; do exam ${bl%%:*} ${bl#*:} $m; done
  done
  if [ -e $R.done ] || ! kill -0 $(cat $B/pm/p1runs/$NAME.pid 2>/dev/null) 2>/dev/null; then
    done_all=1
    for ck in $(ls $R/plan_u*.pt 2>/dev/null); do u=$(basename $ck .pt); u=${u#plan_u}; [ $((u % EVERY)) -eq 0 ] || continue
      for m in $MAPS; do grep -q "^$u	$m	" $TSV || done_all=0; done; done
    [ $done_all = 1 ] && { echo "$(date +%T) training gone and every checkpoint scored: stop"; break; }
  fi
  sleep 300
done
