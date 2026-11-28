#!/bin/bash
# 실행 B(p1b) 학습용 상자 배치 묶음 (ACE, p1env_b 사본으로; 11-29 07:30에 실제로 돌린 방식). 세계: configs/plan_world_p1b_base8.json
#  - 상자를 두는 6개 지도: layout_bank.py(판정 출발선 = 매끄럽게 한 중심선, BANK_LINE=smooth), 시드 20261130 + 7919k
#    (시험 묶음 20261112 / 20261129 / 20261206과 다름). 판정은 5 cm 격자 지도에서(+smooth 1.25 cm 격자는 판정기의 거리 계산이
#    16배라 트랙당 약 7시간이 걸렸음; 상자 좌표는 세계 좌표, 트랙 이름·중심선 길이는 같음을 p1_bank_merge.py가 확인).
#    트랙마다 프로세스 2개 x 1000 배치, ICRA 2022(가장 느림)는 14개 x 143.
#  - 상자를 두지 않는 2개 지도(IV 2026, ICRA 2025: 코스 파일 none_reason, 차로가 좁음): 상자 없는 배치 하나(compbench.layouts empty)
# 쓰는 곳: /data1/shchon11_f1sim/pm/p1b_data/ 만. GPU=<번호>(기본 0; 판정기는 GPU를 조금만 씀)
# 띄우는 법(이 PC에서): ssh shchon11@10.100.0.2 "ssh ACE 'GPU=0 setsid nohup bash -s > /data1/shchon11_f1sim/pm/p1b_data/bank.log 2>&1 < /dev/null &'" < 이 파일
B=/data1/shchon11_f1sim
source $B/env.sh
C=$B/pm/p1env_b/F1tenth_E2E
export PYTHONPATH=$C/f1sim CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
D=$B/pm/p1b_data; P=$D/parts5; BK=$D/bank_train_base8; mkdir -p $P $BK
W=$C/f1sim/f1sim/learn/configs/plan_world_p1b_base8.json
cd $C
for t in "iv2026 real:iv2026+smooth" "icra2025 real:icra2025+smooth"; do
  set -- $t
  nice -n 10 python -W ignore -m f1sim.compbench.layouts empty "$2" $P/empty_$1 && cp $P/empty_$1/bank.pt $BK/empty_$1.pt
done
python - <<PY
import json
w = json.load(open("$W"))
w["tracks"] = w["tracks"].replace("+smooth", "")
json.dump(w, open("$P/world_5cm.json", "w"), indent=1)
PY
cd $C/docs/research/plan-output-2026-11-01/tools
one() {  # part-index track n
  BANK_WORLD=$P/world_5cm.json BANK_TRACKS=$2 BANK_LINE=smooth BANK_SEED=$((20261130 + 7919 * $1)) BANK_DEVICE=cuda \
    nice -n 10 python -u -W ignore layout_bank.py $P/world_5cm.json $P/part_$1.pt $3 > $P/part_$1.log 2>&1 < /dev/null &
}
k=2
for t in real:pnu2025 real:iccas2024 real:iv2024 real:cdc2024 real:icra2023_short; do one $k $t 1000; one $((k + 1)) $t 1000; k=$((k + 2)); done
for k in $(seq 20 33); do one $k real:icra2022+duct 143; done
wait
files=""; for k in 2 3 4 5 6 7 8 9 10 11 $(seq 20 33); do files="$files $P/part_$k.pt"; done
python -W ignore $C/docs/pm/redesign-2026-11-29/scripts/p1_bank_merge.py $BK/train6.pt $W $files && touch $D/BANK_READY && echo "$(date +%T) BANK READY"
