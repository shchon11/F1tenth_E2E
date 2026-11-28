#!/bin/bash
# 실행 A (p1a): IFAC 2026 단일 지도, 처음부터, --recipe p1_base. ACE에서 실행(이 PC에서: 아래 '띄우는 법').
# 쓰는 곳은 /data1/shchon11_f1sim/pm 아래만. GPU는 GPU=<번호>(기본 1, nvidia-smi 번호 = PCI 순서).
# 띄우는 법(이 PC에서, 코드 사본을 먼저 맞춤):
#   bash docs/pm/redesign-2026-11-29/scripts/ace_sync_p1env.sh
#   ssh shchon11@10.100.0.2 "ssh ACE 'GPU=1 bash -s'" < docs/pm/redesign-2026-11-29/runs/ace_p1a.sh
# 실행 B(기반)는 같은 스크립트를 NAME=p1base WORLD=<다지도 세계 json> GPU=2 로.
set -e
# (11-29 08시) hs43a/hs43b 명령줄에 있던 기본값 아닌 인자 6개(--plan-hit-share 0.0 --tail-target driven --tail-trunk
# --tail-trunk-ratio 0.5 --mem-chunk 128 --opp-restart-s 2.0)를 처음 판(p1a, p1b)에서 빠뜨렸음 -> 되살림
B=/data1/shchon11_f1sim
source $B/env.sh
export PYTHONPATH=$B/pm/p1env/F1tenth_E2E/f1sim CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-1}
R=$B/pm/p1runs; mkdir -p $R
cd $B/pm/p1env/F1tenth_E2E
W=${WORLD:-$PYTHONPATH/f1sim/learn/configs/plan_world_korea26scan_qual_d1.json}
NAME=${NAME:-p1a}
INIT=${INIT:-}
[ -e $R/$NAME/progress.jsonl ] && { echo "already ran: $R/$NAME"; exit 1; }
used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$CUDA_VISIBLE_DEVICES '$1==g{print $2}')
[ "${used:-99999}" -lt 2000 ] || { echo "GPU $CUDA_VISIBLE_DEVICES not free (${used} MiB used)"; exit 1; }
Q=${QUESTION:-"질문: 차의 응답을 넣은 조건 + 반복 충돌 대책으로 처음부터 배운 정책이, 실차 방식 시험에서 지금 최고(scan31b u475, hs43b u900)보다 덜 박고 같은 상자를 다시 박지 않는가, 그러면서 빈 구간에서 느려지지 않는가."}
echo "$Q" > $R/$NAME.log
echo "$Q" > $R/$NAME.question.txt
echo "code: $(cat $B/pm/p1env/F1tenth_E2E/SYNCED 2>/dev/null || echo p1env copy) world: $W gpu: $CUDA_VISIBLE_DEVICES init: ${INIT:-none}" >> $R/$NAME.log
EXTRA=""
[ -n "$INIT" ] && EXTRA="--init $INIT --init-critic --lr-warmup 10"
setsid nohup nice -n 10 python -u -W ignore -m f1sim.learn.plan_rl --name $NAME --runs $R --recipe ${RECIPE:-p1_base} --world $W \
  --envs 1536 --updates ${UPDATES:-1000} --save-every ${SAVE_EVERY:-50} --seed ${SEED:-1} \
  --memory 128 --mem-front --mem-value 0.15 --mem-prev 80 --mem-chunk-rollout --tail-consistency 1.0 --hard-contact-ends \
  --plan-hit-share 0.0 --tail-target driven --tail-trunk --tail-trunk-ratio 0.5 --mem-chunk 128 --opp-restart-s 2.0 \
  --scene-keep-unsolved --scene-from 100 --noise-corr 0.9 --noise-corr-steer --noise-corr-box 1.5,4.0 --noise-corr-car 2.0,4.0 \
  --noise-corr-ramp 200,250 --speed-std-floor 0.4 --steer-std-floor 0.3 --shaping-fade 100,150 --plan-lat-margin 0.95 \
  --lidar-mount-x 0.12555 --online-boxes 0.5 --online-late 4.0 --box-range 12.0 --horizon-auto 4 --horizon-auto-min 2 \
  --horizon-auto-mult 2.0 --horizon-auto-down --accum-actor-auto --accum-ratchet --accum-auto-frac 0.5 --noise-probe-every 4 \
  --opp-every 4 --compile-leaves --align-episodes $EXTRA >> $R/$NAME.log 2>&1 < /dev/null &
echo $! > $R/$NAME.pid
echo "started $NAME pid $(cat $R/$NAME.pid) on GPU $CUDA_VISIBLE_DEVICES; log $R/$NAME.log"
