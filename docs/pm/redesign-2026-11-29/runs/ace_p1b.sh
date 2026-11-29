#!/bin/bash
# 실행 B (p1b): 일반 기반 학습. 8개 대회 지도(plan_world_p1b_base8.json), 처음부터, --recipe p1_base, 실행 A(p1a)와 같은 학습 인자.
# 코드 사본은 /data1/shchon11_f1sim/pm/p1env_b (p1a의 p1env 와 따로). 쓰는 곳은 /data1/shchon11_f1sim/pm 아래만.
#   GPUS="0 2"  두 GPU로 같은 1536대를 나눠 돌림(--dist-world 2, 순위마다 --envs ENVS/2; update 하나의 경험량은 한 장 1536대와 같음,
#               기울기는 결정 수로 가중 평균, 관측 정규화 통계는 롤아웃마다 합침). 순위 0이 기록·저장, 순위 1은 <실행>/rank1/
#   GPUS="2"    한 GPU, --envs ENVS
# 띄우는 법(이 PC에서, 코드 사본을 먼저 맞춤):
#   bash docs/pm/redesign-2026-11-29/scripts/ace_sync_p1env_b.sh
#   ssh shchon11@10.100.0.2 "ssh ACE 'GPUS=\"0 2\" bash -s'" < docs/pm/redesign-2026-11-29/runs/ace_p1b.sh
# 시험 삼아 짧게: NAME=p1b_dsmoke UPDATES=3 SAVE_EVERY=3
set -e
# (11-29 08시) hs43a/hs43b 명령줄에 있던 기본값 아닌 인자 6개(--plan-hit-share 0.0 --tail-target ${TAIL_TARGET:-driven} --tail-trunk
# --tail-trunk-ratio 0.5 --mem-chunk 128 --opp-restart-s 2.0)를 처음 판(p1a, p1b)에서 빠뜨렸음 -> 되살림
B=/data1/shchon11_f1sim
source $B/env.sh
C=$B/pm/p1env_b/F1tenth_E2E
export PYTHONPATH=$C/f1sim CUDA_DEVICE_ORDER=PCI_BUS_ID
R=$B/pm/p1runs; mkdir -p $R
cd $C
W=${WORLD:-$C/f1sim/f1sim/learn/configs/plan_world_p1b_base8.json}
NAME=${NAME:-p1b}
GPUS=${GPUS:-"0 2"}
ENVS=${ENVS:-1536}
PORT=${PORT:-29561}
INIT=${INIT:-}
[ -e $R/$NAME/progress.jsonl ] && { echo "already ran: $R/$NAME"; exit 1; }
set -- $GPUS; NG=$#
for g in $GPUS; do
  [ -n "$SKIP_FREE" ] && continue          # (짧은 시험만) 내 상자 묶음 생성이 같은 GPU를 조금 쓰는 동안
  used=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1==g{print $2}')
  [ "${used:-99999}" -lt 2000 ] || { echo "GPU $g not free (${used} MiB used)"; exit 1; }
done
Q=${QUESTION:-"질문: 차의 응답을 넣은 조건 + 반복 충돌 대책으로 8개 대회 지도에서 처음부터 배운 정책 하나가, 처음 보는 대회 지도(IFAC 2026, ICCAS 2025, 거리장 수리 뒤 ICRA 2026 Classic)에서 무난하게 달리고 같은 상자를 다시 박지 않는가, 그러면서 빈 구간에서 느려지지 않는가."}
echo "$Q" > $R/$NAME.log
echo "$Q" > $R/$NAME.question.txt
echo "code: $(cat $C/SYNCED 2>/dev/null || echo p1env_b copy) world: $W gpus: $GPUS envs: $ENVS init: ${INIT:-none}" >> $R/$NAME.log
EXTRA=""
[ -n "$INIT" ] && EXTRA="--init $INIT --init-critic --lr-warmup 10 --update-offset ${OFFSET:-0}"
# FADE: 진행 보상을 끄는 구간 "U0,U1"(기본 100,150), FADE=none 이면 끄지 않음(11-29: 응답을 다 켜고 진행 보상이 꺼진 뒤 모든 실행이 느려지다 섬)
TAIL_TRUNK_ARGS=${TAIL_TRUNK_ARGS---tail-trunk --tail-trunk-ratio 0.5}   # TAIL_TRUNK_ARGS="" 이면 뒷부분 손실의 기울기가 트렁크로 가지 않음
FADE=${FADE:-100,150}; FADE_ARG="--shaping-fade $FADE"; [ "$FADE" = none ] && FADE_ARG=""
ARGS="--name $NAME --runs $R --recipe ${RECIPE:-p1_base} --world $W --updates ${UPDATES:-1000} --save-every ${SAVE_EVERY:-50} --seed ${SEED:-1} \
  --memory 128 --mem-front --mem-value 0.15 --mem-prev 80 --mem-chunk-rollout --tail-consistency 1.0 --hard-contact-ends \
  --plan-hit-share 0.0 --tail-target ${TAIL_TARGET:-driven} $TAIL_TRUNK_ARGS --mem-chunk 128 --opp-restart-s 2.0 \
  --scene-keep-unsolved --scene-from 100 --noise-corr 0.9 --noise-corr-steer --noise-corr-box 1.5,4.0 --noise-corr-car 2.0,4.0 \
  --noise-corr-ramp 200,250 --speed-std-floor ${SPEED_STD:-0.4} --steer-std-floor 0.3 $FADE_ARG --plan-lat-margin 0.95 \
  --lidar-mount-x 0.12555 --online-boxes 0.5 --online-late 4.0 --box-range 12.0 --horizon-auto 4 --horizon-auto-min 2 \
  --horizon-auto-mult 2.0 --horizon-auto-down --accum-actor-auto --accum-ratchet --accum-auto-frac 0.5 --noise-probe-every 4 \
  --opp-every 4 --compile-leaves --align-episodes $EXTRA"
if [ $NG -eq 1 ]; then
  CUDA_VISIBLE_DEVICES=$GPUS setsid nohup nice -n 10 python -u -W ignore -m f1sim.learn.plan_rl $ARGS --envs $ENVS \
    >> $R/$NAME.log 2>&1 < /dev/null &
  echo $! > $R/$NAME.pid
else
  per=$((ENVS / NG)); k=0; pids=""
  for g in $GPUS; do
    log=$R/$NAME.log; [ $k -gt 0 ] && log=$R/$NAME.rank$k.log
    CUDA_VISIBLE_DEVICES=$g setsid nohup nice -n 10 python -u -W ignore -m f1sim.learn.plan_rl $ARGS --envs $per \
      --dist-world $NG --dist-rank $k --dist-init tcp://127.0.0.1:$PORT --dist-backend gloo >> $log 2>&1 < /dev/null &
    pids="$pids $!"; k=$((k + 1))
  done
  set -- $pids; echo $1 > $R/$NAME.pid; echo $pids > $R/$NAME.pids
fi
echo "started $NAME pid(s) $(cat $R/$NAME.pids 2>/dev/null || cat $R/$NAME.pid) on GPU(s) $GPUS; log $R/$NAME.log"
