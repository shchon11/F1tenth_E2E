#!/bin/bash
# 한 측정: 체크포인트를 학습과 같은 롤아웃(학습 없음, --dump-rollout)으로, 이 PC 4070(PCI 1), 256대, 128결정 x UPD
# 인자: 태그 체크포인트 조건(cfg/rec_<조건>.json) 잡음(train|speed0|none) update_offset  (센서 민감도, 11-30)
TAG=$1; CK=$2; COND=$3; NOISE=$4; OFF=${5:-100}; UPD=${UPD:-6}
REPO=/home/shchon11/F1tenth_E2E; H=$REPO/docs/pm/redesign-2026-11-29/scripts/sensors_a7
D=/data/p1diag/sens; mkdir -p $D
N=$([ "$NOISE" = train ] && echo "" || echo "$NOISE")
cd $REPO
systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  PYTHONPATH=$REPO/f1sim F1SIM_DUMP_NOISE=$N PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
  $REPO/.venv/bin/python -u -W ignore -m f1sim.learn.plan_rl --name $TAG --runs $D --recipe $H/cfg/rec_$COND.json \
  --world $REPO/f1sim/f1sim/learn/configs/plan_world_korea26scan_qual.json --envs 256 --updates $((OFF + UPD)) --save-every 100000 --seed 5 \
  --init $CK --init-critic --update-offset $OFF --dump-rollout $D/$TAG.dump --horizon 128 \
  --memory 128 --mem-front --mem-value 0.15 --mem-prev 80 --mem-chunk-rollout --tail-consistency 1.0 --hard-contact-ends \
  --plan-hit-share 0.0 --tail-target next --tail-trunk --tail-trunk-ratio 0.5 --mem-chunk 128 --opp-restart-s 2.0 \
  --scene-keep-unsolved --scene-from 100 --noise-corr 0.9 --noise-corr-steer --noise-corr-box 1.5,4.0 --noise-corr-car 2.0,4.0 \
  --noise-corr-ramp 200,250 --speed-std-floor 0.4 --steer-std-floor 0.3 --shaping-fade 100,150 --plan-lat-margin 0.95 \
  --lidar-mount-x 0.12555 --online-boxes 0.5 --online-late 4.0 --box-range 12.0 --opp-every 4 --align-episodes > $D/$TAG.log 2>&1
echo "$TAG rc $?"
