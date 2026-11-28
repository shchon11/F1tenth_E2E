#!/bin/bash
# p1a stall diagnosis: the p1a u50 checkpoint's own training rollouts (same recipe, world, args), 128 cars, no update
B=/data1/shchon11_f1sim
source $B/env.sh
C=$B/pm/p1env_b/F1tenth_E2E
export PYTHONPATH=$C/f1sim CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-1}
D=$B/pm/p1b_data/diag; mkdir -p $D
CK=${CK:-$B/pm/p1runs/p1a/plan_u50.pt}
NAME=${NAME:-p1a_u50_dump}
cd $C
W=$C/f1sim/f1sim/learn/configs/plan_world_korea26scan_qual_d1.json
nice -n 10 python -u -W ignore -m f1sim.learn.plan_rl --name $NAME --runs $D --recipe ${RECIPE:-p1_base} --world $W \
  --envs ${ENVS:-128} --updates ${UPDATES:-10} --save-every 1000 --seed 77 --init $CK --init-critic --dump-rollout $D/$NAME.dump \
  --memory 128 --mem-front --mem-value 0.15 --mem-prev 80 --mem-chunk-rollout --tail-consistency 1.0 --hard-contact-ends \
  --scene-keep-unsolved --scene-from 100 --noise-corr 0.9 --noise-corr-steer --noise-corr-box 1.5,4.0 --noise-corr-car 2.0,4.0 \
  --noise-corr-ramp 200,250 --speed-std-floor 0.4 --steer-std-floor 0.3 --shaping-fade 100,150 --plan-lat-margin 0.95 \
  --lidar-mount-x 0.12555 --online-boxes 0.5 --online-late 4.0 --box-range 12.0 --horizon 128 \
  --opp-every 4 --align-episodes $EXTRA > $D/$NAME.log 2>&1
echo "rc $?"
