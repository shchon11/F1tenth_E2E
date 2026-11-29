#!/bin/bash
# A small CPU training run (docs/pm/sim-m5-2026-11-29/tools/fleet_dev.sh's flags) of the code under CODE (a directory holding
# f1sim/ and external/): the default-path regression (the code before and after, the same run, weights compared bit for bit)
# and the range-image smoke test (RECIPE=p1_a3_rimg_standin). Memory 3 GB, no GPU.
#   CODE=<root> NAME=<run> RUNS=<dir> [RECIPE=p1_a3_critic] [ENVS=16] [UPDATES=2] [HORIZON=8] bash train_small.sh
set -e
R=${RUNS:?}; NAME=${NAME:?}; mkdir -p $R
cd ${CODE:?}
W=f1sim/f1sim/learn/configs/plan_world_korea26scan_qual.json
TR=${TRACKS:-real:korea26_scan+duct+smooth,real:korea26_scan+duct+smooth+warp0,real:korea26_scan+duct+smooth+warp1}
exec systemd-run --user --scope -q -p MemoryMax=${MEM:-3G} -p MemorySwapMax=0 env PYTHONPATH=$CODE/f1sim CUDA_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=${THREADS:-4} F1SIM_WORLD_TRACKS=$TR \
  /home/shchon11/F1tenth_E2E/.venv/bin/python -u -W ignore -m f1sim.learn.plan_rl --name $NAME --runs $R --recipe ${RECIPE:-p1_a3_critic} \
  --world $W --envs ${ENVS:-16} --updates ${UPDATES:-2} --save-every ${SAVE_EVERY:-1} --seed ${SEED:-1} --horizon ${HORIZON:-8} \
  --device cpu --memory 128 --mem-front --mem-value 0.15 --mem-prev 80 --mem-chunk-rollout --tail-consistency 1.0 \
  --hard-contact-ends --plan-hit-share 0.0 --tail-target driven --tail-trunk --tail-trunk-ratio 0.5 --mem-chunk 128 \
  --opp-restart-s 2.0 --noise-corr 0.9 --noise-corr-steer --noise-corr-box 1.5,4.0 --noise-corr-car 2.0,4.0 \
  --speed-std-floor 0.4 --steer-std-floor 0.3 --plan-lat-margin 0.95 --lidar-mount-x 0.12555 --online-boxes 0.5 \
  --online-late 4.0 --box-range 12.0 ${EXTRA:-} > $R/$NAME.log 2>&1
