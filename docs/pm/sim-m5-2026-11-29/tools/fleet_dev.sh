#!/bin/bash
# M5-D 개발·캡처용 작은 학습(이 PC; 4070 금지): 훈련 화면의 '학습 중인 차 전부' 보기를 실제 흐름으로 시험한다.
#   NAME=fleetdev ENVS=256 UPDATES=6 DEVICE=cuda GPU=1 bash fleet_dev.sh      (GPU=1 = 5060, CUDA 기본 순서)
#   DEVICE=cpu ENVS=16 UPDATES=2 HORIZON=8 ...                                 (회귀 시험용 아주 작은 것)
# 쓰는 곳: /data/tenth/fleetdev/<NAME> (학습 실행 폴더와 같은 모양). 메모리 3 GB 상한(systemd-run scope).
set -e
R=${RUNS:-/data/tenth/fleetdev}; NAME=${NAME:-fleetdev}; mkdir -p $R
cd /home/shchon11/F1tenth_E2E
W=${WORLD:-f1sim/f1sim/learn/configs/plan_world_korea26scan_qual.json}
echo "질문: 학습 중인 차 전부를 앱에서 겹쳐 보기(M5-D 개발용 작은 실행)" > $R/$NAME.log
GPU_ENV=""
[ "${DEVICE:-cuda}" = "cuda" ] && GPU_ENV="CUDA_VISIBLE_DEVICES=${GPU:-1}" || GPU_ENV="CUDA_VISIBLE_DEVICES="
# 메모리(3 GB 상한): 지도를 몇 개로 줄여 상자 은행을 덜 읽음(TRACKS, 기본 바탕 + 변형 둘)
TR=${TRACKS:-real:korea26_scan+duct+smooth,real:korea26_scan+duct+smooth+warp0,real:korea26_scan+duct+smooth+warp1}
exec systemd-run --user --scope -q -p MemoryMax=${MEM:-3G} -p MemorySwapMax=0 env PYTHONPATH=${PYROOT:-f1sim} $GPU_ENV OMP_NUM_THREADS=${THREADS:-4} F1SIM_WORLD_TRACKS=$TR \
  .venv/bin/python -u -W ignore -m f1sim.learn.plan_rl --name $NAME --runs $R --recipe ${RECIPE:-p1_a3_critic} --world $W \
  --envs ${ENVS:-256} --updates ${UPDATES:-6} --save-every ${SAVE_EVERY:-2} --seed ${SEED:-1} --horizon ${HORIZON:-32} \
  --device ${DEVICE:-cuda} --memory 128 --mem-front --mem-value 0.15 --mem-prev 80 --mem-chunk-rollout --tail-consistency 1.0 \
  --hard-contact-ends --plan-hit-share 0.0 --tail-target driven --tail-trunk --tail-trunk-ratio 0.5 --mem-chunk 128 \
  --opp-restart-s 2.0 --noise-corr 0.9 --noise-corr-steer --noise-corr-box 1.5,4.0 --noise-corr-car 2.0,4.0 \
  --speed-std-floor 0.4 --steer-std-floor 0.3 --plan-lat-margin 0.95 --lidar-mount-x 0.12555 --online-boxes 0.5 \
  --online-late 4.0 --box-range 12.0 ${EXTRA:-} >> $R/$NAME.log 2>&1
