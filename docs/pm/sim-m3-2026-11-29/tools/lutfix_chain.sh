#!/bin/bash
# 조향표 수정 전후 비교 묶음: 한 번에 하나, 3G 상한, 5060(CUDA 1), 시작 전 가용 메모리 3 GB 확인
cd /home/shchon11/F1tenth_E2E/docs/pm/sim-m3-2026-11-29/tools
OUT=/data/tenth/m3_eval/lutfix
while read -r name args; do
  [ -z "$name" ] && continue
  if [ -f "$OUT/$name.json" ]; then echo "skip $name"; continue; fi
  while [ "$(free -g | awk '/Mem:/{print $7}')" -lt 3 ]; do echo "waiting for memory $(date +%T)"; sleep 30; done
  echo "=== $name $(date +%T) :: $args"
  CUDA_VISIBLE_DEVICES=1 systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 \
    /home/shchon11/F1tenth_E2E/.venv/bin/python lutfix_eval.py $args --out "$OUT/$name.npz" > "$OUT/$name.log" 2>&1
  echo "rc=$? $(grep '\[eval\] done' $OUT/$name.log | cut -c1-400)"
done <<'LIST'
s31_car --driver scan31b-u475 --steer-table car --plan-limits car
s31_fix --driver scan31b-u475 --steer-table neutral --plan-limits car
s31_fix_trained --driver scan31b-u475 --steer-table neutral --plan-limits trained
h43_fix --driver hs43b-u900 --steer-table neutral --plan-limits car
h43_fix_trained --driver hs43b-u900 --steer-table neutral --plan-limits trained
h43_car --driver hs43b-u900 --steer-table car --plan-limits car
LIST
echo "CHAIN DONE $(date +%T)"
