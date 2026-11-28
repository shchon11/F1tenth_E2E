#!/bin/bash
# 추론 지연 0 / 30 / 60 ms × scan31b u475(학습된 드라이버, 실차 방식), 120 s × 8세션. 한 번에 하나, 3G, 5060
cd /home/shchon11/F1tenth_E2E/docs/pm/sim-m3-2026-11-29/tools
OUT=/data/tenth/m3_eval/delay
while read -r name args; do
  [ -z "$name" ] && continue
  if [ -f "$OUT/$name.json" ]; then echo "skip $name"; continue; fi
  while [ "$(free -g | awk '/Mem:/{print $7}')" -lt 3 ]; do echo "waiting for memory $(date +%T)"; sleep 30; done
  echo "=== $name $(date +%T) :: $args"
  CUDA_VISIBLE_DEVICES=1 systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 \
    /home/shchon11/F1tenth_E2E/.venv/bin/python delay_eval.py $args --out "$OUT/$name.npz" > "$OUT/$name.log" 2>&1
  echo "rc=$? $(grep '\[eval\] done' $OUT/$name.log | cut -c1-400)"
done <<'LIST'
inf0 --driver scan31b-u475 --inference-ms 0
inf30 --driver scan31b-u475 --inference-ms 30
inf60 --driver scan31b-u475 --inference-ms 60
LIST
echo "CHAIN DONE $(date +%T)"
