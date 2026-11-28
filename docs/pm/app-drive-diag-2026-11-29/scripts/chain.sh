#!/bin/bash
# 진단 실행 묶음: 한 번에 하나, 3G 상한, 시작 전 가용 메모리 3 GB 확인. 인자: 목록 파일 (한 줄 = 이름 + run_app.py 인자)
cd /home/shchon11/F1tenth_E2E/docs/pm/app-drive-diag-2026-11-29/scripts
OUT=/data/pm-app-drive-diag-2026-11-29/runs
LIST=$1
while read -r name args; do
  [ -z "$name" ] && continue
  case "$name" in \#*) continue;; esac
  if [ -f "$OUT/$name.json" ]; then echo "skip $name"; continue; fi
  while [ "$(free -g | awk '/Mem:/{print $7}')" -lt 3 ]; do echo "waiting for memory $(date +%T)"; sleep 30; done
  echo "=== $name $(date +%T) :: $args"
  CUDA_VISIBLE_DEVICES=0 systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 \
    nice -n 5 /home/shchon11/F1tenth_E2E/.venv/bin/python run_app.py $args --out "$OUT/$name.npz" > "$OUT/$name.log" 2>&1
  echo "rc=$? $(grep '\[diag\] done' $OUT/$name.log | cut -c1-220)"
done < "$LIST"
echo "CHAIN DONE $(date +%T)"
