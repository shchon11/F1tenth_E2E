#!/bin/bash
# 코스 자료 작성 + FTG 완주 확인을 지도마다 차례로(한 번에 하나, 3 GB 상한 scope, 시작 전 가용 3 GB 확인).
# 사용: run_batch.sh <map id ...>   (map id = maps.COMPETITION_MAPS 키)
cd /home/shchon11/F1tenth_E2E
T=docs/pm/maps-register-2026-11-29/tools
LOG=docs/pm/maps-register-2026-11-29/ftg/batch.log
mkdir -p docs/pm/maps-register-2026-11-29/ftg
waitmem() { for i in $(seq 1 60); do a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$a" -ge 3 ] && return 0; echo "가용 ${a} GB: 30 s 기다림" >> $LOG; sleep 30; done; return 1; }
SC="systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 env PYTHONPATH=f1sim OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1 F1SIM_RACELINE_CACHE_ONLY=1 CUDA_VISIBLE_DEVICES=1"
for m in "$@"; do
  cid=$(.venv/bin/python -c "import runpy; print(runpy.run_path('$T/course_meta.py')['COURSES']['$m'][0])")
  echo "== $(date +%T) $m -> $cid" >> $LOG
  waitmem || { echo "메모리 부족으로 $m 건너뜀" >> $LOG; continue; }
  $SC .venv/bin/python $T/make_courses.py $m >> $LOG 2>&1
  waitmem || { echo "메모리 부족으로 $m FTG 건너뜀" >> $LOG; continue; }
  $SC .venv/bin/python $T/verify_ftg.py $cid 2>&1 | grep -v -i warning >> $LOG
done
echo "== $(date +%T) batch done" >> $LOG
