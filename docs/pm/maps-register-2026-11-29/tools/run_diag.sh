#!/bin/bash
# 진단 실행(한 번에 하나, 3 GB scope): Classic 다시 + 기존 코스 3개 FTG + 완주 못 한 코스를 FTG 최고 속도 3 m/s로
# 사용: run_diag.sh "<slow 코스 id ...>"
cd /home/shchon11/F1tenth_E2E
T=docs/pm/maps-register-2026-11-29/tools
LOG=docs/pm/maps-register-2026-11-29/ftg/diag.log
waitmem() { for i in $(seq 1 60); do a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$a" -ge 3 ] && return 0; echo "가용 ${a} GB: 30 s 기다림" >> $LOG; sleep 30; done; return 1; }
SC="systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 env PYTHONPATH=f1sim OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1 F1SIM_RACELINE_CACHE_ONLY=1 CUDA_VISIBLE_DEVICES=1"
echo "== $(date +%T) classic" >> $LOG
waitmem && $SC .venv/bin/python $T/make_courses.py icra2026_classic >> $LOG 2>&1
waitmem && $SC .venv/bin/python $T/verify_ftg.py icra2026-classic 2>&1 | grep -v -i warning >> $LOG
for c in kr26-hall kr25-iccas icra2022; do
  echo "== $(date +%T) $c" >> $LOG
  waitmem && $SC .venv/bin/python $T/verify_ftg.py $c --duration 120 2>&1 | grep -v -i warning >> $LOG
done
for c in $1; do
  echo "== $(date +%T) slow $c" >> $LOG
  waitmem && $SC .venv/bin/python $T/verify_ftg.py $c --opts '{"max_speed": 3.0}' --tag slow3 2>&1 | grep -v -i warning >> $LOG
done
echo "== $(date +%T) diag done" >> $LOG
