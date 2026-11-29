#!/bin/bash
# 시연 자료 묶음 여러 개를 차례로(메모리 3 GB 상한은 한 번에 하나): demo_c<k>, 시드 k. 앞의 것이 끝나기를 기다린 뒤 시작.
#   FIRST=2 LAST=4 ENVS=64 bash fleet_demo_chain.sh
T=/home/shchon11/F1tenth_E2E/docs/pm/sim-m5-2026-11-29/tools
while pgrep -f "fleet_demo.py" > /dev/null; do sleep 5; done
for k in $(seq ${FIRST:-2} ${LAST:-4}); do
  until [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -ge 3 ]; do sleep 10; done
  sleep ${GAP:-60}; until [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -ge 3 ]; do sleep 10; done
  rm -rf /data/tenth/fleetdev/demo_c$k /data/tenth/fleetdev/demo_c${k}_rec
  NAME=demo_c$k SEED=$k ENVS=${ENVS:-64} UPDATES=${UPDATES:-3} DEVICE=cpu THREADS=3 bash $T/fleet_demo.sh
done
echo chain_done
