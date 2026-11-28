#!/bin/bash
D=/data/pm-arch-review-2026-11-29
S=/home/shchon11/F1tenth_E2E/docs/pm/arch-review-2026-11-29/scripts
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$D/src/f1sim
until [ -e $D/probe/all.done ] || grep -q "stop" $D/chain2.out; do sleep 10; done
for F in 0 1 2 3; do
  AV=$(free -g | awk '/Mem:/{print $7}'); [ "$AV" -lt 4 ] && { echo "RAM low"; exit 1; }
  echo "$(date +%T) critic fold $F start"
  FOLD=$F SEEDS=2 systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 timeout 3600 /home/shchon11/F1tenth_E2E/.venv/bin/python -u $S/critic_probe.py > $D/critic_probe_f$F.log 2>&1
  echo "$(date +%T) critic fold $F end rc $?"
done
/home/shchon11/F1tenth_E2E/.venv/bin/python -u $S/critic_pool.py > $D/critic_pool.log 2>&1
echo "$(date +%T) chain3 done"
