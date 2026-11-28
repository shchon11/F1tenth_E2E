#!/bin/bash
D=/data/pm-arch-review-2026-11-29
S=/home/shchon11/F1tenth_E2E/docs/pm/arch-review-2026-11-29/scripts
until grep -q "chain5 done\|RAM low" $D/chain5.out 2>/dev/null; do sleep 10; done
SOLO="lite" RACE="" EP=8 bash $S/run_probes.sh
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$D/src/f1sim
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 /home/shchon11/F1tenth_E2E/.venv/bin/python -u $S/timing.py > $D/timing2.log 2>&1
echo "$(date +%T) chain6 done"
