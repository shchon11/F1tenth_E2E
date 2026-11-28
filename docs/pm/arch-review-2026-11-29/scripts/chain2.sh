#!/bin/bash
D=/data/pm-arch-review-2026-11-29
S=/home/shchon11/F1tenth_E2E/docs/pm/arch-review-2026-11-29/scripts
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$D/src/f1sim
AV=$(free -g | awk '/Mem:/{print $7}'); [ "$AV" -lt 4 ] && { echo "RAM low"; exit 1; }
echo "$(date +%T) critic start"
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 timeout 3600 /home/shchon11/F1tenth_E2E/.venv/bin/python -u $S/critic_probe.py > $D/critic_probe.log 2>&1
echo "$(date +%T) critic end rc $?"
bash $S/run_probes.sh
