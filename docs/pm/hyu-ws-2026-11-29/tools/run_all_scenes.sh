#!/bin/bash
# The validation scenes of the HYU_WS report, one after another on the 4070 (each ~1-4 min).
#   bash run_all_scenes.sh OUT_DIR
set -u
OUT=$1
mkdir -p "$OUT"
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../../.." && pwd)
PY=/home/shchon11/F1tenth_E2E/.venv/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 F1SIM_EXTERNAL=/home/shchon11/F1tenth_E2E/external WANDB_MODE=disabled
export PYTHONPATH=$WT/f1sim
Q=20260826-025918_map08x23_v9.2_118s_qualifying
R=20260827-115713_map08x23_v9.2_161s_fastest-longest
RESP=$WT/docs/pm/hyu-ws-2026-11-29/physics/comp_car_map08x23_resp1129.yaml
run() {
  name=$1; shift
  echo "== $name $(date +%H:%M:%S)"
  systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 -q $PY "$HERE/run_scene.py" "$OUT/$name.npz" "$@" > "$OUT/$name.log" 2>&1
  echo "   rc $? $(tail -1 "$OUT/$name.log" | cut -c1-160)"
}
cd "$WT/f1sim"
run q0826        --secs 118 --boxes bag:$Q@112
run r0827        --secs 45 --keep-boxes --boxes bag:$R@39.5
run empty        --secs 125 --boxes none
run q0826_true   --secs 118 --boxes bag:$Q@112 --loc true
run q0826_resp   --secs 118 --boxes bag:$Q@112 --profile "$RESP"
run exam3_k0     --secs 120 --boxes exam3:0 --remove-s 60
echo "== done $(date +%H:%M:%S)"
