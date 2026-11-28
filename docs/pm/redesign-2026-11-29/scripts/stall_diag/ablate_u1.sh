#!/bin/bash
# which p1_base piece makes a RANDOM policy (update 1's rollout, before any learning) drive faster and hit 200x more hard
# contacts than hs43a's? one change each, 256 cars, 1 update, IFAC 2026 (p1a's world), seed 1
B=/data1/shchon11_f1sim
source $B/env.sh
C=$B/pm/p1env_b/F1tenth_E2E
export PYTHONPATH=$C/f1sim CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-1}
D=$B/pm/p1b_data/ablate; mkdir -p $D
cd $C
python - <<PY
import json
allr = json.load(open("$C/f1sim/f1sim/learn/configs/recipes.json"))
base = {k: v for k, v in allr["p1_base"].items() if k != "extends"}
v = {}
v["ref"] = dict(base)
v["start_est"] = json.loads(json.dumps(base)); v["start_est"]["actor"]["plan_start"] = "estimate"
v["ideal"] = json.loads(json.dumps(base)); v["ideal"].pop("exec")
v["nosession"] = json.loads(json.dumps(base)); v["nosession"].pop("session")
v["oldactor"] = json.loads(json.dumps(base)); a = v["oldactor"]["actor"]
a["prev_plan_in"] = False; a["std_param"] = "max"; a["mean_bound"] = 0.0
for k, r in v.items():
    json.dump(r, open("$D/rec_%s.json" % k, "w"), indent=1)
PY
W=$C/f1sim/f1sim/learn/configs/plan_world_korea26scan_qual_d1.json
for k in ref start_est ideal nosession oldactor; do
  nice -n 10 python -u -W ignore -m f1sim.learn.plan_rl --name ab_$k --runs $D --recipe $D/rec_$k.json --world $W \
    --envs 256 --updates 1 --save-every 1000 --seed 1 \
    --memory 128 --mem-front --mem-value 0.15 --mem-prev 80 --mem-chunk-rollout --tail-consistency 1.0 --hard-contact-ends \
    --scene-keep-unsolved --scene-from 100 --noise-corr 0.9 --noise-corr-steer --noise-corr-box 1.5,4.0 --noise-corr-car 2.0,4.0 \
    --noise-corr-ramp 200,250 --speed-std-floor 0.4 --steer-std-floor 0.3 --shaping-fade 100,150 --plan-lat-margin 0.95 \
    --lidar-mount-x 0.12555 --online-boxes 0.5 --online-late 4.0 --box-range 12.0 --horizon 128 \
    --opp-every 4 --align-episodes > $D/ab_$k.log 2>&1 &
done
wait
echo done
