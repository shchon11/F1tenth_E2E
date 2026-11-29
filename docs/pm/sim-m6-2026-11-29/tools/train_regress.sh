#!/bin/bash
# M6-S 회귀: 같은 작은 CPU 학습(16대, 2 update, 지평 8)을 코어 고치기 전 사본(/data/tenth/m6s_base)과 지금 저장소로 돌려
# update마다 actor·critic 체크섬과 보상이 비트까지 같은지. 결과: /data/tenth/m6s_regress/train.txt
set -e
T=/home/shchon11/F1tenth_E2E/docs/pm/sim-m5-2026-11-29/tools
R=/data/tenth/m6s_regress
rm -rf $R/tr_base $R/tr_after $R/tr_base.log $R/tr_after.log
RUNS=$R NAME=tr_base PYROOT=/data/tenth/m6s_base/f1sim DEVICE=cpu ENVS=16 UPDATES=2 HORIZON=8 THREADS=3 bash $T/fleet_dev.sh
RUNS=$R NAME=tr_after PYROOT=/home/shchon11/F1tenth_E2E/f1sim DEVICE=cpu ENVS=16 UPDATES=2 HORIZON=8 THREADS=3 bash $T/fleet_dev.sh
python3 - <<'PY' > $R/train.txt
import json
rows = lambda n: [json.loads(l) for l in open(f"/data/tenth/m6s_regress/{n}/progress.jsonl")]
a, b = rows("tr_base"), rows("tr_after")
keys = ["actor_checksum", "critic_checksum", "reward", "speed", "kl", "vloss"]
for x, y in zip(a, b):
    print("update", x["update"], {k: (x.get(k), y.get(k)) for k in keys})
same = len(a) == len(b) and len(a) > 0 and all(x.get(k) == y.get(k) for x, y in zip(a, b) for k in keys)
print("BIT_EXACT" if same else "DIFFERENT")
PY
cat $R/train.txt
