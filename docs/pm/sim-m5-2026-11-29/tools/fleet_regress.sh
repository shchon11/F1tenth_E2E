#!/bin/bash
# 내보내기 회귀 시험: 같은 작은 CPU 학습(16대, 2 update)을 보는 중(want 파일을 1초마다 고침)과 아닌 중으로 두 번 돌려
# update마다 actor·critic 체크섬과 보상이 비트까지 같은지. 결과: /data/tenth/fleetdev/regress.txt
set -e
T=/home/shchon11/F1tenth_E2E/docs/pm/sim-m5-2026-11-29/tools
R=/data/tenth/fleetdev
rm -rf $R/rg_on $R/rg_off $R/rg_on.log $R/rg_off.log
mkdir -p $R/rg_on
echo '{"rep": 3}' > $R/rg_on/live_fleet.want
( while true; do touch $R/rg_on/live_fleet.want; sleep 1; done ) & TP=$!
NAME=rg_on DEVICE=cpu ENVS=16 UPDATES=2 HORIZON=8 THREADS=4 bash $T/fleet_dev.sh
kill $TP
NAME=rg_off DEVICE=cpu ENVS=16 UPDATES=2 HORIZON=8 THREADS=4 bash $T/fleet_dev.sh
python3 - <<'PY' > $R/regress.txt
import json
def rows(n):
    return [json.loads(l) for l in open(f"/data/tenth/fleetdev/{n}/progress.jsonl")]
a, b = rows("rg_on"), rows("rg_off")
keys = ["actor_checksum", "critic_checksum", "reward", "speed", "kl", "vloss"]
same = all(x.get(k) == y.get(k) for x, y in zip(a, b) for k in keys) and len(a) == len(b)
for x, y in zip(a, b):
    print("update", x["update"], {k: (x.get(k), y.get(k)) for k in keys})
import os
print("export_written", os.path.exists("/data/tenth/fleetdev/rg_on/live_fleet.bin"), os.path.exists("/data/tenth/fleetdev/rg_off/live_fleet.bin"))
print("BIT_EXACT" if same else "DIFFERENT")
PY
cat $R/regress.txt
