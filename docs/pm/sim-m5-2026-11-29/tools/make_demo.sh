#!/bin/bash
# M5-D 2차 시연: 기록 묶음(demo_c1..4, hs43b u900을 학습 환경 그대로)을 합쳐 1536대로 다시 쓰며 앱 흐름(steps_e)으로 전체·대표 차 따라가기를 찍고
# 4 s 영상을 만든다. 영상·연속 캡처는 /data/tenth/media/m5d_round2 (저장소 밖), 정지 그림 두 장만 docs/pm/sim-m5-2026-11-29/flow_e로.
set -e
R=/data/tenth/fleetdev; M=/data/tenth/media/m5d_round2; T=/home/shchon11/F1tenth_E2E/docs/pm/sim-m5-2026-11-29/tools
D=/home/shchon11/F1tenth_E2E/docs/pm/sim-m5-2026-11-29/flow_e
# 쓸 기록: 대표 차를 찾았고(로그의 "rep ... frame F") 그 뒤로 150묶음 넘게 있는 것. 겹 수 = 1536 / 차 수
RECS=""; SK=""; NC=0
for d in $R/demo_c*_rec; do
  n=$(basename $d _rec)
  f=$(grep -ho "frame [0-9]*" $R/${n}_rec*.log 2>/dev/null | tail -1 | awk '{print $2+2}')
  [ -z "$f" ] && continue
  c=$(ls $d | grep -c "^f.*bin$")
  [ $((c - f)) -lt 150 ] && continue
  [ -f $d/live_fleet.json ] || continue
  RECS="$RECS,$d"; SK="$SK,$f"; NC=$((NC + 64))
done
RECS=${RECS#,}; SK=${SK#,}
TILE=${TILE:-$((1536 / NC))}
echo "기록: $RECS  앞 버림: $SK  차 $NC x $TILE"
rm -rf $R/hs43b_demo $M/flow_e; mkdir -p $R/hs43b_demo $M $D
cp $R/demo_c1/args.json $R/hs43b_demo/ 2>/dev/null || true
python3 $T/fleet_replay.py $RECS $R/hs43b_demo --hz 10 --skip $SK \
  --tile $TILE --shift ${SHIFT:-15} --loop > $R/hs43b_demo.replay.log 2>&1 &
RP=$!
sleep 3; cat $R/hs43b_demo.replay.log
cd /home/shchon11/F1tenth_E2E
TENTH_TRAINING=$T/training_dev.yaml timeout 600 python3 game/tools/tenth.py flow --steps $T/steps_e.json --seconds 150 --out $M/flow_e || true
kill $RP 2>/dev/null || true
for b in overview follow; do
  [ -d $M/flow_e/burst_$b ] || continue
  ffmpeg -y -loglevel error -framerate 20 -i $M/flow_e/burst_$b/b_%03d.png -c:v libx264 -pix_fmt yuv420p -crf 20 $M/fleet_$b.mp4
  ffmpeg -y -loglevel error -i $M/fleet_$b.mp4 -vf "fps=15,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" $M/fleet_$b.gif
done
cp $M/flow_e/*.png $M/flow_e/fleet_stats_*.json $D/ 2>/dev/null || true
ls -la $M $D
