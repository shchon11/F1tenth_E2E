#!/bin/bash
# 기존 정책(t7_next_full u200)을 새 센서 조건에 넣었을 때: 잡음 없는 주행(none)과 학습 잡음(train), 조건 셋 -- 둘씩 나란히
H=$(dirname $(readlink -f $0)); CK=/data/p1diag/ck/t7_next_full/plan_u200.pt
printf "%s\n" "t7_base_none $CK t7_base none 200" "t7_sensors_none $CK t7_sensors none 200" "t7_scan_none $CK t7_scan none 200" \
  "t7_base_train $CK t7_base train 200" "t7_sensors_train $CK t7_sensors train 200" | \
  xargs -P 2 -L 1 bash -c 'while [ $(free -m | awk "/Mem:/{print \$7}") -lt 3500 ]; do sleep 20; done; '$H'/run_sens.sh "$@"' _
echo ALL DONE
