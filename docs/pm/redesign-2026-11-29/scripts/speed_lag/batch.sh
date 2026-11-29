#!/bin/bash
# speed_lag 측정 묶음: 둘씩 나란히(4070, 각 3 GB RAM 한도)
H=$(dirname $(readlink -f $0)); CK=/data/p1diag/ck
cat > /data/p1diag/jobs.txt <<J
a3c100_la0_train $CK/p1a3c/plan_u100.pt la0 train 100
a3c100_la141_train $CK/p1a3c/plan_u100.pt la141 train 100
a3c100_la25_train $CK/p1a3c/plan_u100.pt la25 train 100
a3c100_ideal_train $CK/p1a3c/plan_u100.pt ideal train 100
a3c100_la141_speed0 $CK/p1a3c/plan_u100.pt la141 speed0 100
a3c100_la141_none $CK/p1a3c/plan_u100.pt la141 none 100
a3c100_ideal_speed0 $CK/p1a3c/plan_u100.pt ideal speed0 100
a3c100_ideal_none $CK/p1a3c/plan_u100.pt ideal none 100
a3c150_la141_train $CK/p1a3c/plan_u150.pt la141 train 150
t5so150_la141_train $CK/t5_speedonly/plan_u150.pt la141 train 150
t5ns150_la141_train $CK/t5_nospeed/plan_u150.pt la141 train 150
J
cat /data/p1diag/jobs.txt | xargs -P 2 -L 1 bash -c 'while [ $(free -m | awk "/Mem:/{print \$7}") -lt 3500 ]; do sleep 20; done; '$H'/run_dump.sh "$@"' _
echo ALL DONE
