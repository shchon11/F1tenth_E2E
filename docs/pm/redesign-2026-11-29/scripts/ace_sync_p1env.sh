#!/bin/bash
# P1: 코드 사본을 ACE의 /data1/shchon11_f1sim/pm/p1env/ 에만 보냄 (다른 작업자의 ACE 코드 트리는 건드리지 않음)
set -e
cd /home/shchon11/F1tenth_E2E
LAB=shchon11@10.100.0.2
O="-o BatchMode=yes -o ConnectTimeout=20"
ST=F1tenth/ace_stage_p1env/F1tenth_E2E
ssh $O $LAB "mkdir -p ~/$ST/docs/research/plan-output-2026-11-01/tools ~/$ST/docs/pm/redesign-2026-11-29/scripts"
rsync -az --delete -e "ssh $O" --exclude __pycache__ --exclude '*.pyc' --exclude tests/data --exclude tests/reference f1sim/ "$LAB:$ST/f1sim/"
rsync -az --delete -e "ssh $O" --exclude __pycache__ docs/research/plan-output-2026-11-01/tools/ "$LAB:$ST/docs/research/plan-output-2026-11-01/tools/"
ssh $O $LAB "mkdir -p ~/$ST/docs/pm/redesign-2026-11-29/runs"
rsync -az -e "ssh $O" --exclude __pycache__ docs/pm/redesign-2026-11-29/scripts/ "$LAB:$ST/docs/pm/redesign-2026-11-29/scripts/"
rsync -az -e "ssh $O" docs/pm/redesign-2026-11-29/runs/ "$LAB:$ST/docs/pm/redesign-2026-11-29/runs/"
ssh $O $LAB "mkdir -p ~/$ST/docs/pm/audit-2026-11-28/C_scripts"
rsync -az -e "ssh $O" --exclude __pycache__ docs/pm/audit-2026-11-28/C_scripts/ "$LAB:$ST/docs/pm/audit-2026-11-28/C_scripts/"
ssh $O $LAB "ssh $O ACE 'mkdir -p /data1/shchon11_f1sim/pm/p1env/F1tenth_E2E' && cd ~/F1tenth/ace_stage_p1env && rsync -rlt --delete --exclude __pycache__ F1tenth_E2E/ ACE:/data1/shchon11_f1sim/pm/p1env/F1tenth_E2E/ && ssh $O ACE 'du -sh /data1/shchon11_f1sim/pm/p1env; ls /data1/shchon11_f1sim/pm/p1env/F1tenth_E2E'"
