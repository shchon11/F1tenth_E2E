#!/bin/bash
# 목업(round3 out/)과 M5 캡처를 나란히: compare/<이름>.png
cd /home/shchon11/F1tenth_E2E/docs/pm/sim-m5-2026-11-29
M=../sim-design-2026-11-28/round3/out
S=../sim-m2-2026-11-29/tools/side_by_side.py
mkdir -p compare
pair() { [ -f "$2" ] && /home/shchon11/F1tenth_E2E/.venv/bin/python $S --out "compare/$1.png" --left "목업:$M/$3" --right "M5:$2" --h 540; }
pair train_list "$(ls flow_b/*_b1_list.png 2>/dev/null | head -1)" 16_train.png
pair train_run "$(ls flow_b/*_b2_run.png 2>/dev/null | head -1)" 17_train_run.png
pair setup_response "$(ls flow_a/*_a1_setup_response.png 2>/dev/null | head -1)" 02_race.png
ls compare
