#!/bin/bash
# 목업(round3 out/)과 M3 캡처를 나란히: compare/<이름>.png
cd /home/shchon11/F1tenth_E2E/docs/pm/sim-m3-2026-11-29
M=../sim-design-2026-11-28/round3/out
S=../sim-m2-2026-11-29/tools/side_by_side.py
mkdir -p compare
pair() { [ -f "$2" ] && /home/shchon11/F1tenth_E2E/.venv/bin/python $S --out "compare/$1.png" --left "목업:$M/$3" --right "M3:$2" --h 540; }
pair garage "$(ls flow2/*_garage.png 2>/dev/null | head -1)" 10_garage.png
pair garage_steer "$(ls flow2/*_garage_steer.png 2>/dev/null | head -1)" 11_garage_steer.png
pair garage_sensor "$(ls flow2/*_garage_sensor.png 2>/dev/null | head -1)" 12_garage_sensor.png
pair records "$(ls flow2/*_records.png 2>/dev/null | head -1)" 18_records.png
ls compare
