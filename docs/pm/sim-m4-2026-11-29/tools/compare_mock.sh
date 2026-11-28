#!/bin/bash
# 목업(round3 out/)과 M4 캡처를 나란히: compare/<이름>.png
cd /home/shchon11/F1tenth_E2E/docs/pm/sim-m4-2026-11-29
M=../sim-design-2026-11-28/round3/out
S=../sim-m2-2026-11-29/tools/side_by_side.py
mkdir -p compare
pair() { [ -f "$2" ] && /home/shchon11/F1tenth_E2E/.venv/bin/python $S --out "compare/$1.png" --left "목업:$M/$3" --right "M4:$2" --h 540; }
pair course_list "$(ls flow_b/*_b0_user_group.png 2>/dev/null | head -1)" 13_course.png
pair course_edit_hose "$(ls flow_a/*_a2_moved.png 2>/dev/null | head -1)" 14_course_edit.png
pair course_new "$(ls flow_b/*_b4_tweak.png 2>/dev/null | head -1)" 14_course_edit.png
pair bag_import "$(ls flow_c/*_c3_result.png 2>/dev/null | head -1)" 15_course_bag.png
ls compare
