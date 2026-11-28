#!/bin/bash
cd /tmp
P=/home/shchon11/F1tenth_E2E/.venv/bin/python
run() { echo "== $1" >> /home/shchon11/F1tenth_E2E/docs/pm/maps-register-2026-11-29/overlay/overlays.txt; $P -I /home/shchon11/F1tenth_E2E/docs/pm/maps-register-2026-11-29/tools/overlay.py "$2" "$3" "/home/shchon11/F1tenth_E2E/docs/pm/maps-register-2026-11-29/overlay/$1.png" --title "$1" ${@:4} >> /home/shchon11/F1tenth_E2E/docs/pm/maps-register-2026-11-29/overlay/overlays.txt 2>&1; }
until grep -q "cps2018_felrock_vs_diandry" /home/shchon11/F1tenth_E2E/docs/pm/maps-register-2026-11-29/overlay/overlays.txt && [ $(grep -c IoU /home/shchon11/F1tenth_E2E/docs/pm/maps-register-2026-11-29/overlay/overlays.txt) -ge 11 ]; do sleep 5; done
run iv2024_jeju_vs_ieee_iv /data/tenth/map_candidates/github/IV-2024_HoJaeLee-unknowbk_IEEE-IV-2024-f1tenth-3rd_place/jeju.yaml /data/tenth/map_candidates/github/IV-2024_coldbell8918_f1tenth_ros2/ieee_iv.yaml
run icra2023_long_vs_short_outline /data/tenth/map_candidates/github/ICRA-2023_F1Tenth-INI_f1tenth_development_gym/london3.yaml /data/tenth/map_candidates/github/ICRA-2023_Billo-Officiel_f1tenth_gym_ros/icra2023.yaml --fill --scales 0.95:1.15:0.01
run icra2023_dagb_vs_short_outline /data/tenth/map_candidates/github/ICRA-2023_DAG00DAG33_F1Tenth-dag/b.yaml /data/tenth/map_candidates/github/ICRA-2023_Billo-Officiel_f1tenth_gym_ros/icra2023.yaml --fill --scales 0.95:1.15:0.01
run icra2026_master_vs_final_ground /data/tenth/map_candidates/intl/ICRA-2026_f1tenth-official/icra2026_master.yaml /data/tenth/map_candidates/github/ICRA-2026_Noce99_AuRoRus/Vienna_2026_Final_Ground/map.yaml --scales 0.95:1.05:0.01
echo done2 >> /home/shchon11/F1tenth_E2E/docs/pm/maps-register-2026-11-29/overlay/overlays.txt
