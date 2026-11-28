#!/bin/bash
# 같은 대회 다른 판끼리 축척 대조(읽기만). 결과: overlay/*.png + overlay/overlays.txt
cd /tmp
run() { echo "== $1" >> /home/shchon11/F1tenth_E2E/docs/pm/maps-register-2026-11-29/overlay/overlays.txt; /home/shchon11/F1tenth_E2E/.venv/bin/python -I /home/shchon11/F1tenth_E2E/docs/pm/maps-register-2026-11-29/tools/overlay.py "$2" "$3" "/home/shchon11/F1tenth_E2E/docs/pm/maps-register-2026-11-29/overlay/$1.png" --title "$1" ${4:-} >> /home/shchon11/F1tenth_E2E/docs/pm/maps-register-2026-11-29/overlay/overlays.txt 2>&1; }
: > /home/shchon11/F1tenth_E2E/docs/pm/maps-register-2026-11-29/overlay/overlays.txt
run icra2025_aurorus_vs_shreyas /data/tenth/map_candidates/github/ICRA-2025_Noce99_AuRoRus/Atlanta_2025/map.yaml /data/tenth/map_candidates/intl/ICRA-2025_Shreyas0812-SLAM/icra_race_2.yaml
run iv2024_jeju_vs_ieee_iv /data/tenth/map_candidates/github/IV-2024_HoJaeLee-unknowbk_IEEE-IV-2024-f1tenth-3rd_place/jeju.yaml /data/tenth/map_candidates/github/IV-2024_coldbell8918_f1tenth_ros2/ieee_iv.yaml
run iv2024_jeju_vs_hgu /data/tenth/map_candidates/github/IV-2024_HoJaeLee-unknowbk_IEEE-IV-2024-f1tenth-3rd_place/jeju.yaml /data/tenth/map_candidates/github/IV-2024_HGU-BREATH_Raceline-Optimization/IV2024_map.yaml "--scales 0.9:1.35:0.02"
run iccas2024_breath_vs_geonwoo /data/tenth/map_candidates/github/ICCAS-2024_livmeraki_backup_breath_autonomous_vehicle/ICCAS2024.yaml /data/tenth/map_candidates/github/ICCAS-2024_geonwoo-kim-2002_RL-SMPC/iccas2024_in.yaml
run icra2023_london3_vs_dag_b /data/tenth/map_candidates/github/ICRA-2023_F1Tenth-INI_f1tenth_development_gym/london3.yaml /data/tenth/map_candidates/github/ICRA-2023_DAG00DAG33_F1Tenth-dag/b.yaml
run cdc2024_milan1_vs_anjrew /data/tenth/map_candidates/github/CDC-2024_F1Tenth-INI_f1tenth_development_gym/Milan1.yaml /data/tenth/map_candidates/github/CDC-2024_anjrew_race-lines-optimization/cdc_2024.yml
run icra2026_classic_vs_quali /data/tenth/map_candidates/intl/ICRA-2026_f1tenth-official/icra2026_classic.yaml /data/tenth/map_candidates/github/ICRA-2026_Noce99_AuRoRus/Vienna_2026_Quali/map.yaml
run icra2026_classic_vs_teamscan /data/tenth/map_candidates/intl/ICRA-2026_f1tenth-official/icra2026_classic.yaml /data/tenth/map_candidates/github/ICRA-2026_cedrichld_opp_aware_mppi_f1tenth/ICRA_1.yaml
run icra2022_icra2_vs_ladavis4 /home/shchon11/F1tenth_E2E/library/course_maps/icra2022/icra_2.yaml /data/tenth/map_candidates/github/ICRA-2022_ladavis4_F1Tenth_Final_Project_and_ICRA2022/icra_1st.yaml
run iccas2025_kora_vs_dcam1 /home/shchon11/F1tenth_E2E/library/course_maps/iccas2025/real.yaml /data/tenth/map_candidates/github/ICCAS-2025_DCAM1_F1Tenth_Simulator/iccas2025_map.yaml
run cps2018_felrock_vs_diandry /data/tenth/map_candidates/github/CPS-Week-2018_felrock_racecar_simulator/porto.yaml /data/tenth/map_candidates/github/CPS-Week-2018_Diandry_f1tenth/porto_track.yaml "--scales 0.45:0.7:0.01"
echo done >> /home/shchon11/F1tenth_E2E/docs/pm/maps-register-2026-11-29/overlay/overlays.txt
