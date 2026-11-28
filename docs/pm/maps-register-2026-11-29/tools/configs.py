"""지도별 정리 설정(clean_map.py가 읽음). 11-29 PM 거르기 뒤: 현장 스캔(SLAM) 지도만, 정리는 잔상·광선 제거까지(minimal).
도면·그림으로 판정해 보류한 것의 옛 설정은 configs_v1_before_filter.py에 그대로."""
G = "/data/tenth/map_candidates/github/"
I = "/data/tenth/map_candidates/intl/"
K = "/data/tenth/map_candidates/korea/"
PT = "/data/tenth/map_paths/"   # 원 저장소의 경로 파일(주행 방향·경로 근거), 데이터로만

MAPS = {
    # ICCAS 2024: 정본을 팀 BREATH 판(벽을 굵은 붓으로 다시 칠한 판)에서 다른 저장소의 스캔 판으로 바꿈. 같은 트랙(IoU 0.934, 1.00배)
    "iccas2024": dict(event="ICCAS 2024", src=G + "ICCAS-2024_geonwoo-kim-2002_RL-SMPC/iccas2024_in.yaml",
                      out_dir="iccas2024", name="iccas2024",
                      guide=PT + "ICCAS-2024_geonwoo-kim-2002_RL-SMPC/maps__iccas2024_in__iccas2024_in_centerline.csv",
                      guide_recenter=False,
                      extra_originals=[G + "ICCAS-2024_livmeraki_backup_breath_autonomous_vehicle/ICCAS2024.yaml",
                                       G + "ICCAS-2024_livmeraki_backup_breath_autonomous_vehicle/ICCAS2024.pgm"]),
    "iv2024": dict(event="IV 2024", src=G + "IV-2024_HoJaeLee-unknowbk_IEEE-IV-2024-f1tenth-3rd_place/jeju.yaml",
                   out_dir="iv2024", name="iv2024", direction="ccw",
                   # 오른쪽 끝: 타원 섬과 위·아래 작은 덩어리 사이로 위·아래 벽까지 열린 두 틈을 0.10 m 호스 한 가닥씩으로 막음.
                   # 근거: HGU 정리 지도가 타원 섬 왼쪽에서 트랙을 닫음(1.02배로 겹침). 막지 않으면 FTG가 타원 섬 오른쪽 바닥으로 돌아 랩이 안 셈
                   gap_walls=[((4.6, -0.85), (4.6, 0.95)), ((4.5, -5.05), (4.5, -6.35))]),
    "pnu2025": dict(event="PNU-HYUNSONG CHAMPIONSHIP 2025", src=K + "PNU-HYUNSONG-2025_columncat-jeoktoma/pnu_champ.yaml",
                    out_dir="pnu2025", name="pnu2025",
                    # 1위 팀 트랙 경계(outer_bound)가 코스 밖으로 둔 오른쪽 띠의 입구 두 곳(위 호스 끝~상자, 상자 아래~오른쪽 벽)만 0.10 m 호스 한
                    # 가닥으로 막음. 막지 않으면 FTG가 오른쪽 띠로 돌아 랩이 안 셈
                    gap_walls=[((5.25, 0.6), (4.7, -0.95)), ((7.45, -6.4), (9.6, -6.6))],
                    extra_originals=[PT + "PNU-HYUNSONG-2025_columncat-jeoktoma/csv__pnu_champ__outer_bound.csv",
                                     PT + "PNU-HYUNSONG-2025_columncat-jeoktoma/csv__pnu_champ__inner_bound.csv"],
                    guide=PT + "PNU-HYUNSONG-2025_columncat-jeoktoma/csv__pnu_champ__centerline.csv", guide_recenter=False),
    "icra2023_long": dict(event="ICRA 2023 (long)", src=G + "ICRA-2023_F1Tenth-INI_f1tenth_development_gym/london3.yaml",
                          out_dir="icra2023", name="icra2023_long",
                          guide=PT + "ICRA-2023_F1Tenth-INI_f1tenth_development_gym/utilities__maps__london3_large__london3_large_wp.csv"),
    "icra2023_short": dict(event="ICRA 2023 (short)", src=G + "ICRA-2023_Billo-Officiel_f1tenth_gym_ros/icra2023.yaml",
                           out_dir="icra2023", name="icra2023_short", direction="ccw"),
    "icra2025": dict(event="ICRA 2025", src=I + "ICRA-2025_Shreyas0812-SLAM/icra_race_2.yaml",
                     out_dir="icra2025", name="icra2025", direction="cw",
                     guide=PT + "ICRA-2025_Shreyas0812-SLAM/pure_pursuit_lane__config__manual_wp_spline.csv",
                     extra_originals=[G + "ICRA-2025_Noce99_AuRoRus/Atlanta_2025/map.tiff",
                                      G + "ICRA-2025_Noce99_AuRoRus/Atlanta_2025/info.json",
                                      G + "ICRA-2025_Noce99_AuRoRus/Atlanta_2025/map.yaml",
                                      G + "ICRA-2025_Noce99_AuRoRus/Atlanta_2025/map.png"]),
    # ICRA 2026 Classic: 정본을 주최 측 도면에서 팀 cedrichld가 대회장에서 스캔한 지도(ICRA_1, 2026-06-01 'ICRA actual map')로.
    # 점선 경계는 실제로 놓인 블록(콘)이 따로따로 찍혀 있다: 잇지 않고 그대로 둠. 경로 = 대회 중 웨이포인트 ICRA_11(2026-06-03)
    "icra2026_classic": dict(event="ICRA 2026 Classic", src=G + "ICRA-2026_cedrichld_opp_aware_mppi_f1tenth/ICRA_1.yaml",
                             out_dir="icra2026", name="icra2026_classic", speck_m2=0.0,
                             guide=PT + "ICRA-2026_cedrichld_opp_aware_mppi_f1tenth/mppi_bringup__waypoints__old__ICRA__ICRA_11.csv",
                             extra_originals=[I + "ICRA-2026_f1tenth-official/icra2026_classic.yaml",
                                              I + "ICRA-2026_f1tenth-official/icra2026_classic.pgm"]),
    "cdc2024": dict(event="CDC 2024", src=G + "CDC-2024_F1Tenth-INI_f1tenth_development_gym/Milan1.yaml", out_dir="cdc2024",
                    name="cdc2024", direction="ccw"),
    "iv2026": dict(event="IV 2026", src=PT + "IV-2026_RobeSafe/mppi_bringup__maps__IV1.yaml", out_dir="iv2026", name="iv2026",
                   guide=PT + "IV-2026_RobeSafe/mppi_bringup__waypoints__IV15.csv"),
    # 왼쪽 위: 바깥벽 선 너머로 새어 나간 광선·모름 띠(SLAM 잔상) -> 바깥벽 선을 따라 자름
    "german2022": dict(event="German Open 2022", src=G + "German-Open-2022_F1Tenth-INI_f1tenth_development_gym/Germany2022.yaml",
                       out_dir="german_open2022", name="german_open2022", open_m=0.25,
                       wall_polys=[[(-3.0, 3.3), (0.0, 3.3), (2.9, 3.75), (2.9, 7.0), (-3.0, 7.0)]]),
    "cps2018": dict(event="CPS Week 2018", src=G + "CPS-Week-2018_felrock_racecar_simulator/porto.yaml", out_dir="cps2018",
                    name="cps2018"),
    "esweek2018": dict(event="ESWeek 2018", src=G + "ESWeek-2018_felrock_racecar_simulator/torino.yaml", out_dir="esweek2018",
                       name="esweek2018"),
    "cpsiot2019": dict(event="CPS-IoT Week 2019", src=G + "CPS-IoT-Week-2019_felrock_racecar_simulator/mtl.yaml",
                       out_dir="cpsiot2019", name="cpsiot2019"),
}

# 보류(도면·그림 또는 근거 약함): 지도 파일은 library/course_maps/에 그대로, 코스는 library/courses_hold/
HELD = ['china2026', 'cpsiot2023', 'icra2026_final', 'icra2026_quali', 'iros2026']
