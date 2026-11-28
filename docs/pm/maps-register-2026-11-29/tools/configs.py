"""지도별 정리 설정(clean_map.py가 읽음). 경로는 내려받은 후보(데이터)이고, 값의 근거는 REPORT.md에 적는다."""
G = "/data/tenth/map_candidates/github/"
I = "/data/tenth/map_candidates/intl/"
K = "/data/tenth/map_candidates/korea/"
PT = "/data/tenth/map_paths/"   # 원 저장소의 경로 파일(주행 방향·경로 근거), 데이터로만

MAPS = {
    # ---------------------------------------------------------------- 한국 개최
    # 경로: 팀 BREATH의 대회 첫날 묶음(ICCAS2024_inner.zip, 2024-10-29)의 중심선(반시계, clockwise: False)
    "iccas2024": dict(event="ICCAS 2024", src=G + "ICCAS-2024_livmeraki_backup_breath_autonomous_vehicle/ICCAS2024.yaml",
                      out_dir="iccas2024", name="iccas2024",
                      # 팀이 대회 첫날 쓴 코스 지도(ICCAS2024_inner: 같은 격자, 왼쪽 띠·아래쪽을 코스 밖으로 지움) -> 코스 밖은 벽
                      block_with=G + "ICCAS-2024_livmeraki_backup_breath_autonomous_vehicle/ICCAS2024_inner.yaml",
                      extra_originals=[G + "ICCAS-2024_livmeraki_backup_breath_autonomous_vehicle/ICCAS2024_inner.yaml",
                                       G + "ICCAS-2024_livmeraki_backup_breath_autonomous_vehicle/ICCAS2024_inner.pgm"],
                      guide=PT + "ICCAS-2024_livmeraki_backup_breath_autonomous_vehicle/zip2024-10-29__ICCAS2024_inner__centerline.csv", guide_recenter=False),
    # 오른쪽 타원 섬 오른편: HGU 정리 지도가 타원 섬 왼쪽 가장자리에서 트랙을 닫음 -> 막음. 방향: HGU 웨이포인트·3위 팀 README(반시계)
    "iv2024": dict(event="IV 2024", src=G + "IV-2024_HoJaeLee-unknowbk_IEEE-IV-2024-f1tenth-3rd_place/jeju.yaml",
                   out_dir="iv2024", name="iv2024", direction="ccw",
                   wall_polys=[[(4.5, -8.5), (14.0, -8.5), (14.0, 2.0), (4.5, 2.0)]]),
    # 경로: 1위 팀 자신의 중심선(csv/pnu_champ/centerline.csv, 반시계, clockwise: False)
    "pnu2025": dict(event="PNU-HYUNSONG CHAMPIONSHIP 2025", src=K + "PNU-HYUNSONG-2025_columncat-jeoktoma/pnu_champ.yaml",
                    out_dir="pnu2025", name="pnu2025",
                    # 팀 경계(csv/pnu_champ/outer_bound.csv)의 코스: 위 호스 끝과 상자 사이, 상자 아래 오른쪽을 닫아 오른쪽 띠를 코스 밖으로
                    wall_polys=[[(4.95, -1.15), (5.3, -1.15), (5.3, 0.8), (4.95, 0.8)],
                                [(7.3, -6.75), (9.95, -6.75), (9.95, -6.35), (7.3, -6.35)]],
                    extra_originals=[PT + "PNU-HYUNSONG-2025_columncat-jeoktoma/csv__pnu_champ__outer_bound.csv",
                                     PT + "PNU-HYUNSONG-2025_columncat-jeoktoma/csv__pnu_champ__inner_bound.csv"],
                    guide=PT + "PNU-HYUNSONG-2025_columncat-jeoktoma/csv__pnu_champ__centerline.csv", guide_recenter=False),
    # ---------------------------------------------------------------- 해외
    # 경로: INI london3_large 웨이포인트(긴 배치, 반시계). 같은 지도의 london3_small(짧은 경로)은 브래킷 안쪽으로 돈다
    "icra2023_long": dict(event="ICRA 2023 (long)", src=G + "ICRA-2023_F1Tenth-INI_f1tenth_development_gym/london3.yaml",
                          out_dir="icra2023", name="icra2023_long",
                          guide=PT + "ICRA-2023_F1Tenth-INI_f1tenth_development_gym/utilities__maps__london3_large__london3_large_wp.csv"),
    # 방향: INI london3_small(대회에서 쓴 속도표 동봉)·Billo 출발 자세는 반시계, VAUL 레이스라인 파일은 시계 -> 반시계(상충 표시)
    "icra2023_short": dict(event="ICRA 2023 (short)", src=G + "ICRA-2023_Billo-Officiel_f1tenth_gym_ros/icra2023.yaml",
                           out_dir="icra2023", name="icra2023_short", direction="ccw"),
    # 정본 = 팀 SLAM(Shreyas0812 icra_race_2, README "ICRA 2025에 쓴 노드"). AuRoRus가 가져온 대회 지도(Atlanta_2025)와 0.99배·IoU 0.836으로
    # 같은 트랙이나, AuRoRus 판은 벽을 두껍게 칠해 차로 면적이 8 % 작고(153.8 대 167.4 m2) 오른쪽 위 머리핀이 차의 최소 회전원(0.74 m)보다
    # 좁아진다(최소 곡률 선이 벽에 닿음). 센서가 본 실제 벽 위치인 SLAM을 쓰고 AuRoRus 판은 original/에 대조용으로 둔다
    "icra2025": dict(event="ICRA 2025", src=I + "ICRA-2025_Shreyas0812-SLAM/icra_race_2.yaml",
                     out_dir="icra2025", name="icra2025", direction="cw",
                     guide=PT + "ICRA-2025_Shreyas0812-SLAM/pure_pursuit_lane__config__manual_wp_spline.csv",
                     extra_originals=[G + "ICRA-2025_Noce99_AuRoRus/Atlanta_2025/map.tiff",
                                      G + "ICRA-2025_Noce99_AuRoRus/Atlanta_2025/info.json",
                                      G + "ICRA-2025_Noce99_AuRoRus/Atlanta_2025/map.yaml",
                                      G + "ICRA-2025_Noce99_AuRoRus/Atlanta_2025/map.png"]),
    "icra2026_classic": dict(event="ICRA 2026 Classic", src=I + "ICRA-2026_f1tenth-official/icra2026_classic.yaml",
                             out_dir="icra2026", name="icra2026_classic", close_m=0.25,
                             # 경로: RobeSafe가 공식 지도에서 만든 중심선(반시계). 팀 cedrichld의 대회 웨이포인트(ICRA_5·11)와 같은 길(J 섬 안쪽)
                             direction="ccw",
                             # J 섬 바깥(왼쪽 아래 바깥벽 사이)은 코스 밖: 두 팀 경로(RobeSafe 중심선, cedrichld ICRA_5·11)가 모두 J 안쪽.
                             # J 위 끝·오른쪽 끝에서 바깥벽까지 막는다
                             wall_polys=[[(-17.5, 1.2), (-14.45, 1.2), (-14.45, 4.3), (-17.5, 4.3)],   # J 위 끝 바깥(막다른 주머니 포함)
                                         [(-9.55, -8.6), (-9.25, -8.6), (-9.25, -6.55), (-9.55, -6.55)]],
                             extra_originals=[PT + "ICRA-2026_f1tenth-official/src__base_system__rbsf_worlds__tracks__icra2026_classic__icra2026_classic_centerline.csv"]),
    "icra2026_quali": dict(event="ICRA 2026 Quali", src=G + "ICRA-2026_Noce99_AuRoRus/Vienna_2026_Quali/map.yaml",
                           out_dir="icra2026", name="icra2026_quali", direction="ccw",
                           extra_originals=[G + "ICRA-2026_Noce99_AuRoRus/Vienna_2026_Quali/map.tiff",
                                            G + "ICRA-2026_Noce99_AuRoRus/Vienna_2026_Quali/info.json"]),
    "icra2026_final": dict(event="ICRA 2026 Final Ground", src=G + "ICRA-2026_Noce99_AuRoRus/Vienna_2026_Final_Ground/map.yaml",
                           out_dir="icra2026", name="icra2026_final", direction="ccw",
                           extra_originals=[G + "ICRA-2026_Noce99_AuRoRus/Vienna_2026_Final_Ground/map.tiff",
                                            G + "ICRA-2026_Noce99_AuRoRus/Vienna_2026_Final_Ground/info.json"]),
    "iros2026": dict(event="IROS 2026", src=I + "IROS-2026_f1tenth-official/IROS2026.yaml", out_dir="iros2026", name="iros2026",
                     open_m=0.0),
    # INI Milan1: anjrew cdc_2024(IoU 0.93, 1.015배)에 있는 겹친 벽(SLAM 이중상)이 없다
    "cdc2024": dict(event="CDC 2024", src=G + "CDC-2024_F1Tenth-INI_f1tenth_development_gym/Milan1.yaml", out_dir="cdc2024",
                    name="cdc2024", direction="ccw"),
    # 대회 기간(2026-06-22~23) 날짜의 웨이포인트와 함께 있는 팀 cedrichld의 대회장 지도 IV1. 주최 측 '가배치' 그림(RobeSafe 사본)은 배치가 달라 쓰지 않음
    "iv2026": dict(event="IV 2026", src=PT + "IV-2026_RobeSafe/mppi_bringup__maps__IV1.yaml", out_dir="iv2026", name="iv2026",
                   guide=PT + "IV-2026_RobeSafe/mppi_bringup__waypoints__IV15.csv"),
    "german2022": dict(event="German Open 2022", src=G + "German-Open-2022_F1Tenth-INI_f1tenth_development_gym/Germany2022.yaml",
                       out_dir="german_open2022", name="german_open2022", open_m=0.25,
                       # 왼쪽 위: 바깥벽 선((0.2, 4.56)~(2.85, 3.66)) 위로 광선·모름이 섞인 띠 -> (0, 3.3)~(2.9, 3.75) 위를 코스 밖으로
                       wall_polys=[[(-3.0, 3.3), (0.0, 3.3), (2.9, 3.75), (2.9, 7.0), (-3.0, 7.0)]]),
    # 포르투: 실제 SLAM 흔적(광선·벽 떨림)이 있는 racecar_simulator 판(0.05). Diandry porto_track(0.04)은 벽이 그린 듯 매끈한
    # (Gazebo 세계를 지도로 만든) 판으로 1.77배 크고 가로세로 비도 달라 쓰지 않음(REPORT.md)
    "cps2018": dict(event="CPS Week 2018", src=G + "CPS-Week-2018_felrock_racecar_simulator/porto.yaml", out_dir="cps2018",
                    name="cps2018"),
    "esweek2018": dict(event="ESWeek 2018", src=G + "ESWeek-2018_felrock_racecar_simulator/torino.yaml", out_dir="esweek2018",
                       name="esweek2018"),
    "cpsiot2019": dict(event="CPS-IoT Week 2019", src=G + "CPS-IoT-Week-2019_felrock_racecar_simulator/mtl.yaml",
                       out_dir="cpsiot2019", name="cpsiot2019"),
    "china2026": dict(event="RoboRacer China 2026", src=I + "RoboRacer-China-2026_npu-ius-lab/point_lio_competition_track.yaml",
                      out_dir="china2026", name="china2026", link_m=0.8, link_area_m2=0.3,
                      guide=PT + "RoboRacer-China-2026_npu-ius-lab/controller__src__f1tenth_dynamic_mpcc__data__tracks__racelineV2__centerline.csv", guide_recenter=False),
    "cpsiot2023": dict(event="CPS-IoT Week 2023", src=I + "CPS-IoT-Week-2023_TUM-AVS/cps_2023.yaml", out_dir="cpsiot2023",
                       name="cpsiot2023", guide=PT + "CPS-IoT-Week-2023_TUM-AVS/racelines__legacy__cps_2023.csv"),
}
