"""지도별 출처·근거 등급·축척 판정(write_sources.py가 source.yaml로 씀). 대조 수치는 ../overlay/overlays.txt(이번에 다시 잰 것)."""

OV = "docs/pm/maps-register-2026-11-29/overlay/"

PROV = {
    "iccas2024": dict(
        event="3rd F1TENTH Korea Championship (ICCAS 2024), 제주신화월드, 2024-10-29~11-01", course_name="ICCAS 2024",
        grade="A", grade_reason="두 저장소의 같은 트랙: 팀 BREATH(참가 명단) ICCAS2024 + geonwoo-kim-2002 iccas2024_in(IoU 0.934, 1.00배)",
        source=dict(repo="geonwoo-kim-2002/RL-SMPC", branch="main", path="maps/iccas2024_in/iccas2024_in.{pgm,yaml} (+ iccas2024_in_centerline.csv)",
                    tree_commit="36ce87e2bfe2d16588c3c46e1e08ff675db11ce8", last_commit="1658b02be97ec11f21fcd79ec01fe6de395b1c5f",
                    commit_date="2025-09-22", license="MIT"),
        scale=dict(verdict="1.00 (확인)", evidence=[f"BREATH ICCAS2024: 차로 IoU 0.934, 축척 1.000 ({OV}iccas2024_breath_vs_geonwoo.png)"]),
        cleaning_note="최소 정리(원본 격자·벽 그대로, 광선·잔점만 지움). 중심선 = 같은 저장소의 이 지도용 중심선(반시계).",
        notes="11-29 거르기: 수색 보고서의 정본이던 BREATH ICCAS2024는 벽이 굵기 일정한 붓 선(약 0.2 m, 회색 212단계의 안티앨리어싱 "
              "가장자리)으로 다시 칠해져 '그린 지도'에 가까움 -> 벽이 얇고 떨리는 스캔 판(geonwoo)을 정본으로. BREATH의 대회 첫날 코스 지도"
              "(ICCAS2024_inner)로 코스 밖을 막던 처리도 뺌(그것도 손으로 지운 판). BREATH 판은 original/iccas2024/에 대조용.",
    ),
    "iv2024": dict(
        event="18th F1TENTH Grand Prix at IEEE IV 2024, 제주, 2024-06", course_name="IV 2024",
        grade="A", grade_reason="저장소 이름이 IEEE IV 2024 3위 팀 + 다른 팀(coldbell8918 ieee_iv) 판과 같은 트랙",
        source=dict(repo="HoJaeLee-unknowbk/IEEE-IV-2024-f1tenth-3rd_place", branch="main", path="map/jeju.png (+ jeju.yaml, image 이름은 jeju1.pgm으로 적혀 있음)",
                    tree_commit="f0e55db3f6b3f4e4a5482b55aee11d183b88f1fb", last_commit="16041c95804ec34668ce3233cb09dcf48902c26c",
                    commit_date="2024-06-24", license="none declared"),
        scale=dict(verdict="1.00 (확인)", evidence=[
            f"coldbell8918 ieee_iv: IoU 0.849, 축척 1.010 ({OV}iv2024_jeju_vs_ieee_iv.png)",
            f"HGU-BREATH IV2024_map: IoU 0.690, 축척 1.020 ({OV}iv2024_jeju_vs_hgu.png). 수색 보고서의 '20 % 짧음'은 축척이 아니라 "
            "HGU 판이 오른쪽 타원 섬에서 트랙을 닫아 그 오른쪽 바닥을 뺀 것"]),
        cleaning_note="최소 정리(원본 격자·벽 그대로). 코스 밖 막음: 팀 경계 자료 근거 — 타원 섬 위·아래 두 틈만 0.10 m 선으로 막음(HGU 정리 지도가 타원 섬 왼쪽에서 트랙을 닫음).",
    ),
    "pnu2025": dict(
        event="2025 F1TENTH PNU-HYUNSONG Championship, 부산대 기계관, 2025-01-22~23", course_name="PNU-HYUNSONG Championship 2025",
        grade="B", grade_reason="1위 팀 Jeoktoma(부산대) 저장소의 pnu_champ 지도 하나(같은 대회 다른 판 없음)",
        source=dict(repo="columncat/F1Tenth-Racer", branch="main", path="maps/pnu_champ.{yaml,pgm}",
                    commit_date="2025-02-16 한 번 올림(이후 README만 수정, 해상도 바꾼 이력 없음)",
                    license="MIT 파생(f1tenth-racing-stack-ICRA22) 표기, 지도 파일 자체 라이선스 미확인"),
        scale=dict(verdict="미확인 (1.00으로 둠, 근거는 '맞음' 쪽)", evidence=[
            "같은 대회의 다른 판 없음, 랩 기록·rosbag 없음, 기사에 트랙 크기 없음",
            "지도에 찍힌 칸막이 호스 두께(양쪽이 보이는 곳의 최빈값) 9칸 = 0.40~0.45 m: 축척이 1.00~1.01로 교차 확인된 다른 대회 지도"
            "(ICCAS 2024 BREATH 9~10칸, RL-SMPC 10칸, IV 2024 jeju·ieee_iv 9칸)와 같음. 같은 호스로 20~25 % 작게 찍혔다면 11~12칸이어야 함",
            "차로 폭 중앙 약 2.0 m(ICCAS 2024 2.1~2.2, IV 2024 1.8), 팀 중심선 45.9 m",
            "한계: 호스 두께로는 해상도 값이 틀린 경우만 걸러지고, 한 방향으로만 줄어든 경우는 못 거름"]),
        cleaning_note="최소 정리(원본 격자·벽 그대로). 코스 밖 막음: 팀 경계 자료 근거 — 팀 트랙 경계(outer_bound)가 코스 밖으로 둔 오른쪽 띠의 입구 "
                      "두 곳만 0.10 m 선으로 막음. 중심선 = 팀 중심선(L자 섬 둘레).",
    ),
    "icra2023_long": dict(
        event="ICRA 2023 F1TENTH race, 런던, 2023-05-29~06-02 (긴 배치)", course_name="ICRA 2023 긴 배치",
        grade="A", grade_reason="커밋 'Maps from icra 2023'(2023-05-29) + 다른 팀(DAG00DAG33 b, 같은 날 'first day icra') 판",
        source=dict(repo="F1Tenth-INI/f1tenth_development_gym", branch="main", path="utilities/maps/london3_original/london3.{pgm,yaml}",
                    tree_commit="ba2dfe357614591465c8c6bb9639cf7e0ef89396", last_commit="6f418fd7b0e6f5dbcd6bf0d84ea3d117b21afab0",
                    commit_date="2023-05-29", commit_message="Maps from icra 2023", license="MIT"),
        scale=dict(verdict="1.00 (확인)", evidence=[f"DAG00DAG33 b(0.1 m): IoU 0.731, 축척 1.000 ({OV}icra2023_london3_vs_dag_b.png)"]),
        notes="같은 지도(london3) 위에 INI가 두 경로를 둠: london3_large(긴 배치, 오른쪽 끝 브래킷 바깥으로 돎)와 london3_small(브래킷 안쪽으로 "
              "돎). SLAM에는 두 길이 모두 열려 있어 그대로 둠(INI의 london3_large 지도도 브래킷 안을 막지 않음). 중심선은 긴 배치 경로.",
    ),
    "icra2023_short": dict(
        event="ICRA 2023 F1TENTH race, 런던 (짧은 배치)", course_name="ICRA 2023 짧은 배치",
        grade="A", grade_reason="팀 VAUL 지도 + VAUL 레이스라인 저장소 커밋 'F1tenth icra race short and long'(2023-05-30)",
        source=dict(repo="vaul-ulaval/f1tenth_gym_ros (포크 Billo-Officiel/f1tenth_gym_ros에서 받음)", branch="dev-humble",
                    path="maps/icra2023.{pgm,yaml}", tree_commit="d3f7452fcf1450e9ab03f2ad030d168e8360e1bd",
                    last_commit="9bb979259a3b2e0d2fea3f364f55786c0ef3b77b", license="MIT"),
        scale=dict(verdict="미확인 (1.00으로 둠)", evidence=[
            f"짧은 배치의 다른 팀 판 없음. 같은 홀 긴 배치와 바깥 윤곽만 겹치면 INI london3 1.08배(IoU 0.752), DAG b 1.11배(IoU 0.781) "
            f"({OV}icra2023_long_vs_short_outline.png, icra2023_dagb_vs_short_outline.png). 두 배치는 바깥 호스 위치도 달라(왼쪽 위 언덕 모양) "
            "윤곽 비교로 축척을 정할 수 없음"]),
    ),
    "icra2025": dict(
        event="ICRA 2025 RoboRacer Autonomous Racing Competition (24th), 애틀랜타, 2025-05-19~23", course_name="ICRA 2025",
        grade="A", grade_reason="팀 SLAM(Shreyas0812, README 'ICRA 2025에 쓴 노드') + 팀 AuRoRus가 가져온 대회 지도(Atlanta_2025)가 같은 트랙",
        source=dict(repo="Shreyas0812/ICRA_Roboracer", path="maps/icra_race_2.{pgm,yaml} (+ pure_pursuit_lane/config/manual_wp_spline.csv)",
                    license="none declared"),
        scale=dict(verdict="1.00 (확인)", evidence=[
            f"AuRoRus Atlanta_2025: IoU 0.836, 축척 0.990 ({OV}icra2025_aurorus_vs_shreyas.png)",
            "해상도를 0.07로 잘못 적은 사본 4개(DCAM1, JangJunhyeok21, geonwoo-kim-2002, kms8527)는 1.45배 커서 버림"]),
        cleaning_note="SLAM 바깥으로 뻗은 광선을 열림 0.15 m로 끊음. 중심선 = 팀이 직접 주행해 기록한 경로(manual_wp_spline, 시계)를 차로 가운데로 옮긴 것.",
        notes="수색 보고서의 정본 후보였던 AuRoRus 판(Atlanta_2025, 벽을 칠한 대회 지도)은 같은 트랙이지만 벽이 두꺼워 차로 면적이 8 % 작고"
              "(153.8 대 167.4 m2), 오른쪽 위 머리핀에서 최소 곡률 선이 벽에 닿음(차 최소 회전 반지름 0.74 m보다 좁음). 센서가 본 실제 벽 위치인 "
              "팀 SLAM을 정본으로 하고 AuRoRus 판은 original/icra2025/에 대조용으로 둠.",
    ),
    "icra2026_classic": dict(
        event="ICRA 2026 RoboRacer Autonomous Racing Competition (27th), 빈, 2026-06-01~05 — Classic", course_name="ICRA 2026 Classic",
        grade="A", grade_reason="팀 cedrichld가 대회 첫날 올린 'ICRA actual map'(2026-06-01, JacobBau04에 같은 파일) + 주최 측 Classic 도면과 1.00배 겹침",
        source=dict(repo="cedrichld/opp_aware_mppi_f1tenth", branch="main", path="mppi_bringup/maps/ICRA_1.{pgm,yaml} (+ waypoints/old/ICRA/ICRA_11.csv)",
                    tree_commit="5fec286dd2e5017b1a56226d37f1349ab672c2f7", last_commit="1e9096293ae3864b2cc0813648c427ceac3c98d0",
                    commit_date="2026-06-01", commit_message="updating with ICRA actual map + raceline", license="MIT"),
        scale=dict(verdict="1.00 (확인)", evidence=[f"주최 측 Classic 도면(0.019 m): IoU 0.926, 축척 1.000 ({OV}icra2026_classic_vs_teamscan.png)"]),
        cleaning_note="최소 정리. 점선 경계는 실제로 놓인 블록(콘)이 하나씩 찍힌 그대로 둠(잇지 않음, 잔점 지우기도 끔). 중심선 = 대회 중 웨이포인트 "
                      "ICRA_11(2026-06-03)을 차로 가운데로 옮긴 것.",
        notes="11-29 거르기: 주최 측 도면(icra2026_classic, 점선을 자로 그은 설계도)에서 이 팀 스캔으로 정본을 바꿈. 도면은 original/icra2026_classic/에 대조용.",
    ),
    "icra2026_quali": dict(
        event="ICRA 2026 RoboRacer (27th), 빈 — 예선(Quali)", course_name="ICRA 2026 예선",
        grade="A", grade_reason="팀 AuRoRus가 가져온 대회 지도(info.json source 'imported'), 공식 Classic과 1.00배로 겹침",
        source=dict(repo="Noce99/AuRoRus", branch="master", path="maps/Vienna_2026_Quali/map.tiff (+ info.json: 출발·결승선 좌표 있음)",
                    tree_commit="5175016a876335ab0a8bc971b7d71359fe5aa0b0", last_commit="cdb60f6d", commit_date="2026-10-02",
                    license="Apache-2.0"),
        scale=dict(verdict="1.00 (확인)", evidence=[f"공식 Classic: IoU 0.785, 축척 1.000 ({OV}icra2026_classic_vs_quali.png)"]),
    ),
    "icra2026_final": dict(
        event="ICRA 2026 RoboRacer (27th), 빈 — 결승(Master 코스) 바닥층", course_name="ICRA 2026 결승 Ground",
        grade="A", grade_reason="팀 AuRoRus가 가져온 대회 지도(Final_Ground), 공식 Master와 같은 배치",
        source=dict(repo="Noce99/AuRoRus", branch="master", path="maps/Vienna_2026_Final_Ground/map.tiff (+ info.json)",
                    tree_commit="5175016a876335ab0a8bc971b7d71359fe5aa0b0", last_commit="cdb60f6d", commit_date="2026-10-02",
                    license="Apache-2.0"),
        scale=dict(verdict="1.00 (공식 Master와 0.97~1.00, 아래 대조)", evidence=[f"공식 Master: {OV}icra2026_master_vs_final_ground.png"]),
        notes="결승(Master) 코스는 0.7 m 다리가 5갈래 교차로 위를 지나는 입체 코스. 2차원 시뮬에는 바닥층(Ground) 고리만 등록. "
              "다리 위 층(Final_Bridge)과 공식 Master(교차로에서 차로가 겹침)는 등록하지 않음.",
    ),
    "iros2026": dict(
        event="IROS 2026 RoboRacer Autonomous Racing Competition, 피츠버그, 2026-09-27~30", course_name="IROS 2026",
        grade="A", grade_reason="주최 측 배포(f1tenth/iros2026_race assets/maps, 대회 사이트 race_resources 링크)",
        source=dict(repo="f1tenth/iros2026_race", path="assets/maps/IROS2026.{png,yaml}", last_commit="a9cdd791", commit_date="2026-09-26",
                    commit_message="Offer the IROS track map for download on Race Resources", license="NOASSERTION (GitHub 'Other')"),
        scale=dict(verdict="주최 측 도면 그대로 (0.05 m)", evidence=["팀 판 없음(RobeSafe 사본은 바이트 동일). 차로 폭 1.7~2.9 m로 규정(1.2 m 이상)과 맞음"]),
        cleaning_note="벽 선(1~2픽셀)만 있는 윤곽선 지도: 두 선 사이 영역(씨앗 없이 가장자리에 닿지 않는 가장 큰 빈칸)을 차로로 채움. "
                      "격자점 표시(기둥으로 보이는 검은 점)는 차로 경계에 걸린 것만 벽으로 남음.",
    ),
    "cdc2024": dict(
        event="CDC 2024 F1TENTH race (22nd), 밀라노, 2024-12", course_name="CDC 2024",
        grade="A", grade_reason="팀 INI Milan1 + 다른 팀(anjrew cdc_2024) 같은 트랙",
        source=dict(repo="F1Tenth-INI/f1tenth_development_gym", branch="main", path="utilities/maps/Milan1/Milan1.{pgm,yaml}",
                    tree_commit="ba2dfe357614591465c8c6bb9639cf7e0ef89396", last_commit="af6ef6eada8b9b2bf22354c185cadb7a92713948",
                    commit_date="2025-02-17", commit_message="new maps from f1t system", license="MIT"),
        scale=dict(verdict="1.00 (확인, ±2 %)", evidence=[f"anjrew cdc_2024: IoU 0.884, 축척 0.980 ({OV}cdc2024_milan1_vs_anjrew.png)"]),
        notes="수색 보고서의 기준 판 anjrew cdc_2024 대신 INI Milan1을 씀: anjrew 판은 아래쪽 벽과 안쪽 호스가 두 겹으로 찍힌 SLAM 이중상이 있음.",
    ),
    "iv2026": dict(
        event="IEEE IV 2026 RoboRacer Autonomous Racing Competition (28th), 디트로이트, 2026-06-22~25", course_name="IV 2026",
        grade="B", grade_reason="팀 cedrichld의 대회장 지도 IV1: 같은 폴더 웨이포인트 IV1~16이 대회 기간(2026-06-22~23) 날짜이고 "
                                "실행 설정이 IV15를 씀. 단일 출처",
        source=dict(repo="cedrichld/opp_aware_mppi_f1tenth", branch="main", path="mppi_bringup/maps/IV1.{pgm,yaml} (+ waypoints/IV15.csv)",
                    tree_commit="5fec286dd2e5017b1a56226d37f1349ab672c2f7", license="MIT"),
        scale=dict(verdict="미확인 (팀 SLAM, 1.00으로 둠)", evidence=["같은 대회의 다른 팀 판 없음. 차로 폭 1.1~1.7 m"]),
        notes="수색 보고서의 후보였던 주최 측 시뮬 지도(IV_2026_SIM, RobeSafe 사본, '가배치' 그림, 139.6 m)는 실제 대회장 지도 IV1(83.4 m)과 "
              "배치가 전혀 달라 등록하지 않음. 원본은 /data/tenth/map_candidates/intl/IV-2026_RobeSafe/에 그대로.",
    ),
    "german_open2022": dict(
        event="F1TENTH German Open 2022", course_name="German Open 2022",
        grade="B", grade_reason="팀 INI 지도 이름(Germany2022)만, 단일 출처",
        source=dict(repo="F1Tenth-INI/f1tenth_development_gym", branch="main", path="utilities/maps/Germany2022/Germany2022.{pgm,yaml}",
                    tree_commit="ba2dfe357614591465c8c6bb9639cf7e0ef89396", last_commit="af6ef6eada8b9b2bf22354c185cadb7a92713948",
                    commit_date="2025-02-17", commit_message="new maps from f1t system", license="MIT"),
        scale=dict(verdict="미확인", evidence=["같은 대회 다른 판 없음"]),
        cleaning_note="왼쪽 위 바깥으로 퍼진 광선 영역을 열림 0.25 m와 막는 다각형으로 잘라 냄.",
    ),
    "cps2018": dict(
        event="CPS Week 2018 F1TENTH race, 포르투, 2018-04-10~13", course_name="CPS Week 2018",
        grade="B", grade_reason="F1TENTH 시뮬레이터(racecar_simulator)에 들어 있던 개최 도시 이름 지도(porto), 단일 계열",
        source=dict(repo="felrock/racecar_simulator (찾은 가장 이른 사본, 2020-02-10)", branch="master", path="maps/porto.{pgm,yaml}",
                    tree_commit="85bb91f0daa70bd208cc5026d1d1aedfbaf662c0", license="none declared"),
        scale=dict(verdict="1.00 (racecar_simulator 판, 아래 판정)", evidence=[
            "두 판: racecar_simulator porto(0.05, 트랙 15.7×5.35 m, 차로 1.3~2.0 m) / Diandry f1_10_sim porto_track(0.04, 24.9×11.4 m, 차로 2.0~3.3 m)",
            "porto는 벽 떨림·바깥으로 뻗은 광선 등 실제 LiDAR SLAM 흔적이 있음. porto_track은 벽이 완전히 매끈하고 광선이 없어 "
            "(gmapping 기본 캔버스 ±100 m, 0.04 m) Gazebo 세계를 지도로 만든 것으로 보임 -> 미터 축척을 보증하지 못함",
            f"두 판은 축척만 다른 것이 아니라 모양도 다름(가로세로 비 2.9 대 2.2, 겹침 {OV}cps2018_felrock_vs_diandry.png)",
            "실제 SLAM 판의 축척(1.00)을 씀. porto_track은 등록하지 않음"]),
    ),
    "esweek2018": dict(
        event="ESWeek 2018 F1TENTH race, 토리노, 2018-09-30~10-05", course_name="ESWeek 2018",
        grade="B", grade_reason="F1TENTH 시뮬레이터에 들어 있던 개최 도시 이름 지도(torino), 단일 계열",
        source=dict(repo="felrock/racecar_simulator (찾은 가장 이른 사본, 2020-02-10)", branch="master", path="maps/torino.{pgm,yaml}",
                    tree_commit="85bb91f0daa70bd208cc5026d1d1aedfbaf662c0", license="none declared"),
        scale=dict(verdict="미확인 (실제 SLAM 흔적이 있어 1.00으로 둠)", evidence=["같은 대회 다른 판 없음"]),
    ),
    "cpsiot2019": dict(
        event="CPS-IoT Week 2019 F1TENTH race, 몬트리올, 2019-04-15~18", course_name="CPS-IoT Week 2019",
        grade="B", grade_reason="F1TENTH 시뮬레이터에 들어 있던 개최 도시 이름 지도(mtl), 단일 계열",
        source=dict(repo="felrock/racecar_simulator (찾은 가장 이른 사본, 2020-02-10)", branch="master", path="maps/mtl.{pgm,yaml}",
                    tree_commit="85bb91f0daa70bd208cc5026d1d1aedfbaf662c0", license="none declared"),
        scale=dict(verdict="미확인 (실제 SLAM 흔적이 있어 1.00으로 둠)", evidence=["같은 대회 다른 판 없음. 차로가 넓음(중앙 3.8 m)"]),
    ),
    "china2026": dict(
        event="RoboRacer China 2026 (저장소 표기 그대로; 주최 측 쪽은 못 찾음)", course_name="RoboRacer China 2026",
        grade="B", grade_reason="팀 TianRacer(README에 2위) 저장소의 대회 트랙 지도, 단일 출처",
        source=dict(repo="npu-ius-lab/Roboracer_China_2026", branch="gazebo-simulation",
                    path="simulation_ws/src/roboracer_gazebo/config/point_lio_competition_track.{pgm,yaml}",
                    license="모델 GPL-3.0(모델 폴더 LICENSE), 저장소 최상위 미정"),
        scale=dict(verdict="미확인", evidence=["같은 대회 다른 판 없음. ICRA 2026 Classic과 같은 계열 배치(점선 경계, 음표 섬)"]),
        cleaning_note="점선 경계(작은 블록 줄, 블록 간격 약 0.9 m)는 작은 벽 덩어리마다 가장 가까운 이웃 둘(0.8 m 안, 서로 반대쪽)까지 "
                      "0.15 m 선을 그어 막힌 벽으로 이음(link_m). 중심선 = 팀 racelineV2 중심선(점선 사이를 지그재그로 지남).",
    ),
    "cpsiot2023": dict(
        event="CPS-IoT Week 2023 F1TENTH race (파일 이름 cps_2023; 장소·날짜는 저장소 글로 확인 못함)", course_name="CPS-IoT Week 2023",
        grade="B (근거 약함)", grade_reason="TUM-AVS RoboRacer-Evaluation의 파티클 필터 지도 이름 cps_2023뿐(사본 vikasdotvivek/f1tenth)",
        source=dict(repo="TUM-AVS/RoboRacer-Evaluation", path="src/particle_filter/maps/cps_2023.{pgm,yaml}", license="none declared"),
        scale=dict(verdict="미확인", evidence=["같은 대회 다른 판 없음(cps_2023_old는 같은 크기의 이전 판)"]),
        cleaning_note="오른쪽 위 C자 호스 섬의 바깥쪽 길도 열려 있음(그대로 둠). 중심선 = 팀 레이스라인(C자 섬 안쪽 머리핀)을 차로 가운데로 옮긴 것.",
        notes="등록함: 대회 공식 목록에 cps2023-race가 있고, 파일 이름이 대회 이름·연도와 맞으며, F1TENTH 대회 팀(TUM)의 평가 저장소 "
              "지도임. 다만 대회 지도라는 글은 없으므로 근거 약함으로 표시.",
    ),
}
