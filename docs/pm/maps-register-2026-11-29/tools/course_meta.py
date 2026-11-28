"""코스 자료(library/courses/<id>.course.yaml)와 source.yaml에 들어갈 사실들. make_courses.py · write_sources.py가 읽는다.

direction: 원 저장소 경로 파일로 정한 주행 방향(ccw/cw, 지도 세계 좌표계). None = 경로 파일 없음(모름) -> 중심선은 반시계로 두고 표시.
"""

COURSES = {
    # id: (코스 id, 화면 이름, order, 요약)
    "iros2026": ("iros2026", "IROS 2026", 10,
                 "IROS 2026 RoboRacer 대회(피츠버그) 코스. 주최 측이 배포한 윤곽선 지도(벽 선만 그린 바닥 도면)의 두 선 사이를 차로로 채운 것."),
    "iv2026": ("iv2026", "IV 2026", 11,
               "IEEE IV 2026 RoboRacer 대회(디트로이트) 코스. 팀 cedrichld가 대회 기간(2026-06-22~23)에 대회장에서 SLAM으로 만든 지도(IV1)에서 잔상만 지운 것."),
    "icra2026_classic": ("icra2026-classic", "ICRA 2026 Classic", 12,
                         "ICRA 2026 RoboRacer 대회(빈) Classic 코스. 팀 cedrichld가 대회장에서 스캔한 지도(2026-06-01). 점선 경계는 실제로 놓인 블록이 따로따로 찍힌 그대로."),
    "icra2026_quali": ("icra2026-quali", "ICRA 2026 예선", 13,
                       "ICRA 2026 RoboRacer 대회(빈) 예선 코스. 팀 AuRoRus가 가져온 대회 지도(Classic 배치에서 왼쪽 아래 구간을 뺀 것)."),
    "icra2026_final": ("icra2026-final", "ICRA 2026 결승 Ground", 14,
                       "ICRA 2026 RoboRacer 대회(빈) 결승 코스의 바닥층(Ground). 팀 AuRoRus가 가져온 대회 지도. 다리 위 층(Bridge)은 2차원 시뮬에서 뺌."),
    "china2026": ("china2026", "RoboRacer China 2026", 15,
                  "RoboRacer China 2026 코스. 팀 TianRacer(2위) 저장소의 대회장 지도. 점선 경계(블록 줄)는 막힌 벽으로 이음."),
    "icra2025": ("icra2025", "ICRA 2025", 20,
                 "ICRA 2025 RoboRacer 대회(애틀랜타) 코스. 팀(Shreyas0812)이 대회장에서 SLAM으로 만든 지도에서 잔상만 지운 것."),
    "pnu2025": ("pnu2025", "PNU-HYUNSONG Championship 2025", 21,
                "2025 F1TENTH PNU-HYUNSONG Championship(부산대) 코스. 1위 팀 Jeoktoma가 SLAM으로 만든 지도를 정리한 것."),
    "iccas2024": ("iccas2024", "ICCAS 2024", 30,
                  "제3회 F1TENTH Korea Championship(ICCAS 2024, 제주) 코스. 대회장 SLAM 스캔 지도(geonwoo-kim-2002 저장소 판, 팀 BREATH 판과 같은 트랙)에서 잔상만 지운 것."),
    "iv2024": ("iv2024", "IV 2024", 31,
               "IEEE IV 2024 F1TENTH Grand Prix(제주) 코스. 3위 팀(F1T_Lab)이 SLAM으로 만든 지도를 정리한 것."),
    "cdc2024": ("cdc2024", "CDC 2024", 32,
                "CDC 2024 F1TENTH 대회(밀라노) 코스. 팀 INI가 SLAM으로 만든 지도(Milan1)를 정리한 것."),
    "icra2023_long": ("icra2023-long", "ICRA 2023 긴 배치", 40,
                      "ICRA 2023 F1TENTH 대회(런던) 긴 배치. 팀 INI가 대회 주간에 SLAM으로 만든 지도(london3)를 정리한 것."),
    "icra2023_short": ("icra2023-short", "ICRA 2023 짧은 배치", 41,
                       "ICRA 2023 F1TENTH 대회(런던) 짧은 배치. 팀 VAUL의 지도를 정리한 것."),
    "cpsiot2023": ("cpsiot2023", "CPS-IoT Week 2023", 42,
                   "CPS-IoT Week 2023 F1TENTH 대회 코스(파일 이름 cps_2023). TUM 팀 저장소의 SLAM 지도를 정리한 것. 대회 장소·날짜는 저장소 글로 확인 못함."),
    "german_open2022": ("german2022", "German Open 2022", 50,
                        "F1TENTH German Open 2022 코스. 팀 INI가 SLAM으로 만든 지도(Germany2022)를 정리한 것. 같은 대회 다른 판 없음."),
    "cpsiot2019": ("cpsiot2019", "CPS-IoT Week 2019", 60,
                   "CPS-IoT Week 2019 F1TENTH 대회(몬트리올) 코스. F1TENTH 시뮬레이터에 들어 있던 개최 도시 이름 지도(mtl)를 정리한 것."),
    "cps2018": ("cps2018", "CPS Week 2018", 70,
                "CPS Week 2018 F1TENTH 대회(포르투) 코스. F1TENTH 시뮬레이터에 들어 있던 개최 도시 이름 지도(porto)를 정리한 것."),
    "esweek2018": ("esweek2018", "ESWeek 2018", 71,
                   "ESWeek 2018 F1TENTH 대회(토리노) 코스. F1TENTH 시뮬레이터에 들어 있던 개최 도시 이름 지도(torino)를 정리한 것."),
}

# 상자: 최소 폭 1.2 m 이상이고 중앙 폭 1.6 m 이상이면 무작위 상자 배치를 연다(근거: map16x07은 중앙 폭 1.4 m에서 3상자
# 배치 64개 중 2개만 통과, compbench 11-28). 아니면 상자 없음 + 이유.
BOX_MIN_WIDTH = 1.2
BOX_MEDIAN_WIDTH = 1.6
