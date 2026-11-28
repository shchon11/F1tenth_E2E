# 보류한 코스

서버(`f1sim/f1sim/server/library.py`)는 `library/courses/`만 읽는다. 여기 파일은 코스 목록에 나오지 않는다(지도는 `library/course_maps/`에 그대로).
옛 등록 목록(`maps.COMPETITION_MAPS`·`tracks._REAL`)에서도 뺐으므로 여기 코스의 `track: real:<id>`는 지금 로더로 열리지 않는다(되살리려면 두 목록에 다시 넣을 것).

| 코스 | 보류 이유 (11-29) |
|---|---|
| `icra2026-final` (ICRA 2026 결승 Ground) | PM: 다리가 있는 입체 코스의 바닥층만 떼어 낸 고리라 실제 랩과 다름. 지도도 AuRoRus가 칠한 흑백 그림(모름 0 %, 벽 두께 일정, 광선 없음) |
| `cpsiot2023` (CPS-IoT Week 2023) | PM: 대회 근거가 약함(같은 지도가 여러 저장소에 복사돼 원작 팀 불명). 0.1 m 격자에 벽이 붓으로 칠한 듯 굵고 매끈함 |
| `icra2026-quali` (ICRA 2026 예선) | 스캔이 아님: AuRoRus가 가져온 흑백 그림(회색 단계 2, 모름 0 %, 광선 없음, 벽 거칠기 1.97 cm = 그린 선 수준). 예선 배치를 현장에서 스캔한 판을 못 찾음 |
| `iros2026` (IROS 2026) | 스캔이 아님: 주최 측 설계 도면(흰 바탕에 1~2픽셀 윤곽선, 모름 0 %, 벽 거칠기 1.52 cm, 격자점 표시). 팀 스캔 판 없음 |
| `china2026` (RoboRacer China 2026) | 스캔이 아님: 저장소의 Gazebo 시뮬 설정(`simulation_ws/.../roboracer_gazebo/config`)에 든, 블렌더 모델에서 만든 지도(바깥까지 흰색, 모름 0 %, 회색 단계 2). 현장 스캔 판 없음 |
| `cps2018` (CPS Week 2018) | PM 11-29: 스캔이지만 대회 근거가 도시 이름(porto)뿐(F1TENTH 시뮬레이터 저장소 출처). "의심스러우면 뺀다" |
| `esweek2018` (ESWeek 2018) | PM 11-29: 같은 이유(torino, 시뮬레이터 저장소 출처) |
| `cpsiot2019` (CPS-IoT Week 2019) | PM 11-29: 같은 이유(mtl). 원본도 트랙이라기보다 넓은 빈터에 가까움 |
