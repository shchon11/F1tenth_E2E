# GitHub 전수 수색: 대회 트랙 지도 (2026-11-29)

KOREA.md·INTL.md 위에서 이어 간 수색이다. 인증 API(REST·GraphQL·코드 검색)로 저장소를 넓게 열거하고, 트리를 읽어 지도 파일을 모았다. 대회 판정에는 **모양 정합과 커밋 날짜**를 썼다. 모양 정합은 회전·대칭·축척 0.7~1.4배를 탐색해 트랙 free 영역의 IoU가 가장 큰 값을 찾는 방식이다. 지도는 파일 단위로만 받았다(yaml·pgm·png·csv; AuRoRus tiff는 PM 지시로 예외). 저장소 수정·시뮬 등록·git commit은 하지 않았다.

## 0. 결론 먼저

1. **새로 확보한 대회는 9개다.**
   - 한국 개최: **IV 2024 제주**(18th Grand Prix, 팀 판 3개, A), **ICCAS 2024 제주**(3rd Korea, 2개 저장소, A).
   - 해외: **ICRA 2023 런던**(긴 배치 팀 판 2개 + VAUL의 짧은 배치 + 사전 배치 그림, A), **CDC 2024 밀라노**(팀 판 2개, A), **German Open 2022**(B).
   - 2018~2019 대회: **CPS Week 2018 포르투, ESWeek 2018 토리노, CPS-IoT Week 2019 몬트리올**. 이 셋은 주최 측 시뮬레이터에 들어 있던 개최 도시 이름 지도이고 B다. 포르투는 두 판의 축척이 1.77배 어긋난다.
   - **ICRA 2024 요코하마**는 C 1개(날짜만 일치)다.
2. **근거가 올라간 대회는 4개다.**
   - ICRA 2022: B에서 A로. 팀 판 5개가 같은 모양이고 축척 0.96~0.985다. 해외 조사의 "연도 미상 HiPeRT `icra`"도 ICRA 2022 트랙이다.
   - IFAC 2026: 팀 판 8개가 우리 bag 지도와 1.00~1.015배로 겹친다.
   - ICCAS 2025: KORA `real`과 같은 모양·같은 축척인 다른 저장소 판이 2곳(DCAM1, AndrewSNU)에서 나왔다. 우리 팀 비공개 `nov4`는 약 17 % 작다.
   - ICRA 2026: AuRoRus의 **예선(Quali)·결승(Ground·Bridge) 지도**를 PNG로 바꿔 받았다. Quali는 공식 Classic과 1.00배로 겹치고(IoU 0.81), Classic의 왼쪽 아래 구간만 잘라 낸 변형이다.
3. **magp 판정**:
   - IFAC 2026 트랙: `0821`, `0824-1`, `0824-2`(+`_clean`).
   - 연습 트랙: 나머지 8월 지도 약 30개(쐐기 섬 모양, 약 20×7 m).
   - 11월 지도: 작은 연습 트랙들이다. G-NEX 2026(11-01~02)이 끝난 뒤의 것이라 G-NEX 지도가 아니다.
   - `comp26_B`: 커밋 메시지가 "대회 B코스"다. 주최 측 예시 그림(체육관 31.2×19.5 m)에서 그린 지도이고, 어느 대회인지는 저장소에 없다(C).
4. **ICRA 2025 해상도 오기**: 0.07로 잘못 적힌 판이 4개 저장소(DCAM1, JangJunhyeok21, geonwoo-kim-2002, kms8527)에 퍼져 있다. 최적 배율은 0.69, 곧 정본보다 1.45배 크다. 정본은 AuRoRus `Atlanta_2025`와 Shreyas0812 `icra_race_2`이고, 둘은 0.985배·IoU 0.89로 맞는다.
5. **끝내 못 찾은 대회**: 1st Korea 2022 제주, ICCAS 2023 여수, IROS 2023 디트로이트, IROS 2024 아부다비, CDC 2023, CPS-IoT 2024, ITSC 2024, IV 2023, IROS 2025, CDC 2025, G-NEX 2026, ESWeek 2016, Columbia 2019(지도는 있으나 읽기 실패), G-NEX 2025·PNU 2026(C 1개씩).

## 1. 대회별 확보 현황 (KOREA.md·INTL.md 포함, 이번에 바뀐 것 굵게)

| 대회 | 판 수(이번 + 기존) | 정본 후보 | 근거 |
|---|---|---|---|
| ESWeek 2016 피츠버그 | 0 | - | 못 찾음 |
| **CPS Week 2018 포르투** | **2** (Diandry `porto_track`, 시뮬 `porto`) | `porto_track`(0.04 m) | **B**: 도시 이름 + 주최 측 시뮬 동봉. 두 판의 축척이 1.77배 어긋남 |
| **ESWeek 2018 토리노** | **1** (시뮬 `torino`) | `torino` | **B** |
| **CPS-IoT Week 2019 몬트리올** | **1** (시뮬 `mtl`) | `mtl` | **B** |
| Columbia 2019 | 시뮬 `columbia` 있음(파일 읽기 실패, 미확인) | - | C |
| IFAC 2020·IROS 2020(가상) | `berlin`(2020-07-04 추가)·`vegas`(2020-10-13) | - | 가상 대회 시뮬 지도라 받지 않음 |
| ICRA 2022 필라델피아 | **5** (zzjun725 기존 + ladavis4, UCSD, INI, HiPeRT) | zzjun725 `icra_2` / ladavis4 `icra_1st` | **A** (IoU 0.67~0.94, 0.96~0.985배) |
| **German Open 2022** | **1** (INI `Germany2022`) | 같음 | **B** (이름만) |
| 1st Korea 2022 제주 | 0 | - | 못 찾음 |
| CPS-IoT Week 2023 | 1 (TUM-AVS `cps_2023`, 기존) | 같음 | B |
| **ICRA 2023 런던** | **4** (INI `london3`, DAG00DAG33 `b`, VAUL `icra2023`, connected-autonomous-mobility `icra2023-track`) | 긴 배치 INI `london3`, 짧은 배치 VAUL `icra2023` | **A**: INI·DAG00DAG33 모두 2023-05-29 커밋, IoU 0.74, 0.95배. VAUL 커밋 "icra race short and long"으로 두 배치가 있었음을 확인. `icra2023-track`은 사전 배치 그림 |
| IROS 2023 디트로이트 | 0 | - | 못 찾음 |
| ICCAS 2023 여수 | 0 | - | 못 찾음 |
| CDC 2023 싱가포르 | 0 | - | 못 찾음 |
| **ICRA 2024 요코하마** | **1** (Arata-Stu `0513_3`, 2024-05-13) | - | **C** (날짜만, 단일 출처) |
| **IV 2024 제주** | **4** (3위 팀 `jeju`, coldbell8918 `ieee_iv`, HGU-BREATH `IV2024_map`, kms8527 사본) | 3위 팀 `jeju.png` | **A**: 3위 팀 판과 `ieee_iv`가 1.01배, IoU 0.88 |
| **ICCAS 2024 제주** | **3** (BREATH `ICCAS2024`, geonwoo-kim-2002 `iccas2024_in` = kms8527 사본, coldbell8918 `iccas`) | BREATH `ICCAS2024` | **A**: 두 저장소 판이 1.00배, IoU 0.97(같은 원본일 수 있음). coldbell 판은 모양이 달라 C |
| IROS 2024·CDC 2024 이외 2024 해외(ITSC, CPS-IoT HK, SM, BU) | 0 | - | 못 찾음 |
| **CDC 2024 밀라노** | **2** (anjrew `cdc_2024`, INI `Milan1`) | anjrew `cdc_2024` | **A** (IoU 0.93, 1.015배) |
| PNU-HYUNSONG 2025 | 1 (`pnu_champ`, 기존) | 같음 | B (다른 팀 판 없음) |
| ICRA 2025 애틀랜타 | 2 정본 + 0.07 오기 판 4개 + 그린 판 3개 | AuRoRus `Atlanta_2025` | A (오기 판 정리, §3) |
| ICCAS 2025 송도 | KORA `real` + **DCAM1 + AndrewSNU(4판) + 우리 `nov4`** | KORA `real` | **A** (세 저장소가 1.00배, IoU 0.98) |
| G-NEX 2025 창원 | **1** (AndrewSNU `map_changwon`) | - | **C** (파일 이름만) |
| PNU-HYUNSONG 2026 BEXCO | **1** (Brojoon-10 `pnu`, 2026-02-14) | - | **C** |
| ICRA 2026 빈 | 공식 2 + **AuRoRus Quali·Final 3** + 팀 SLAM 4 | 공식 Classic·Master + AuRoRus Quali | **A** |
| IV 2026 디트로이트 | 해외 조사 1개 | - | B(해외 조사) |
| IFAC 2026 부산 | **팀 8곳의 판**(Sangbum-K, magp, ajm11223, hee4040, UNITA, ahnsungho23, kms8527, Napattnpp) + 공유 지도 `ifac_roboracer` + bag 지도 | `korea26_scan`(bag) / `ifac_roboracer` | **A** (전부 1.00~1.015배) |
| IROS 2026 피츠버그 | 공식 1 (+ 팀 사본) | 공식 | A(해외 조사) |
| G-NEX 2026 창원 | 0 | - | 못 찾음 |
| 미상 2026 하반기 국내 대회 "B코스" | 1 (magp `comp26_B`) | - | C |

## 2. 새로 찾은 지도 (받은 것)

받은 위치는 `/data/tenth/map_candidates/github/<대회>_<소유자>_<저장소>/`다. 폴더마다 `source.yaml`이 있다. 내용은 저장소·브랜치·경로·트리 커밋, 그 파일을 마지막으로 바꾼 커밋과 날짜, blob, 라이선스, 해상도, 크기, 폭, 대조 결과, 등급이다. 크기는 트랙 free 영역의 가로×세로이고, 폭은 free 영역 능선 거리의 중앙값×2다. "대조"는 그 대회 기준 판과 비교한 결과다.

| 대회 | 지도 | 출처(저장소 `경로`, 커밋 날짜) | 성격 | 해상도 · 트랙 크기 · 폭 | 대조 | 등급 |
|---|---|---|---|---|---|---|
| IV 2024 | `jeju.png` | HoJaeLee-unknowbk/IEEE-IV-2024-f1tenth-3rd_place `map/`, 2024-06-24 | 3위 팀(F1T_Lab, 인제대) SLAM | 0.05 · 17.9×7.8 m · 1.8 m | 기준 | A |
| IV 2024 | `ieee_iv.pgm` | coldbell8918/f1tenth_ros2 `maps/`, 2024-10-28 | 다른 팀 SLAM | 0.05 · 17.6×8.2 m · 1.7 m | IoU 0.88, 1.01배 | A |
| IV 2024 | `IV2024_map.pgm` | HGU-BREATH/Raceline-Optimization `maps/`, 2024-10-25 | 정리한 팀 지도(한동대) | 0.05 · 13.5×7.8 m | IoU 0.70, 1.20배를 곱해야 맞음(길이 약 20 % 짧음) | A(축척 낮음) |
| ICCAS 2024 | `ICCAS2024.pgm`, `_inner` | livmeraki/backup_breath_autonomous_vehicle `src/maps/`, 백업 2025-09-06 | 팀 BREATH(한동대, 참가 명단에 있음) 지도 | 0.05 · 18.7×9.4 m(회전 사각형) · 2.1 m | 기준 | A |
| ICCAS 2024 | `iccas2024_in.pgm` | geonwoo-kim-2002/RL-SMPC `maps/iccas2024_in/`, 2025-09-22 | 다른 저장소의 같은 트랙(kms8527에 같은 파일) | 0.05 · 18.7×9.4 m · 2.1 m | IoU 0.97, 1.00배 | A |
| ICCAS 2024 | `iccas.png` | coldbell8918/f1tenth_ros2 `maps/`, 2024-10-28 | 대회 하루 전 지도, 모양이 다름(머리핀형) | 0.05 · 19.4×7.1 m | IoU 0.58(다른 트랙) | C |
| ICCAS 2025 | `iccas2025_map.pgm` | DCAM1/F1Tenth_Simulator, 2025-12-12 | 팀 지도 사본 | 0.05 | KORA `real`과 IoU 0.98, 1.00배 | A |
| ICCAS 2025 | `try_1`, `try_2` | AndrewSNU/pure `maps/`, 2026-08-23 일괄 | 팀 SLAM(같은 배치 4판) | 0.05 · 19.9×10.1 m | IoU 0.98~0.99, 0.985배 | A |
| ICCAS 2025 | `nov4.pgm/.yaml/.csv` | antelcore/2025ICCAS_F1Tenth(**비공개**, 우리 팀) `jjin_last` | 우리 팀 대회 당일 SLAM | 0.03 | IoU 0.90, 1.20배를 곱해야 맞음(약 17 % 작음) | A(축척 낮음) |
| IFAC 2026 | `bexco.png` | ajm11223/racing_stack `stack_master/maps/bexco/`, 2026-08-24 "ifac_1" | 팀 SLAM | 0.05 · 21.2×6.2 m · 1.9 m | IoU 0.99, 1.00배 | A |
| IFAC 2026 | `bexco.png` | hee4040/ssupath-f1tenth-race-stack, 2026-08-25 | 팀 SLAM | 0.05 | IoU 0.85, 1.01배 | A |
| IFAC 2026 | `map_win.png` | hyunyoung1018/roboracer_unita_ws, 2026-08-24 "update comp map" | 팀 UNITA(인천대) | 0.05 | IoU 0.98, 1.00배 | A |
| IFAC 2026 | `map.png` | ahnsungho23/IFAC_F1TENTH `src/kinematic_localization/maps/`, 2026-08-26 | 팀 고정 레이스 지도 | 0.05 | IoU 0.98, 1.00배 | A |
| IFAC 2026 | `my_track0824_realfinal` | Sangbum-K/IFAC_2026, 2026-08-24 | 팀 SLAM(KOREA.md B → A) | 0.05 | IoU 0.98, 1.00배 | A |
| IFAC 2026 | `0821`, `0824-2_clean` | sssamsssong/magp `src/race_stack/maps/` | 팀 SLAM | 0.05 | 0.89·0.96, 1.00~1.01배 | A |
| IFAC 2026 | `ifac2026.pgm` | kms8527/Ros2-F1tenth-Simulator, 2026-09-05 | 팀 지도(시뮬) | 0.05 | IoU 0.97, 1.00배 | A |
| ICRA 2022 | `icra_1st.pgm` | ladavis4/F1Tenth_Final_Project_and_ICRA2022 | 팀 SLAM | 0.05 · 23.8×8.3 m · 1.8 m | zzjun725 `icra_2`와 IoU 0.94, 0.985배 | A |
| ICRA 2022 | `icra_bw.pgm` | UCSD-Silberman-…/winter-2024-final-project-team-2aka8 `…/maps/icra/final/` | UCSD 템플릿에 남은 팀 지도 | 0.05 | IoU 0.82, 0.985배 | A |
| ICRA 2022 | `icra2022.png` | F1Tenth-INI/f1tenth_development_gym, 2023-11-11 | INI 정리 지도(안쪽 일부 다름) | 0.05 | IoU 0.77, 0.985배 | A |
| German Open 2022 | `Germany2022.pgm` | F1Tenth-INI/f1tenth_development_gym, 2025-02-17 "new maps from f1t system" | 팀 지도 | 0.05 · 18.7×5.1 m · 1.4 m | 비교 대상 없음 | B |
| ICRA 2023 | `london3.pgm` | F1Tenth-INI/f1tenth_development_gym `utilities/maps/london3_original/`, 2023-05-29 "Maps from icra 2023" | 팀 SLAM | 0.05 · 24.4×7.8 m · 1.8 m | 기준 | A |
| ICRA 2023 | `b.pgm` | DAG00DAG33/F1Tenth-dag `maps/`, 2023-05-29 | 다른 팀 SLAM | 0.05 | IoU 0.74, 0.95배(안쪽 길 일치) | A |
| ICRA 2023 | `icra2023.pgm` | 팀 **VAUL**(라발대) vaul-ulaval/f1tenth_gym_ros `maps/` → 포크 Billo-Officiel/f1tenth_gym_ros에서 받음(Napattnpp에 `_short` 사본) | ICRA 2023 **짧은 배치**. VAUL 레이스라인 저장소 커밋 2023-05-30 "F1tenth icra race short and long" | 0.05 · 22.4×6.9 m | INI `london3`(긴 배치)와 홀 윤곽 1.08배 일치, 안쪽 길 다름 | A |
| ICRA 2023 | `icra2023-track.png` | connected-autonomous-mobility/Raceline-Optimization-icra2023, 2023-05-22 | 대회 일주일 전에 그린 배치(사전 공개 예시로 추정) | 0.0112 | 윤곽만 일치 | B |
| CDC 2024 | `cdc_2024.pgm` | anjrew/race-lines-optimization `maps/cdc_2024/` | 팀 지도 | 0.05 · 13.8×8.7 m · 2.1 m | 기준 | A |
| CDC 2024 | `Milan1.pgm` | F1Tenth-INI/f1tenth_development_gym, 2025-02-17 | 다른 팀 지도 | 0.05 · 13.7×8.1 m | IoU 0.93, 1.015배 | A |
| ICRA 2026 | `Vienna_2026_Quali`, `Final_Ground`, `Final_Bridge` (tiff 원본 + PNG·yaml 변환) | Noce99/AuRoRus `maps/`, 커밋 cdb60f6d 2026-10-02, Apache-2.0 | 팀이 가져온 대회 지도(info.json "imported") | 0.05 · Quali 32.7×28.3 m 이미지 | Quali–공식 Classic IoU 0.81(1.00배), Ground–공식 Master 0.75(0.97배) | A |
| ICRA 2026 | `ICRA_1`, `ICRA_Masters/over_map`, `under_map` | cedrichld/opp_aware_mppi_f1tenth, 2026-06-01~04 "ICRA actual map" | 팀 SLAM(JacobBau04와 같은 파일) | 0.05 | ICRA_1–공식 Classic 0.97(1.00배), under–Master 0.77 | A / B |
| ICRA 2026 | `icra26.pgm` | Hanyuharu/Recruitment_Hackathon_2627 | 사본 | 0.05 | 공식 Classic과 0.93 | A(사본) |
| ICRA 2025 | `Atlanta_2025` (tiff + PNG 변환) | Noce99/AuRoRus `maps/` | RobeSafe `icra2025_original`의 원본 | 0.05 | Shreyas0812와 0.89, 0.985배 | A |
| ICRA 2024 | `0513_3_map.png` | Arata-Stu/f1tenth_racetracks, 2024-05-13 | 대회 첫날 날짜의 지도(일본 사용자) | 0.05 · 28.2×9.1 m · 1.3 m | 비교 대상 없음 | C |
| CPS Week 2018 | `porto_track.pgm` | Diandry/f1tenth `simulator/f1_10_sim/race/maps/`, 2019-06-13 | 옛 F1TENTH 시뮬 동봉 지도 | 0.04 · 24.9×11.4 m | 시뮬 `porto`(0.05)와 모양 같고 축척 1.77배 차 | B |
| ESWeek 2018 / CPS-IoT 2019 | `torino.pgm`, `mtl.pgm` (+ `porto.pgm`) | felrock/racecar_simulator `maps/`, 2020-02-10(찾은 가장 이른 사본) | F1TENTH 시뮬 동봉 지도 | 0.05 · 10.6×22.9 m / 22.6×17.3 m | - | B |
| G-NEX 2025 | `map_changwon.pgm` | AndrewSNU/pure `maps/`, 2026-08-23 일괄 | 이름만 개최 도시 | 0.05 · 16.3×20.9 m | - | C |
| PNU-HYUNSONG 2026 | `pnu.png` | Brojoon-10/ICRA2026_HJ `stack_master/maps/pnu/`, 2026-02-14 | 공기관 직사각형 트랙 | 0.05 · 23.7×11.0 m | ICCAS 2025와 안쪽 배치가 다름 | C |
| 미상(2026 하반기) | `comp26_B.pgm` | sssamsssong/magp, 2026-11-11 | 주최 측 예시 그림에서 그린 지도 | 0.05 · 12.0×12.6 m · 1.9 m | - | C |

라이선스: AuRoRus는 Apache-2.0이다. 나머지는 대부분 선언이 없다(`source.yaml`의 `license`).

## 3. 축척 대조

- **IFAC 2026**: 기준은 우리 bag 지도 `korea26_scan`(실측 1.00 확인)이다. 팀 판 8개가 모두 1.00~1.015배로 맞고 free 면적은 93~98 m²(bag 98 m²)다. 이 대회에서는 팀 SLAM이 작게 나오는 현상이 없다.
- **ICCAS 2025**: KORA `real`, DCAM1, AndrewSNU 세 저장소가 서로 1.00배로 맞는다. 우리 팀 `nov4`만 1.20배를 곱해야 맞는다. 메모리 team-maps-scale의 "팀 지도가 20~25 % 작다"는 우리 `nov4` 한 판의 문제였고, KORA 판의 축척이 옳다(사용자 확인과도 일치).
- **IV 2024**: 3위 팀 판과 `ieee_iv`는 1.01배로 맞고, HGU-BREATH 판만 길이 방향이 약 20 % 짧다. 정본은 3위 팀 `jeju.png`(트랙 17.9×7.8 m)다.
- **ICRA 2025**: 0.07로 적힌 4개 저장소 판은 최적 배율 0.69다. 해상도를 0.05로 고치면 정본과 같다.
- **ICRA 2022**: 5판이 0.96~0.985배다. 트랙은 약 24×8 m다.
- **ICRA 2026**: 팀 SLAM 판이 공식 Classic과 1.00배, IoU 0.97이다. 공식 지도의 비표준 해상도 0.019가 옳다는 뜻이다.
- **CPS Week 2018 포르투**: 두 판이 1.77배 어긋난다. 어느 쪽이 맞는지 가릴 다른 판이 없다.

## 4. magp(sssamsssong/magp) 판정

갤러리: `github_gallery/magp_all.png`, `github_gallery/IFAC-2026_Busan.png`.

| 지도 | 첫 커밋 | 모양 | 판정 |
|---|---|---|---|
| `0821`(+`_clean`) | 2026-08-21 "0821 원본·정제맵·레이싱라인 보존" | IFAC 2026 트랙, IoU 0.89, 1.00배 | IFAC 2026, A. 레이스 사흘 전 지도 |
| `0824-1`, `0824-2`(+`_clean`, `_clean_loc`) | 2026-08-24(원본은 11-13 일괄 업로드) | IFAC 2026 트랙. `0824-2_clean` IoU 0.96, 1.01배 | IFAC 2026 첫날, A |
| `0808*`, `0815*`, `0816*`, `0818_clean`, `0819-*`, `0822-*`, `sohot`, `half*`, `halfhot`, `fun`, `cool`, `track_2*`, `our_second`, `map_0813` | 08-02~08-22 | IFAC와 다른 쐐기 섬 + 오른쪽 혹 모양(약 20×7 m) | 연습 트랙 |
| `0920`~`0922`, `1stfloor`, `2f`, `testlab`, `carto_test_01` | 09월(11-13 일괄 업로드) | 건물 실내 | 연습·연구실 |
| `1108`~`1113`, `c11`, `c1109(_fix)` | 11-10~11-13 | 섬이 있는 작은 트랙(9~18 m). `comp26_B`와는 1.4배 넘게 차이 나 같은 트랙 아님 | 연습. G-NEX 2026 이후 |
| `comp26_B` | 2026-11-11 "대회 B코스 맵" | 체육관 31.2×19.5 m 예시 그림에서 B코스(우회전)를 그린 지도, 폭 규정 1.8 m | 그 뒤 국내 대회의 사전 배치, C(대회 이름 없음) |
| `real_track*`, `Spielberg`, `levine` | - | 시뮬 기본·벽 연습 | 제외 |

## 5. 수색 범위

| 항목 | 수 |
|---|---|
| 저장소 검색어(이름·설명·README·토픽, 생성일로 쪼개 1,000건 한도 회피) | 134개, 검색 API 호출 약 850회 |
| 코드 검색어(`occupied_thresh <키워드>`로 지도 yaml 찾기 + `filename:` 검색) | 147개, 호출 약 360회 |
| 포크 그물(부모 저장소, 포크의 포크까지) | 부모 33개 → 포크 1,844개 |
| 소유자 확장(지도 소유자·대회 팀의 다른 저장소, GraphQL) | 소유자 75명 → 저장소 1,503개 |
| 해외 조사 목록(50 MB 이상 181개 포함) | 1,562개 전부 대상 |
| **열거한 저장소 합계** | **39,654개** (`repos_scanned.csv`) |
| 트리 조회(재귀, 기본 브랜치 + 대회·날짜 이름 브랜치) | 저장소 6,734개, 브랜치 7,112개, 트리 호출 7,106회 |
| 지도 파일(이미지+yaml 쌍 또는 pgm)이 있던 저장소 | 1,990개, 지도 23,149건(이미지 7,597종) |
| 커밋 날짜 조회(GraphQL, 파일별 마지막 커밋) | 10,511건 |
| 내려받아 크기·모양을 잰 지도 | 1,013종 |
| 모양 정합 그룹 | 18개 그룹, 약 120쌍 |
| 웨이백 사본(*.f1tenth.org 대회 사이트) | 22개 사이트, 127쪽 |
| REST 호출 | 약 10,000회(시간당 5,000 한도를 두 번 소진) |

f1tenth 계열 핵심 집합(f1tenth·roboracer·f110·race_stack·forzaeth·iccas 검색, 포크, 소유자 확장, 지도 yaml 코드 검색, 해외 조사 목록)은 11,523개다. 내역은 다음과 같다.
- 트리 읽음: 5,937개.
- 부모와 같은 포크라 생략: 3,283개. 포크 뒤 자기 push가 없는 포크라 부모와 내용이 같다.
- 빈 저장소: 227개.
- **못 읽음: 2,076개.** API 한도 때문이다. 목록 순서상 이름 뒤쪽 저장소가 남았다.

넓은 검색어("autonomous racing" 8,331, "f1/10" 7,900, "레이싱" 1,623 등)로 잡힌 저장소는 대부분 무관하다. 그래서 자기 push가 없는 포크 11,474개를 빼고, 나머지는 관련 단어가 있는 것만 읽었다(797개).

포크 그물에서 부모에 없는 지도를 가진 포크는 64개였다. 그 가운데 대회 지도는 Gangdaewon(ICCAS 2025 날짜, 모양 불일치)뿐이었다.

## 6. 못 찾은 대회와 이유

주최 측 자료: 2023~2024년 대회 사이트(*.f1tenth.org)는 이 PC에서 열리지 않는다. 그래서 웨이백 사본 22개 사이트·127쪽을 받아 확인했다. "Track Layout Example" 링크는 ICRA 2023, IROS 2023, CPS-IoT 2023·2024, ICRA 2024, IROS 2024, SM 2024, BU 2024 **모두 빈 링크**다. ICRA 2022의 구글 드라이브 링크 2개는 이제 404다. 주최 측이 2023~2024년 지도를 공개한 흔적은 없다. 2026년부터 `f1tenth/icra2026_race`·`iros2026_race`가 `track/`을 둔다. f1tenth 조직 저장소 55개는 전부 열거했는데, 그 밖의 대회 저장소(`icra_2022_logs`: F1 서킷 축소판, `iros_2021_logs`, `iv2026_race`, `vtc2026-race`)에는 실제 트랙 지도가 없다.

| 대회 | 출전 팀(웨이백 결과·참가 페이지) | 확인한 것 |
|---|---|---|
| 1st Korea 2022 제주 | 결과 쪽이 비어 있음 | 2022-12-09~16 커밋 지도 중 한국 팀 것 없음 |
| ICCAS 2023 여수 | 대상 HMcar(KATECH), 1위 Paragon(UNIST 미래모빌리티센터), 2위 DSplay, 3위 QueenCar(KEMCTI), 4위 Sonnet, 5위 DDRX(저장대) | 팀 이름 검색(paragon/hmcar/dsplay/queencar/ddrx)과 날짜(10-14~22) 일치 지도 없음. UNIST(HMCL-UNIST) 공개 저장소의 지도는 `f`·`map_test`·`levine`뿐 |
| IROS 2023 디트로이트 | VAUL, Autoware Rocket·Aces, HUMDA-SZE 1·2, Audubon Bisons·Bulls, Technion, Speed Cardinals | 우승 팀 VAUL의 조직(vaul-ulaval) 저장소 43개를 GraphQL로 확인했는데, ICRA 2023 짧은 배치와 가상 대회 지도(berlin·skirk·vegas)뿐이다. 나머지 팀은 이름 검색에서 지도 있는 저장소가 나오지 않음 |
| IROS 2024 아부다비 | Dzik Ultimate, ForzaETH, SAGOL, KU F1tenth Team, Scuderia Segfault, KU-CSL, H2M, Q-silv, RobuRacers, Fiery Racers, Autopilots, IIT Kharagpur | ForzaETH `race_stack`은 공개 지도가 `oval` 예제뿐. 나머지 팀은 저장소를 못 찾았거나 지도가 없음 |
| ICRA 2024 요코하마 | 결과 쪽 없음(Scuderia Segfault 4위 기사) | 날짜 일치 C 1개(Arata-Stu)만 |
| CDC 2023, CPS-IoT 2024, ITSC 2024, SM 2024, BU 2024, IV 2023 | 참가 명단 미공개(웨이백 쪽은 Korea 2024 명단의 복사본) | 날짜 일치 지도 중 대회 모양 후보 없음. CDC 2023 날짜의 `comp_map`(John-Zoscak-02)은 CDC 2024와도 안 맞는 수업 지도 |
| ICCAS 2024 제주(참가 21팀: UNITA, Blue Rabbit, F1T_Lab, 338, BREATH, DDRX, Tayo Eagles, GROMIT, 빠른놈들, Buffalo Wheel, CIRL, CSLab, Drunken Driving, IDEA_LAB, KGX, SAI, VILAB, 역대급 에이스, 머스탱, Success-aMAP, deepSpeed NTU) | BREATH 판만 확보 | 다른 팀 저장소는 대부분 비공개이거나 지도를 안 올림 |
| G-NEX 2025·2026 창원, PNU-HYUNSONG 2026 | 명단 미확인 | 이름·날짜 일치는 C 1개씩. 2026-11-01~02 날짜의 한국 팀 지도 없음 |
| CDC 2025, IROS 2025 | - | 날짜 일치 지도는 모두 연구실·시뮬. IROS 2025 날짜대의 우리 팀(antelcore) 지도는 ICCAS 2025 연습 |

## 7. 다음에 시도할 것

1. **API 한도로 남긴 저장소를 마저 읽는다.** 목록은 `repos_scanned.csv`에서 `tree_read=no`인 줄이다. 대부분 "autonomous racing"·"f1/10"·"레이싱" 같은 넓은 검색어로 잡힌 저장소라 관련도가 낮다. 한도가 시간당 5,000건이므로 2~3시간이면 끝난다. 이어 돌리는 방법: `scan_trees.py`에 남은 목록을 넣는다.
2. **사람에게 직접 묻는다.** ICCAS 2024는 한동대 BREATH 원본 SLAM, IV 2024는 인제대 F1T_Lab, ICCAS 2023은 UNIST Paragon·KATECH HMcar, PNU 2025는 부산대 Jeoktoma(`columncat`)의 다른 판이 필요하다. 2023~2024 해외 대회는 주최 측(contact@roboracer.ai)과 상위 팀(ForzaETH, Scuderia Segfault, UNICORN)에 연락해야 한다. 공개 GitHub에는 더 없다고 본다.
3. **축척 미결을 정한다.** 포르투(두 판 1.77배 차)와 IV 2024 HGU 판(20 % 짧음)이 남았다. 대회 규정의 트랙 크기나 영상으로 확정해야 한다.
4. **`comp26_B`의 대회 이름을 확인한다.** magp 저장소 주인이나 대회 공지(체육관 31.2×19.5 m, B코스 우회전)로 찾는다.
5. `columbia.pgm`(Columbia 2019)은 이 PC의 PIL로 읽히지 않았다(ASCII 또는 16비트 pgm으로 추정). 다른 판으로 확인해야 한다.

## 8. 파일

- **받은 지도**: `/data/tenth/map_candidates/github/` (폴더 40개 안팎, 폴더마다 `source.yaml`). 우리 팀 비공개 `nov4`는 폴더 이름 끝이 `_PRIVATE`다.
- **수색 기록**: `/data/tenth/map_candidates/github/repos_scanned.csv`가 열거한 저장소 전체다. 출처, 포크·부모, 트리를 읽었는지, 읽은 브랜치, 지도 쌍 수, 선택 여부를 적었다. `docs/pm/maps-search-2026-11-29/repos_scanned_read.csv`는 트리를 읽은 저장소만 모은 것이다.
- **갤러리** `docs/pm/maps-search-2026-11-29/github_gallery/`:
  - `KOREA_overview.png`, `INTL_overview.png`: 대회마다 한 장씩, 같은 축척.
  - 대회별 판 비교 + 겹침 그림: `IFAC-2026_Busan.png`, `ICCAS-2024_Jeju.png`, `ICCAS-2025_Songdo.png`, `IV-2024_Jeju.png`, `ICRA-2022_Philadelphia.png`(German Open 2022 포함), `ICRA-2023_London.png`, `CDC-2024_Milan.png`, `ICRA-2026_Vienna_classic_quali.png`.
  - `magp_all.png`: magp 지도 전부.
  - 겹침 그림의 색: 파랑 = 기준, 주황 = 후보, 보라 = 겹침.
- **도구**(저장 폴더 밖): `/data/tenth/map_search_work/`. 주요 파일은 `gh.py`(API, 캐시), `enum_repos.py`, `code_search.py`, `scan_trees.py`, `gql_dates.py`(파일 커밋 날짜), `date_match.py`(대회 날짜 ±3일), `maptools.py`·`pair_overlay.py`(모양 정합), `event_gallery.py`, `organize.py`다. 내려받은 원본 blob은 `/data/tenth/map_blobs/`에 있고, 웨이백 사본은 `/data/tenth/map_textdata/wayback/`에 있다.
- 토큰은 셸에서 환경 변수로만 넘겼다. 파일·출력에 남기지 않았다.
