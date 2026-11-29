# 대회 지도 원본 보존 사본 (2026-11-29)

저장소 밖이나 외부 저장소 안에만 있던 원본을 그대로 복사해 둔 것입니다. 내용은 고치지 않았습니다.

| 폴더 | 대회 | 원래 위치 |
|---|---|---|
| `ifac2026_scan/` | IFAC 2026 | `~/.f1sim/maps/korea26_scan/` (git 밖, 유일본이었음) |
| `icra2022/` | ICRA 2022 | `external/f1tenth-racing-stack-ICRA22/maps/icra_2.yaml` |
| `iccas2025/` | ICCAS 2025 | `external/korea_teams/KORA_K3/src/kora_k3/maps/real.yaml` |

TENTH 서버는 이 세 사본을 먼저 읽는다(`f1sim/server/data_paths.py`): `ifac2026_scan/`은 지도 등록부 꼴(`map.json` + `korea26_scan.yaml`)로
`real:korea26_scan`, 나머지 둘은 하위 모듈 자리 대신 `real:icra2022`, `real:korea_2025_iccas`. 그래서 `~/.f1sim/maps`가 없거나 하위
모듈을 받지 않은 저장소에서도 이 코스들이 달린다. 출처·커밋·라이선스는 폴더마다 `source.yaml`.

## 공개 저장소에서 모은 대회 지도 (2026-11-29 등록)

폴더마다 정리본(`<id>.yaml`·`.pgm`, 0.05 m: 차로 254, 호스 띠 0, 나머지 205), 주행 방향 순서의 중심선 `<id>_centerline.csv`,
원본 그대로의 사본 `original/<id>/`(1 MB 넘는 그림은 gzip), 출처·근거 등급·축척 판정·정리 설정 `source.yaml`.
`maps.COMPETITION_MAPS`가 `real:<id>`로, `library/courses/`가 새 시뮬 코스로 쓴다. 정리 도구와 보고: `docs/pm/maps-register-2026-11-29/`.

| 폴더 | 지도 id |
|---|---|
| `iccas2024/` | `iccas2024` |
| `iv2024/` | `iv2024` |
| `pnu2025/` | `pnu2025` |
| `icra2023/` | `icra2023_long`, `icra2023_short` |
| `icra2025/` | `icra2025` |
| `icra2026/` | `icra2026_classic`, `icra2026_quali`, `icra2026_final` |
| `iros2026/` | `iros2026` |
| `cdc2024/` | `cdc2024` |
| `iv2026/` | `iv2026` |
| `german_open2022/` | `german_open2022` |
| `cps2018/` | `cps2018` |
| `esweek2018/` | `esweek2018` |
| `cpsiot2019/` | `cpsiot2019` |
| `china2026/` | `china2026` |
| `cpsiot2023/` | `cpsiot2023` |

11-29 거르기: 현장 스캔(SLAM) 지도만 코스로 쓴다. `icra2026/`의 `icra2026_quali`·`icra2026_final`, `iros2026/`, `china2026/`, `cpsiot2023/`은
도면·그림 또는 근거 약함으로 보류(코스는 `library/courses_hold/`, 옛 등록 목록에서도 뺌). 남긴 13개는 원본 격자·벽을 그대로 두고 광선·잔점만 지운 판이다.

11-29 PM 추가 결정: `cps2018/`, `esweek2018/`, `cpsiot2019/`도 보류(대회 근거가 도시 이름뿐). 지도 파일은 그대로, 코스는 `library/courses_hold/`, 옛 등록 목록에서도 뺌. 남은 대회 코스 13개(IFAC 2026, ICRA 2026 Classic, IV 2026, ICCAS 2025, ICRA 2025, PNU-HYUNSONG Championship 2025, CDC 2024, ICCAS 2024, IV 2024, ICRA 2023 긴·짧은 배치, German Open 2022, ICRA 2022).
