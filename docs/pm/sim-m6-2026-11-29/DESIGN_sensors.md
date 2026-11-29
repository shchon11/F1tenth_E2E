M6-S 설계안 (센서 고르기: 2D LiDAR·IMU·3D LiDAR) — 코어를 읽고 정리

0. 코어에서 확인한 것
- lidar.py는 이미 '빔마다 3D 광선'이다: 빔마다 출발점(장착 위치를 차의 롤·피치로 돌린 높이), 수평 방향, 기울기 k(dz/ds). 세계도 높이를 가짐:
  바닥(z=0), 호스(높이 duct_h의 둥근 단면), 상자(z_lo~z_hi 각기둥), 다른 차(메시를 1 cm 높이마다 자른 윤곽), 높은 벽(높이 무한).
  자세·장착 기울기로 바닥·호스를 놓치는/맞는 시험(tests/test_lidar3d.py, 해석해 비교)도 있음. Triton 커널(trace3d)도 빔마다 k를 받음.
  -> 3D LiDAR = 빔 표에 고도각을 더하는 일반화가 맞음. 추적·상자·차 메시는 그대로 씀.
- 막힌 곳 4가지:
  (1) rays()가 고도각을 못 받음(빔 = 방위각 하나). (2) 스캔은 제어 주기(40 Hz)마다 한 장, 움직임 왜곡도 한 제어 주기에 걸쳐서만 펼침
      (cfg.lidar.rate는 시뮬에 안 닿음; 차고의 '주기'가 읽기 전용인 이유). 10/20 Hz 센서는 못 만듦.
  (3) 높은 벽이 무한히 높음: 위로 쏘는 채널이 벽 위로 못 빠짐. (4) 최소 거리는 '붙여서 그 값'(clamp) — 3D 센서의 사각(0.1~0.5 m는 안 나옴)과 다름.
- 거리 잡음: noise_std + noise_std_rel·r, 튐, 누락, 바닥·호스 스침 누락. IMU: 한 개(VESC BMI160급), 위치·주기·백색잡음 rms·바이어스(+랜덤워크)·양자화·진동.
- 호환: cars.check_driver가 빔·시야·주기 다르면 '고를 수 없음', 거리·장착이 범위 밖이면 경고 — 이미 있음.

1. 2D LiDAR·IMU 고르기 (코어 변경 작음)
- 부품 고르기(차고 sensors 갈래, compute 기종 고르기와 같은 preset 방식): lidars.yaml 한 줄 -> 차 문서 lidar.{model,fov,beams,rate,range_max,range_min,noise,noise_rel}
  src: spec, ref: 규격서(쪽·URL) — 값마다 기존 출처 표시 그대로.
- 빔·주기를 읽기 전용에서 '부품이 정함'으로: 세션은 차의 빔 수로 LiDAR를 만들고, 드라이버 requires와 다르면 기존 호환 표시('빔 1081개로 학습함').
- 규격 잡음 -> 시뮬 잡음: 규격서의 정밀도(1σ, 거리별)를 noise_std/noise_std_rel로. '정확도 ±x'(계통 오차)는 잡음이 아니라 거리 치우침 범위로(무작위화 range).
  주의: UST-10LX 규격 ±40 mm vs 실차 측정 4.4 mm — 측정값이 있으면 측정값이 이김(src: measured), 규격은 참고로 남김.
- IMU: imus.yaml -> ImuParams: 잡음 밀도(µg/√Hz, mdps/√Hz) x √(대역폭) = rms, 바이어스 불안정·랜덤워크, 범위, 분해능(양자화), 주기.
  sample_schedule이 주기 비율을 이미 처리(50/100/200 Hz OK). 3D LiDAR 내장 IMU = 같은 모형에 위치(LiDAR 장착점)·규격만 바꾼 '부품'(IMU 두 개를 동시에 두지 않음).

2. 3D LiDAR 센서 모형 (코어 변경, 승인 필요)
- 빔 표: 빔마다 (방위, 고도, 프레임 안 발사 시각). 회전형(Ouster·Hesai·RoboSense·Unitree L2): 채널 고도 목록(규격서) x 방위 분해능, 시각 = 방위 순.
  Livox Mid-360(비반복): 프레임마다 다른 표 — 실제 점 구름 기록(공개 샘플 bag)에서 (방위, 고도, 시각) 표를 뽑아 K프레임 돌려 씀(출처 남김); 없으면 프리즘 회전식 근사.
- rays(): 고도 e를 더해 몸체 빔 (cos e cos a, cos e sin a, sin e) -> 롤·피치 -> 지금과 같은 출발점·k. 2D 경로(고도 전부 0)는 지금 코드를 그대로 탐(비트 동일).
- 센서 시계: 스캔을 센서 주기마다(40 Hz 제어에서 10 Hz = 4스텝마다) 만들고 사이에는 지난 스캔을 유지·나이를 남김; 움직임 왜곡은 센서 한 프레임(0.1 s) 동안의
  자세 기록(제어 스텝 몇 개)을 빔 시각으로 끼워 펼침. IMU의 sample_schedule과 같은 방식(주기 비율이 정수가 아니면 순환표).
- 세계 보강: 높은 벽 높이(트랙마다, 기본 무한 = 지금과 같음; 대회장 벽 높이는 재야 함 -> assumed로 시작), 그 위는 안 맞음. 천장은 안 둠(없음으로 표시).
  자기 차 가림: 아래로 쏘는 채널이 제 차 몸에 맞는 것 — 기존 차 메시 교차(ray_slices_hits)를 제 자세로 한 번 더(앱만; 학습 축약은 발 아래 고도 잘라냄).
- 최소 거리 사각: range_min 안은 '안 나옴'(3D 센서) / 지금처럼 붙임(UST) — 부품 값 하나(min_mode).
- 잡음: 거리 1σ(규격서, 거리별 두 점이면 선형), 반사율별 최대 거리(규격 10 % 반사 기준을 range_max로), 누락·튐은 2D와 같은 틀.
- 내장 IMU: 1절의 IMU 부품으로(위치 = LiDAR 장착점).

3. 비용 (잰 값: docs/pm/sim-m6-2026-11-29/tools/lidar3d_cost.py, 5060)
  -> 표 채움

4. 회귀 방법 (코어를 고치기 전에 고정)
- 2D 경로 비트 동일: 고정 시드로 sim.step 수백 스텝의 스캔·타입·상태 체크섬을 고치기 전·후 비교(CPU·CUDA). 기존 tests/test_lidar*.py, test_prop_triton,
  test_car_mesh_triton, 서버 시험 전부 통과. 학습 결과 비트 동일(작은 CPU 16대 2 update: fleet_regress.sh 방식).
- 3D 새 경로: 해석해 시험 — 평평한 바닥에서 고도 e 채널의 바닥 거리 = h/tan(e)(롤·피치 더해), 높이 h_w 벽은 h_w 위 채널만 빠짐, 상자 윗면 위로 지나는 채널,
  다른 차 메시 높이; 센서 주기 10 Hz면 스캔이 4스텝마다 바뀜·나이; 왜곡: 일정 회전에서 한 프레임 끝·처음 빔의 각 차이 = ω/주기.
- 코어 파일: lidar.py(빔 표·rays 3D 갈래·사각), lidar_triton.py(벽 높이 한 줄), track.py(벽 높이 값), sim.py(센서 시계·자세 기록), params.py(필드 추가).
  다른 작업자가 sim.py·learn/을 고치는 중 -> sim.py는 스캔 부분만, 기본값이면 지금 경로 그대로.

5. 앱
- 주행 화면: 점 구름 보기(LiDAR 점 보기와 같은 키로 켜고 끔). 높이에 따라 밝기만(강조색 없음). 한 장 2~3만 점: MultiMesh/점 메시 하나.
- 차고: 센서 갈래에서 (가) 차 둘레 시야(수평 시야 부채꼴 + 고도 범위 원뿔), (나) 주사 무늬 그림: 회전형은 채널 고리, Livox는 0.1 s / 1 s 누적 꽃잎(덮이는 정도).
- 호환: 3D 센서를 고르면 지금 드라이버는 '고를 수 없음'(requires.lidar.kind: 2d 추가해 '2D 1081빔으로 학습함'). 3D 입력 드라이버는 범위 밖.

6. 3D 입력 정책 메모(범위 밖)
- (a) 2D 조각으로 줄임: 장착 높이 둘레 얇은 띠(±2~3 cm, 지면 기준)의 점을 1081 방위 칸에 넣음 -> 지금 정책 입력 형식. 비반복 센서는 한 프레임에 칸이 비고(덮임 낮음),
  회전형도 채널 간격(2°)이면 띠에 드는 채널이 0~1개 — 낮은 상자·호스 아래를 못 봄(지금과 같음). 장점: 지금 정책·학습 그대로.
- (b) 3D 그대로: 거리 영상(채널 x 방위) 2D conv 또는 BEV 높이 격자. 낮은 상자·차 높이를 봄. 비용: 학습 환경 1536대에서 광선 수 x(위 표) + 인코더.

---
## 1단계 구현 (11-29, 승인 뒤): 2D LiDAR·IMU 고르기 + 센서 시계 + 삼각측량 잡음 + 360° 차체 가림

### 코어 변경 (lidar.py, sim.py 스캔 부분, params.py) — 기본 구성은 그대로
- `params.LidarParams`
  - `noise_std_quad` (σ += q·r², 기본 0)
  - `occlusion` (차체가 가리는 구간들, 기본 없음)
  - `sensor_clock` (기본 False = 지금처럼 제어 한 스텝마다 스캔 하나)
- `lidar.scan_schedule(rate, control_dt)`
  - 프레임이 제어 스텝 안 어디서 끝나는지(IMU의 sample_schedule과 같은 방식)
  - 예: 10 Hz → 4스텝 주기, 15 Hz → 8스텝, 5.5 Hz → 80스텝
- `Lidar`
  - 360° 빔 간격 2π/n(같은 방향 두 번 없음)
  - 가린 빔 = 돌아오지 않음(가정)
  - `scan_beams`(빔마다 자세를 받는 스캔). 기존 `scan` 끝부분을 `_finish`로 나눔(같은 연산 순서).
- `Simulator`(`sensor_clock`일 때만)
  - 자세·롤피치 기록, 프레임 끝 스텝에서만 추적하고 사이는 유지, `StepResult.scan_age`
  - 왜곡: 각 빔의 발사 시각 자세를 기록에서 보간 → 한 프레임(0.1 s)에 걸침
  - 다시 시작한 차는 그 자리 기록으로 바로 새 프레임. `warmup`이 시계 상태도 되돌림.

### 회귀 (조건 1)
- 스캔·상태·IMU·자세·odom 체크섬, 240스텝, 실제 지도 + 경주 2대 + 무작위화 + 부분 다시 시작
  - 고치기 전(코어 사본 `/data/tenth/m6s_base`)과 후가 CPU와 5060 CUDA 모두 비트까지 같음
  - 도구: `tools/scan_regress.py`
- 작은 학습(CPU 16대, 2 update): update마다 actor·critic 체크섬, 보상, KL, value 손실이 같음
  - 도구: `tools/train_regress.sh`
  - 결과: `/data/tenth/m6s_regress/train.txt`, BIT_EXACT
- 새 시험 `f1sim/tests/test_lidar_clock.py` (7개)
  - 주사 일정
  - 10 Hz 유지·나이
  - 프레임에 걸친 요 차이(해석해)
  - 360° 간격
  - 가림
  - 거리² 잡음 통계
  - 기본은 시계 없음
- 기존 LiDAR 시험 통과

### 차고 (server/cars.py, garage.gd)
- 부품 목록 `library/parts/{lidars,imus}.parts.yaml` (25 + 18)
  - 생성기: `tools/build_parts.py`
  - 근거: PM 목록과 PDF 대조(`verify_sensors.yaml`)
- LiDAR·IMU 줄은 기종 고르기(컴퓨터 기종과 같은 좌우 고르기)
  - 고르면 시야·빔·주기·거리·최소 거리·잡음 3항·차체 가림(또는 IMU 주기·잡음·대역폭·범위·양자화)이 그 기종의 값·출처로 바뀜
  - PDF와 대조 못 한 값은 상세에 "상태 미확인"
- 빔·주기는 "기종이 정함"(손으로 못 고침)
  - 이제 시뮬에 들어감. 주기가 제어 주기와 다르면 `sensor_clock`
- 호환: 기존 표시 그대로
  - 지금 드라이버(1081빔·270°·40 Hz)는 다른 LiDAR에서 '고를 수 없음'
  - FTG(방위로 읽음)는 됨
- 측정 > 규격
  - UST-10LX는 실측 잡음 4.4 mm·0.99 mm/m 그대로
  - VESC IMU는 실측 잡음 그대로
- 기본 차에 생긴 차이: 최소 거리 0.06 m(규격; 전 0.02 m는 params 기본값)
  - 6 cm 안쪽 값만 붙임 값이 달라짐

### 남은 것 (2단계)
- 3D: 빔 표(고도·Livox 무늬), 벽 높이, 최소 거리 사각(지금은 붙임)
- 점 구름 보기, 차고의 시야·무늬 그림(지금 차고 바닥 그림은 2D 270° 부채꼴 그대로), 비용 표

---
## 2단계 구현 (11-29): 3D LiDAR 모형 + 벽 높이 + 최소 거리 사각 + 내장 IMU + 3D 부품 + 앱 점 구름

### 코어 (기본 2D 구성은 비트 동일: CPU·5060 CUDA 스캔 회귀, 작은 학습 BIT_EXACT)
- `params.LidarParams`: `kind`("2d" 기본 | "3d"), `pattern`(rotating | livox | mirror), `channels`, `elevations`, `fov_v_min/max`,
  `scan_lines`, `min_mode`("clamp" 기본 | "blind"). kind "2d"면 새 값은 읽지 않음.
- `lidar.beam_table_3d(lp)`: 빔마다 (방위, 고도, 발사 시각)
  - rotating: 채널 x 방위 칸(같은 방위의 채널이 이웃, 시각 = 방위 순). 360°면 방위 = 칸 가운데 -π + (j + ½)·2π/A
    -> `scan3d` 격자(16x360 등)와 칸마다 빔 하나(모으기). 고도 = 규격서 표, 없으면 세로 시야에 고르게.
  - livox / mirror: `PathPattern`, 프레임마다 다른 표. **근사**(Mid-360 설명서에 기구 없음): 레이저 L개, 방위 한 바퀴/프레임,
    sin(고도) 삼각파. livox는 프레임마다 시작 위상을 정해진 의사난수로 -> 0.5° 칸 덮임 0.1 s 25 %·0.5 s 67 %·1 s 93 %
    (설명서 '0.5 s 약 70 %'). mirror(Unitree)는 위상이 시간으로 이어짐.
- `Lidar.rays()`: 고도가 있을 때만 3D 갈래(몸체 빔 (cos e cos a, cos e sin a, sin e) -> 롤 -> 피치, 출발점·k는 그대로).
  `frame_table()` = 지금 스캔의 (az, el) (N,), 2D면 None -> `learn.scan3d.sensor_beam_table`이 그대로 찾음(learn/ 안 고침).
  비반복 표는 `advance_frame()`이 같은 버퍼에 제자리로(새 프레임 직전, 시뮬이 부름; `warmup`도 되돌림).
- 벽 높이: `Track.wall_height`(기본 무한, 복사·변형에 따라감), `TrackTensors.t_wall_h`·`set_wall_height`. 그 위의 빔은 벽을 넘어감
  (torch·Triton 둘 다, 무한이면 그 분기 자체가 없음). 천장 없음.
- 사각: `min_mode` "blind"면 참 거리 < range_min은 반환 없음.
- 앱 표시: `Lidar.keep_points` -> `last_points` (B, N, 3) 세계 좌표·`last_valid`, `frame_count`(추적한 프레임 수).

### 차고·부품 (server/cars.py, tools/build_parts.py)
- `library/parts/lidars3d.parts.yaml`(kind lidar3d, 17종: PM 목록의 excluded Velodyne 셋만 뺌). 규칙은 2D와 같음
  (verified spec, partial·mismatch는 PDF 값·미확인, no_pdf는 값마다 unverified, 가정은 assumed + not_identified).
  만들기: `python docs/pm/sim-m6-2026-11-29/tools/build_parts.py` (lidars.parts.yaml은 가림 끝값 3.14159 -> π만 바뀜, IMU는 그대로;
  3D만은 `--only 3d`).
- 줄: `lidar.kind / fov_v_min / fov_v_max / pattern / channels / scan_lines / points_per_s / min_mode`, `imu.mount`(모두 읽기 전용).
  2D 부품을 고르면 이 줄은 2D 값으로 돌아감.
- 내장 IMU: 부품의 `imu`(이름·주기·위치, 칩이 IMU 목록에 있으면 그 값)를 차의 IMU로. 위치 = LiDAR 장착점 + 칩 위치(프레임 lidar).
  없는 값은 그대로. 내장 없는 LiDAR로 바꾸면 기본 차의 IMU로.
- 호환: `requires.lidar.kind`(없으면 2d). 다르면 '고를 수 없음': "2D 1081빔으로 학습함(지금 3D)", FTG는 "2D LiDAR용(지금 3D)".

### 앱 계약: 상태 프레임의 3D 점 구름
- 3D LiDAR일 때만 `scans[0]`에 더함(2D는 그대로, 새 키 없음):
  - `kind`: "3d"
  - `pts3`: 배열 사전 {"$nd": "f4", "shape": [n, 3], "data": little-endian float32} = x0, y0, z0, x1, ... (PackedByteArray
    .to_float32_array()). 가장 새 센서 프레임의 점, 세계 좌표 [m], z = 바닥 위 높이. 반환 없는 빔은 뺌. n <= 20000(넘으면 고르게 솎음).
  - `pts3_new`: bool, 지난 상태 프레임 뒤 새 센서 프레임이 들어왔으면 true(10 Hz 센서 + 40 Hz 프레임이면 대략 4번에 한 번).
    false면 pts3는 지난번과 같은 점(늦게 붙은 앱도 바로 그릴 수 있게 매번 보냄).
  - `ranges`/`hit`는 빔 표 순서(2D 부채꼴 아님): 3D면 부채꼴로 그리지 말 것.
- 코스 메시지 `lidar`: `kind`, `fov_v` [rad 둘], `pattern`, `channels` 더함.

### 비용 (cost_table.md, 4070)
- 1536대 한 프레임: 2D 1081 8.4 ms(시뮬 1초 335 ms) / 16x360 75 ms(747) / 16x1024 217 ms(2173) / 32x1024 433 ms(4333, 768대에서 잼)
  / Mid-360급 20k 272 ms(2715). 앱 1대: Mid-360 3.8 ms, OS1-32 32x2048 1.8 ms.

---
## 3단계 (11-29): 3D 차를 FTG가 몬다 · 직접 출력 드라이버의 궤적 · 차고 그림을 실제 빔 표로

### 3D 수평 단면 -> 2D 부채꼴 (server/scan_slice.py, 코어 안 고침)
- 빔 (방위 a, 고도 e, 거리 r; 센서 틀) -> 수평 거리 r cos e, 센서 수평면 위 높이 r sin e. |높이| <= 5 cm 인 빔만(바닥·벽 위쪽 빠짐).
- 칸 = FTG가 튜닝된 스캐너 그대로(1081빔·270°, `map_scan`은 거리 자르기만): 칸마다 띠 안 점의 최소 수평 거리
  (ROS `pointcloud_to_laserscan`과 같은 꼴). 점 없는 칸은 양옆 칸에서 방위로 선형 보간(비면 벽 앞에 가짜 빈 틈).
- 엔진이 세션을 만든 뒤 `env.external_drivers[0]`(FTG)를 감싼 것으로 바꿔 끼움(`Engine.scan_slice`, facts.scan_adapter).
- 확인(kr26 홀, 정지 자세 75곳, 같은 자리 2D 1081빔 참 스캔과 ±90°·3.5 m 안 비교): Mid-360 중앙 2.0 cm·10 cm 넘게 다른 빔
  0.7 %, OS1-32 중앙 0.9 cm·0.3 %. 60초 주행 FTG(접촉 0): 2D UST 13.0~13.3 s, Mid-360 16.6~17.5 s, OS1-32 16.9~17.5 s,
  2D 10 Hz RPLIDAR S3 17.1~17.9 s -> 느려진 것은 10 Hz 센서 때문(단면 아님).
- 호환: 3D 차 + 기준선(`kind: baseline`, `requires.lidar.adapt: angles`, `baseline.kind` ftg·disparity) = 새 수준 "adapt"
  (이유 "수평 단면 ±5 cm"). 학습된 드라이버는 그대로 "no". 앱: 설정 화면 "Follow-the-Gap · 3D 단면", 차고 칸에 이유.

### 직접 출력 드라이버는 궤적을 보내지 않음 (server/quali.py)
- `output.kind: direct`(FTG)면 상태 프레임 `plan` = None, 실행기의 궤적 겹그림(driver_viz 명령 호)도 끔. 전에는 명령을
  1초 굴린 호가 벽을 뚫고 그려졌다(flow_s2/07).

### 점 구름의 반환 없음 빔 (server/quali.py points3)
- 반환 없음 값 65.533 m가 거리 한계 안인 기종(OS1-32 90 m 등)은 `last_valid`가 사각·빠짐 빔을 못 걸러 65.5 m 밖(바닥 아래)
  점이 섞였다(OS1-32 프레임마다 24576점 -> 상한 20000 넘어 절반으로 솎임). 거리 배열로 그 빔을 뺀다(이제 ~18000점, 안 솎임).

### 차고 3D 그림 = 그 기종의 실제 빔 표 (server/lidar_preview.py, garage_view.gd)
- 차 메시지(`car`, `car_check`)에 `lidar_scan` = {model, fast (n, 3) f4, slow (m, 3) f4, room_r 2.5, frames}(3D만, 아니면 None):
  둥근 방(센서 둘레 반지름 2.5 m 벽 + 바닥)을 빔 표(`beam_table_3d`, 비반복형은 프레임마다 `PathPattern.table`)로 추적한 점,
  거리 한계·사각(blind)·몸체 가림 포함, 잡음 없음. fast = 한 프레임(<= 20000), slow = 1초(비반복형만, <= 12000).
- 차고는 기종 이름이 지금 줄과 같을 때만 그 점을 그림(0.1 s 밝게, 1 s 옅게), 아니면 2단계 그림용 무늬.
- 같은 방을 시뮬레이터로 1초 돌린 점과 빔마다: 반환 여부 일치 96.5 %(OS1-32)·97.7 %(Mid-360, 차이 = 바닥 스침 빠짐),
  거리 차 중앙 5 mm·18 mm(잡음). 그림: garage_fig/04~06(tools/garage_scan_real.py -> garage_fig_real.gd, 실제 시뮬 스캔).
