"""시험 기록 (exam1, 11-12). 학습 표(plan_validate ideal -> plan_table)는 학습 세계 그대로라 "학습이 움직이나"만 말해 줌(11-11: 같은
트랙 변형·같은 상자 은행·plan대로 정확히·40 s·세션 단위 점수 없음·기준 행 없음). 이 도구는 조건을 한 번 정해 얼려 둔 시험:
  - 트랙: 실제 Korea 2025 지도 하나 (뒤튼 변형·크기 변형 없음)
  - 실행: 물리 전부 + 제어기 (map = MAP이 plan을 따라감 / track = 계획 추종기(plan_follow.PlanFollower: plan을 시각대로, 학습 실행기와
    같은 지연·속도 앞섬 상수, 차가 재는 바퀴 속도·자이로로 자기 움직임을 셈 -- 12-01 밤부터 앱 실차 방식과 규칙 시험의 기본) /
    ideal = plan대로 정확히, 비교용)
  - 상자: 학습에 쓰인 적 없는 은행(prop_banks_exam1, 11-12 새로 뽑음), 개수는 인자 (max2 = 대회처럼 2개 / uniform = 1개~전부, 학습 분포)
  - 세션: 90 s 통째(약 10바퀴), 상자가 있는 세션은 50 s에 모두 치움 (대회 형식: 고정 배치 -> 치우면 가장 빠른 길로)
  - 네 경우(혼자·상대 차 x 상자 유무)는 학습 세계와 같은 반반 추첨, 상대 차는 학습 세계의 종류·속도 배율 0.4~1.2 그대로,
    2 s 동안 0.5 m도 못 간 상대 차는 다시 출발 (모든 checkpoint에 똑같이)
  - 고정 시드, policy 평균 행동, LiDAR 자리·타이어 한계 여유는 checkpoint가 학습한 값
기록 형식은 drive_record.py와 같아(장면 도구가 그대로 읽음) 거기에 두 차의 '트랙 따라 남은 거리'(보상의 벽 기준 거리장, 중심선 없음)와
한 바퀴 길이를 더함 -> 누가 더 멀리 갔나·앞지름을 exam_table.py가 셈.
인자: checkpoint 출력npz [제어기 map|track|ideal, 기본 map] [환경 수, 기본 1024] [상자 개수 max2|uniform, 기본 max2] [초 90] [치우는 시각 50]
F1SIM_EXAM_SEED: 두 번째 시드(같은 조건에서 숫자가 얼마나 흔들리나).
F1SIM_EXAM_SLIP_FRAME=oracle (11-12, 원인 검증용이지 시험 점수가 아님): plan의 모형은 미끄러지지 않는 차(차체 방향에서 조금 안쪽으로 나아감)인데
실제 차는 코너에서 차체 방향보다 바깥쪽으로 나아감 -> policy가 보는 스캔·가속도계와 plan의 출발 방향을 '미끄러지지 않는 차라면 지금 진행
방향으로 나아가고 있을 차체 방향'으로 돌려 줌 (돌리는 각 = 실제 진행 방향(시뮬레이터의 참 옆속도: 실차에는 없는 값) − 모형의 진행 방향).
MAP이 받는 구간별 곡률·속도는 그대로. 기록에 그 각(dlt, 결정마다)을 남김.
F1SIM_EXAM_SLIP_FRAME=table + F1SIM_EXAM_SLIP_TABLE=표npz: 같은 일을 참 옆속도 없이, 차가 스스로 아는 값(속도 x 회전 속도 = 옆가속도, 속도)으로
표(ay, v, beta[rad])에서 읽은 미끄럼 각으로 함 (속도와 회전 속도는 시뮬레이터의 참값: 센서 잡음은 안 넣음). 참 옆속도(vy)는 기록에만 남김.
F1SIM_EXAM_SPEED_LEAD=초 (제어기 쪽 진단, 시험 점수가 아님): MAP이 속도 명령으로 plan의 첫 0.1 s 구간 속도 대신 그 초만큼 뒤의 속도를 냄
(속도 루프가 명령을 시간 상수 0.2 s로 따라가서, 첫 구간 속도를 그대로 주면 plan이 낸 가속의 절반도 안 나옴).
F1SIM_EXAM_SAVE_MEM=1 (11-12, 사용자: "기억이 반복이 되던데 그 반복되는거에서 특정 구간을 뭔가 이용할 수는 없나"): 결정마다 policy가 읽은
특징(스캔 인코더 출력 + 정규화한 상태 입력; 기억이 읽는 것)과 그 결정 뒤의 기억 상태를 `출력_mem.npz`(feat, mem; float16)에 따로 남김.
F1SIM_EXAM_SAVE_SCAN=1 (11-13, policy가 상자를 보고도 왜 그대로 가는지 policy 안에서 보는 분석용): 결정마다 policy가 읽은 가장 새 스캔
(range_max로 나눈 값, float16; 입력은 이것과 앞 두 결정의 스캔)과 빔마다 맞은 것(lidar.HIT_*)을 `출력_scan.npz`(scan, typ, range_max, angles)에 남김.
주행·기록은 그대로.
F1SIM_EXAM_TRACK_MPC=1 (11-24): 제어기 "track"에서 시간 추종기 대신 모형 예측 추종기(plan_mpc.PlanMPC, 기본값)로 몲.
F1SIM_EXAM_SAVE_PLAN=1 (11-24, 제어기 튜닝 방 map_room.py용): 결정마다 차 상태 전부와 MAP이 읽는 plan(구간 곡률·속도), plan을 만든 행동·출발 속도·조향을
`출력_plan.npz`에 따로 남김. 주행은 그대로.
F1SIM_EXAM_SAVE_VALUE=1 (11-13, 상자에 닿기 전 critic은 언제부터 그 상자를 값에 치는지 보는 분석용): 결정마다 critic이 읽은
참값 입력(학습과 같은 것: 상자 칸은 트랙을 따라 --box-range 안)과 critic의 값을 `출력_priv.npz`(priv, value, box_cols)에 남김.
F1SIM_EXAM_OPP_SLOT=JSON (11-12, 시험 점수가 아니라 상대 차 하나를 따로 보는 기록): 상대 차 자리 설정에 덮어씀(state_rl.build_env의
`--opp-slot`과 같음). 예: AuRoRus 포팅본만 상대로 `{"kind": "aurorus", "kind_mix": [], "reactive": {}, "events": [], "event_rate": 0.0,
"speed_scale": [1.0, 1.0]}` (그 차는 자기 선 속도의 0.8 x speed_scale로 달리고, 자기 LiDAR로 본 점만으로 비켜 감). 기록의 opp_slot에 남김.
F1SIM_EXAM_START_REST=1 (11-12, 대회 규칙의 출발을 따로 보는 기록): 모든 차가 선 채로(0 m/s) 출발. 규칙(RoboRacer 2025)은 1대1을 같은 출발선에서
30 cm 떨어져 나란히 세움 -> `F1SIM_EXAM_OPP_SLOT='{"spawn": "alongside"}'`(상대 차 종류·속도는 그대로, 배치만 나란히)와 같이 씀.
기록의 start_rest에 남김.
F1SIM_EXAM_HALF_LAP=1 (11-12, 사용자가 나간 대회의 1대1 출발): 상대 차를 반 바퀴 떨어진 반대쪽에 세움(spawn_gap = 트랙 길이의 절반).
`F1SIM_EXAM_OPP_SLOT='{"spawn": "ahead"}'` + F1SIM_EXAM_START_REST=1과 같이 씀. 기록의 half_lap에 남김.
상자 개수 "race4" (11-24, exam4 = 경주 시험, 사용자와 정한 설계): 기준 policy(F1SIM_EXAM_REF, 기본 scan31b u500 -- 시험 보는 checkpoint가
아님)의 얼린 복사본이 상대 차를 몲(학습의 SelfOpponents 그대로: plan대로 정확히, 느리게 하는 배율 = 참 속도/f에서 plan, 속도 x f).
조건 = {반 바퀴 떨어져 출발, 5 m 뒤에서 출발} x {상대 페이스 0.6, 0.8, 0.95, 제 페이스} x {줄 위 상자 3개(exam3 은행), 상자 없음} = 16가지,
조건마다 같은 수의 세션(F1SIM_EXAM4_PER, 기본 8 -> 128 세션 = 환경 256), 경주 i는 조건 i % 16. 90 s, 상자는 50 s에 치움.
기록에 조건(c_start 0 반 바퀴/1 5 m 뒤, c_pace, c_box), 우리 책임 차 접촉(cfault: env 규칙 car_contact_charge -- 뒤 차, 또는 차 길이
안에 나란히)을 더함; 표는 exam_race_table.py.
F1SIM_EXAM_PRED_ORACLE=1 / F1SIM_EXAM_PRED_PROBE=1 (11-24, 사용자: "예측이 도움이 됐나" -- 입력을 0으로 지우는 건 학습 분포 밖이라 거절, 이 둘만
OK): race4 + 상대 차 예측 머리가 있는 checkpoint(plan_rl --pred-opp)만. 둘 다 결정마다 머리의 예측(우리 차 틀, m)·P(보임), 상대 차 복사본의
자기 plan으로 만든 오라클(같은 형식: 0.1..1.0 s 뒤 10점, 페이스 f인 복사본은 plan의 길을 f배 빠르기로 -> t초 뒤 = plan의 f t초 자리),
'있음' 규칙(학습 타깃과 같음: 10 m(--pred-range) 안 + 1 s 안에 LiDAR 빔에 맞음), 두 차 거리를 `출력_pred.npz`에 남김.
  ORACLE: policy가 읽는 예측 입력을 매 결정 오라클로 바꿔 몲(P(보임) = 규칙대로 1 / 0, 점 x P -- 머리 출력은 logit이고 몸통은 sigmoid를 읽음).
    복사본의 plan을 우리 결정보다 먼저 만듦(복사본은 우리 plan을 안 읽어 값은 같음). 나머지는 보통 exam4 그대로.
  PROBE: 주행은 그대로(기록이 보통 exam4와 비트까지 같아야 함). 결정마다 같은 입력으로 policy를 더 돌려 예측만 바꿨을 때 plan이 얼마나
    움직이나: 예측 점 0.5 m 왼쪽 / 오른쪽 / 앞 / 뒤, P(보임) = 없음; 기준 = 우리 속도 입력(마지막 명령 속도 + 지난 plan 속도 10개) +0.5 m/s,
    지난 plan 9점 0.5 m 왼쪽. 같은 입력으로 다시 돈 plan이 몬 plan과 같은지도 남김(base_err). 분석은 pred_check.py.
  SAVE (11-25, LiDAR 표현 시험 lidar_repr_test.py): 주행은 그대로, 머리의 예측·P(보임)·'있음'·거리·오라클만 남김 (교란 추가 계산 없음).
F1SIM_EXAM_PRED_CLEAR_ORACLE=1 (11-25, 오라클 관문 -- plan_rl --pred-clear-oracle로 배운 policy의 exam4는 이것으로 봐야 학습과 같은 입력):
  race4 + --pred-clear checkpoint만. trunk가 읽는 간격 10개를 예측 head 대신 상대 복사본이 이번 결정에 그린 자기 plan으로 잼(학습과 같은
  코드 pred_oracle.copy_oracle: 페이스 f인 복사본은 t초 뒤 = plan의 f t초 자리, 원 3개, '있음' 규칙 P = 1 / 0, 없으면 3 m). 예측 입력(점 20개 +
  P(보임))은 head 그대로. 복사본 plan을 우리 결정보다 먼저 그림(값은 같음). `출력_pred.npz`에 there/dist/head/orc와 간격 입력(pc, pc_use)을 남김.
F1SIM_EXAM4_PACES="a,b,c,d" (11-25, 표현 시험용 기록이지 exam4 점수가 아님): race4의 상대 페이스 4가지를 바꿈 (기본 0.6,0.8,0.95,1.0).
F1SIM_EXAM_SAVE_SCAN=1이면 `_scan.npz`에 결정마다 우리 차의 참 속도·옆속도·회전 속도(ego: vx, vy, r)도 남김 (11-25).
F1SIM_EXAM_SAVE_BOXVIS=1 (11-25, 상자 기억 시험): 결정마다 상자 칸마다 트랙 따라 앞 거리(plan_rl.box_along, 학습의 벽 기준 거리장 -- 타깃
정의용이지 입력이 아님)·살아 있음·지금 LiDAR에 보이나(plan_rl.boxes_in_view: 거리·시야각·벽에 안 가림)를 `_boxvis.npz`에 남김.
F1SIM_EXAM_ALL_BOXES=1 (11-25, line3): 모든 세션에 은행 배치를 차례로 깜 (기본은 리셋 추첨이 상자를 준 절반만).
상자 개수 "tmaze" (11-26, 레이싱 T-미로 시험, RQ3/4/6): world json의 "tmaze" 블록(configs/plan_world_korea26scan_tmaze.json; 다른 세계에서
배운 checkpoint는 F1SIM_EXAM_WORLD로 그 세계를 줌)의 상자 하나를 세션 i마다 b = i % 3 (0 = L, 1 = R, 2 = 없음) 자리에 깔고 치우지 않음
-> 세션 192개(환경 384) = b마다 64개. 고정 시드. 결정마다 plan·기억(_mem.npz)·plan 입력(_plan.npz)을 늘 남기고, 기록에 tm_b(세션마다 b),
tm_L / tm_R(자리), tm_p를 더함. 분석은 tmaze_measure.py.
plan_rl --contact-cond로 배운 checkpoint: 상태 마지막 입력 log(c), c = F1SIM_CONTACT_COND(없으면 LO·HI의 기하평균); 기록의 cond에 세션마다 c.
상자 개수 "rules_ifac2026" (11-30, IFAC 2026 공식 예선 규칙 그대로; 규칙·해석·심판은 rules_ifac2026.py): 줄 시험(line3)의 세계·은행에서
세션마다 Q1(상자 없음, 최대 240 s, 무효 아닌 연속 3바퀴면 끝) -> 완충 바퀴(상자 2개를 차가 지나간 자리부터 깖) -> Q2(상자 2개, 최대
240 s, 어떤 세기로든 상자에 닿으면 바퀴 수가 0으로) -> 완충 바퀴(지나간 자리부터 치움) -> Q3(상자 없음, 60 s, 가장 빠른 랩). Q1·Q2에
실패하면 그 세션은 끝. 모든 차가 출발선 0.6 m 뒤에 서서 출발. Q2의 상자 2개 = 줄 시험 은행(exam3) 배치의 상자 3개 중 2개로, 규칙의
크기(0.5 m 미만)·간격(발자국 사이 1 m 이상)·통로(0.5 m 이상)를 지키는 조합만, 세션마다 다른 조합(고정 시드로 섞음). 모든 세션이
끝나면 멈춤 -> 초 인자는 상한(규칙 전부 = 600 권장), 치우는 시각 인자는 안 씀. 기록에 rules_* (단계, 상자 자리, 검사 결과)를 더함;
채점은 docs/pm/rules-exam-2026-11-30/rules_score.py (같은 심판을 기록에 다시 돌리고 단계 변화가 같은지 확인).
F1SIM_EXAM_CAR=<f1sim/profiles의 이름> (11-30, 시험의 차 물리를 그 프로필로; 없으면 지금까지처럼 params.py 기본 차 + 기본 무작위화):
프로필 값을 Config에 얹고 프로필이 잰 값 중 범위가 절대값인 것은 그 값에 고정(compbench `apply_physics`, pin_identified -- 지연·서보·모터
시간상수 등; 나머지 무작위화는 코드 기본). 마찰은 세계의 고정(x1.0)을 그대로 둬 프로필의 명목 마찰이 됨. 정책의 계획은 배운 차(기본 차)의
한계로 풂(compbench plan_limits "trained": 같은 출력 = 같은 계획). 예: comp_car_map08x23(대회 bag으로 맞춘 차: 마찰 1.35, 속도 지연
0.043 + 0.144 s·루프 0.053 s, 조향 지연 0.043·서보 0.030). 기록 이름에 +car_<이름>, 적용 내역은 기록의 car_profile·car_applied.
F1SIM_EXAM_MU=<값> (11-30, 바닥·타이어 그립만): 리셋 뒤 모든 차의 타이어 최대 마찰을 이 값으로(코너링 강성·MAP 조향표·계획 한계는
차 그대로). 기록 이름에 +mu<값>, 기록의 mu_override. F1SIM_EXAM_CAR와 같이 쓰면 그 차의 다른 값은 그대로 두고 마찰만 바꿈."""
import os, sys, json, argparse, hashlib, time
os.environ["F1SIM_NO_STAGGER"] = "1"      # whole episodes: no staggered first-episode restarts (11-10)
os.environ.pop("F1SIM_WORLD_TRACKS", None)
import numpy as np
import torch
sys.path.insert(0, os.environ.get("F1SIM_SRC", "/home/shchon11/F1tenth_E2E/f1sim"))   # F1SIM_SRC: a worktree's code

EXAM = "exam1"
BANK = "/home/shchon11/f1sim_runs/prop_banks_exam1"
SEED = int(os.environ.get("F1SIM_EXAM_SEED", 20261112))
OPP_RESTART_S = 2.0
SLIP = os.environ.get("F1SIM_EXAM_SLIP_FRAME", "")
assert SLIP in ("", "oracle", "table"), SLIP
LEAD = float(os.environ.get("F1SIM_EXAM_SPEED_LEAD") or 0.0)
# (11-30) F1SIM_EXAM_MAP_LOWV=문턱[m/s] (mode map만): MAP 추종기가 문턱 이하 속도에서 계획 그대로의 조향 atan(kappa L)(차가 선
# 경유점의 곡률)을 내고 문턱~1.5배 사이에서 MAP 조향으로 섞음 (`map_controller.MAPParams.low_speed_kin`; 정지 근처에서 MAP 조향이 0이
# 되는 것 대신). 기록의 exam 이름에 "+lowk<문턱>"이 붙음(첫 판 c9ed9298의 0.3 m 평균·1-|v|/문턱 가중은 "+lowv"였음). 0/없음 = 끔
MAP_LOWV = float(os.environ.get("F1SIM_EXAM_MAP_LOWV") or 0.0)
# (11-30) F1SIM_EXAM_STEER_MIN / F1SIM_EXAM_STEER_MAX [rad] (mode map, both or neither): the policy's steering command cut to
# [MIN, MAX] where the real car's VESC cuts it -- the servo command, before the servo's gain and trim (`map_controller.cut_steer`;
# the competition car's mechanical stops right -0.254 / left +0.412, centred +-0.333). Record name "+steer<MIN>_<MAX>"; the record
# gains steer_cut [MIN, MAX], steer_lim (T, B, 2) = control steps of each decision at the right / left limit and steer_rng
# (T, B, 2) = the smallest / largest command MAP asked for in it. Unset: no cut, nothing more recorded (as before)
_sl = (os.environ.get("F1SIM_EXAM_STEER_MIN") or "", os.environ.get("F1SIM_EXAM_STEER_MAX") or "")
assert bool(_sl[0]) == bool(_sl[1]), "F1SIM_EXAM_STEER_MIN and F1SIM_EXAM_STEER_MAX: both or neither"
STEER_CUT = (float(_sl[0]), float(_sl[1])) if _sl[0] else None
SAVE_MEM = os.environ.get("F1SIM_EXAM_SAVE_MEM", "") == "1"
SAVE_SCAN = os.environ.get("F1SIM_EXAM_SAVE_SCAN", "") == "1"   # the newest scan the policy read + what each beam hit
SAVE_VALUE = os.environ.get("F1SIM_EXAM_SAVE_VALUE", "") == "1"  # the critic's privileged input and its value
# (11-24, the controller tuning room: tools/map_room.py) "1": every decision's full car state (x, y, yaw, vx, vy, r, steering,
# wheel speed), the plan as MAP reads it (10 segments' curvature and speed, plan_segments) and as it was drawn (the action in
# [-1, 1] and the start speed / steering `plan_steps.roll` took) -> `<output>_plan.npz` (float32); driving unchanged
SAVE_PLAN = os.environ.get("F1SIM_EXAM_SAVE_PLAN", "") == "1"
# (11-24) mode "track" with the model-predictive follower (plan_mpc.PlanMPC, defaults) instead of PlanFollower: "1"
TRACK_MPC = os.environ.get("F1SIM_EXAM_TRACK_MPC", "") == "1"
PLN = {"state": [], "kap": [], "vseg": [], "act": [], "v0": [], "d0": []}
OPP_SLOT = os.environ.get("F1SIM_EXAM_OPP_SLOT", "")                # "" = the training world's opponents
REST = os.environ.get("F1SIM_EXAM_START_REST", "") == "1"        # every car starts standing (the rule's grid)
HALF = os.environ.get("F1SIM_EXAM_HALF_LAP", "") == "1"          # the opponent starts half a lap away (the user's events)
# (11-16, the user: "gru 네트워크가 ... 상대차에 관해서 도움을 줄 수도 있나? ... 근데 이거 측정이 거의 불가할 것 같은데") the memory wiped
# before the decision whenever the opponent is within R m ("near:R"), or at random on a share P of the decisions with NO car
# within R ("rand:P:R", the control: what wiping costs anyway); the wiped rows go to the record ("wiped")
WIPE = os.environ.get("F1SIM_EXAM_WIPE", "")
# (11-16) wiping is confounded: a random 5 % wipe alone cost 85 m / 90 s on the empty track (the memory carries the car's own
# pace). FREEZE keeps the memory as it was (not updated) instead: "near:R" while the opponent is within R m; the control
# "rand:P:L:R" freezes L decisions from a random start (chance P a decision) in races WITHOUT an opponent -- the cost of a
# stale memory alone. The frozen rows go to the record ("frozen")
FREEZE = os.environ.get("F1SIM_EXAM_FREEZE", "")
# (11-19) "1": the box memory (`Actor2.box_memory`, plan_rl --box-memory) cleared before every decision -- the policy drives
# with the box GRU reading only the scan of the moment, nothing remembered of the boxes (does the policy lean on it?)
WIPE_BOX = os.environ.get("F1SIM_EXAM_WIPE_BOX", "") == "1"
# (11-20, the user: "한번 편향이 잡히면 거기서 엎치락뒤치락") "1": drive SAMPLED plans with the policy's own exploration noise, as in
# training (on the empty track the training noise is drawn afresh every decision: --noise-corr-box/-car hold it only near a box
# or a car) -- how far from its line does training ever take the car?
SAMPLE = os.environ.get("F1SIM_EXAM_SAMPLE", "") == "1"
# (11-20) with SAMPLE, as plan_rl's exploration: only the first step's turn and speed get noise (its rl_mask), the turn's noise
# held AR(1) with this rho (plan_rl --noise-corr; 0 = a fresh draw every decision) and its std floored at this many (plan_rl's
# log_std_floor; 0 = the policy's own): how far from its line can exploration take the car?
NOISE_RHO = float(os.environ.get("F1SIM_EXAM_NOISE_RHO", "0") or 0)
STEER_STD_FLOOR = float(os.environ.get("F1SIM_EXAM_STEER_STD_FLOOR", "0") or 0)
# (11-21) with SAMPLE: the first step's SPEED noise held as AR(1) with this rho (0 = fresh, as training) -- how far the approach
# speed to a blind box swings between passes when the speed noise is held 1-2 s (training's fresh noise: 0.20 m/s, needed ~2 m/s)
SPEED_RHO = float(os.environ.get("F1SIM_EXAM_SPEED_RHO", "0") or 0)
# (11-21, measurement for the redesign: can a speed cap alone avoid the blind-corner boxes the policy hits every lap?) "C,D": while a
# box is present within D m ahead along the track, the plan's speeds are capped at C m/s (braking to it at most a_brake a step).
# An oracle: it knows every box from the start (perfect memory, the first pass too)
CAP = [float(x) for x in os.environ.get("F1SIM_EXAM_CAP", "").split(",") if x.strip()]
# (11-27, the race stage: would braking earlier have avoided the closing rear-ends?) F1SIM_EXAM_FOLLOW="G,DV": while the other car
# is ahead along the track within G m, the plan's speed is capped at its speed + DV (a scripted 'brake earlier when closing', the
# policy does not know about it). Analysis only; the rows capped go to the record ("follow")
FOLLOW = [float(x) for x in os.environ.get("F1SIM_EXAM_FOLLOW", "").split(",") if x.strip()]
# (11-21, the user: "미리 알고 미리 라인 다르게" -- a known box is not blind any more) "oracle": every box the car has passed
# once in this session is drawn into the policy's LiDAR input at its true place, as if no wall hid it (min with the real
# scan); the walls, the contacts and the boxes themselves are untouched. Measures whether the avoid-when-visible skill, fed
# what a memory knows, takes a different line before the box shows. Passing = the car's distance to go crosses the box's
VIRT = os.environ.get("F1SIM_EXAM_VIRTUAL_BOXES", "")
# (11-22, plan_rl --line-shifts) "K": a line-level policy drives level K the whole session (0 = its own line) -- run once with
# 0 and once with K on the same sessions; how far apart the two driven lines are is how much a picked level moves the car
LINE_LEVEL = os.environ.get("F1SIM_EXAM_LINE_LEVEL", "")
# (11-21, measurement for "미리 라인 다르게": does trying a different line before a KNOWN box avoid it at speed?) "RHO,STD,D0,D1"
# with SAMPLE: only while a box the car has passed once this session lies D0..D1 m ahead along the track, the first step's
# turn gets noise held as AR(1) (RHO) at least STD wide; everywhere else, and the speed always, the policy's mean
TARGET = [float(x) for x in os.environ.get("F1SIM_EXAM_TARGET_NOISE", "").split(",") if x.strip()]
# (11-16) opponents crash ~0.55 times a minute per box present (they meet boxes on their own line): "1" keeps every box out of
# the racing-line corridor the opponents drive (EnvConfig.procedural_raceline_corridor "on"; the training worlds run "off")
CORRIDOR = os.environ.get("F1SIM_EXAM_CORRIDOR", "") == "1"
# (11-24) a pred_opp checkpoint in race4: the other car's prediction fed from the copy's own plan (ORACLE), or extra forward
# passes with the prediction perturbed, driving unchanged (PROBE); see the docstring
PRED_ORACLE = os.environ.get("F1SIM_EXAM_PRED_ORACLE", "") == "1"
PRED_PROBE = os.environ.get("F1SIM_EXAM_PRED_PROBE", "") == "1"
# (11-25) the head's prediction, 'there' and the oracle recorded, driving unchanged and no extra passes (lidar_repr_test.py)
PRED_SAVE = os.environ.get("F1SIM_EXAM_PRED_SAVE", "") == "1"
# (11-25, the ORACLE gate) a --pred-clear checkpoint in race4: its 10 clearances against the copy's own plan (plan_rl
# --pred-clear-oracle's input, `pred_oracle.copy_oracle`), the prediction inputs the head's own
PRED_CLEAR_ORACLE = os.environ.get("F1SIM_EXAM_PRED_CLEAR_ORACLE", "") == "1"
assert (PRED_ORACLE + PRED_PROBE + PRED_SAVE + PRED_CLEAR_ORACLE) <= 1, \
    "one of F1SIM_EXAM_PRED_ORACLE / _PROBE / _SAVE / _CLEAR_ORACLE"
# (11-25) the box memory probe: every box slot's along-track distance ahead, live, in view now (boxes_in_view)
SAVE_BOXVIS = os.environ.get("F1SIM_EXAM_SAVE_BOXVIS", "") == "1"
ALL_BOXES = os.environ.get("F1SIM_EXAM_ALL_BOXES", "") == "1"   # line3: a bank layout in every session
# (11-27, RQ5 step 0 "참 기울기" / T-maze v4: the nudge test -- what is anticipation worth?) tmaze only. JSON
#   {"b": [0, 1, 2] (which sessions' b get the bias), "d": [D_end, D_start] (window: the car's along-track distance to its session's
#    spot, the walls-only field of the reward / tmaze_measure; none sessions: the middle of L and R), "lat": y [m, left +] (steer onto
#    the policy's own empty-track line `line` (npy (n, 2), 0.1 m bins, tmaze_measure.ref_line; (n, 4) with the wall distance
#    along the normal left / right: the shift kept 0.3 m off the walls, eased in / out at <= 0.6 m per m) shifted by y, pure
#    pursuit on the shifted line, lookahead max(1.5, 0.5 v) m, the steering at most "alat" [m/s^2, default 3] of lateral
#    acceleration away from the policy's own), "cap": C [m/s] (the plan's speeds capped at C, braking at most a_brake a step)}
# In the window the policy's own action is changed (its first-step turn re-aimed / its speeds capped) and the plan re-rolled from it,
# so the car drives -- and the next decision reads -- exactly that plan (as a policy that chose it would). Outside it: untouched.
# Analysis only (a scripted bias the policy does not know about); the rows in the window go to the record ("nudge").
NUDGE = json.loads(os.environ.get("F1SIM_EXAM_NUDGE", "") or "{}")

torch.set_grad_enabled(False)
ck_path, out_npz = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "map"
n_env = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
count = sys.argv[5] if len(sys.argv) > 5 else "max2"
secs = float(sys.argv[6]) if len(sys.argv) > 6 else 90.0
rm_t = float(sys.argv[7]) if len(sys.argv) > 7 else 50.0
assert mode in ("map", "track", "ideal"), mode
dev = torch.device(os.environ.get("F1SIM_EXAM_DEVICE", "cuda"))      # "cpu": a handful of sessions for a quick look
ck = torch.load(ck_path, map_location=dev, weights_only=False)
assert ck.get("format") == "plan_steps2", ck.get("format")
# the checkpoint's own scanner place and tyre-limit margin, set before anything reads them
from f1sim.learn.plan_policy import lidar_mount_of
_mx = lidar_mount_of(ck)
if _mx > 0:
    os.environ["F1SIM_LIDAR_MOUNT_X"] = str(_mx)
else:
    os.environ.pop("F1SIM_LIDAR_MOUNT_X", None)
_mg = (ck.get("args") or {}).get("plan_lat_margin")
if _mg is not None:
    os.environ["F1SIM_PLAN_LAT_MARGIN"] = str(_mg)
else:
    os.environ.pop("F1SIM_PLAN_LAT_MARGIN", None)
from f1sim.learn import state_rl as SR
from f1sim.learn.graph_runtime import prepare_graph_runtime
from f1sim.learn.plan_reward import PlanReward
from f1sim.learn.plan_policy import PlanObs2, load_actor2, plan_v2, plan_world, plan_segments, PT_IDX
from f1sim.learn.plan_rl import WORLD
WORLD_DEFAULT = WORLD                                       # (12-01) this code's configs folder (the IFAC qualifier worlds)
from f1sim import plan_steps as PS
from f1sim import map_controller as M
from f1sim import dynamics as dyn
from f1sim.sim import CONTACT_FRAME_COLUMNS as CC
from f1sim.lidar import HIT_CAR
from f1sim import props as _props

from world_of import world_path, exam_bank, map_name, rules_world, ExamBankMissing
WORLD = world_path(ck)                                     # the world the checkpoint was trained in (11-14)
if os.environ.get("F1SIM_EXAM_WORLD"):
    # (11-23) another map's exam for this checkpoint: the references (qual26r, ...) trained on the old map, examined on the new
    # bag-scan map (`configs/plan_world_korea26scan_qual.json`) so a new run there has its baseline
    WORLD = os.path.abspath(os.environ["F1SIM_EXAM_WORLD"])
#: (12-01) the IFAC 2026 qualifier's worlds (this machine's bank paths: _d1 = the lab servers', plain = this PC's, _ace = ACE's NAS)
IFAC_QUAL = ("plan_world_korea26scan_qual_d1.json", "plan_world_korea26scan_qual.json", "plan_world_korea26scan_qual_ace.json")
if count == "rules_ifac2026" and not os.environ.get("F1SIM_EXAM_WORLD"):
    # (12-01) the qualifier's format on the run's own venue: a single-venue world with its exam bank here is examined as it is
    # (an IFAC 2026 run: IFAC, as before; recipe p3_a's second venue: its own -- `world_of.rules_world`); a world of several
    # venues (p2m2: 10 venues, no IFAC -- its rules exam had stopped at "one map") on IFAC 2026's qualifier world beside the
    # training world (or in this code's configs), the first whose exam bank is on this machine
    _cand = [os.path.join(d_, n_) for d_ in (os.path.dirname(WORLD), os.path.dirname(WORLD_DEFAULT)) for n_ in IFAC_QUAL]
    try:
        _rw = rules_world(WORLD, _cand)
    except ExamBankMissing as e_:
        # (12-01 review) loud: the scorer writes this line's reason into the table's FAILED row (no IFAC in its place)
        print(f"[rules] FAIL {e_}", flush=True)
        sys.exit(3)
    if not _rw:
        print(f"[rules] FAIL {os.path.basename(WORLD)} has several venues and no IFAC 2026 qualifier world with its exam bank is "
              f"here ({_cand}); give F1SIM_EXAM_WORLD", flush=True)
        sys.exit(3)
    if _rw != WORLD:
        print(f"[rules] 학습 세계 {os.path.basename(WORLD)}(대회장 여러 곳) 대신 IFAC 2026 예선 세계 {_rw}", flush=True)
    else:
        print(f"[rules] 규칙 시험을 학습한 대회장에서: {os.path.basename(WORLD)} (시험 은행 {exam_bank(WORLD)})", flush=True)
    WORLD = _rw
BANK = exam_bank(WORLD)
# (11-18, the user: "시험에서는 막 쭈르륵 장애물 깔지 말고, 빈 트랙에서 가는 길에 장애물을 그 근처에서 뽑히게", "맵당 한 대략 3개 씩?",
# "좀 더 균일하고 라인쪽에 밀집되게", then "ㄱㅊ네" to the preview) count "line3" = exam2: the exam2 bank (exam_line_bank.py: 3 boxes a
# layout on the line three good checkpoints drive on the empty track, the layouts together covering the lap evenly), and every box
# race its own layout, in order -- drawn at random, 56 races from 56 layouts would repeat some and miss others
LINE3 = count == "line3"
# (11-30) the official qualifier as it is run (rules_ifac2026.py): the line exam's world and bank, its own stages and boxes
RULES = count == "rules_ifac2026"
if LINE3 or RULES:
    # (11-23) a world names its own line exam ("exam3" = exam2's design on the bag-scan map with real-size boxes; its
    # "exam_bank" is that bank itself, so the exam1 -> exam2 rename below does nothing there)
    EXAM = str(json.load(open(WORLD)).get("exam_name") or "exam2")
    BANK = BANK.replace("prop_banks_exam1", "prop_banks_exam2")
    assert os.path.isdir(BANK), BANK
    if RULES:
        EXAM = EXAM + "+rules_ifac2026"
if (LINE3 or RULES) and json.load(open(WORLD)).get("solo_world"):
    # (11-24) a race world's line exam (exam3) is its solo world's, exactly (the seat empty, the same grid and draws as the
    # qualifier's exam3): the race world names it
    WORLD = os.path.join(os.path.dirname(WORLD), str(json.load(open(WORLD))["solo_world"]))
    assert os.path.isfile(WORLD), WORLD
RACE4 = count == "race4"
# (11-26) the racing T-maze exam: the world's own "tmaze" block, b = session % 3, no removal; plans and memory always saved
TMAZE = count == "tmaze"
if TMAZE:
    TM = json.load(open(WORLD)).get("tmaze")
    assert TM, f"{WORLD}: no tmaze block (F1SIM_EXAM_WORLD=configs/plan_world_korea26scan_tmaze.json)"
    EXAM = str(json.load(open(WORLD)).get("exam_name") or "exam_tmaze")
    SAVE_MEM, SAVE_PLAN = True, True
if RACE4:
    # (11-24) exam4: the race exam on the world's own map; boxes = the world's line exam bank (exam3's), written per race below
    EXAM = str(json.load(open(WORLD)).get("race_exam") or "exam4")
    REF = os.path.expanduser(os.environ.get("F1SIM_EXAM_REF", "~/f1sim_runs/exam4_ref/plan_u500.pt"))
    PER = int(os.environ.get("F1SIM_EXAM4_PER", "8"))
    C_PACES = (0.6, 0.8, 0.95, 1.0)
    if os.environ.get("F1SIM_EXAM4_PACES"):                 # (11-25) another set of 4 paces (not exam4's score)
        C_PACES = tuple(float(x) for x in os.environ["F1SIM_EXAM4_PACES"].split(","))
        assert len(C_PACES) == 4, C_PACES
    assert os.path.isdir(BANK), BANK
a = argparse.Namespace(**json.load(open(WORLD)))
if RACE4:
    # every session a 1v1: the seat filled, its scripted kind (ftg, no race line) only stands in -- the copy drives it
    a.stage, a.opp_present, a.spawn_half_lap = "race", 1.0, 0.0
    a.opp_slot = json.dumps({"kind": "ftg", "kind_mix": [], "reactive": {}, "events": [], "event_rate": 0.0,
                             "speed_scale": [1.0, 1.0], "spawn": "ahead", "present": 1.0})
if getattr(a, "stage", "race") != "race":
    # (11-17) a single-seat world (the qualifier, stage "props"): this record reads every car's opponent seat, so the exam runs
    # the same world as two-seat races with the seat left empty -- the ego meets and sees exactly what it trained in
    a.stage, a.opp_present = "race", 0.0
    if getattr(a, "empty_seat", None):
        # (11-23) the world names the empty seat's kind: one that drives without a race line ("ftg"), so the exam builds none
        a.opp_slot = json.dumps({"kind": str(a.empty_seat), "kind_mix": [], "reactive": {}, "events": [], "event_rate": 0.0})
a.envs, a.seed, a.device = n_env, SEED, dev.type
# (11-30) the car the checkpoint trained with (recipe section "vehicle", e.g. the steering lock s_max 0.333): the exam's Config
# takes it, so the plan's limits, the car's response, the servo and MAP's table read the same value as in training
_VEH = dict((ck.get("args") or {}).get("vehicle") or {})
if _VEH:
    a.vehicle_cfg = _VEH
    EXAM = EXAM + "+veh_" + "_".join(f"{k_}{v_:g}" if isinstance(v_, (int, float)) else str(k_) for k_, v_ in sorted(_VEH.items()))
a.episode_s = secs + 5.0                                   # one episode per car: no respawn inside the session
a.warps, a.track_scales = 0, None                          # the real map only
a.prop_bank, a.prop_count = ("" if TMAZE else BANK), ("fixed" if (LINE3 or RACE4 or TMAZE or RULES) else count)
if OPP_SLOT:
    a.opp_slot = OPP_SLOT                                   # merged over the training world's slot (`state_rl.build_env`)
if mode == "map":
    a.plan_format, a.repeat = "tw", 4
torch.manual_seed(SEED)
_extra = dict({"spawn_speed_max": 0.0} if (REST or RULES) else {}, **({"procedural_raceline_corridor": "on"} if CORRIDOR else {}))
# (11-30) F1SIM_EXAM_CAR: the car's physics from a profile (see the docstring); "" = params.py's default car, as before
CAR = os.environ.get("F1SIM_EXAM_CAR", "")
CAR_DONE = {}
if CAR:
    from f1sim.compbench.engine_exam import apply_physics
    from f1sim.learn import common as _C
    _mk_env = _C.make_env

    def _make_env_car(*a_, **k_):
        cfg_ = k_.get("cfg")
        assert cfg_ is not None, "F1SIM_EXAM_CAR: make_env without a Config"
        CAR_DONE.update(apply_physics(cfg_, {"physics_profile": CAR, "pin_identified": True}))
        return _mk_env(*a_, **k_)
    _C.make_env = _make_env_car
    EXAM = EXAM + f"+car_{CAR}"
env = SR.build_env(a, dev, extra=_extra or None)
if CAR:
    _C.make_env = _mk_env
    _P = env.sim.P
    print(f"[car] {CAR}: " + " · ".join(f"{k_} {float(_P[k_].float().min()):.4g}-{float(_P[k_].float().max()):.4g}"
                                         for k_ in ("mu", "mu_f_scale", "cmd_delay", "motor_delay", "motor_tau", "a_max", "a_brake",
                                                    "servo_tau", "steer_gain", "steer_bias", "m") if k_ in _P), flush=True)
    # the policy's plan decoded with the limits of the car it trained on (params.py's default car and its steering table)
    from f1sim.params import Config as _Cfg
    _cfg_t = _Cfg()
    for _k, _v in _VEH.items():                             # (11-30) the trained car's own settings (e.g. s_max)
        setattr(_cfg_t.vehicle, _k, type(getattr(_cfg_t.vehicle, _k))(_v))
    _lut_t, _nom_t = M.config_lut(_cfg_t, device=dev)
    lim = PS.Limits.from_nominal(_nom_t, _lut_t, M.GRIP_LEVELS.index(1.0), dev)
else:
    lim = PS.Limits.from_nominal(env.tracker.nominal, env.tracker.map.lut, M.GRIP_LEVELS.index(1.0), dev)
if mode == "ideal":
    env.enable_ideal()
elif RACE4:
    env.enable_ideal(learner=False)                         # only the copy drives exactly; MAP / the follower drives ours
if LEAD > 0:
    assert mode == "map", mode
    env.tracker.tw_speed_lead = LEAD
if STEER_CUT is not None:
    assert mode == "map", f"F1SIM_EXAM_STEER_MIN/MAX: mode map only, not {mode}"
    _SC = {"lim": torch.zeros(env.B, 2, device=dev), "lo": torch.full((env.B,), float("inf"), device=dev),
           "hi": torch.full((env.B,), float("-inf"), device=dev)}
    _tcall0 = M.MAPPlanTracker.__call__

    def _tcall_cut(self, *a_, **k_):
        o_ = _tcall0(self, *a_, **k_)
        rows_ = self.map_rows
        cut_, r_, l_ = M.cut_steer(o_[:, 0], rows_, STEER_CUT[0], STEER_CUT[1])
        _SC["lim"] += torch.stack([r_, l_], 1).float()
        _SC["lo"] = torch.where(rows_, torch.minimum(_SC["lo"], o_[:, 0].float()), _SC["lo"])
        _SC["hi"] = torch.where(rows_, torch.maximum(_SC["hi"], o_[:, 0].float()), _SC["hi"])
        o_ = o_.clone(); o_[:, 0] = cut_
        return o_
    M.MAPPlanTracker.__call__ = _tcall_cut
    EXAM = EXAM + f"+steer{STEER_CUT[0]:g}_{STEER_CUT[1]:g}"
    print(f"조향 명령을 [{STEER_CUT[0]:g}, {STEER_CUT[1]:g}] rad로 자름 (VESC 서보 명령 단계, map_controller.cut_steer)", flush=True)
if MAP_LOWV > 0:
    assert mode == "map", f"F1SIM_EXAM_MAP_LOWV: mode map only, not {mode}"
    env.tracker.map.p.low_speed_kin = MAP_LOWV
    print(f"MAP 저속 조향: |v| <= {MAP_LOWV:g} m/s에서 계획 그대로의 조향 atan(kappa L), {1.5 * MAP_LOWV:g} m/s까지 MAP으로 섞음 "
          f"(map_controller.MAPParams.low_speed_kin)", flush=True)
if HALF:
    h = 0.5 * float(env.sim.track.length.min())                 # the real map only: one lap length
    env.ecfg.spawn_gap = (h, h)                                 # read when the reset lays the race out
    print(f"반 바퀴 출발: 트랙 길이 {[round(float(x), 1) for x in env.sim.track.length]} m -> 간격 {h:.1f} m", flush=True)
prepare_graph_runtime(env, log=lambda _t: None)
if RACE4:
    # conditions per race (i % 16): start (0 half a lap apart, 1 we 5 m behind), the copy's pace, boxes on the line or none
    G4 = env.B // env.M
    ci = torch.arange(G4, device=dev) % 16
    c_start, c_pace_i, c_box = ci % 2, (ci // 2) % 4, (ci // 8 == 0)
    c_pace = torch.tensor(C_PACES, device=dev)[c_pace_i]
    h4 = 0.5 * float(env.sim.track.length.min())
    env.spawn_gap_race = torch.where(c_start == 0, torch.full((G4,), h4, device=dev), torch.full((G4,), 5.0, device=dev))
    print(f"[exam4] 경주 {G4}개 = 조건 16가지 x {G4 // 16}: 출발(반 바퀴 {h4:.1f} m / 5 m 뒤) x 상대 페이스 {C_PACES} x 상자(줄 위 3개 / 없음)", flush=True)
if RULES:
    # every car starts standing RULES_BACK m behind the start line, on the lap's line through it, facing along the lap (the
    # qualifier starts at the line; the 120 s exam's spawns all over the lap put some cars nose-on in a corner)
    RULES_BACK = 0.6
    _sim_reset = env.sim.reset

    def _reset_at_line(ids, poses, speed, *a_, **k_):
        m_ = env.learner[ids]
        if bool(m_.any()):
            tid_ = env.sim.tid[ids][m_]
            xy_, yaw_ = env.sim.track.pose_at_s((env.sim.track.length[tid_] - RULES_BACK).float(), tid_)
            poses[m_] = torch.cat([xy_, yaw_[:, None]], 1).to(poses.dtype)       # in place: the caller reads them on
            speed[m_] = 0.0
        return _sim_reset(ids, poses, speed, *a_, **k_)
    env.sim.reset = _reset_at_line
env.reset(seed=SEED)
# (11-30) F1SIM_EXAM_MU=<value>: every car's tyre peak friction (`sim.P["mu"]`, read live by the tyre model) set to this after the
# reset -- the floor / tyre grip alone: the cornering stiffness stays (it scales with mu_ref / mu), MAP's steering table and the
# policy's plan limits stay those of the car (they do not know the floor); re-set after a restart's new draw. 0 / unset = as before
MU = float(os.environ.get("F1SIM_EXAM_MU") or 0.0)
if MU > 0:
    env.sim.P["mu"].fill_(MU)
    EXAM = EXAM + f"+mu{MU:g}"
    print(f"[mu] 타이어 최대 마찰 {MU:g} (모든 차; 조향표·계획 한계는 그대로)", flush=True)
lid = env.learner_ids; Bl = int(lid.numel())
follower = None
FOLLOW_DR = False


def car_measured():
    """(12-01) what the car measures of its own motion, learner rows: the VESC odometry's wheel speed now and the gyro's yaw
    rate averaged over the control step that just ended (`plan_policy.PlanRunner.measured`)"""
    odo_ = env.sim.odom.state
    imu_ = getattr(env.last_result, "imu", None)
    r_ = imu_[lid, :, 2].mean(1) if (imu_ is not None and imu_.shape[1] > 0) else odo_[lid, 4]
    return odo_[lid, 3], r_


if mode == "track":
    # (12-01) the time follower as the app's real-car mode drives it (`plan_policy.PlanRunner`, mode "track"): its defaults
    # (exec_response la6's constants, gains tuned in tools/follow_room.py), the car's own steering table (MAP's for this car),
    # the car's state from what it measures. No observation delay here (the plan is handed on at its decision: k0 = 0)
    from f1sim.plan_follow import PlanFollower, to_car
    follower = PlanFollower(Bl, dev, s_max=float(env.s_max), lut=env.tracker.map.lut, grip=M.GRIP_LEVELS.index(1.0),
                            wheelbase=lim.wheelbase, lr=lim.lr)
    FOLLOW_DR = True
    print(f"[follower] 계획 추종 (plan_follow.PlanFollower): 조향 앞섬 {follower.delay + 0.5 * follower.h:.4f} s, 서보 {follower.servo_tau:g} s, "
          f"속도 앞섬 {follower.speed_lead:g} s, 이득 k_lat {follower.k_lat:g} k_head {follower.k_head:g} k_v {follower.k_v:g} "
          f"k_yaw {follower.k_yaw:g}, 조향표 늦춤 {follower.slow_tau:g} s; 바퀴 속도·자이로로 추측 항법", flush=True)
    if TRACK_MPC:
        # (11-24, the controller room's reference row) the model-predictive follower with its defaults (`plan_policy.PlanRunner`'s
        # F1SIM_TRACK_MPC=1: horizon 20, weights 400/100/2500/0, k_v 2)
        from f1sim.plan_mpc import PlanMPC
        follower = PlanMPC(Bl, dev, env.tracker.nominal, s_max=float(env.s_max), lut=env.tracker.map.lut, grip=M.GRIP_LEVELS.index(1.0))
        FOLLOW_DR = False
    env.ext_mask[lid] = True; env._ext_ids.update(int(i) for i in lid.tolist())
actor = load_actor2(ck, dev)
if STEER_STD_FLOOR > 0:                     # the first step's turn: exploration at least this wide (plan_rl's log_std_floor)
    actor.log_std_floor[0] = float(np.log(STEER_STD_FLOOR))
pr = PlanReward(env, float(ck["args"].get("gamma", 0.995)), dev)


class SlipObs(PlanObs2):
    """`PlanObs2` from the frame turned by `turn` (B_l,) [rad] about the CoG: the accelerometer's x / y in that frame (the scan
    is turned at the scanner, `sim.P["mount_yaw"]`; the gyro's z and the last plan in its own frame do not change)"""
    turn = None

    def state(self) -> torch.Tensor:
        s = super().state()
        if self.turn is None:
            return s
        c, s_ = torch.cos(self.turn), torch.sin(self.turn)
        o = s.clone()
        o[:, 3] = s[:, 3] * c + s[:, 4] * s_
        o[:, 4] = -s[:, 3] * s_ + s[:, 4] * c
        return o


if SLIP == "table":
    _t = np.load(os.environ["F1SIM_EXAM_SLIP_TABLE"])
    TAB_A, TAB_V, TAB_B = (torch.tensor(_t[k], dtype=torch.float32, device=dev) for k in ("ay", "v", "beta"))
    assert TAB_B.shape == (len(TAB_A), len(TAB_V)) and float(TAB_B.abs().max()) < 0.5


def table_slip(ay: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """[rad] slip angle read from the table (rows = lateral acceleration, columns = speed), bilinear, held at the table's edges"""
    def cell(x, g):
        x = x.clamp(g[0], g[-1]); i = torch.bucketize(x, g).clamp(1, len(g) - 1)
        return i, (x - g[i - 1]) / (g[i] - g[i - 1])
    ia, wa = cell(ay, TAB_A); iv, wv = cell(v, TAB_V)
    return ((1 - wa) * (1 - wv) * TAB_B[ia - 1, iv - 1] + wa * (1 - wv) * TAB_B[ia, iv - 1]
            + (1 - wa) * wv * TAB_B[ia - 1, iv] + wa * wv * TAB_B[ia, iv])


def slip_turn(d_next: torch.Tensor) -> torch.Tensor:
    """[rad] (B_l,) the car's true direction of travel relative to its body (atan2(vy, vx)) minus the plan model's (a
    kinematic bicycle about the CoG at the next plan's first steering angle `d_next`); fades to 0 below 1.5 m/s, 0 backward"""
    s = env.sim.state[lid]
    vx, vy = s[:, dyn.IVX], s[:, dyn.IVY]
    if SLIP == "table":                                         # from what the car knows: speed and yaw rate
        b_real = table_slip(vx * s[:, dyn.IR], vx)
    else:
        b_real = torch.atan2(vy, vx.clamp_min(1e-3))
    b_kin = torch.atan(lim.lr / lim.wheelbase * torch.tan(d_next))
    w = (vx - 0.5).clamp(0.0, 1.0)
    return (w * (b_real - b_kin)).clamp(-0.35, 0.35)


obs = (SlipObs if SLIP else PlanObs2)(env, lim, pr.goal)
obs.epi_diag_on = SAVE_MEM                                  # (11-30) epi_mem: keep the read's diagnostics for _mem.npz
# (11-26) a --contact-cond checkpoint: log(c) as its last state input (F1SIM_CONTACT_COND, else the range's geometric mean)
from f1sim.learn.plan_policy import contact_cond_log
obs.cond = contact_cond_log(ck.get("args") or {}, Bl, dev)
if getattr(actor, "pace_levels", 0):                         # (11-21) a pace policy: its state inputs exist before the first read
    obs.pace_on(actor.pace_levels, actor.pace_hold)
if getattr(actor, "intent_k", 0):                            # (11-26) an intent policy (argmax at each redraw; F1SIM_INTENT_FIX=k:
    obs.intent_on(actor.intent_k, actor.intent_hold)         # that intent throughout), its critic's inputs from the first read
# (11-22) a rolling-plan policy (plan_rl --plan-roll) is examined the way it was trained: every decision the committed plan
# keeps its next 0.9 s and the policy's last step is appended; a whole new plan at a start, after a contact, or when something
# out of view (a box: nor passed) when a part was added now blocks the committed path (`plan_rl.roll_blocked`)
ROLL = (bool(ck["args"].get("plan_roll", False)) or bool(ck["args"].get("roll_grow", False))
        or os.environ.get("F1SIM_EXAM_ROLL") == "1")   # =1: any v2 checkpoint, rolled
# (11-22) --roll-grow: the steps a rolling decision kept when this checkpoint was saved (--plan-roll: 9)
ROLL_C = int(ck.get("roll_c", PS.N_STEP - 1)) if ck["args"].get("roll_grow", False) else PS.N_STEP - 1
ROLL_C = int(os.environ.get("F1SIM_EXAM_ROLL_C", ROLL_C))     # (11-23) drive a rolling checkpoint with another commitment
# (11-23) --roll-replan-seen: a whole new plan also when the committed path runs into a wall / box in view or known now
REPLAN_SEEN = bool(ck["args"].get("roll_replan_seen", False)) or os.environ.get("F1SIM_EXAM_REPLAN_SEEN") == "1"
if ROLL:
    from f1sim.learn.plan_rl import roll_blocked, boxes_in_view, box_along
    from f1sim.learn.plan_policy import roll_shift_c
    r_u = torch.zeros(Bl, PS.ACT_DIM, device=dev); r_p = None; r_full = torch.ones(Bl, dtype=torch.bool, device=dev)
    r_w = torch.zeros(Bl, PS.N_STEP, 3, device=dev); r_t = torch.zeros(Bl, PS.N_STEP, dtype=torch.long, device=dev)
    SEENB = None; SCANB = torch.zeros(11, Bl, 3, device=dev); t_dec = 0
    sb_seen = sb_ds = sb_pos = None
    h_mx = float(_mx) if _mx else 0.297; h_rmax = float(env.cfg.lidar.range_max)
    print("[exam] 한 칸씩 이어 붙이는 plan (출발·접촉·안 보이던 게 길을 막을 때만 통째로 새로 그림)", flush=True)
po = env.procedural
if LINE3:
    # the races the reset gave boxes are exam1's (the draw takes the same random numbers whatever the bank holds); each gets bank
    # layout 0, 1, 2, ... in learner order, written into every car of its race
    box_l = lid if ALL_BOXES else lid[(po.p_sid[lid] >= 0).any(1)]
    n_lay = int(po.b_n[0])
    if box_l.numel() > n_lay:
        print(f"[exam2] 상자 경주 {box_l.numel()}개 > 은행 배치 {n_lay}개: 배치를 되풀이해 씀", flush=True)
    k_l = torch.arange(box_l.numel(), device=dev) % n_lay
    t_l = env.sim.tid[box_l]
    sid_l, pose_l = po.b_sid[t_l, k_l], po.b_pose[t_l, k_l]
    mates = env.sim.other_idx[box_l]
    rows_ = torch.cat([box_l[:, None], mates], 1)
    src_ = torch.arange(box_l.numel(), device=dev)[:, None].expand_as(rows_)
    ok_ = rows_ >= 0
    dst_, src_ = rows_[ok_], src_[ok_]
    po.last_live.index_copy_(0, dst_, torch.zeros(box_l.numel(), po.P, dtype=torch.bool, device=dev)[src_])
    po._write(dst_, src_, pose_l[..., :2], pose_l[..., 2], sid_l.clamp_min(0), sid_l >= 0, P=po.C, Q=1)
    _nk = (po.p_sid[box_l] >= 0).sum(1)
    print(f"[exam2] 상자 경주 {box_l.numel()}개에 은행 배치 0..{box_l.numel() - 1}을 차례로: 경주마다 상자 {int(_nk.min())}-{int(_nk.max())}개", flush=True)
if RACE4:
    # the box races get the line bank's layouts in order, the others none; every car of a race the same
    n_lay = int(po.b_n[0])
    rl_ = torch.arange(G4, device=dev) * env.M                      # the learner row of each race
    kb_ = torch.cumsum(c_box.long(), 0) - 1
    k_l = torch.where(c_box, kb_ % n_lay, torch.zeros_like(kb_))
    t_l = env.sim.tid[rl_]
    sid_l, pose_l = po.b_sid[t_l, k_l], po.b_pose[t_l, k_l]
    live_l = (sid_l >= 0) & c_box[:, None]
    rows_ = torch.cat([rl_[:, None], env.sim.other_idx[rl_]], 1)
    src_ = torch.arange(G4, device=dev)[:, None].expand_as(rows_)
    dst_, src_ = rows_.reshape(-1), src_.reshape(-1)
    po.last_live.index_copy_(0, dst_, torch.zeros(G4, po.P, dtype=torch.bool, device=dev)[src_])
    po._write(dst_, src_, pose_l[..., :2], pose_l[..., 2], sid_l.clamp_min(0), live_l, P=po.C, Q=1)
    _nk = (po.p_sid[rl_] >= 0).sum(1)
    print(f"[exam4] 상자 경주 {int(c_box.sum())}개에 은행 배치 0..{int(c_box.sum()) - 1}: 경주마다 상자 {int(_nk[c_box].min())}-{int(_nk[c_box].max())}개, "
          f"상자 없는 경주 {int((~c_box).sum())}개 (상자 {int(_nk[~c_box].max())}개)", flush=True)
if TMAZE:
    # every session's box: race i gets b = i % 3 (0 L, 1 R, 2 none), written into every car of the race; never removed
    G_t = env.B // env.M
    rl_t = torch.arange(G_t, device=dev) * env.M
    assert torch.equal(rl_t, lid), "tmaze: the learner is expected in the first seat of every race"
    tm_b = torch.arange(G_t, device=dev) % 3
    sid_t = po.b_sid[0, tm_b.clamp_max(1)].clone(); pose_t = po.b_pose[0, tm_b.clamp_max(1)].clone()
    live_t = (sid_t >= 0) & (tm_b < 2)[:, None]
    rows_ = torch.cat([rl_t[:, None], env.sim.other_idx[rl_t]], 1) if env.M > 1 else rl_t[:, None]
    src_ = torch.arange(G_t, device=dev)[:, None].expand_as(rows_)
    dst_, src_ = rows_.reshape(-1), src_.reshape(-1)
    po.last_live.index_copy_(0, dst_, torch.zeros(G_t, po.P, dtype=torch.bool, device=dev)[src_])
    po._write(dst_, src_, pose_t[..., :2], pose_t[..., 2], sid_t.clamp_min(0), live_t, P=po.C, Q=1)
    _nk = (po.p_sid[rl_t] >= 0).sum(1)
    print(f"[tmaze] 세션 {G_t}개: L {int((tm_b == 0).sum())} / R {int((tm_b == 1).sum())} / 없음 {int((tm_b == 2).sum())}, 상자 수 "
          f"{[int(_nk[tm_b == k_].max()) for k_ in range(3)]}, L {TM['L']} R {TM['R']}, 치우지 않음", flush=True)
if RULES:
    # Q1 runs on an empty track: every slot of every row dead. Each race's Q2 pair: two of a line-exam layout's three boxes,
    # only the pairs inside the rule's size / gap / passage (`rules_ifac2026.check_layout`), shuffled with the seed, race i
    # the i-th (all different while there are as many pairs as races)
    import rules_ifac2026 as RU
    G_r = env.B // env.M
    rl_r = torch.arange(G_r, device=dev) * env.M
    assert torch.equal(rl_r, lid), "rules_ifac2026: the learner is expected in the first seat of every race"
    rows_r = torch.cat([rl_r[:, None], env.sim.other_idx[rl_r]], 1) if env.M > 1 else rl_r[:, None]
    po.p_sid[:] = -1; po.p_zhi[:] = po.p_zlo - 1.0; po.p_mass[:] = 0.0; po.p_vel[:] = 0.0
    t_r = int(env.sim.tid[lid[0]])
    assert bool((env.sim.tid[lid] == t_r).all()), "rules_ifac2026: one map"
    _fpc = {}

    def _fp(sid_):
        if sid_ not in _fpc:
            sh = po.shapes[sid_]
            _fpc[sid_] = np.asarray(_props.build(sh.style, seed=0, **dict(sh.dims)).envelope.footprint, np.float64)
        return _fpc[sid_]

    def _free(pts_):
        p_ = torch.as_tensor(pts_, dtype=torch.float32, device=dev)
        return (env.sim.track.sample_edt(p_, torch.full((p_.shape[0],), t_r, device=dev)) > 0.0).cpu().numpy()
    _bs, _bp = po.b_sid[t_r].cpu().numpy(), po.b_pose[t_r].cpu().numpy().astype(np.float64)
    cands, n_fail = [], {"size": 0, "gap": 0, "passage": 0}
    for k_ in range(int(po.b_n[t_r])):
        js = [j_ for j_ in range(_bs.shape[1]) if _bs[k_, j_] >= 0]
        for i1 in range(len(js)):
            for i2 in range(i1 + 1, len(js)):
                pair = (js[i1], js[i2])
                polys = [RU.footprint_world(_fp(int(_bs[k_, j_])), _bp[k_, j_]) for j_ in pair]
                ctr = torch.as_tensor(np.stack([P_.mean(0) for P_ in polys]), dtype=torch.float32, device=dev)
                tg_, kn_ = pr.goal.downhill(ctr, torch.full((2,), t_r, device=dev))
                assert bool(kn_.all()), f"rules_ifac2026: no along-track direction at layout {k_} boxes {pair}"
                chk = RU.check_layout(polys, tg_.cpu().numpy().astype(np.float64), _free)
                if chk["ok"]:
                    cands.append((k_, pair, chk))
                else:
                    n_fail["size"] += int(max(chk["sides"]) >= RU.BOX_MAX_SIDE)
                    n_fail["gap"] += int(chk["gap"] < RU.BOX_GAP_MIN)
                    n_fail["passage"] += int(chk["passage"] < RU.PASSAGE_MIN)
    assert cands, "rules_ifac2026: no pair of the bank's boxes meets the rule"
    _perm = np.random.default_rng(SEED).permutation(len(cands))
    pick = [cands[_perm[i % len(cands)]] for i in range(G_r)]
    q2_sid = torch.tensor([[int(_bs[k_, j_]) for j_ in pr_] for k_, pr_, _ in pick], dtype=torch.long, device=dev)      # (G, 2)
    q2_pose = torch.tensor(np.stack([[_bp[k_, j_] for j_ in pr_] for k_, pr_, _ in pick]), dtype=torch.float32, device=dev)
    q2_xy = np.stack([[RU.footprint_world(_fp(int(_bs[k_, j_])), _bp[k_, j_]).mean(0) for j_ in pr_] for k_, pr_, _ in pick])
    _rb = pr.goal.remaining(torch.as_tensor(q2_xy.reshape(-1, 2), dtype=torch.float32, device=dev),
                            torch.full((2 * G_r,), t_r, device=dev)).float().cpu().numpy().astype(np.float64).reshape(G_r, 2)
    assert np.isfinite(_rb).all(), "rules_ifac2026: a box centre off the walls-only field"
    L_r = float(pr.goal.lap[t_r])
    rules_box_s = L_r - _rb                                 # [m] along the lap from the start line
    rules_box_xy = q2_xy
    rules_check = [dict(layout=int(k_), pair=list(pr_), **{q_: v_ for q_, v_ in c_.items()}) for k_, pr_, c_ in pick]
    print(f"[rules] {RU.RULES}: Q2 상자 조합 {len(cands)}개가 규칙 안 (크기 {n_fail['size']} · 간격 {n_fail['gap']} · 통로 "
          f"{n_fail['passage']}개 조합 탈락), 세션 {G_r}개에 {len(set(i_ for i_ in _perm[:G_r]))}가지; 통로 최소 "
          f"{min(c_['passage'] for _, _, c_ in pick):.2f} m, 간격 최소 {min(c_['gap'] for _, _, c_ in pick):.2f} m, 변 최대 "
          f"{max(max(c_['sides']) for _, _, c_ in pick):.2f} m", flush=True)

    def rules_put(races_, c_):
        """put Q2 box c_ of these races down (every car of the race), slot c_"""
        rows_ = rows_r[races_].reshape(-1)
        src_ = races_.repeat_interleave(rows_r.shape[1])
        s_ = q2_sid[src_, c_]
        po.p_sid[rows_, c_] = s_; po.p_poses[rows_, c_] = q2_pose[src_, c_]
        po.p_n[rows_, c_] = po.sh_n[s_]; po.p_d[rows_, c_] = po.sh_d[s_]
        po.p_zlo[rows_, c_] = po.sh_z0[s_]; po.p_zhi[rows_, c_] = po.sh_z1[s_]
        po.p_mass[rows_, c_] = po.sh_mass[s_]; po.p_vel[rows_, c_] = 0.0

    def rules_kill(races_, c_):
        """pick box slot c_ of these races up (a dead slot, as `PropRemoval`)"""
        rows_ = rows_r[races_].reshape(-1)
        po.p_sid[rows_, c_] = -1; po.p_zhi[rows_, c_] = po.p_zlo[rows_, c_] - 1.0
        po.p_mass[rows_, c_] = 0.0; po.p_vel[rows_, c_] = 0.0
    rules_ref = None
if NUDGE:
    assert TMAZE, "F1SIM_EXAM_NUDGE: the tmaze exam only"
    _ctr = lambda v_: np.asarray(v_, float).reshape(-1, 4)[:, :2].mean(0)
    _sp = np.stack([_ctr(TM["L"]), _ctr(TM["R"]), 0.5 * (_ctr(TM["L"]) + _ctr(TM["R"]))])
    nd_spot = torch.as_tensor(_sp, dtype=torch.float32, device=dev)[tm_b]                  # (Bl, 2) each session's spot
    nd_on = torch.as_tensor([int(k_) in [int(q_) for q_ in NUDGE.get("b", [0, 1, 2])] for k_ in tm_b.tolist()], device=dev)
    nd_d0, nd_d1 = (float(x_) for x_ in NUDGE["d"])
    nd_lat, nd_cap = float(NUDGE.get("lat", 0.0) or 0.0), float(NUDGE.get("cap", 0.0) or 0.0)
    ND_ALAT = float(NUDGE.get("alat", 3.0))                 # [m/s^2] the lateral acceleration the bias may add (gentle)
    assert nd_lat != 0.0 or nd_cap > 0.0, NUDGE
    if nd_lat != 0.0:
        _Pa = torch.as_tensor(np.load(NUDGE["line"]), dtype=torch.float32, device=dev)  # (n, 2) the policy's empty-track line
        _Pl = _Pa[:, :2]
        _tl = torch.roll(_Pl, -1, 0) - torch.roll(_Pl, 1, 0); _tl = _tl / _tl.norm(dim=1, keepdim=True)
        _sh = torch.full((_Pl.shape[0],), nd_lat, device=dev)
        if _Pa.shape[1] >= 4:
            # (n, 4): + the wall distance along the normal, left / right [m] -> the shift kept 0.3 m (half the car + 0.15) off
            # the walls (the shifted line never runs into a wall where the line hugs one)
            _sh = torch.minimum(torch.maximum(_sh, -(_Pa[:, 3] - 0.3).clamp_min(0.0)), (_Pa[:, 2] - 0.3).clamp_min(0.0))
            # and it changes by at most 0.6 m per m along the line (where a wall cuts the shift, the shifted line eases in and
            # out instead of jumping): the largest such profile under the bound, a forward and a backward pass, around the lap
            _m = _sh.abs().cpu().numpy().astype(np.float64); _dm = 0.6 * float((_Pl[1] - _Pl[0]).norm())
            for _ in range(2):
                for _i in range(len(_m)):
                    _m[_i] = min(_m[_i], _m[_i - 1] + _dm)
                for _i in range(len(_m) - 1, -1, -1):
                    _m[_i] = min(_m[_i], _m[(_i + 1) % len(_m)] + _dm)
            _sh = torch.sign(_sh) * torch.as_tensor(_m, dtype=torch.float32, device=dev)
        nd_path = _Pl + _sh[:, None] * torch.stack([-_tl[:, 1], _tl[:, 0]], 1)          # the shifted line (left of travel +)
    print(f"[nudge] {NUDGE}: 세션 {int(nd_on.sum())}개에, 자리까지 {nd_d1:g} -> {nd_d0:g} m 동안", flush=True)

    def nudge_plan(u_in, v_hat_in, cmd_d_in):
        """(rows in the window, the re-rolled plan or None, the action driven (pre-tanh))"""
        _tid = env.sim.tid[lid]
        _dc = pr.goal.remaining(env.sim.state[lid, :2].float(), _tid)
        _db = pr.goal.remaining(nd_spot, _tid)
        _ah = torch.remainder(_dc - _db, pr.goal.lap[_tid])                 # along the track to the spot ahead [m]
        win = nd_on & torch.isfinite(_ah) & (_ah >= nd_d0) & (_ah <= nd_d1)
        if not bool(win.any()):
            return win, None, u_in
        a_ = torch.tanh(u_in).clone()
        if nd_lat != 0.0:
            st_ = env.sim.state[lid].float()
            dd = (st_[:, None, :2] - nd_path[None]).norm(dim=-1)                # (Bl, n)
            j_ = dd.argmin(1)
            look = (0.5 * st_[:, dyn.IVX].abs()).clamp_min(1.5)
            jt = (j_ + (look / 0.1).round().long()) % nd_path.shape[0]
            tx, ty = nd_path[jt, 0] - st_[:, 0], nd_path[jt, 1] - st_[:, 1]
            alpha = torch.atan2(ty, tx) - st_[:, dyn.IYAW]
            alpha = torch.remainder(alpha + np.pi, 2 * np.pi) - np.pi
            ld = torch.sqrt(tx * tx + ty * ty).clamp_min(0.3)
            d_want = torch.atan(2.0 * lim.wheelbase * torch.sin(alpha) / ld)
            vs_ = v_hat_in.detach().clamp(-PS.V_REV, PS.V_FWD)
            # a gentle bias, not a swerve: at most ND_ALAT m/s^2 of lateral acceleration away from the policy's own first-step
            # steering (an unbounded pure pursuit onto a line 1 m off turned so hard that the tyre limit in `PS.step_targets`
            # capped the plan's speed to ~4.5 m/s -- a slowdown the bias made, not the policy)
            d_pol = PS.step_targets(a_, vs_, cmd_d_in, lim)[0][:, 0]
            dd_max = torch.atan(lim.wheelbase * ND_ALAT / vs_.abs().clamp_min(1.0) ** 2)
            d_want = d_pol + torch.maximum(torch.minimum(d_want - d_pol, dd_max), -dd_max)
            # the first step's turn range [lo, hi] (servo rate, grip) as `PS.step_targets` spreads it: a = -1 / +1
            a_lo, a_hi = a_.clone(), a_.clone(); a_lo[:, 0] = -1.0; a_hi[:, 0] = 1.0
            d_lo = PS.step_targets(a_lo, vs_, cmd_d_in, lim)[0][:, 0]; d_hi = PS.step_targets(a_hi, vs_, cmd_d_in, lim)[0][:, 0]
            a0 = 2.0 * (torch.minimum(torch.maximum(d_want, d_lo), d_hi) - d_lo) / (d_hi - d_lo).clamp_min(1e-6) - 1.0
            a_[:, 0] = torch.where(win, a0.clamp(-0.999999, 0.999999), a_[:, 0])
        cap_ = None
        if nd_cap > 0.0:
            cap_ = torch.where(win, torch.full_like(v_hat_in, nd_cap), torch.full_like(v_hat_in, float("inf")))
        p_ = PS.roll(a_, v_hat_in.detach().clamp(-PS.V_REV, PS.V_FWD), cmd_d_in, lim, cap_)
        return win, p_, torch.atanh(a_.clamp(-0.999999, 0.999999))
remover = (SR.PropRemoval(env, 1.0, rm_t, rm_t, seed=SEED) if (po is not None and not TMAZE and not RULES) else None)
KNOWN = bool(VIRT) or bool(TARGET)
if KNOWN:
    v_seen = torch.zeros(Bl, po.C, dtype=torch.bool, device=dev)    # passed at least once this session
    v_prev = torch.full((Bl, po.C), float("nan"), device=dev)       # last decision's distance along the track to the box
    v_zone = torch.zeros(Bl, dtype=torch.bool, device=dev)          # TARGET: a known box D0..D1 m ahead
    t_stat = {"zone": 0.0, "n": 0.0}
if VIRT:
    assert VIRT == "oracle" and po is not None, VIRT
    _fp = [torch.as_tensor(np.asarray(_props.build(sh.style, seed=0, **dict(sh.dims)).envelope.footprint), dtype=torch.float32)
           for sh in po.shapes]
    _V = max(int(f.shape[0]) for f in _fp)
    FPV = torch.zeros(len(_fp), _V, 2, device=dev)                 # each shape's footprint, the last vertex repeated to _V
    for _k, _f in enumerate(_fp):
        FPV[_k, :_f.shape[0]] = _f.to(dev); FPV[_k, _f.shape[0]:] = _f[-1].to(dev)
    _ang = env.sim.lidar.angles.float()
    _mx = float(os.environ.get("F1SIM_LIDAR_MOUNT_X") or 0.297)
    _orig_scan = obs._scan
    v_stat = {"drawn": 0.0, "n": 0.0}

    def _virt_scan():
        sc_ = _orig_scan()                                           # (Bl, beams) normalized
        sid_ = po.p_sid[lid]; ok_ = (sid_ >= 0) & v_seen
        if not bool(ok_.any()):
            return sc_
        st_ = env.sim.state[lid].float()
        sx = st_[:, 0] + _mx * torch.cos(st_[:, 2]); sy = st_[:, 1] + _mx * torch.sin(st_[:, 2])
        a_ = st_[:, 2:3] + _ang[None, :]                             # (Bl, N) world beam directions
        dx, dy = torch.cos(a_), torch.sin(a_)
        pose_ = po.p_poses[lid].float()                              # (Bl, C, 3)
        fp_ = FPV[sid_.clamp_min(0)]                                 # (Bl, C, V, 2) box frame
        c_, s_ = torch.cos(pose_[..., 2])[..., None], torch.sin(pose_[..., 2])[..., None]
        wx = pose_[..., 0:1] + c_ * fp_[..., 0] - s_ * fp_[..., 1]; wy = pose_[..., 1:2] + s_ * fp_[..., 0] + c_ * fp_[..., 1]
        ax, ay = wx, wy; bx = torch.roll(wx, -1, -1); by = torch.roll(wy, -1, -1)          # edges A -> B, (Bl, C, V)
        ex, ey = bx - ax, by - ay
        # ray S + t d against every edge: t = cross(A - S, E) / cross(d, E), u = cross(A - S, d) / cross(d, E)
        asx = (ax - sx[:, None, None])[:, None]; asy = (ay - sy[:, None, None])[:, None]        # (Bl, 1, C, V)
        dxx = dx[:, :, None, None]; dyy = dy[:, :, None, None]                                  # (Bl, N, 1, 1)
        den = dxx * ey[:, None] - dyy * ex[:, None]
        t_ = (asx * ey[:, None] - asy * ex[:, None]) / den
        u_ = (asx * dyy - asy * dxx) / den
        hit = (den.abs() > 1e-9) & (t_ > 0) & (u_ >= 0) & (u_ <= 1) & ok_[:, None, :, None]
        rng_ = torch.where(hit, t_, torch.full_like(t_, float("inf"))).amin((2, 3))            # (Bl, N) [m]
        v_ = (rng_ / obs.range).clamp(0.0, 1.0)
        out_ = torch.minimum(sc_, v_)
        v_stat["drawn"] += float((out_ < sc_ - 1e-6).float().sum()); v_stat["n"] += float(sc_.numel())
        return out_
    obs._scan = _virt_scan
restarter = SR.OppRestart(env, OPP_RESTART_S, PS.DT) if env.M > 1 else None
so = None
if RACE4:
    # the other car: a frozen copy of the FIXED reference policy, at the race's pace (plan_rl.SelfOpponents, as in training)
    from f1sim.learn.plan_rl import SelfOpponents
    ref_ck = torch.load(REF, map_location=dev, weights_only=False)
    assert abs(lidar_mount_of(ref_ck) - _mx) < 1e-6, "the reference policy's LiDAR place differs from the examined one's"
    so = SelfOpponents(env, lim, 1.0, seed=SEED, max_pool=1, p_newest=1.0, pace=(0.6, 0.95, 0.0))
    so.add(load_actor2(ref_ck, dev), int(ref_ck.get("update") or 0))
    so.pace[:] = c_pace
    so.on[:] = True
    R_c = {"c_start": c_start.cpu().numpy(), "c_pace": c_pace.cpu().numpy(), "c_box": c_box.cpu().numpy()}
    print(f"[exam4] 상대 차 = {REF}의 얼린 복사본 (update {ref_ck.get('update')})", flush=True)
others = env.sim.other_idx[lid][:, 0]
eid = env.sim.eid[lid]
absent = env.sim.absent if getattr(env.sim, "absent_any", False) else torch.zeros(env.B, dtype=torch.bool, device=dev)
PRED = PRED_ORACLE or PRED_PROBE or PRED_SAVE or PRED_CLEAR_ORACLE
if PRED:
    assert RACE4 and so is not None and getattr(actor, "pred_opp", False), "PRED_ORACLE / PRED_PROBE: race4 and a pred_opp checkpoint"
    assert getattr(actor, "branches", 1) == 1 and not getattr(actor, "pace_levels", 0) and not ROLL and not SLIP
    from f1sim.learn.plan_policy import PRED_N, PRED_SCALE, PC_SCALE, pred_points, pred_headings, prev_plan_poses
    PC_ON = bool(getattr(actor, "pred_clear", False))       # (11-25) --pred-clear: the clearances follow the probe / oracle too
    assert PC_ON or not PRED_CLEAR_ORACLE, "F1SIM_EXAM_PRED_CLEAR_ORACLE: a --pred-clear checkpoint"
    PC_PREV = {}
    from f1sim.learn.plan_reward import SEEN_S
    PRED_RANGE = float(ck["args"].get("pred_range") or 10.0)
    _orow = torch.full((env.B,), -1, dtype=torch.long, device=dev)
    _orow[so.rows] = torch.arange(so.rows.numel(), device=dev)
    O_OF = _orow[others]                                    # each learner's other car among the copy's rows
    assert bool((O_OF >= 0).all())
    PRD = {k: [] for k in ("there", "dist", "head", "head_p", "orc")}
    _kk = torch.arange(1, PRED_N + 1, device=dev, dtype=torch.float32) * PS.SUB      # 0.1 .. 1.0 s on the dense grid

    def opp_oracle(st_me: torch.Tensor) -> torch.Tensor:
        """the copy's own plan of this decision (`so.plan` done) -> where it will be 0.1 .. 1.0 s on, (B_l, PRED_N, 2) [m] in
        our car's frame at the decision (as plan_rl's --pred-opp targets). A copy at pace f drives its plan's path f times
        as fast (`SelfOpponents.PACE_KEYS`): t s on = the plan's pose at f t (linear between the dense poses)"""
        sub = {k_: so.p[k_][O_OF] for k_ in ("x", "y", "psi")}
        xw, yw, _ = plan_world(sub, env.sim.state[so.rows[O_OF]])
        tau = so.pace[O_OF].float()[:, None] * _kk[None, :]
        i0 = tau.floor().long().clamp(0, xw.shape[1] - 2)
        w = (tau - i0.float()).clamp(0.0, 1.0)
        px = xw.gather(1, i0) * (1.0 - w) + xw.gather(1, i0 + 1) * w
        py = yw.gather(1, i0) * (1.0 - w) + yw.gather(1, i0 + 1) * w
        dx, dy = px - st_me[:, 0:1], py - st_me[:, 1:2]
        c_, s_ = torch.cos(st_me[:, dyn.IYAW])[:, None], torch.sin(st_me[:, dyn.IYAW])[:, None]
        return torch.stack([dx * c_ + dy * s_, -dx * s_ + dy * c_], -1)

    def feed_of(pts_m: torch.Tensor, p_vis: torch.Tensor) -> torch.Tensor:
        """what the trunk reads (`Actor2.pred_feed`'s layout): P(visible), then the points / PRED_SCALE x P(visible)"""
        return torch.cat([p_vis[:, None], (pts_m / PRED_SCALE).reshape(pts_m.shape[0], -1) * p_vis[:, None]], 1)

if PRED_PROBE:
    # the perturbations (name, kind, value): the prediction's points shifted [m] (x ahead, y left, our car's frame), the
    # prediction's P(visible) set to 0; references on our own inputs (STATE_DIM2's layout: imu 0-5, last steering 6, last
    # speed 7, the last plan's points 2..10 8-25 (x, y), its speeds 26-35)
    PROBES = [("pred_left", "shift", (0.0, 0.5)), ("pred_right", "shift", (0.0, -0.5)), ("pred_ahead", "shift", (0.5, 0.0)),
              ("pred_behind", "shift", (-0.5, 0.0)), ("pred_gone", "gone", None),
              ("own_speed+0.5", "state", ([7] + list(range(26, 36)), 0.5)), ("own_lastplan_left0.5", "state", (list(range(9, 26, 2)), 0.5))]
    PCOLS = ("mean_disp", "disp_05", "disp_10", "dv_abs", "dy_10", "dx_10", "dv_mean")
    PRD.update(probe=[], base_err=[])

    def plan_from(scans: torch.Tensor, s_in: torch.Tensor, h_in: torch.Tensor, cmd_d: torch.Tensor, pin_of=None, q_of=None):
        """one forward pass of the actor as `plan_v2` runs it (mean plan), touching neither `obs` nor the driving state;
        `pin_of(q)` replaces what the trunk reads of the prediction q. (11-25) a --pred-clear policy: its clearances from the
        prediction as perturbed (`q_of(q)`, the raw prediction) and the last plan as the (perturbed) state has it"""
        f_ = actor.features(scans, s_in)
        h1 = actor.mem_cell(f_, h_in)
        q_ = actor.pred_q(scans, f_, h1)
        pin = actor.pred_feed(q_) if pin_of is None else pin_of(q_)
        pc_ = None
        if PC_ON:
            i0, i1 = 8, 8 + 2 * (PS.N_STEP - 1)                 # STATE_DIM2: the last plan's points 2..10, then its speeds
            prev_ = (prev_plan_poses(s_in[:, i0:i1].reshape(-1, PS.N_STEP - 1, 2), PC_PREV["psi"], s_in[:, i1:i1 + PS.N_STEP]),
                     PC_PREV["ok"])
            pc_ = actor.clear_in(q_ if q_of is None else q_of(q_), prev_)
        m_, _, vh = actor.heads(actor.mem_trunk(f_, h1, pin, pc_))
        return PS.roll(torch.tanh(m_), vh.clamp(-PS.V_REV, PS.V_FWD), cmd_d, lim), q_

    def probe_all(scans, s_in, h_in, cmd_d, p_drv) -> torch.Tensor:
        """(B_l, len(PROBES), len(PCOLS)): how far each perturbation moves the plan from the unperturbed one"""
        pb, qb = plan_from(scans, s_in, h_in, cmd_d)
        PRD["base_err"].append(torch.stack([(pb["pts"] - p_drv["pts"]).abs().amax(), (pb["pv"] - p_drv["pv"]).abs().amax()]).float().cpu())
        out_ = []
        for _nm, kind, val in PROBES:
            if kind == "shift":
                d_ = torch.tensor(val, device=dev) / PRED_SCALE
                q_of = lambda q, d_=d_: torch.cat([(q[:, :2 * PRED_N].view(-1, PRED_N, 2) + d_).reshape(q.shape[0], -1), q[:, -1:]], 1)
                pin_of = lambda q, q_of=q_of: type(actor).pred_feed(q_of(q))
                pk, _ = plan_from(scans, s_in, h_in, cmd_d, pin_of, q_of)
            elif kind == "gone":
                pk, _ = plan_from(scans, s_in, h_in, cmd_d, lambda q: torch.zeros(q.shape[0], 2 * PRED_N + 1, device=dev),
                                  lambda q: torch.cat([q[:, :-1], torch.full_like(q[:, -1:], -30.0)], 1))
            else:
                ix_, dv_ = val
                s2 = s_in.clone(); s2[:, ix_] = s2[:, ix_] + dv_
                pk, _ = plan_from(scans, s2, h_in, cmd_d)
            dp = pk["pts"] - pb["pts"]; dd = dp.norm(dim=-1); dv = pk["pv"] - pb["pv"]
            out_.append(torch.stack([dd.mean(1), dd[:, 4], dd[:, 9], dv.abs().mean(1), dp[:, 9, 1], dp[:, 9, 0], dv.mean(1)], 1))
        return torch.stack(out_, 1)

COLS =("onsets_wall", "onsets_prop", "onsets_car", "hard_wall", "hard_prop", "hard_car")
I_CNT = [CC.index(k) for k in COLS]
i_hk, i_hx, i_hy, i_hs = (CC.index(k) for k in ("held_kind", "held_x", "held_y", "held_severity"))
KN = list(getattr(env, "alt_teacher_kinds", ())) + [str(json.loads(OPP_SLOT).get("kind", "raceline")) if OPP_SLOT else "raceline"]
ii = PT_IDX.to(dev)
T = int(round(secs / PS.DT))
SCR = {"lim": [], "rng": []}                                # (11-30) F1SIM_EXAM_STEER_MIN/MAX
R = {k: [] for k in ("st", "op", "on", "pl", "rs", "cnt", "ocnt", "held", "sid", "pose", "tid", "kind", "scale", "lap", "ors",
                     "rem", "orem")}
if RACE4:
    R["cfault"] = []                                        # car contact onsets this decision that the env's rule puts on us
if RULES:
    R["stage"] = []                                         # (11-30) the referee's stage after each decision
TWO = getattr(actor, "branches", 1) == 2
if NUDGE:
    R["nudge"] = []                                         # (11-27) rows driving the nudged plan this decision
if TWO:
    # a two-plan policy (11-13): which plan was driven, both logits, and the plan NOT driven (world points, as "pl")
    R["br"] = []; R["logit"] = []; R["pl_other"] = []
    obs.prev_branch = torch.zeros(Bl, device=dev)           # the state input exists from the first decision on
act0 = torch.zeros(env.B, env.act_dim, device=dev)
kk = torch.zeros(env.B, PS.N_STEP, device=dev); vv = torch.zeros(env.B, PS.N_STEP, device=dev)
turn = torch.zeros(Bl, device=dev)                          # the frame the newest scan was taken in (SLIP)
if SLIP:
    R["dlt"] = []; R["vy"] = []
else:
    R["vy"] = []                                            # 11-16: the side speed every decision -> slip angle (sliding)
    yaw0 = env.sim.P["mount_yaw"][lid].clone()
    # the scanner does turn with P["mount_yaw"] (a compiled scan path could have kept its angles): a scan taken 0.2 rad round
    # must be the scan before, 0.2 rad of beams along (one control step of a standing car, before the session's first decision)
    if mode == "map":
        env.ext_plan_kv = (kk, vv)                          # a standing plan
    _s0 = obs._scan().clone(); env.sim.P["mount_yaw"][lid] = yaw0 + 0.2; env.step(act0)
    _s1 = obs._scan().clone(); env.sim.P["mount_yaw"][lid] = yaw0
    _n = int(round(0.2 / float(env.sim.lidar.angles[1] - env.sim.lidar.angles[0])))
    _e_turn = float((_s1[:, :-_n] - _s0[:, _n:]).abs().median()); _e_same = float((_s1 - _s0).abs().median())
    print(f"스캐너 돌림 확인: 0.2 rad({_n} 빔) 돌린 스캔과 원래 스캔을 {_n} 빔 민 것의 차 중앙 {_e_turn:.4f}, 안 민 것과의 차 {_e_same:.4f} (거리/최대거리)", flush=True)
    assert _e_turn < 0.25 * max(_e_same, 1e-4), "the scan did not turn with P['mount_yaw']"
    env.step(act0); obs.reset_rows(torch.arange(Bl, device=dev))


def snap():
    """the world as the decision about to be made sees it"""
    R["st"].append(env.sim.state[lid, :4].float().cpu()); R["op"].append(env.sim.state[others, :4].float().cpu())
    R["on"].append((~absent[others]).cpu())
    if po is None:
        R["sid"].append(torch.full((Bl, 1), -1, dtype=torch.int16)); R["pose"].append(torch.zeros(Bl, 1, 3))
    else:
        R["sid"].append(po.p_sid[eid].to(torch.int16).cpu()); R["pose"].append(po.p_poses[eid].float().cpu())
    R["tid"].append(env.sim.tid[lid].to(torch.int16).cpu())
    code = env.slot_kind_code[others] if hasattr(env, "slot_kind_code") else torch.full((Bl,), -1, device=dev, dtype=torch.long)
    R["kind"].append(torch.where(code < 0, torch.full_like(code, len(KN) - 1), code).to(torch.int8).cpu())
    sc = env.teacher.speed_scale[others] if torch.is_tensor(getattr(env.teacher, "speed_scale", None)) else torch.ones(Bl, device=dev)
    R["scale"].append(sc.float().cpu())
    # the walls-only distance to go of both cars (NaN in a wall / off the grid)
    R["rem"].append(pr.goal.remaining(env.sim.state[lid, :2].float(), env.sim.tid[lid]).float().cpu())
    R["orem"].append(pr.goal.remaining(env.sim.state[others, :2].float(), env.sim.tid[others]).float().cpu())


MEM = {"feat": [], "mem": []}
if SAVE_MEM:
    assert getattr(actor, "memory", 0), "이 checkpoint에는 기억이 없습니다"
SCN = {"scan": [], "typ": [], "ego": []}
BXV = {"ds": [], "live": [], "view": []}
if SAVE_BOXVIS:
    assert po is not None, "F1SIM_EXAM_SAVE_BOXVIS: a world with boxes"
    from f1sim.learn.plan_rl import box_along as _box_along, boxes_in_view as _boxes_in_view
    _bv_mx = float(_mx) if _mx else 0.297; _bv_rmax = float(env.cfg.lidar.range_max)
VAL = {"priv": [], "value": []}
if SAVE_VALUE:
    from f1sim.learn.plan_policy import Critic
    from f1sim.learn.plan_rl import track_boxes, PRIV_V2_PROP_SLOTS
    _br = float(ck["args"].get("box_range") or 0.0)
    assert not ck["args"].get("hold_p"), "a hold-trained critic also reads the decisions left on the plan in hand"
    critic = Critic(obs.beams, int(ck["priv_dim"]), state_dim=int(obs.state().shape[1])).to(dev)
    critic.load_state_dict(ck["critic"]); critic.eval()
    _P0 = _w = 0
    if _br > 0:                                             # plan_rl's --box-range: the box block's columns, refilled along the track
        _pv0, _pb0 = obs.priv(), env._prop_block(env.sim.state)[lid].float()
        _w = _pb0.shape[1]
        _hit = [j for j in range(_pv0.shape[1] - _w + 1) if torch.allclose(_pv0[:, j:j + _w].float(), _pb0, atol=1e-5)]
        assert len(_hit) == 1 and float(_pb0.abs().sum()) > 0.0, f"the critic's box block not found unambiguously ({_hit})"
        _P0 = _hit[0]

    def priv_now():
        pv = obs.priv()
        if _br > 0:
            pv[:, _P0:_P0 + _w] = track_boxes(env, pr.goal, lid, PRIV_V2_PROP_SLOTS, _br)
        return pv
t0 = time.time()
for kd in range(T):
    if RULES and rules_ref is not None and bool((rules_ref.stage == RU.DONE).all()):
        print(f"  [rules] 모든 세션이 끝남: {kd * PS.DT:.1f} s", flush=True)
        break
    snap()
    if RULES and rules_ref is None:                         # the referee starts from the first snap
        rules_ref = RU.Referee(Bl, float(pr.goal.lap[t_r]), PS.DT, R["st"][0][:, :2].numpy(), R["rem"][0].numpy(),
                               schedule="rules", box_s=rules_box_s, box_xy=rules_box_xy)
    st = env.sim.state[lid].clone()
    if not SLIP:
        R["vy"].append(st[:, dyn.IVY].float().cpu())
    if SLIP:
        R["dlt"].append(turn.float().cpu()); R["vy"].append(st[:, dyn.IVY].float().cpu())
        st[:, dyn.IYAW] = st[:, dyn.IYAW] + turn            # the plan starts in the frame its scan was taken in
        obs.turn = turn
    if SAVE_MEM:
        MEM["feat"].append(torch.cat([actor.enc(obs.scans), actor.norm(obs.state())], 1).half().cpu())
    if SAVE_SCAN:
        SCN["scan"].append(obs.scans[:, 0].half().cpu()); SCN["typ"].append(env.last_result.scan_type[lid].to(torch.uint8).cpu())
        SCN["ego"].append(st[:, [dyn.IVX, dyn.IVY, dyn.IR]].float().cpu())
    if SAVE_BOXVIS:
        _ds, _lv, _ps = _box_along(env, pr.goal, lid)
        BXV["ds"].append(_ds.half().cpu()); BXV["live"].append(_lv.cpu())
        BXV["view"].append(_boxes_in_view(env, lid, _ps, _lv, _bv_mx, _bv_rmax).cpu())
    if SAVE_VALUE:
        _pv = priv_now()
        VAL["priv"].append(_pv.half().cpu()); VAL["value"].append(critic(obs.scans, obs.state(), _pv).float().cpu())
    if WIPE:
        _w = WIPE.split(":")
        _near = (~absent[others]) & ((env.sim.state[lid, :2] - env.sim.state[others, :2]).norm(dim=1) < float(_w[-1]))
        _wipe = _near if _w[0] == "near" else (~_near) & (torch.rand(Bl, device=dev) < float(_w[1]))
        if getattr(obs, "mem_h", None) is not None:
            obs.mem_h[_wipe] = 0.0
        R.setdefault("wiped", []).append(_wipe.cpu())
    if WIPE_BOX and getattr(actor, "box_memory", 0) and getattr(obs, "mem_h", None) is not None:
        obs.mem_h[:, actor.memory_main:] = 0.0
    if FREEZE:
        _f = FREEZE.split(":")
        _near = (~absent[others]) & ((env.sim.state[lid, :2] - env.sim.state[others, :2]).norm(dim=1) < float(_f[-1]))
        if _f[0] == "near":
            _fz = _near
        else:
            if kd == 0:
                fz_left = torch.zeros(Bl, dtype=torch.long, device=dev)
            _st = absent[others] & (fz_left == 0) & (torch.rand(Bl, device=dev) < float(_f[1]))
            fz_left[_st] = int(_f[2])
            _fz = fz_left > 0
            fz_left = (fz_left - 1).clamp_min(0)
        h_prev = obs.mem_h.clone() if getattr(obs, "mem_h", None) is not None else None
        R.setdefault("frozen", []).append(_fz.cpu())
    cmd_d0 = obs.cmd_d.clone()
    _eps = None
    if SAMPLE:
        if "_eps_n" not in globals() or _eps_n.shape[0] != obs.scans.shape[0]:
            _eps_n = torch.randn(obs.scans.shape[0], PS.ACT_DIM, device=obs.scans.device)
        _rs = env_restarted if "env_restarted" in globals() and env_restarted is not None else None
        _fresh = torch.randn_like(_eps_n)
        _sp = SPEED_RHO * _eps_n[:, PS.N_STEP] + (1.0 - SPEED_RHO ** 2) ** 0.5 * _fresh[:, PS.N_STEP]
        _eps_n[:, 0] = NOISE_RHO * _eps_n[:, 0] + (1.0 - NOISE_RHO ** 2) ** 0.5 * _fresh[:, 0]
        _eps_n[:, 1:] = _fresh[:, 1:]
        _eps_n[:, PS.N_STEP] = _sp
        if _rs is not None:
            _eps_n[_rs] = torch.randn_like(_eps_n[_rs])
        _eps = torch.zeros_like(_eps_n); _eps[:, 0] = _eps_n[:, 0]; _eps[:, PS.N_STEP] = _eps_n[:, PS.N_STEP]
        if TARGET:
            # held turn noise only in the zone, at least TARGET[1] wide (the policy's own std scaled up); no speed noise
            if "_tn" not in globals():
                _tn = torch.randn(obs.scans.shape[0], device=obs.scans.device)
            _tn = TARGET[0] * _tn + (1.0 - TARGET[0] ** 2) ** 0.5 * torch.randn_like(_tn)
            _sd0 = float(torch.maximum(actor.log_std, actor.log_std_floor)[0].exp())
            _eps = torch.zeros_like(_eps_n)
            _eps[:, 0] = torch.where(v_zone, _tn * max(1.0, TARGET[1] / _sd0), torch.zeros_like(_tn))
    _cap = None
    if CAP and po is not None:                                  # F1SIM_EXAM_CAP: a box present within D m ahead -> the cap
        _tid = env.sim.tid[lid]
        _dc = pr.goal.remaining(env.sim.state[lid, :2].float(), _tid)                                   # (Bl,)
        _pb = po.p_poses[lid][..., :2].float()                                                        # (Bl, P, 2)
        _db = pr.goal.remaining(_pb.reshape(-1, 2), _tid[:, None].expand(-1, _pb.shape[1]).reshape(-1)).view(_pb.shape[:2])
        _L = pr.goal.lap[_tid][:, None]
        _ah = torch.remainder(_dc[:, None] - _db, _L)
        _ok = (po.p_sid[lid] >= 0) & torch.isfinite(_ah) & (_ah < CAP[1])
        _cap = torch.where(_ok.any(1), torch.full_like(_dc, CAP[0]), torch.full_like(_dc, float("inf")))
    if FOLLOW and env.M > 1:                                    # (11-27) F1SIM_EXAM_FOLLOW: the other car close ahead -> its speed + DV
        _tid = env.sim.tid[lid]; _oi = env.sim.other_idx[lid, 0]
        _dme = pr.goal.remaining(env.sim.state[lid, :2].float(), _tid)
        _dop = pr.goal.remaining(env.sim.state[_oi, :2].float(), _tid)
        _ahd = torch.remainder(_dme - _dop, pr.goal.lap[_tid])
        _okf = torch.isfinite(_ahd) & (_ahd > 0.0) & (_ahd <= FOLLOW[0])
        if getattr(env.sim, "absent_any", False):
            _okf = _okf & ~env.sim.absent[_oi]
        _vo = env.sim.state[_oi, dyn.IVX].float()
        _cf = torch.where(_okf, (_vo + FOLLOW[1]).clamp_min(0.5), torch.full_like(_vo, float("inf")))
        _cap = _cf if _cap is None else torch.minimum(_cap, _cf)
        R.setdefault("follow", []).append(_okf.cpu())
    if ROLL:                                                    # the known boxes and the scanner now; is the committed path blocked
        _ds, _live, _pos = box_along(env, pr.goal, lid)
        if sb_seen is None:
            sb_seen = torch.zeros_like(_live); sb_ds = torch.full_like(_ds, float("nan")); sb_pos = _pos.clone()
        _moved = ((_pos - sb_pos).abs().sum(-1) > 0.05) | ~_live
        _passed = _live & ~_moved & (sb_ds > 0.0) & (sb_ds <= 3.0) & (_ds <= 0.0) & (_ds > -3.0)
        _view = boxes_in_view(env, lid, _pos, _live, h_mx, h_rmax)
        sb_seen = (sb_seen & ~_moved) | _passed | _view
        sb_ds = torch.where(_live, _ds, torch.full_like(_ds, float("nan"))); sb_pos = _pos
        _sn = env.sim.state[lid, :3].float()
        SCANB[t_dec % 11] = torch.stack([_sn[:, 0] + h_mx * torch.cos(_sn[:, 2]), _sn[:, 1] + h_mx * torch.sin(_sn[:, 2]), _sn[:, 2]], 1)
        if SEENB is None:
            SEENB = torch.zeros(11, *sb_seen.shape, dtype=torch.bool, device=dev)
        SEENB[t_dec % 11] = sb_seen
        _blk = torch.zeros(Bl, dtype=torch.bool, device=dev)
        if r_p is not None and bool((~r_full).any()):
            _ix = r_t[:, :ROLL_C + 1] % 11; _ar = torch.arange(Bl, device=dev)[:, None]     # the committed points only
            _kn = ((sb_seen & ~_moved)[:, None, :].expand(-1, ROLL_C + 1, -1) if REPLAN_SEEN
                   else SEENB[_ix, _ar] & ~_moved[:, None, :])
            _bw, _bb = roll_blocked(env, lid, pr, r_w[:, :ROLL_C + 1], _kn, SCANB[_ix, _ar], _view, h_mx, h_rmax,
                                    any_seen=REPLAN_SEEN)
            _blk = (_bw | _bb) & ~r_full
            r_full = r_full | _blk
        R.setdefault("newp", []).append(r_full.to(torch.int8).cpu()); R.setdefault("blocked", []).append(_blk.to(torch.int8).cpu())
    if PRED:
        # the other car "there" by the rule plan_rl's --pred-opp target uses (not absent, within --pred-range, a beam on a car
        # within SEEN_S)
        _dist = (env.sim.state[others, :2] - st[:, :2]).norm(dim=1)
        _there = (~absent[others]) & (_dist <= PRED_RANGE) & (pr.seen_t <= SEEN_S)
        PRD["there"].append(_there.cpu()); PRD["dist"].append(_dist.float().cpu())
    if PRED_ORACLE:
        so.plan()                                               # the copy's plan first (it does not read ours): the oracle
        _orc = opp_oracle(st)
        PRD["orc"].append(_orc.float().cpu())
        _pin = feed_of(_orc, _there.float())
        actor.pred_feed = lambda q_, _p=_pin: _p.to(q_.dtype)    # the trunk reads the oracle (the head still runs: pred_out)
        if PC_ON:                                               # (11-25) and its clearances are measured to the oracle's path
            _qo = torch.cat([(_orc / PRED_SCALE).reshape(Bl, -1), (_there.float() * 60.0 - 30.0)[:, None]], 1)
            actor.clear_in = (lambda q_, prev_, psi=None, _q=_qo, _h=pred_headings(_orc.float()):
                              type(actor).clear_in(actor, _q, prev_, psi=_h))
    if PRED_CLEAR_ORACLE:
        so.plan()                                               # the copy's plan first (it does not read ours): the oracle
        PRD["orc"].append(opp_oracle(st).float().cpu())
        from f1sim.learn.pred_oracle import copy_oracle
        _pcv, _pcu = copy_oracle(so, O_OF, st[:, :3], _there, absent[others], obs.prev_poses(), actor.pc_dims)
        # the trunk reads these where a copy drives the other car (every race4 race) -- plan_rl's `pc_over`
        actor.clear_in = (lambda q_, prev_, psi=None, _v=_pcv, _u=_pcu:
                          torch.where(_u[:, None], _v, type(actor).clear_in(actor, q_, prev_, psi=psi)))
    if PRED_PROBE:
        _scans0, _s0 = obs.scans.clone(), obs.state().clone()
        if PC_ON:
            PC_PREV.update(psi=obs.rel_psi.clone(), ok=obs.prev_ok.clone())
        _h0 = (obs.mem_h.clone() if getattr(obs, "mem_h", None) is not None
               else torch.zeros(Bl, actor.memory, device=dev))
    u_, mean, _, v_hat, p = (plan_v2(actor, obs, lim, sample=SAMPLE, eps=_eps, cap=_cap) if (_eps is not None or _cap is not None)
                             else plan_v2(actor, obs, lim, sample=SAMPLE))
    if NUDGE:                                                   # (11-27) the nudge test: the window's rows drive the changed plan
        _win, _pn, _un = nudge_plan(u_, v_hat, cmd_d0)
        if _pn is not None:
            p = {k_: (torch.where(_win.view(-1, *([1] * (v_.dim() - 1))), _pn[k_], v_) if (torch.is_tensor(v_) and v_.dim() >= 1
                                                                                          and v_.shape[0] == Bl) else v_)
                 for k_, v_ in p.items()}
            u_ = torch.where(_win[:, None], _un, u_)
        R["nudge"].append(_win.cpu())
    if os.environ.get("F1SIM_EXAM_SAVE_ACT") == "1":            # (11-22) every output the policy gave (pre-tanh), driven or not
        R.setdefault("uall", []).append(u_.float().cpu())
    if PRED:                                                    # the head's own answer this decision (computed in either mode)
        _hp, _hv = pred_points(actor.pred_out.float())
        PRD["head"].append(_hp.cpu()); PRD["head_p"].append(_hv.cpu())
    if PRED_CLEAR_ORACLE:                                       # the clearances the trunk read [m], where the oracle gave them
        PRD.setdefault("pc", []).append((actor.pc_out * PC_SCALE).float().cpu()); PRD.setdefault("pc_use", []).append(_pcu.cpu())
    if ROLL:                                                    # the committed 0.9 s rolled on, the policy's last step appended
        u_x = u_ if r_p is None else torch.where(r_full[:, None], u_, roll_shift_c(r_u, u_, ROLL_C))
        v_s = v_hat.detach().clamp(-PS.V_REV, PS.V_FWD); d_s = cmd_d0
        if r_p is not None:
            v_s = torch.where(r_full, v_s, r_p["v"][:, PS.SUB]); d_s = torch.where(r_full, d_s, r_p["delta"][:, PS.SUB])
        p = PS.roll(torch.tanh(u_x), v_s, d_s, lim)
        r_t = torch.where(r_full[:, None], torch.full_like(r_t, t_dec),
                          torch.cat([r_t[:, 1:ROLL_C + 1], torch.full_like(r_t[:, ROLL_C:], t_dec)], 1))
        r_u, r_p = u_x, p
        if os.environ.get("F1SIM_EXAM_SAVE_ACT") == "1":            # (11-22) what a rolling policy appends: the plan's speeds
            R.setdefault("plv", []).append(p["pv"].float().cpu()); R.setdefault("ulast", []).append(u_[:, [PS.N_STEP - 1, 2 * PS.N_STEP - 1]].float().cpu())
        _xr, _yr, _pr = plan_world(p, env.sim.state[lid]); _ir = PT_IDX.to(dev)
        r_w = torch.stack([_xr[:, _ir], _yr[:, _ir], _pr[:, _ir]], -1)
    if LINE_LEVEL != "" and getattr(obs, "pace_idx", None) is not None:   # F1SIM_EXAM_LINE_LEVEL: the level held fixed
        obs.pace_idx[:] = int(LINE_LEVEL)
    if getattr(obs, "pace_idx", None) is not None:              # (11-21) a pace policy: the level in force each decision
        R.setdefault("pace", []).append(obs.pace_idx.to(torch.int8).cpu())
    if getattr(obs, "intent_z", None) is not None:              # (11-26) an intent policy: the intent each decision drove
        R.setdefault("intent", []).append(obs.intent_z.to(torch.int8).cpu())
    if FREEZE and h_prev is not None:
        obs.mem_h = torch.where(_fz[:, None], h_prev, obs.mem_h)
    if SAVE_MEM:
        MEM["mem"].append(obs.mem_h.half().cpu())
        if getattr(obs, "epi_diag", None) is not None:      # (11-30) epi_mem: the heaviest slot's decision index, its weight, the age
            MEM.setdefault("epi_top", []).append(obs.epi_diag["top_t"].int().cpu())
            MEM.setdefault("epi_w", []).append(obs.epi_diag["top_w"].half().cpu())
            MEM.setdefault("epi_age", []).append(obs.epi_diag["age"].half().cpu())
    x, y, psi = plan_world(p, st)
    if TWO:
        br = actor.branch_out
        p_o = PS.roll(torch.tanh(actor.means_out[torch.arange(Bl, device=dev), 1 - br]),
                      v_hat.detach().clamp(-PS.V_REV, PS.V_FWD), cmd_d0, lim)
        xo, yo, _ = plan_world(p_o, st)
        R["br"].append(br.to(torch.int8).cpu()); R["logit"].append(actor.logits_out.float().cpu())
        R["pl_other"].append(torch.stack([xo[:, ii], yo[:, ii]], -1).cpu())
    pc = pr.plan_cost(x, y, psi, p["v"])
    if os.environ.get("F1SIM_EXAM_SAVE_ACT") == "1":            # (11-22) where the plan driven first meets a wall / anything
        c_, s_ = torch.cos(psi)[..., None], torch.sin(psi)[..., None]; P_ = pr.corners
        pw_ = torch.stack([x[..., None] + P_[:, 0] * c_ - P_[:, 1] * s_, y[..., None] + P_[:, 0] * s_ + P_[:, 1] * c_], -1)
        wh_ = (env.sim.track.sample_edt(pw_, env.sim.tid[lid][:, None, None].expand(pw_.shape[:-1])) <= 0.0).any(-1); wh_[:, 0] = False
        R.setdefault("pwall", []).append(torch.where(wh_.any(1), wh_.float().argmax(1), torch.full_like(wh_[:, 0], -1, dtype=torch.long)).to(torch.int16).cpu())
        R.setdefault("pany", []).append(torch.where(pc["hit"], pc["first"], torch.full_like(pc["first"], -1)).to(torch.int16).cpu())
    pts = torch.stack([x[:, ii], y[:, ii]], -1)
    if SAVE_PLAN:
        _k, _v = plan_segments(p, lim)
        PLN["state"].append(st.float().cpu()); PLN["kap"].append(_k.float().cpu()); PLN["vseg"].append(_v.float().cpu())
        PLN["act"].append(torch.tanh(u_).float().cpu()); PLN["v0"].append(p["v"][:, 0].float().cpu()); PLN["d0"].append(p["delta"][:, 0].float().cpu())
    if mode == "map":
        k_, v_ = plan_segments(p, lim); kk[lid] = k_; vv[lid] = v_; env.ext_plan_kv = (kk, vv)
    elif mode == "track" and FOLLOW_DR:
        # (12-01) the plan in its own frame, its clock from this decision, its origin the follower's dead reckoning now
        follower.observe(*car_measured())
        follower.set_plan(slice(None), p["x"], p["y"], p["psi"], p["v"], p["delta"], k0=0, origin=follower.pose())
    elif mode == "track":
        follower.set_plan(slice(None), x, y, psi, p["v"], p["delta"])
    else:
        env.sim.ideal_vcap[lid] = 1e3
    restarted = torch.zeros(Bl, dtype=torch.bool, device=dev)
    if so is not None:
        if not (PRED_ORACLE or PRED_CLEAR_ORACLE):              # (ORACLE: made before our decision)
            so.plan()
        cf_ = torch.zeros(Bl, device=dev)
    if PRED_PROBE or PRED_SAVE:                                 # driving above is done; these passes touch nothing it reads
        PRD["orc"].append(opp_oracle(st).float().cpu())
    if PRED_PROBE:
        PRD["probe"].append(probe_all(_scans0, _s0, _h0, cmd_d0, p).cpu())
    for j in range(PS.SUB):
        if mode == "ideal":
            env.ideal_cmd[lid, 0] = p["cmd_d"][:, j]; env.ideal_cmd[lid, 1] = p["cmd_v"][:, j]
        if follower is not None and FOLLOW_DR:
            if j > 0:
                follower.observe(*car_measured())
            env.ext_cmd[lid] = to_car(env, lid, follower.command_dr())
        elif follower is not None:
            env.ext_cmd[lid] = to_car(env, lid, follower.command(env.sim.state[lid]))
        if SLIP:
            turn = slip_turn(p["delta"][:, PS.SUB]); env.sim.P["mount_yaw"][lid] = yaw0 + turn
        if so is not None:
            so.command(j)
        _, _, te, trc, _ = env.step(act0)
        restarted |= (te | trc)[lid]
        if so is not None:
            so.stepped(te | trc)
            on_ = env.last_result.contact_onsets
            if on_ is not None and bool(on_[lid, 2].any()):
                cf_ += (on_[lid, 2] & pr.at_fault()).float()
        pr.control_step((env.last_result.scan_type[lid] == HIT_CAR).any(1))
    out = pr.decision(pts, pc["price"], restarted)
    if ROLL:                                                    # off the plan (held / pushed), a restart or a contact: a whole plan
        r_full = restarted | ((env.sim.state[lid, :2].float() - r_w[:, 0, :2]).norm(dim=-1) > 0.01) | (out["contact"] < 0)
        if ROLL_C == 0:                                         # --roll-grow at 0 kept: every decision a whole new plan
            r_full = torch.ones_like(r_full)
        t_dec += 1
    if KNOWN:
        _tid = env.sim.tid[lid]
        _dc = pr.goal.remaining(env.sim.state[lid, :2].float(), _tid)
        _pb = po.p_poses[lid][..., :2].float()
        _db = pr.goal.remaining(_pb.reshape(-1, 2), _tid[:, None].expand(-1, _pb.shape[1]).reshape(-1)).view(_pb.shape[:2])
        _L = pr.goal.lap[_tid][:, None]
        _ah = torch.remainder(_dc[:, None] - _db, _L)               # along the track to the box ahead [m]
        v_seen |= (v_prev < 3.0) & (_ah > _L - 3.0) & (po.p_sid[lid] >= 0)     # it was just ahead, now just behind
        v_prev = _ah
        if TARGET:
            v_zone = (v_seen & (po.p_sid[lid] >= 0) & (_ah >= TARGET[2]) & (_ah <= TARGET[3])).any(1)
            t_stat["zone"] += float(v_zone.float().sum()); t_stat["n"] += float(Bl)
    obs.push_scan(); obs.set_plan(pts, p["pv"]); obs.set_plan2(p)
    if so is not None:
        so.after()
        so.on[:] = True                                     # a restarted race keeps its copy (and pace: not drawn again)
        so.pace[:] = c_pace
        R["cfault"].append(cf_.cpu())
    if bool(restarted.any()):
        rows = torch.nonzero(restarted)[:, 0]
        obs.reset_rows(rows)
        if hasattr(follower, "reset_rows"):
            follower.reset_rows(rows)
        if MU > 0:
            env.sim.P["mu"].fill_(MU)                       # a restart drew the car's physics again
    if remover is not None:
        remover.step()
    ors = torch.zeros(env.B, dtype=torch.bool, device=dev)
    if restarter is not None:
        pre = env.sim.state[:, :2].clone()
        if restarter.step():
            ors = (env.sim.state[:, :2] - pre).norm(dim=1) > 1e-6          # the restarted cars are the ones that moved
    R["ors"].append(ors[others].cpu())
    R["pl"].append(pts.cpu()); R["rs"].append(restarted.cpu()); R["lap"].append(out["lap"].float().cpu())
    if STEER_CUT is not None:                               # this decision's control steps at the limits, the commands' range
        SCR["lim"].append(_SC["lim"][lid].cpu()); SCR["rng"].append(torch.stack([_SC["lo"][lid], _SC["hi"][lid]], 1).cpu())
        _SC["lim"].zero_(); _SC["lo"].fill_(float("inf")); _SC["hi"].fill_(float("-inf"))
    cf = env.sim.contact_frame()
    R["cnt"].append(cf[lid].float()[:, I_CNT].cpu()); R["ocnt"].append(cf[others].float()[:, I_CNT].cpu())
    R["held"].append(cf[lid].float()[:, [i_hk, i_hx, i_hy, i_hs]].cpu())
    if RULES:
        # the referee reads what the next snap records (the same tensors), then the buffer laps' boxes go down / come up
        _xy = env.sim.state[lid, :2].float().cpu()
        _rm = pr.goal.remaining(env.sim.state[lid, :2].float(), env.sim.tid[lid]).float().cpu()
        _pl, _rv = rules_ref.step(_xy.numpy(), _rm.numpy(), R["lap"][-1].numpy(), R["cnt"][-1].numpy(),
                                  R["held"][-1][:, 0].numpy(), R["rs"][-1].numpy())
        for c_ in range(_pl.shape[1]):
            if _pl[:, c_].any():
                rules_put(torch.as_tensor(np.nonzero(_pl[:, c_])[0], device=dev), c_)
            if _rv[:, c_].any():
                rules_kill(torch.as_tensor(np.nonzero(_rv[:, c_])[0], device=dev), c_)
        if bool(restarted.any()):
            # a restarted race got a fresh draw from the env's own bank: back to the referee's boxes (a restart is a
            # human hand anyway, the referee has failed the session's full autonomy)
            for c_ in range(po.C):
                rules_kill(torch.nonzero(restarted)[:, 0], c_)
            for c_ in range(_pl.shape[1]):
                up_ = restarted.cpu().numpy() & rules_ref.placed[:, c_] & ~rules_ref.removed[:, c_]
                if up_.any():
                    rules_put(torch.as_tensor(np.nonzero(up_)[0], device=dev), c_)
        R["stage"].append(torch.from_numpy(rules_ref.stage.copy()))
    if kd in (9, 99) or (kd + 1) % 300 == 0:
        print(f"  {(kd + 1) * PS.DT:5.1f} s / {secs:g} s ({time.time() - t0:.0f} s)", flush=True)
snap()
D = {k: torch.stack(v).numpy() for k, v in R.items()}
trk = env.sim.track
_bank = sorted(f for f in os.listdir(BANK) if f.endswith(".pt")) if not TMAZE else []
_sha = hashlib.sha256(b"".join(open(os.path.join(BANK, f), "rb").read() for f in _bank) if not TMAZE
                      else json.dumps(TM, sort_keys=True).encode()).hexdigest()[:12]
if TMAZE:
    BANK = "tmaze " + json.dumps({k_: TM[k_] for k_ in ("L", "R", "p")})
D.update(edt=trk.edt.float().cpu().numpy(), t_off=trk.t_off.cpu().numpy(), t_H=trk.t_H.cpu().numpy(), t_W=trk.t_W.cpu().numpy(),
         t_res=trk.t_res.cpu().numpy(), t_origin=trk.t_origin.cpu().numpy(),
         car=np.array([float(env.cfg.vehicle.length), float(env.cfg.vehicle.width)]), dt=np.array(PS.DT),
         kinds=np.array(KN), cols=np.array(COLS), name=np.array(f"{os.path.basename(os.path.dirname(ck_path))}/{os.path.basename(ck_path)}"),
         ep_s=np.array(secs + 5.0), level=env.level_seed[lid].cpu().numpy(), lapL=pr.goal.lap.float().cpu().numpy(),
         exam=np.array(EXAM + ("+mpc" if TRACK_MPC else "") + ("+slip_" + SLIP if SLIP else "") + (f"+lead{LEAD:.2f}" if LEAD > 0 else "")
                       + (f"+lowk{MAP_LOWV:g}" if MAP_LOWV > 0 else "")), speed_lead=np.array(float(getattr(env.tracker, "tw_speed_lead", 0.0) or 0.0) if mode == "map" else LEAD), mode=np.array(mode), count=np.array(count), rm_t=np.array(rm_t), seed=np.array(SEED),
         map=np.array(map_name(WORLD)), bank=np.array(f"{BANK} ({', '.join(_bank)}; sha256 {_sha})"), opp_restart_s=np.array(OPP_RESTART_S),
         lidar_mount_x=np.array(_mx), lat_margin=np.array(float(_mg) if _mg is not None else 1.0), opp_slot=np.array(OPP_SLOT), start_rest=np.array(REST), half_lap=np.array(HALF))
if RACE4:
    D.update(R_c, ref=np.array(REF), per=np.array(PER))
if CAR:
    D.update(car_profile=np.array(CAR), car_applied=np.array(json.dumps(CAR_DONE, default=str)))
if MU > 0:
    D["mu_override"] = np.array(MU)
if FOLLOW_DR:                                               # (12-01) the time follower's constants and gains
    D["follower"] = np.array(json.dumps({"kind": "plan_follow", "delay": follower.delay, "servo_tau": follower.servo_tau,
                                         "speed_lead": follower.speed_lead, "k_lat": follower.k_lat, "k_head": follower.k_head,
                                         "k_v": follower.k_v, "k_yaw": follower.k_yaw, "slow_tau": follower.slow_tau,
                                         "state": "dead reckoning: odometry wheel speed + gyro mean"}))
if _VEH:
    D["vehicle_cfg"] = np.array(json.dumps(_VEH))
if STEER_CUT is not None:
    D.update(steer_cut=np.array(STEER_CUT, np.float32), steer_lim=torch.stack(SCR["lim"]).numpy().astype(np.uint8),
             steer_rng=torch.stack(SCR["rng"]).numpy())
if RULES:
    # the referee's inputs the scorer needs to replay it (rules_score.py), its stages, and the boxes it was given
    D["rules_stage"] = D.pop("stage")
    D.update(rules=np.array(RU.RULES), rules_box_s=rules_box_s, rules_box_xy=rules_box_xy,
             rules_layout=np.array([k_ for k_, _, _ in pick]), rules_pair=np.array([list(p_) for _, p_, _ in pick]),
             rules_q2_sid=q2_sid.cpu().numpy(), rules_q2_pose=q2_pose.cpu().numpy(), rules_stage_s=np.array(RU.STAGE_S),
             rules_q3_s=np.array(RU.Q3_S), rules_start_back=np.array(RULES_BACK),
             rules_check=np.array(json.dumps(rules_check)), rules_candidates=np.array(len(cands)),
             rules_placed=rules_ref.placed, rules_removed=rules_ref.removed)
    for sid_ in sorted({int(s_) for s_ in q2_sid.reshape(-1).tolist()}):   # every Q2 shape, placed or not
        sh = po.shapes[sid_]
        D[f"fp_{sid_}"] = np.asarray(_props.build(sh.style, seed=0, **dict(sh.dims)).envelope.footprint, np.float32)
    _S = rules_ref.sessions()
    print(f"[rules] 완전 자율 {sum(s_['auto_ok'] for s_ in _S)}/{Bl}, Q1 통과 {sum(s_['q1_pass'] for s_ in _S)}, Q2 통과 "
          f"{sum(s_['q2_pass'] for s_ in _S)}, Q3 랩 있음 {sum(s_['stages_passed'] == 3 for s_ in _S)}, 미완 "
          f"{sum(s_['unfinished'] for s_ in _S)}", flush=True)
if TMAZE:
    D.update(tm_b=tm_b.cpu().numpy(), tm_L=np.array(TM["L"], np.float32), tm_R=np.array(TM["R"], np.float32), tm_p=np.array(TM["p"]))
if NUDGE:
    D["nudge_cfg"] = np.array(json.dumps(NUDGE, sort_keys=True))
if obs.cond is not None:                                    # (11-26) --contact-cond: each session's c
    D["cond"] = obs.cond.exp().float().cpu().numpy()
for k in sorted({int(s) for s in np.unique(D["sid"]) if s >= 0}):
    sh = po.shapes[k]
    D[f"fp_{k}"] = np.asarray(_props.build(sh.style, seed=0, **dict(sh.dims)).envelope.footprint, np.float32)
if getattr(actor, "intent_k", 0):                           # (11-26) argmax at each redraw, or F1SIM_INTENT_FIX's
    D["intent_fix"] = np.array(os.environ.get("F1SIM_INTENT_FIX", "")); D["intent_hold"] = np.array(actor.intent_hold)
D["pred_mode"] = np.array("oracle" if PRED_ORACLE else ("clear_oracle" if PRED_CLEAR_ORACLE else ("probe" if PRED_PROBE else ("save" if PRED_SAVE else "")))); D["wipe"] = np.array(WIPE); D["wipe_box"] = np.array(WIPE_BOX); D["sample"] = np.array(SAMPLE); D["noise_rho"] = np.array(NOISE_RHO); D["steer_std_floor"] = np.array(STEER_STD_FLOOR); D["freeze"] = np.array(FREEZE); D["corridor"] = np.array(CORRIDOR)
os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
np.savez_compressed(out_npz, **D)
if SAVE_MEM:
    np.savez(out_npz[:-4] + "_mem.npz", feat=torch.stack(MEM["feat"]).numpy(), mem=torch.stack(MEM["mem"]).numpy(),
             **{k_: torch.stack(MEM[k_]).numpy() for k_ in ("epi_top", "epi_w", "epi_age") if MEM.get(k_)})
if SAVE_VALUE:
    np.savez_compressed(out_npz[:-4] + "_priv.npz", priv=torch.stack(VAL["priv"]).numpy(), value=torch.stack(VAL["value"]).numpy(),
                        box_cols=np.array([_P0, _w]), box_range=np.array(_br))
if SAVE_PLAN:
    np.savez_compressed(out_npz[:-4] + "_plan.npz", **{k: torch.stack(v).numpy() for k, v in PLN.items()})
if PRED:
    _pd = {k: torch.stack(v).numpy() for k, v in PRD.items() if v}
    _pd.update(mode=np.array("oracle" if PRED_ORACLE else ("clear_oracle" if PRED_CLEAR_ORACLE else ("probe" if PRED_PROBE else "save"))), pred_range=np.array(PRED_RANGE), seen_s=np.array(SEEN_S),
               pace_of=so.pace[O_OF].float().cpu().numpy(), pred_scale=np.array(PRED_SCALE))
    if PRED_PROBE:
        _pd.update(probe_names=np.array([n_ for n_, _, _ in PROBES]), probe_cols=np.array(PCOLS))
    np.savez_compressed(out_npz[:-4] + "_pred.npz", **_pd)
    if PRED_PROBE:
        _be = _pd["base_err"].max(0)
        print(f"[pred probe] 같은 입력으로 다시 돈 plan과 몬 plan의 차 최대: 점 {_be[0]:.2e} m, 속도 {_be[1]:.2e} m/s", flush=True)
if SAVE_SCAN:
    np.savez_compressed(out_npz[:-4] + "_scan.npz", scan=torch.stack(SCN["scan"]).numpy(), typ=torch.stack(SCN["typ"]).numpy(),
                        ego=torch.stack(SCN["ego"]).numpy(),
                        mount=torch.stack([env.sim.P[k_][lid].float() for k_ in ("mount_x", "mount_y", "mount_yaw")], 1).cpu().numpy(),
                        range_max=np.array(obs.range), angles=env.sim.lidar.angles.float().cpu().numpy())
if SAVE_BOXVIS:
    np.savez_compressed(out_npz[:-4] + "_boxvis.npz", ds=torch.stack(BXV["ds"]).numpy(), live=torch.stack(BXV["live"]).numpy(),
                        view=torch.stack(BXV["view"]).numpy(), mount_x=np.array(_bv_mx), rmax=np.array(_bv_rmax))
c = D["cnt"][-1].sum(0)
print(f"[{EXAM}{' · 진행 방향 틀(' + SLIP + ')' if SLIP else ''} · {mode} · 상자 {count} · 시드 {SEED}] {D['name']}: 세션 {Bl}개 x {secs:.0f} s (상자는 {rm_t:g} s에 치움), 도중 다시 출발 "
      f"{int(D['rs'].sum())}번, 선 상대 차 다시 출발 {restarter.count if restarter is not None else 0}번 | 누적: "
      + " · ".join(f"{k} {int(v)}" for k, v in zip(COLS, c)) + f" | {time.time() - t0:.0f} s | 저장 {out_npz}", flush=True)
if VIRT:
    print(f"[virtual boxes] passed boxes drawn into the policy's scan: {100.0 * v_stat['drawn'] / max(v_stat['n'], 1.0):.2f} % of beams "
          f"shortened; boxes passed at least once at the end: {int(v_seen.sum())}", flush=True)
if TARGET:
    print(f"[target noise] decisions in the zone (a passed box {TARGET[2]:g}-{TARGET[3]:g} m ahead): "
          f"{100.0 * t_stat['zone'] / max(t_stat['n'], 1.0):.1f} %", flush=True)
