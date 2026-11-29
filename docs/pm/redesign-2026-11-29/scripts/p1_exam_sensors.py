"""채점 조건 "실차 방식 + 실차 센서"(real_sensors, 2026-11-30): 이전 개발자의 exam_record.py(mode map = MAP 추종기 + 동역학)를 고치지
않고(runpy) 감싸, 학습 구성 `p1_a7`의 실차 센서를 시험 환경에 넣는다 -- 기준선과 이어지는 `real` 조건은 그대로 두고 한 줄 더.
  - LiDAR·IMU 설정: 레시피의 sensors.lidar(시뮬 LiDAR 자체 잡음 0, 무작위 누락 0.5 %)와 sensors.imu(지상 주행에 맞춘 진동)를
    `state_rl.build_env`에 넘김(`sensor_cfg`).
  - 정책 입력 스캔: `scan_model.ScanModel`을 학습 차의 관측(`PlanObs2`)에 붙임: 거리·입사각 잡음, 채우기('max').
    (11-30 정정) 가린 빔 구간은 넣지 않음: '빔 58개가 항상 무효'는 정지 측정 장소의 장면이었음(대회 주행 bag에서는 그 구간이
    0.6~3.8 %만 무효; docs/pm/realcar-2026-11-29/scan_invalid.py). 레시피 p1_a8은 그 구간이 비어 있음.
환경 변수: P1_SENSORS_RECIPE = 센서를 읽을 레시피 이름(기본 p1_a8). 인자: exam_record.py와 같음(ckpt out.npz map n_env count secs rm_t)."""
import json
import os
import runpy
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
TOOLS = os.environ.get("P1_TOOLS", os.path.join(_REPO, "docs", "research", "plan-output-2026-11-01", "tools"))
SRC = os.environ.get("F1SIM_SRC", os.path.join(_REPO, "f1sim"))
os.environ["F1SIM_SRC"] = SRC
sys.path.insert(0, TOOLS)
sys.path.insert(0, SRC)
import torch  # noqa: E402

import f1sim.learn.plan_policy as PP  # noqa: E402
import f1sim.learn.state_rl as SR  # noqa: E402
from f1sim.scan_model import ScanModel  # noqa: E402

_rname = os.environ.get("P1_SENSORS_RECIPE", "p1_a8")
_rec = json.load(open(os.path.join(SRC, "f1sim", "learn", "configs", "recipes.json")))
while _rname and "sensors" not in _rec[_rname]:
    _rname = _rec[_rname].get("extends")
SENS = _rec[_rname]["sensors"]
SCAN = dict(SENS["scan"], jitter_beams=0, p_drop_sector=0.0, p_add_sector=0.0)   # the measured sectors, fixed
#: P1_SENSORS_PARTS (진단용): 넣을 부분만, 쉼표로 -- scan(정책 입력 스캔 모형), lidar(시뮬 LiDAR 설정), imu(IMU 진동). 기본 셋 다
PARTS = set((os.environ.get("P1_SENSORS_PARTS") or "scan,lidar,imu").split(","))
if "scan_sectors" in PARTS:                  # (진단) 스캔 모형 중 가린 구간만(잡음 없음)
    SCAN["noise"] = {}; SCAN["edge_dropout"] = 0.0; PARTS.add("scan")
if "scan_noise" in PARTS:                    # (진단) 스캔 모형 중 거리·입사각 잡음만(가린 구간 없음)
    SCAN["sectors_deg"] = []; SCAN["edge_dropout"] = 0.0; PARTS.add("scan")

_build = SR.build_env


def build_env(a, device, *args, **kw):
    a.sensor_cfg = {"lidar": dict(SENS.get("lidar") or {}) if "lidar" in PARTS else {},
                    "imu": dict(SENS.get("imu") or {}) if "imu" in PARTS else {}}
    return _build(a, device, *args, **kw)


SR.build_env = build_env
_init = PP.PlanObs2.__init__


def init(self, env, lim, goal=None, rows=None):
    _init(self, env, lim, goal, rows)
    if rows is None and "scan" in PARTS:                   # the learner's observation (a policy-driven opponent keeps its own)
        L = env.sim.cfg.lidar
        self.scan_model = ScanModel(SCAN, int(L.n_beams), float(L.fov), float(L.range_max), int(self.lid.numel()), self.lid.device,
                                    seed=int(os.environ.get("F1SIM_EXAM_SEED", 20261112)))
        self.reset_rows(torch.arange(int(self.lid.numel()), device=self.lid.device))


PP.PlanObs2.__init__ = init
print(f"[P1] 실차 방식 + 실차 센서 (부분 {sorted(PARTS)}; 레시피 {_rname}의 sensors; 가린 구간 {len(SCAN['sectors_deg'])}개 고정, LiDAR "
      f"{SENS.get('lidar')}, IMU 진동 다시 맞춤)", flush=True)
sys.argv = [os.path.join(TOOLS, "exam_record.py")] + sys.argv[1:]
runpy.run_path(os.path.join(TOOLS, "exam_record.py"), run_name="__main__")
