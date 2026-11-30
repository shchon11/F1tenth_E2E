"""차 자료(M3, 설계서 §3.1·§3.2·§3.4): `library/cars/<id>.car.yaml` 읽기·쓰기, 시뮬 설정으로 옮기기(compose), 드라이버 호환 검사.

파일 하나 = 차 한 대. 값은 모두 양(quantity) 사전 {v, u(SI), err | lo/hi | range, src, status, ref, note}.
- src: measured 실측 / estimated 추정 / spec 규격 / assumed 가정.  status: measured / lower_bound / not_identified / not_applied
- `v: null` + `range: [lo, hi]` = 한 값으로 정해지지 않은 가정 범위(예: 추론 시간). 시뮬은 그 범위에서 결정마다 고르게 뽑는다.
- 차고에서 손으로 고친 값은 src: assumed, `edited` 날짜와 원래 값·출처를 note에 남긴다(앱은 값만 보낸다. 출처는 서버가 정한다).

시뮬에 들어가는 길(코어 수정 없음)
- `config`가 있는 줄: 세션을 만들 때 `params.Config`의 그 필드를 차 값으로 바꾼다(엔진이 `viewer_config`를 감싸 얹음, M1의
  프로필 경로와 같음). 만든 뒤 시뮬레이터가 실제로 가진 값(`sim.P` 또는 `sim.cfg`)을 다시 읽어 같은지 확인한다.
- `runtime` 줄(컴퓨터: 추론 시간·스캔 수신): 서버의 드라이버 감싸기 층이 정책 출력을 그만큼 늦게 추종기에 넘긴다(`obs_delay.py`).
- `readonly` 줄: 코어를 고치지 않고는 시뮬에 넣을 수 없는 값. 이유를 한 줄로 둔다(보고서의 "코어에 제안할 변경").
"""
from __future__ import annotations

import copy
import datetime as _dt
import glob
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import yaml

from .library import LIBRARY, REPO, SOURCES, LibraryError, check_quantity, dump

SCHEMA = "tenth.car/1"
CARS_ROOT: Optional[str] = None            # 시험이 바꿈(임시 폴더)
DEFAULT_ID = "traxxas-slash-4x4"
DELAY_REPORT = "docs/pm/delay-budget-2026-11-29/REPORT.md"
SYSID_REPORT = "docs/pm/sysid-2026-11-28/REPORT.md"
PROFILE = "default_comp_car_pre_place"
# (M7-C, 11-30) 실차 측정(PM 확정 값)의 출처
REALCAR_REPORT = "docs/pm/realcar-2026-11-29/REPORT.md"
SERVO_VIDEO = "docs/pm/realcar-2026-11-29/SERVO_VIDEO.md"
BAG_SCAN = "docs/pm/redesign-2026-11-29/scripts/sensors_a7/out/bag_scan_stats.json"
IMU_FIT = "docs/pm/redesign-2026-11-29/scripts/sensors_a7/imu_fit2.json"
RACE_SPEED_FIT = "docs/pm/redesign-2026-11-29/scripts/speed_race/out/race_speed_fit.json"
#: 지상 주행 IMU 진동(`IMU_FIT`의 imu_overrides): 시뮬 설정 imu.<키>. 축마다 배수는 바닥·기울기 모두에 곱함(params.ImuParams)
IMU_VIB = {"vib_accel_floor": 0.0, "vib_accel": 0.2919, "vib_ax_x": 1.0, "vib_ax_y": 1.981, "vib_ax_z": 6.906,
           "vib_gyro_floor": 0.2151, "vib_gyro": 0.1391, "vib_gy_x": 1.0, "vib_gy_y": 1.684, "vib_gy_z": 0.676}

BRANCHES = [("chassis", "섀시"), ("tires", "타이어"), ("drive", "구동"), ("steering", "조향"), ("sensors", "센서"),
            ("compute", "컴퓨터"), ("appearance", "외관")]

# 컴퓨터 빠른 선택: 추론 시간은 실측이 없다(지연 예산 보고서). AGX Orin은 보고서의 가정 범위 3~17 ms(설계 목표 17 ms 이하),
# 다른 둘은 그 범위를 INT8 규격 연산량 비(AGX Orin 64GB 275 TOPS / Orin NX 16GB 100 / Orin Nano 8GB 40)로 늘린 가정.
COMPUTE_PRESETS = [
    {"name": "Jetson AGX Orin", "range": [0.003, 0.017],
     "ref": f"{DELAY_REPORT}: Jetson 추론 시간 실측 없음, 스캔당 17 ms 이하는 설계 목표. 3~17 ms를 가정 범위로"},
    {"name": "Jetson Orin NX", "range": [0.008, 0.047],
     "ref": "AGX Orin 가정 범위 × 275/100 TOPS(규격 연산량 비). 실측 없음"},
    {"name": "Jetson Orin Nano", "range": [0.021, 0.117],
     "ref": "AGX Orin 가정 범위 × 275/40 TOPS(규격 연산량 비). 실측 없음"},
]

# ------------------------------------------------------------------ 줄 표
# key: 파일 안 경로(섹션.이름).  cfg: 시뮬 설정 필드(여럿이면 같은 값).  scale: 화면 값 = SI × scale.  dec: 소수 자리.
# step: 화면 단위의 한 칸.  lo/hi: 화면 단위의 범위(넘으면 자름).  ro: 읽기 전용 이유(코어 수정이 필요).  kind: num | text | window | range
F = []


def _f(key, branch, label, unit="", scale=1.0, dec=3, step=None, lo=None, hi=None, cfg=None, ro=None, kind="num",
       runtime=None):
    F.append({"key": key, "branch": branch, "label": label, "unit": unit, "scale": scale, "dec": dec, "step": step,
              "lo": lo, "hi": hi, "cfg": list(cfg or []), "ro": ro, "kind": kind, "runtime": runtime})


_f("chassis.mass", "chassis", "질량", "kg", 1, 2, 0.05, 1.0, 10.0, ["vehicle.m"])
_f("chassis.yaw_inertia", "chassis", "요 관성", "kg·m²", 1, 4, 0.002, 0.005, 0.5, ["vehicle.Iz"])
_f("chassis.cog_to_front", "chassis", "무게중심 → 앞 차축", "m", 1, 3, 0.005, 0.05, 0.4, ["vehicle.lf"])
_f("chassis.cog_to_rear", "chassis", "무게중심 → 뒤 차축", "m", 1, 3, 0.005, 0.05, 0.4, ["vehicle.lr"])
_f("chassis.track_width", "chassis", "윤거", "m", 1, 3, ro="시뮬은 한 줄 바퀴(single track) 모델이라 윤거가 없음")
_f("chassis.cog_height", "chassis", "무게중심 높이", "m", 1, 3, 0.005, 0.0, 0.2, ["vehicle.h"])
_f("chassis.width", "chassis", "폭", "m", 1, 2, 0.01, 0.15, 0.6, ["vehicle.width"])
_f("chassis.length", "chassis", "길이", "m", 1, 2, 0.01, 0.3, 1.0, ["vehicle.length"])

_f("tires.grip", "tires", "최대 마찰", "", 1, 2, 0.05, 0.3, 2.0, ["vehicle.mu", "vehicle.mu_ref"])
_f("tires.front_grip_ratio", "tires", "앞 / 뒤 마찰", "", 1, 2, 0.01, 0.5, 1.5, ["vehicle.mu_f_scale"])
_f("tires.front_stiffness", "tires", "앞 강성 B", "", 1, 2, 0.1, 0.5, 10.0, ["vehicle.B_f"])
_f("tires.rear_stiffness", "tires", "뒤 강성 B", "", 1, 2, 0.1, 0.5, 12.0, ["vehicle.B_r"])
_f("tires.front_shape", "tires", "앞 모양 C", "", 1, 2, 0.05, 1.0, 2.5, ["vehicle.C_f"])
_f("tires.rear_shape", "tires", "뒤 모양 C", "", 1, 2, 0.05, 1.0, 2.5, ["vehicle.C_r"])
_f("tires.wheel_radius", "tires", "바퀴 반지름", "mm", 1000, 1, 0.5, 30, 90, ["vehicle.r_w"])

_f("drive.accel_max", "drive", "가속 한계", "m/s²", 1, 2, 0.1, 0.5, 15.0, ["vehicle.a_max"])
_f("drive.brake_max", "drive", "제동 한계", "m/s²", 1, 2, 0.1, 0.5, 15.0, ["vehicle.a_brake"])
_f("drive.power_speed", "drive", "출력 제한 시작 속도", "m/s", 1, 1, 0.5, 1.0, 15.0, ["vehicle.v_switch"])
_f("drive.top_speed", "drive", "최고 속도", "m/s", 1, 1, 0.5, 2.0, 20.0, ["vehicle.v_max"])
# 속도 응답(M7-C): 모형이 둘. "ramp_2lag"(실측: 대회 bag 08-26~27 맞춤, PM 확정 11-30) = 지연(명령 -> 바퀴 속도 전체) -> VESC 설정값
# 기울기 제한 -> 1차 지연 두 단(각 τ). "p_loop"(옛 차 파일) = 지연(명령 지연 위에 더하는 몫) -> 1차 지연 한 단. 시뮬로 옮기는 법은
# `speed_response`
_f("drive.speed_model", "drive", "속도 응답 모델", kind="text", ro="모형 구조는 실측이 정함(값만 고침)")
_f("drive.speed_tau", "drive", "속도 루프 응답", "s", 1, 3, 0.005, 0.01, 1.0, ["actuator.motor_tau"])
_f("drive.speed_delay", "drive", "속도 지연", "s", 1, 3, 0.005, 0.0, 0.5, ["actuator.motor_delay"])
_f("drive.speed_ramp_up", "drive", "가속 기울기", "m/s²", 1, 2, 0.1, 0.0, 15.0)
_f("drive.speed_ramp_down", "drive", "감속 기울기", "m/s²", 1, 2, 0.1, 0.0, 15.0)
_f("drive.erpm_gain", "drive", "ERPM 게인", "ERPM/(m/s)", 1, 0,
   ro="시뮬은 속도(m/s)로 명령하므로 모터 회전수 변환이 없음")
_f("drive.esc", "drive", "모터 제어기", kind="text", ro="기록용(시뮬은 속도 응답 줄로 흉내 냄)")
_f("drive.battery", "drive", "배터리", kind="text", ro="기록용(시뮬은 전압을 모름: 가속·제동 한계에 들어 있음)")

_f("steering.servo_window", "steering", "서보 범위", "rad", 1, 3, kind="window",
   ro="시뮬의 조향 한계는 좌우 대칭 하나(s_max)뿐이라 치우친 창을 넣을 수 없음")
_f("steering.max_angle", "steering", "조향 한계", "rad", 1, 3, 0.005, 0.1, 0.7, ["vehicle.s_max"])
_f("steering.cmd_delay", "steering", "명령 지연", "s", 1, 3, 0.001, 0.0, 0.2, ["actuator.cmd_delay"])
_f("steering.servo_tau", "steering", "서보 응답", "s", 1, 3, 0.001, 0.0, 0.3, ["actuator.servo_tau"])
_f("steering.rate_limit", "steering", "조향 속도 한계", "rad/s", 1, 1, 0.1, 0.5, 20.0, ["vehicle.sv_max"])
_f("steering.trim", "steering", "트림", "rad", 1, 3, 0.001, -0.1, 0.1, ["actuator.steer_bias"])
_f("steering.gain", "steering", "조향 게인", "", 1, 3, 0.005, 0.5, 1.5, ["actuator.steer_gain"])
_f("steering.servo_center", "steering", "서보 중립값", "", 1, 3,
   ro="시뮬은 바퀴 각(rad)으로 명령함: 직진 치우침은 트림·조향 이득(주행 식별 값)이 맡음")
_f("steering.pwm_wait", "steering", "PWM 대기", "ms", 1000, 0, kind="range",
   ro="평균(약 10 ms)이 명령 지연 0.033 s 안에 들어 있음. 따로 흔들림으로 넣으면 두 번 셈")

_f("lidar.model", "sensors", "LiDAR", kind="preset")
# (M6-S 2단계) 3D LiDAR: 종류·세로 시야·채널(또는 레이저)·주사 방식·점/초·최소 거리 안쪽(사각/붙임). 모두 기종이 정함
_f("lidar.kind", "sensors", "종류", kind="text", cfg=["lidar.kind"], ro="LiDAR 기종이 정함")
_f("lidar.fov", "sensors", "시야", "°", 180 / math.pi, 0, 5.0, 90.0, 360.0, ["lidar.fov"])
_f("lidar.fov_v_min", "sensors", "세로 시야 아래", "°", 180 / math.pi, 1, cfg=["lidar.fov_v_min"], ro="LiDAR 기종이 정함")
_f("lidar.fov_v_max", "sensors", "세로 시야 위", "°", 180 / math.pi, 1, cfg=["lidar.fov_v_max"], ro="LiDAR 기종이 정함")
_f("lidar.pattern", "sensors", "스캔 방식", kind="text", cfg=["lidar.pattern"], ro="LiDAR 기종이 정함")
_f("lidar.channels", "sensors", "채널", "", 1, 0, cfg=["lidar.channels"], ro="LiDAR 기종이 정함")
_f("lidar.scan_lines", "sensors", "세로 스캔 / 프레임", "", 1, 1, cfg=["lidar.scan_lines"], ro="LiDAR 기종이 정함")
_f("lidar.points_per_s", "sensors", "점 / 초", "", 1, 0, ro="LiDAR 기종이 정함(빔 x 주기)")
_f("lidar.beams", "sensors", "빔", "", 1, 0, cfg=["lidar.n_beams"], ro="LiDAR 기종이 정함")
_f("lidar.rate", "sensors", "주기", "Hz", 1, 1, cfg=["lidar.rate"], ro="LiDAR 기종이 정함")
_f("lidar.range_max", "sensors", "거리", "m", 1, 1, 0.5, 2.0, 30.0, ["lidar.range_max"])
_f("lidar.range_min", "sensors", "최소 거리", "m", 1, 2, 0.01, 0.0, 1.0, ["lidar.range_min"])
_f("lidar.min_mode", "sensors", "최소 거리 이내 처리", kind="text", cfg=["lidar.min_mode"], ro="LiDAR 기종이 정함")
_f("lidar.mount_x", "sensors", "장착 위치", "m", 1, 3, 0.005, -0.3, 0.35, ["lidar.mount_x"])
_f("lidar.mount_z", "sensors", "장착 높이", "m", 1, 3, 0.005, 0.03, 0.4, ["lidar.mount_z"])
_f("lidar.mount_pitch", "sensors", "장착 기울기", "°", 180 / math.pi, 1, 0.5, -15.0, 15.0, ["lidar.mount_pitch"])
_f("lidar.mount_yaw", "sensors", "장착 방향", "°", 180 / math.pi, 1, 0.5, -15.0, 15.0, ["lidar.mount_yaw"])
_f("lidar.noise", "sensors", "거리 잡음", "mm", 1000, 1, 0.5, 0.0, 50.0, ["lidar.noise_std"])
_f("lidar.noise_rel", "sensors", "거리 비례 잡음", "mm/m", 1000, 2, 0.1, 0.0, 50.0, ["lidar.noise_std_rel"])
_f("lidar.noise_quad", "sensors", "거리² 잡음", "mm/m²", 1000, 2, 0.1, 0.0, 50.0, ["lidar.noise_std_quad"])
# (M7-C) 실측 잡음 표: 학습 환경과 같은 정책 입력 스캔 모형(f1sim/scan_model.py)이 세션에서 넣음(server/car_runtime.py)
_f("lidar.noise_range", "sensors", "거리별 잡음", "mm", kind="text", ro="실측 표(스캔 모형이 드라이버 입력에 넣음)")
_f("lidar.noise_incidence", "sensors", "입사각 잡음 배수", kind="text", ro="실측 표(스캔 모형이 드라이버 입력에 넣음)")
_f("lidar.occlusion", "sensors", "차체 가림", kind="text", ro="LiDAR 기종이 정함")
_f("lidar.dropout", "sensors", "누락", "%", 100, 3, 0.005, 0.0, 10.0, ["lidar.dropout_prob"])
_f("imu.model", "sensors", "IMU", kind="preset")
_f("imu.mount", "sensors", "IMU 위치", kind="text", cfg=["imu.imu_x", "imu.imu_y", "imu.imu_z"], ro="IMU 기종이 정함")
_f("imu.rate", "sensors", "IMU 주기", "Hz", 1, 0, 10.0, 10.0, 400.0, ["imu.imu_rate"])
_f("imu.gyro_noise", "sensors", "자이로 잡음", "°/s", 180 / math.pi, 3, 0.01, 0.0, 5.0, ["imu.gyro_noise"])
_f("imu.accel_noise", "sensors", "가속도 잡음", "m/s²", 1, 3, 0.005, 0.0, 2.0, ["imu.accel_noise"])
_f("imu.bandwidth", "sensors", "IMU 대역폭", "Hz", 1, 0, 5.0, 5.0, 500.0, ["imu.bandwidth"])
_f("imu.vibration", "sensors", "주행 진동", kind="text", ro="진동 값 10개는 파일·시뮬에만(imu.vib_*)")
_f("odom.speed_noise", "sensors", "바퀴 속도 잡음", "m/s", 1, 3, 0.005, 0.0, 0.5, ["odom.speed_noise_std"])

_f("compute.model", "compute", "기종", kind="preset")
_f("compute.inference", "compute", "추론 시간", "ms", 1000, 0, 1.0, 0.0, 300.0, kind="range", runtime="inference")
_f("compute.scan_rx", "compute", "스캔 수신", "ms", 1000, 1, 0.5, 0.0, 100.0, kind="range", runtime="scan_rx")
_f("compute.control_rate", "compute", "제어 주기", "Hz", 1, 0, ro="드라이버가 40 Hz 결정 박자로 학습됨(바꾸면 계획 시각이 어긋남)")

_f("appearance.body", "appearance", "바디", kind="text", ro="모델에 바디 껍데기가 없음(열린 섀시만)")

FIELDS = {f["key"]: f for f in F}

# 화면에 없고 파일·시뮬에만 있는 모델 구조 값(프로필에서 옮김): 시뮬 설정 필드 -> 파일 경로
STRUCT = {"vehicle.E_f": "model.front_curve", "vehicle.E_r": "model.rear_curve",
          "vehicle.contact_z_end": "model.contact_z_end", "vehicle.contact_z_side": "model.contact_z_side",
          "imu.accel_range": "imu.accel_range", "imu.quant_gyro": "imu.quant_gyro", "imu.quant_accel": "imu.quant_accel"}
# (M7-C) 지상 주행 진동: 파일에 없으면(옛 차 파일) 시뮬 기본값 그대로
STRUCT.update({f"imu.{k}": f"imu.{k}" for k in IMU_VIB})

# (M6-S) 센서 부품 목록: library/parts/<lidars|imus>.parts.yaml (docs/pm/sim-m6-2026-11-29/tools/build_parts.py가 PM 센서 목록과
# 규격서 PDF 대조 결과에서 만듦). 부품 = 이름 + values(차 문서 lidar.<키> / imu.<키>의 양 사전, 출처·상태째로)
# (M6-S 2단계) 3D LiDAR는 lidars3d.parts.yaml(같은 생성기): 기종 고르기 줄은 2D 뒤에 이어 붙여 보여 줌
PART_FILES = {"lidar.model": ("lidars.parts.yaml", "lidars3d.parts.yaml"), "imu.model": ("imus.parts.yaml",)}
_PARTS_CACHE: Dict[str, tuple] = {}


def _part_file(fn: str) -> List[dict]:
    try:
        m = os.stat(fn).st_mtime
    except OSError:
        return []
    c = _PARTS_CACHE.get(fn)
    if c is None or c[0] != m:
        with open(fn, encoding="utf-8") as f:
            d = yaml.safe_load(f) or {}
        _PARTS_CACHE[fn] = c = (m, list(d.get("parts") or []))
    return c[1]


def parts(key: str) -> List[dict]:
    files = PART_FILES[key]
    out: List[dict] = []
    for fn in ((files,) if isinstance(files, str) else files):
        out += _part_file(os.path.join(LIBRARY, "parts", fn))
    return out


# 2D 부품(lidars.parts.yaml)에 없는 3D 줄: 2D 값으로 채움(3D 기종에서 2D로 돌아올 때 3D 값이 남지 않게)
def _lidar2d_fill(values: dict) -> dict:
    v = dict(values)
    beams = float((values.get("beams") or {}).get("v") or 0.0)
    rate = float((values.get("rate") or {}).get("v") or 0.0)
    ref = "2D LiDAR: 한 줄(고도 0)"
    fill = {"kind": {"v": "2d", "src": "spec", "ref": ref},
            "fov_v_min": {"v": 0.0, "u": "rad", "src": "spec", "ref": ref},
            "fov_v_max": {"v": 0.0, "u": "rad", "src": "spec", "ref": ref},
            "pattern": {"v": "rotating", "src": "spec", "ref": ref},
            "channels": {"v": 1.0, "u": "-", "src": "spec", "ref": ref},
            "scan_lines": {"v": 0.0, "u": "-", "src": "spec", "ref": "회전형: 쓰지 않음"},
            "points_per_s": {"v": round(beams * rate, 3), "u": "1/s", "src": "spec", "ref": "계산: 빔 x 주기"},
            "min_mode": {"v": "clamp", "src": "assumed", "ref": "2D: 최소 거리 안쪽은 그 값으로 붙임(지금 시뮬)",
                         "status": "not_identified"}}
    for k, q in fill.items():
        v.setdefault(k, q)
    return v


def lidar_part_values(part: dict) -> dict:
    vals = dict(part.get("values") or {})
    return vals if (vals.get("kind") or {}).get("v") == "3d" else _lidar2d_fill(vals)


def lidar_noise_tables(vals: dict, name: str) -> dict:
    """(M7-C) 기종을 고르면 실측 잡음 표(거리별·입사각)도 그 기종의 것: 부품에 없으면 비움(스캔 모형 없음, 부품의 잡음 값만)"""
    v = dict(vals)
    for k, u in (("noise_range", "mm"), ("noise_incidence", "-")):
        v.setdefault(k, {"v": [], "u": u, "src": "spec", "ref": f"{name}: 실측 잡음 표 없음(부품의 잡음 값만)"})
    return v




def occlusion_text(v) -> str:
    if not v:
        return "없음"
    deg = sum(abs(float(b) - float(a)) for a, b in v) * 180 / math.pi
    return f"뒤 {deg:.0f}°"


# ------------------------------------------------------------------ 기본 차(대회 차 설정 프로필에서)
def _q(v, u, src, ref, status=None, err=None, rng=None, note=None):
    d: Dict[str, Any] = {"v": v, "u": u, "src": src}
    if status:
        d["status"] = status
    if isinstance(err, (list, tuple)):
        d["lo"], d["hi"] = float(err[0]), float(err[1])
    elif err is not None:
        d["err"] = float(err)
    if rng is not None:
        d["range"] = [float(rng[0]), float(rng[1])]
    d["ref"] = ref
    if note:
        d["note"] = note
    return d


def default_car_doc() -> dict:
    """기본 차: 대회 차 설정 프로필(`profiles/default_comp_car_pre_place.yaml`)의 값·오차·출처를 그대로 옮기고, 명령 지연만
    지연 예산 보고서(11-29)의 학습용 값 0.033 s로 바로잡는다. 프로필에 없는 값은 `params.py` 기본값과 그 근거.
    (M7-C, 11-30) PM이 확정한 실차 측정 값(출처 '실측', ref = 문서 + 날짜)이 프로필 값을 대신하는 줄: LiDAR 잡음(거리별 표 +
    입사각 배수, 시뮬 LiDAR 자체 잡음 0)·누락, IMU 주기·지상 진동, ERPM 이득·VESC·배터리, 서보 직진 값, 속도 응답(대회 bag 맞춤).
    조향 응답(명령 지연·서보 응답·트림·이득)은 그대로."""
    from ..params import Config
    from ..profiles.loader import load_profile
    prof = load_profile(PROFILE)
    base = Config()
    pref = f"f1sim/f1sim/profiles/{PROFILE}.yaml"

    def p(grp, k, unit=None, note=None):
        e = prof[grp][k]
        src = e["source"]
        st = e.get("status")
        q = _q(float(e["value"]), unit if unit is not None else e.get("unit", ""), src, f"{pref} ({e.get('how', '')})".strip(),
               status=st, err=e.get("err"), note=note or e.get("note"))
        if src == "estimated" and e.get("err") is None:
            q["no_interval"] = True          # 프로필에 구간이 없음(맞춤 한 값). 지어내지 않고 "없음"으로 표시
        return q

    def d(grp, k, unit, src, ref, status=None, err=None, note=None):
        return _q(float(getattr(getattr(base, grp), k)), unit, src, ref, status=status, err=err, note=note)

    par = "f1sim/f1sim/params.py"
    car = prof["car"]
    doc = {
        "schema": SCHEMA, "id": DEFAULT_ID, "name": "Traxxas Slash 4x4", "builtin": True, "order": 1,
        "based_on": PROFILE,
        "parts": {"chassis": "Traxxas Slash 4x4", "lidar": "Hokuyo UST-10LX", "compute": "Jetson AGX Orin"},
        "note": "대회 차 설정(8월 대회 bag)의 차 값 + 대회 이전 시험 장소의 장소 값(11-28 재식별). 명령 지연은 11-29 지연 예산으로 바로잡음. "
                "11-30(M7-C): 실차 측정(PM 확정) -- LiDAR 잡음·누락, IMU 50 Hz·지상 진동, VESC·배터리, 서보 직진 값, 속도 응답(대회 bag 맞춤).",
        "chassis": {
            "mass": p("vehicle", "m", "kg"),
            "yaw_inertia": p("vehicle", "Iz", "kg*m^2"),
            "cog_to_front": p("vehicle", "lf", "m"),
            "cog_to_rear": p("vehicle", "lr", "m"),
            "track_width": _q(0.29, "m", "assumed", "game/assets/models/f1tenth_car.glb 바퀴 중심 간격(±0.145 m)",
                              status="not_applied", note="실차 저울·자로 잰 기록 없음"),
            "cog_height": p("vehicle", "h", "m"),
            "width": d("vehicle", "width", "m", "measured", f"{par} VehicleParams.width (충돌 외곽)"),
            "length": d("vehicle", "length", "m", "measured", f"{par} VehicleParams.length (충돌 외곽)"),
        },
        "tires": {
            "grip": p("vehicle", "mu", "-"),
            "front_grip_ratio": p("vehicle", "mu_f_scale", "-"),
            "front_stiffness": p("vehicle", "B_f", "1/rad"),
            "rear_stiffness": p("vehicle", "B_r", "1/rad"),
            "front_shape": p("vehicle", "C_f", "-"),
            "rear_shape": p("vehicle", "C_r", "-"),
            "wheel_radius": d("vehicle", "r_w", "m", "measured", f"{par} VehicleParams.r_w (imu.tire_d와 ERPM 이득 두 가지로 잼)"),
        },
        "drive": {
            "accel_max": p("vehicle", "a_max", "m/s^2"),
            "brake_max": p("vehicle", "a_brake", "m/s^2"),
            "power_speed": d("vehicle", "v_switch", "m/s", "estimated", f"{par} VehicleParams.v_switch (11-09 전류 한계 구간 맞춤)",
                             err=[6.0, 7.0]),
            "top_speed": d("vehicle", "v_max", "m/s", "assumed", f"{par} VehicleParams.v_max"),
            # (M7-C, PM 확정 11-30) 속도 응답 = 대회 bag(08-26 02:59, 08-27 11:57, 깨끗한 구간 4개) 맞춤: 지연 -> 설정값 기울기 ->
            # 1차 지연 두 단(RMSE 0.163 m/s; 07-22 bag 하나의 맞춤 0.06 / 3.4·3.3 / 0.056은 0.327로 감속이 늦었음). 시뮬로 옮기는 법은
            # `speed_response`. 구간 = 차의 응답 학습 설정(exec_response_la5_curr.json)의 범위
            "speed_model": {"v": "ramp_2lag", "src": "measured",
                            "ref": f"{RACE_SPEED_FIT} (대회 bag 08-26~27, 11-30): 지연 → 기울기 제한 → 1차 지연 2단"},
            "speed_tau": _q(0.097, "s", "measured", f"{RACE_SPEED_FIT} (11-30): 'race fit all' 루프 지연 0.0969 ×2",
                            status="measured", err=[0.085, 0.11],
                            note="1차 지연 두 단 각각의 시간상수. 실차 방식 시뮬(한 단)에는 1.5배와 둘째 단의 반(지연)으로 옮김"),
            "speed_delay": _q(0.05, "s", "measured", f"{RACE_SPEED_FIT} (11-30): 'race fit all' 순수 지연 0.049",
                              status="measured", err=[0.045, 0.06],
                              note="VESC 속도 명령 -> 바퀴 속도의 순수 지연 전체(조향과 같은 명령 지연 0.033 s 포함)"),
            "speed_ramp_up": _q(5.3, "m/s^2", "measured", f"{RACE_SPEED_FIT} (11-30): 'race fit all' 가속 기울기 5.30",
                                status="measured", err=[5.0, 5.7],
                                note="VESC 속도 설정값의 가속 기울기(설정 22000 ERPM/s ÷ 4204 = 5.23과 일치)"),
            "speed_ramp_down": _q(5.1, "m/s^2", "measured", f"{RACE_SPEED_FIT} (11-30): 'race fit all' 감속 기울기 5.14",
                                  status="measured", err=[4.8, 5.4], note="VESC 속도 설정값의 감속 기울기"),
            "erpm_gain": _q(4204.0, "ERPM/(m/s)", "measured", f"{REALCAR_REPORT} §장비 (11-29): vesc.yaml(08-22) speed_to_erpm_gain "
                                                              "4204 (7월 bag 4514)", status="not_applied"),
            "esc": {"v": "VESC 6 MkVI", "src": "measured",
                    "ref": f"{REALCAR_REPORT} §장비 (11-29): 펌웨어 7.00, 속도 모드, 전류 한계 모터 +60 / −30 A"},
            "battery": {"v": "4S (15.8 V)", "src": "measured", "ref": f"{REALCAR_REPORT} §장비 (11-29)",
                        "note": "7월 bag 때는 3S(12.1 V)"},
        },
        "steering": {
            "servo_window": {"v": [float(x) for x in car["steer_window"]["value"]], "u": "rad", "src": "measured",
                             "status": "not_applied", "ref": f"{pref} (car.steer_window: {car['steer_window'].get('how', '')})",
                             "note": car["steer_window"].get("note", "")},
            "max_angle": d("vehicle", "s_max", "rad", "assumed", f"{par} VehicleParams.s_max (24°, 좌우 대칭)",
                           note="실제 창은 −0.254 / +0.412(서보 창 줄)"),
            "cmd_delay": _q(0.033, "s", "estimated",
                            f"{DELAY_REPORT} §학습 환경에 주는 판단 재료 2: 대회 프로필의 0.043은 IMU 시각 늦음(약 11 ms)을 흡수해 약 10 ms 큼",
                            status="measured", err=[0.028, 0.038],
                            note="11-28 재식별 0.043(0.04~0.05)에서 IMU 늦음을 뺀 값. 서보 응답 0.0298과 함께 실차 50 % 도달 75~85 ms와 맞음"),
            "servo_tau": p("actuator", "servo_tau", "s"),
            "rate_limit": d("vehicle", "sv_max", "rad/s", "assumed", f"{par} VehicleParams.sv_max", status="not_identified",
                            note=f"{DELAY_REPORT}: 서보 속도 제한은 bag으로 식별 안 됨"),
            "trim": p("actuator", "steer_bias", "rad"),
            "gain": p("actuator", "steer_gain", "-"),
            "servo_center": _q(0.405, "-", "measured", f"{SERVO_VIDEO} (11-29~30, 120 fps 영상): 직진 서보 값 0.405 ± 0.006, "
                                                       "지금 vesc.yaml(08-22)의 부호·중심이 맞음", status="not_applied", err=0.006,
                               note="서보 명령 값(0~1). 시뮬은 바퀴 각으로 명령: 직진 치우침은 트림·조향 이득(주행 식별)이 맡음"),
            "pwm_wait": _q(None, "s", "measured", f"{DELAY_REPORT} §시각의 출처: VESC 펌웨어 서보 PWM 50 Hz, 새 값은 다음 주기부터",
                           status="not_applied", rng=[0.0, 0.020]),
        },
        "lidar": {
            "model": {"v": "Hokuyo UST-10LX", "src": "spec", "ref": "실차 /scan 드라이버 urg_node"},
            "fov": d("lidar", "fov", "rad", "spec", "Hokuyo UST-10LX 규격 270°"),
            "beams": d("lidar", "n_beams", "-", "measured", "실차 bag /scan 1081개(270° / 0.25° + 1)"),
            "rate": d("lidar", "rate", "Hz", "spec", "Hokuyo UST-10LX 규격 40 Hz"),
            "range_max": d("lidar", "range_max", "m", "assumed", f"{par} LidarParams.range_max", note="규격 최대 30 m, 쓸 만한 거리 10 m로 둠"),
            "mount_x": p("lidar", "mount_x", "m", note="무게중심 앞. /tf_static base_link→laser x 0.297 − lr 0.17145"),
            "mount_z": p("lidar", "mount_z", "m"),
            "mount_pitch": _q(0.0, "rad", "assumed", f"{par} LidarParams.mount_pitch", rng=[-0.02, 0.02],
                              note="실차 기울기 잰 기록 없음. 학습 무작위 범위 ±0.02 rad(±1.15°)"),
            "mount_yaw": _q(0.0, "rad", "assumed", f"{par} LidarParams.mount_yaw", rng=[-0.015, 0.015],
                            note="학습 무작위 범위 ±0.015 rad"),
            # (M7-C, PM 확정 11-30) 거리 잡음은 실측 표(거리별 x 입사각 배수)를 스캔 모형이 드라이버 입력에 넣는다 -> 시뮬 LiDAR
            # 자체 잡음은 0(겹치지 않게; 학습 레시피 p1_a8과 같은 나눔). 가린 빔 구간 없음(정지 측정 장면의 산물이었음)
            "noise": _q(0.0, "m", "measured", f"{BAG_SCAN} (대회 주행 bag 2개, 11-30): 거리 잡음은 '거리별 잡음' 표로 옮김",
                        status="measured", note="시뮬 LiDAR 자체 잡음 0(스캔 모형과 겹치지 않게). 이전 4.4 mm(정지 bag)"),
            "dropout": _q(0.0001, "-", "measured", f"{BAG_SCAN} (대회 주행 bag 2개, 11-30): 가까운 벽 위 외톨이 누락 0.001~0.002 % "
                                                   "-> 0.01 % (PM 확정)", status="measured"),
            "range_min": _q(0.06, "m", "spec", "Hokuyo UST-10LX 규격 0.06 m (UST-10LX_mirror-bremen.pdf)",
                            note="시뮬은 이보다 가까운 값을 이 값으로 붙임(params.py range_min 0.02 대신 규격)"),
            "noise_rel": _q(0.0, "-", "measured", f"{BAG_SCAN} (11-30): 거리에 따른 잡음은 '거리별 잡음' 표로 옮김",
                            status="measured", note="이전 0.1 %/m"),
            "noise_range": {"v": [5.0, 4.4, 4.9, 6.5, 13.5], "u": "mm", "edges_m": [0.0, 0.5, 1.0, 2.0, 4.0, 8.0],
                            "src": "measured", "status": "measured",
                            "ref": f"{BAG_SCAN} (대회 주행 bag 0826_025918·0827_115713, 11-30): 직선 벽 위 빔 잔차의 표준편차"
                                   "(1.4826 MAD), 두 bag 평균",
                            "note": "벽 거칠기가 섞인 위쪽 한계. 빔을 모은 값이라 빔마다 배수는 넣지 않음. 8 m 밖은 마지막 구간 값"},
            "noise_incidence": {"v": [1.0, 1.4, 3.2, 4.0], "u": "-", "edges_deg": [0.0, 50.0, 65.0, 80.0, 90.0],
                                "src": "measured", "status": "measured",
                                "ref": f"{BAG_SCAN} (11-30): 1~4 m 직선 벽, 입사각 0~50° 대비 표준편차 비 (PM 확정 값)",
                                "note": "bag 값: 50~65° 1.39~1.45, 65~80° 3.3~4.7, 80~90° 17~19(모서리·벽 거칠기 섞임)"},
            "noise_quad": _q(0.0, "1/m", "spec", "ToF 측정(삼각측량 아님): 거리² 잡음 없음"),
            "occlusion": {"v": [], "u": "rad", "src": "spec", "ref": "270° 시야: 뒤 90°는 보지 않음"},
        },
        "imu": {"model": {"v": "VESC 6 내장 (BMI160)", "src": "spec", "ref": "VESC 펌웨어 hw_60 계열 IMU_DEV_BMI160 (docs/pm/sensors-2026-11-29/SOURCES.md)"},
                "mount": {"v": [float(base.imu.imu_x), float(base.imu.imu_y), float(base.imu.imu_z)], "u": "m", "src": "assumed",
                          "frame": "base_link", "ref": f"{par} ImuParams.imu_x/y/z (뒤 차축 기준, VESC 섀시 가운데 왼쪽)",
                          "status": "not_identified", "note": "실차 VESC 위치 잰 기록 없음"},
                "rate": _q(50.0, "Hz", "measured", f"{REALCAR_REPORT} §정지 상태 65 s (11-29): 50.0 Hz(드라이버가 50 Hz 타이머로 "
                                                   "VESC에 물음), 주기 표준편차 0.63 ms", status="measured"),
                "vibration": {"v": "ground_fit2", "src": "measured",
                              "ref": f"{IMU_FIT} (11-30): 지상 주행 bag의 5 Hz 고역통과 표준편차(속도 구간 5개)에 맞춤",
                              "note": "로그 오차 rms 가속도 0.46, 자이로 0.30. 큰 충격 모형(shock_*)은 시뮬 기본값 그대로"},
                "gyro_noise": d("imu", "gyro_noise", "rad/s", "measured", f"{par} ImuParams.gyro_noise (멈춘 구간 bag)"),
                "accel_noise": d("imu", "accel_noise", "m/s^2", "measured", f"{par} ImuParams.accel_noise (멈춘 구간 bag)"),
                "bandwidth": d("imu", "bandwidth", "Hz", "spec", f"{par} ImuParams.bandwidth (BMI160 ~ODR/2.5)"),
                "accel_range": d("imu", "accel_range", "m/s^2", "spec", f"{par} ImuParams.accel_range (±16 g)"),
                "quant_gyro": d("imu", "quant_gyro", "rad/s", "spec", f"{par} ImuParams.quant_gyro (±2000 °/s, 16 bit)"),
                "quant_accel": d("imu", "quant_accel", "m/s^2", "spec", f"{par} ImuParams.quant_accel (±16 g, 16 bit)")},
        "odom": {"speed_noise": d("odom", "speed_noise_std", "m/s", "assumed", f"{par} OdomParams.speed_noise_std")},
        "compute": {
            "model": {"v": "Jetson AGX Orin", "src": "spec", "ref": "실차 컴퓨터(메모: real-car-compute-agx-orin)"},
            "inference": _q(None, "s", "assumed", COMPUTE_PRESETS[0]["ref"], status="not_identified",
                            rng=COMPUTE_PRESETS[0]["range"]),
            "scan_rx": _q(None, "s", "measured", f"{DELAY_REPORT} §시각의 출처: /scan 수신 지터 0~11.6 ms", status="measured",
                          rng=[0.0, 0.0116], note="최소값(지터 밑바닥)은 모름"),
            "control_rate": _q(40.0, "Hz", "spec", "/drive 제어기 타이머 25 ms"),
        },
        "appearance": {"body": {"v": "없음", "src": "spec", "ref": "f1tenth_car.glb(열린 섀시)"}},
        "model": {},
    }
    vib_u = {"vib_accel_floor": "m/s^2", "vib_accel": "m/s^2 per m/s", "vib_gyro_floor": "rad/s", "vib_gyro": "rad/s per m/s"}
    for k, v in IMU_VIB.items():                    # (M7-C) 지상 주행 진동(PM 확정 11-30)
        doc["imu"][k] = _q(float(v), vib_u.get(k, "-"), "measured", f"{IMU_FIT} imu_overrides.{k} (11-30)", status="measured")
    for cfgk, path in STRUCT.items():
        grp, k = cfgk.split(".")
        sec, key = path.split(".")
        # 파일 경로의 제 자리에(전에는 imu.* 줄도 model 아래에 한 벌 더 적혔음 -- 시뮬은 imu 아래 것을 읽음)
        doc.setdefault(sec, {}).setdefault(key, p(grp, k) if k in (prof.get(grp) or {}) else
                                           d(grp, k, "", "assumed", f"{par} {grp}.{k}"))
    # (M6-S 2단계) 3D 줄: UST-10LX는 2D(고도 0 한 줄, 가까운 값은 붙임)
    for k, q in _lidar2d_fill(doc["lidar"]).items():
        doc["lidar"].setdefault(k, q)
    doc["lidar"]["min_mode"] = {"v": "clamp", "src": "spec", "ref": "UST-10LX: 0.06 m 안쪽은 0.06으로 붙임(지금 시뮬과 같음)"}
    return doc


# ------------------------------------------------------------------ 파일
def cars_dir(root: Optional[str] = None) -> str:
    return os.path.join(root or CARS_ROOT or LIBRARY, "cars")


def _get(doc: dict, key: str) -> Optional[dict]:
    a, b = key.split(".")
    return (doc.get(a) or {}).get(b)


def _set(doc: dict, key: str, q: dict) -> None:
    a, b = key.split(".")
    doc.setdefault(a, {})[b] = q


def validate(doc: dict, fname: str = "?") -> None:
    bad = []
    if doc.get("schema") != SCHEMA:
        bad.append(f"schema가 {SCHEMA!r}이 아닙니다")
    for k in ("id", "name"):
        if not doc.get(k):
            bad.append(f"필수 키 {k!r}가 없습니다")
    for key, f in FIELDS.items():
        q = _get(doc, key)
        if q is None:
            bad.append(f"{key}가 없습니다")
            continue
        if f["kind"] in ("text", "preset"):
            if not isinstance(q, dict) or "v" not in q or q.get("src") not in SOURCES:
                bad.append(f"{key}: {{v, src}} 사전이어야 합니다")
            continue
        if q.get("v") is None and f["kind"] == "range":
            if not (isinstance(q, dict) and isinstance(q.get("range"), list) and len(q["range"]) == 2 and q.get("src") in SOURCES):
                bad.append(f"{key}: v가 없으면 range [lo, hi]가 있어야 합니다")
            continue
        bad += [b for b in check_quantity(q, key) if not (q.get("no_interval") and "오차" in b)]
    if bad:
        raise LibraryError(f"{fname}: " + "; ".join(bad))


def load_all(root: Optional[str] = None) -> List[dict]:
    out = []
    for fn in sorted(glob.glob(os.path.join(cars_dir(root), "*.car.yaml"))):
        with open(fn, encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
        fill_missing(doc)
        validate(doc, os.path.basename(fn))
        doc["_file"] = fn
        out.append(doc)
    out.sort(key=lambda d: (0 if d.get("builtin") else 1, d.get("order", 99), d.get("created", 0), d["name"]))
    return out


def get(ident: str, root: Optional[str] = None) -> dict:
    for d in load_all(root):
        if d["id"] == ident:
            return d
    raise LibraryError(f"차 {ident!r}가 없습니다")


def default(root: Optional[str] = None) -> dict:
    cars = load_all(root)
    for d in cars:
        if d.get("builtin"):
            return d
    if cars:
        return cars[0]
    raise LibraryError("차 파일이 없습니다(library/cars)")


def ensure_default(root: Optional[str] = None) -> str:
    """기본 차 파일이 없으면 프로필에서 만든다(있으면 그대로)."""
    d = cars_dir(root)
    path = os.path.join(d, f"{DEFAULT_ID}.car.yaml")
    if not os.path.isfile(path):
        os.makedirs(d, exist_ok=True)
        _write(path, default_car_doc())
    return path


def _write(path: str, doc: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(dump(doc))
    os.replace(tmp, path)


def _slug(name: str) -> str:
    s = re.sub(r"[^0-9A-Za-z가-힣_-]+", "-", name.strip()).strip("-").lower()
    return s[:40] or "car"


def _u(f: dict) -> str:
    """값 뒤 단위(° 는 붙여 씀)"""
    return "" if not f["unit"] else (f["unit"] if f["unit"] == "°" else " " + f["unit"])


def _fmt_si(f: dict, v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, list):                      # 서보 창: 오른쪽 / 왼쪽, 부호 붙여
        return " / ".join(("+" if float(x) > 0 else "") + _num(f, x) for x in v)
    return _num(f, v)


def _num(f: dict, v: float) -> str:
    x = float(v) * f["scale"]
    s = f"{x:.{f['dec']}f}"
    if s.startswith("-"):
        s = "−" + s[1:]
    return s


def apply_edits(base: dict, values: Dict[str, Any], name: str) -> Tuple[dict, List[str]]:
    """앱이 보낸 화면 값들(SI)을 차 문서에 넣는다. 바뀐 줄만 src: assumed + 원래 값·출처 기록. (새 문서, 바뀐 키 목록)."""
    doc = copy.deepcopy({k: v for k, v in base.items() if not k.startswith("_")})
    changed = []
    today = _dt.date.today().isoformat()
    for key, val in (values or {}).items():
        f = FIELDS.get(key)
        if f is None:
            raise LibraryError(f"모르는 값 {key!r}")
        if f["ro"]:
            raise LibraryError(f"{f['label']}는 읽기 전용입니다")
        old = _get(doc, key) or {}
        if f["kind"] == "preset" and key in PART_FILES:
            part = next((p for p in parts(key) if p["name"] == str(val)), None)
            if part is None:
                raise LibraryError(f"모르는 기종 {val!r}")
            if old.get("v") == part["name"]:
                continue
            sec = key.split(".")[0]
            _set(doc, key, {"v": part["name"], "src": "spec", "ref": "차고에서 고름" + (f" (규격서 {part['pdf']})" if part.get("pdf") else "")})
            vals = lidar_part_values(part) if sec == "lidar" else (part.get("values") or {})
            if sec == "lidar":
                vals = lidar_noise_tables(vals, part["name"])
            for k, q in vals.items():
                _set(doc, f"{sec}.{k}", dict(q))
                changed.append(f"{sec}.{k}")
            doc.setdefault("parts", {})[sec] = part["name"]
            changed.append(key)
            if sec == "lidar":
                changed += _apply_builtin_imu(doc, part)
            elif (_get(doc, "imu.mount") or {}).get("frame") == "lidar":     # 따로 단 IMU: 위치는 기본 차의 자리로
                _set(doc, "imu.mount", dict(default_car_doc()["imu"]["mount"]))
                changed.append("imu.mount")
            continue
        if f["kind"] == "preset":
            preset = next((p for p in COMPUTE_PRESETS if p["name"] == str(val)), None)
            if preset is None:
                raise LibraryError(f"모르는 기종 {val!r}")
            if old.get("v") == preset["name"]:
                continue
            _set(doc, key, {"v": preset["name"], "src": "spec", "ref": "차고에서 고름"})
            _set(doc, "compute.inference", _q(None, "s", "assumed", preset["ref"], status="not_identified", rng=preset["range"]))
            doc["parts"]["compute"] = preset["name"]
            changed += [key, "compute.inference"]
            continue
        if isinstance(val, (list, tuple)) and f["kind"] == "range":
            lo_, hi_ = sorted(float(x) for x in val)
            new = {"v": None, "u": old.get("u", "s"), "range": [lo_, hi_]}
            same = old.get("v") is None and [round(x, 6) for x in old.get("range") or []] == [round(lo_, 6), round(hi_, 6)]
        else:
            x = float(val)
            if f["lo"] is not None:
                x = max(f["lo"] / f["scale"], min(f["hi"] / f["scale"], x))
            new = {"v": round(x, 7), "u": old.get("u", "")}
            same = old.get("v") is not None and abs(float(old["v"]) - round(x, 7)) <= 1e-7 * max(1.0, abs(x))
        if same:
            continue
        was = _fmt_si(f, old.get("v") if old.get("v") is not None else old.get("range")) + _u(f)
        new.update(src="assumed", status="not_identified", edited=today,
                   ref=f"차고에서 손으로 고침 ({today})",
                   note=f"원래 {was.strip()}, {SOURCES.get(old.get('src'), old.get('src'))}" + (f" ({old.get('ref')})" if old.get("ref") else ""))
        _set(doc, key, new)
        changed.append(key)
    doc["name"] = name
    return doc, changed


def _apply_builtin_imu(doc: dict, part: dict) -> List[str]:
    """(M6-S 2단계) 3D LiDAR 내장 IMU: 부품에 `imu`(규격서·PM 목록에 있는 값: 이름·주기·위치, 칩이 IMU 목록에 있으면 그 값)가
    있으면 차의 IMU를 그것으로 바꿈(위치 = LiDAR 장착점 + 칩 위치, 프레임 "lidar"). 없는 값은 그대로 둠.
    부품에 내장 IMU가 없는데 지금 IMU가 다른 LiDAR의 내장이면 기본 차의 IMU로 되돌림(LiDAR와 함께 빠짐)."""
    imu = part.get("imu")
    cur = _get(doc, "imu.model") or {}
    if not imu:
        if cur.get("builtin"):
            base = default_car_doc()["imu"]
            for k, q in base.items():
                _set(doc, f"imu.{k}", dict(q))
            doc.setdefault("parts", {})["imu"] = base["model"]["v"]
            return ["imu." + k for k in base]
        return []
    out = []
    _set(doc, "imu.model", {"v": imu["name"], "src": "spec", "builtin": True,
                            "ref": f"{part['name']} 내장 (LiDAR를 고르면 함께 바뀜)" + (f": {imu['ref']}" if imu.get("ref") else "")})
    out.append("imu.model")
    for k, q in (imu.get("values") or {}).items():
        _set(doc, f"imu.{k}", dict(q))
        out.append(f"imu.{k}")
    if imu.get("mount"):
        _set(doc, "imu.mount", dict(imu["mount"], frame="lidar"))
        out.append("imu.mount")
    doc.setdefault("parts", {})["imu"] = imu["name"]
    return out


def save(doc_in: dict, values: Dict[str, Any], name: str, as_new: bool, root: Optional[str] = None) -> dict:
    """저장: as_new면 새 id(이름에서). 기본 차(builtin)는 덮어쓰지 않는다(다른 이름으로만)."""
    name = str(name or "").strip()
    if not name:
        raise LibraryError("차 이름이 비었습니다")
    if len(name) > 40:
        raise LibraryError("차 이름은 40자까지입니다")
    existing = load_all(root)
    doc, changed = apply_edits(doc_in, values, name)
    if doc_in.get("builtin") and not as_new:
        raise LibraryError("기본 차는 덮어쓸 수 없습니다. 다른 이름으로 저장하십시오")
    ident = "" if as_new else str(doc_in.get("id") or "")
    for e in existing:
        if e["name"] == name and e["id"] != ident:
            raise LibraryError(f"같은 이름의 차가 있습니다: {name}")
    if not ident:
        base = _slug(name)
        ident, k = base, 2
        ids = {e["id"] for e in existing}
        while ident in ids:
            ident = f"{base}-{k}"
            k += 1
        doc["created"] = round(time.time(), 1)
        doc["based_on"] = doc_in.get("id")
        doc.pop("builtin", None)
        doc.pop("order", None)
    doc["id"] = ident
    doc["updated"] = round(time.time(), 1)
    validate(doc, ident)
    d = cars_dir(root)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{ident}.car.yaml")
    _write(path, doc)
    doc["_file"] = path
    doc["_changed"] = changed
    return doc


def copy_car(ident: str, root: Optional[str] = None) -> dict:
    src = get(ident, root)
    names = {e["name"] for e in load_all(root)}
    k = 2
    while f"{src['name']} ({k})" in names:
        k += 1
    return save(src, {}, f"{src['name']} ({k})", as_new=True, root=root)


def delete(ident: str, root: Optional[str] = None) -> None:
    doc = get(ident, root)
    if doc.get("builtin"):
        raise LibraryError("기본 차는 지울 수 없습니다")
    os.remove(doc["_file"])


def reset_values(doc: dict, root: Optional[str] = None) -> Dict[str, Any]:
    """기본값으로 되돌리기: 이 차가 나온 차(based_on, 없으면 기본 차)의 값. {key: SI 값 또는 [lo, hi]}"""
    try:
        src = get(str(doc.get("based_on") or ""), root)
    except LibraryError:
        src = default(root)
    out = {}
    for key, f in FIELDS.items():
        if f["ro"]:
            continue
        q = _get(src, key) or {}
        out[key] = q.get("v") if q.get("v") is not None else q.get("range")
    return out


# ------------------------------------------------------------------ 시뮬로
def compose(doc: dict) -> Tuple[Dict[str, dict], dict]:
    """(Config 덮어쓰기 {grp: {field: 값}}, 실행 설정 {obs_delay: {inference: (lo, hi), scan_rx: (lo, hi)}, scan_model: ScanModel
    설정 | None, vesc_ramp: (가속, 감속) m/s² | None, response_speed: exec_response speed 값 | None}).
    한 값이면 (v, v), 범위면 그 범위(결정마다 고르게 뽑음)."""
    from ..params import Config
    base = Config()
    out: Dict[str, dict] = {}
    for key, f in FIELDS.items():
        if not f["cfg"]:                 # 읽기 전용이라도 시뮬 값이 있으면 넣음(M6-S: 빔·주기는 기종이 정함)
            continue
        q = _get(doc, key) or {}
        v = q.get("v")
        if v is None or key == "imu.mount":
            continue
        for c in f["cfg"]:
            grp, k = c.split(".")
            cur = getattr(getattr(base, grp), k)
            if isinstance(cur, str):                     # (M6-S 2단계) 종류·주사 방식·최소 거리 안쪽
                out.setdefault(grp, {})[k] = str(v)
                continue
            out.setdefault(grp, {})[k] = int(round(float(v))) if isinstance(cur, int) and not isinstance(cur, bool) else float(v)
    # (M6-S 2단계) IMU 위치: 뒤 차축 기준(base_link) 그대로, LiDAR 내장이면 LiDAR 장착점(무게중심 기준) + 칩 위치
    mq = _get(doc, "imu.mount") or {}
    mv = mq.get("v")
    if isinstance(mv, (list, tuple)) and len(mv) == 3:
        x, y, z = (float(a) for a in mv)
        if mq.get("frame") == "lidar":
            g = lambda k, dflt: float((_get(doc, k) or {}).get("v") if (_get(doc, k) or {}).get("v") is not None else dflt)
            x += g("chassis.cog_to_rear", base.vehicle.lr) + g("lidar.mount_x", base.lidar.mount_x)
            y += float(base.lidar.mount_y)
            z += g("lidar.mount_z", base.lidar.mount_z)
        out.setdefault("imu", {}).update(imu_x=x, imu_y=y, imu_z=z)
    for cfgk, path in STRUCT.items():
        q = _get(doc, path)
        if q is not None and q.get("v") is not None:
            grp, k = cfgk.split(".")
            out.setdefault(grp, {})[k] = float(q["v"])
    # (M6-S) 차체 가림(구간 목록)과 센서 시계: LiDAR 주기가 제어 주기와 다르면 시뮬이 센서 박자로 스캔을 만들고 그 사이는 유지
    occ = (_get(doc, "lidar.occlusion") or {}).get("v")
    if occ:
        out.setdefault("lidar", {})["occlusion"] = tuple((float(a), float(b)) for a, b in occ)
    rate = (_get(doc, "lidar.rate") or {}).get("v")
    ctl = (_get(doc, "compute.control_rate") or {}).get("v") or base.sim.control_rate
    if rate is not None and abs(float(rate) - float(ctl)) > 1e-6:
        out.setdefault("lidar", {})["sensor_clock"] = True
    rt = {}
    for key, f in FIELDS.items():
        if f["runtime"]:
            q = _get(doc, key) or {}
            if q.get("v") is not None:
                rt[f["runtime"]] = (float(q["v"]), float(q["v"]))
            elif q.get("range"):
                rt[f["runtime"]] = (float(q["range"][0]), float(q["range"][1]))
            else:
                rt[f["runtime"]] = (0.0, 0.0)
    # (M7-C) 속도 응답: 실차 방식의 속도 채널(motor_tau / motor_delay)은 모형에 맞춰 옮긴 값. 설정값 기울기·스캔 모형·차의 응답
    # 방식의 속도 값은 세션을 만든 뒤(또는 만드는 동안) 서버가 넣는다(`car_runtime.install`, `car_runtime.response_patch`)
    sp = speed_response(doc)
    out.setdefault("actuator", {}).update(sp["cfg"])
    ramp = (sp["ramp_up"], sp["ramp_down"]) if sp["ramp_up"] > 0 and sp["ramp_down"] > 0 else None
    return out, {"obs_delay": rt, "scan_model": scan_model_cfg(doc), "vesc_ramp": ramp, "response_speed": sp["response"]}


#: (M7-C) 시뮬에 들어가는 새 줄 중 옛 차 파일에 기본 차 값을 채우면 그 차의 시뮬이 바뀌는 것: 옛 동작 그대로의 값으로 채움
_OLD_REF = "이 줄이 생기기 전(11-30)의 차 파일: 전과 같은 시뮬"
OLD_FILL = {
    "drive.speed_model": {"v": "p_loop", "src": "assumed", "ref": _OLD_REF},
    "drive.speed_ramp_up": {"v": 0.0, "u": "m/s^2", "src": "assumed", "ref": _OLD_REF, "note": "0 = 기울기 제한 없음"},
    "drive.speed_ramp_down": {"v": 0.0, "u": "m/s^2", "src": "assumed", "ref": _OLD_REF, "note": "0 = 기울기 제한 없음"},
    "lidar.noise_range": {"v": [], "u": "mm", "src": "assumed", "ref": _OLD_REF, "note": "스캔 모형 없음(시뮬 LiDAR 자체 잡음만)"},
    "lidar.noise_incidence": {"v": [], "u": "-", "src": "assumed", "ref": _OLD_REF},
    "imu.vibration": {"v": "params", "src": "assumed", "ref": _OLD_REF},
}


def fill_missing(doc: dict) -> dict:
    """(M6-S) 이 판에서 생긴 줄이 없는 옛 차 파일: 그 줄을 기본 차의 값(출처째)으로 채움 -- 시뮬 값은 그대로(기본값).
    (M7-C) 시뮬을 바꾸는 새 줄(OLD_FILL)은 옛 동작 그대로의 값으로."""
    dflt = None
    for key in FIELDS:
        if _get(doc, key) is None:
            if key in OLD_FILL:
                _set(doc, key, dict(OLD_FILL[key]))
                continue
            dflt = dflt or default_car_doc()
            q = _get(dflt, key)
            if q is not None:
                _set(doc, key, dict(q))
    return doc


# ------------------------------------------------------------------ (M7-C) 속도 응답·스캔 모형
#: 두 단 1차 지연(각 τ)을 한 단으로: 시간상수 τ + τ/2, 나머지 τ/2는 순수 지연(Skogestad SIMC 반 규칙). 대회 bag 4구간(명령 -> 바퀴
#: 속도)에서 이 시뮬 구조(서버의 설정값 기울기 + 한 단)의 RMSE 0.171 m/s = 두 단 모형 자체 0.164와 거의 같음; 대회 프로필의 P 루프
#: 맞춤(지연 0.177, τ 0.053, 기울기 없음) 0.209, 07-22 bag 값(0.06 / 3.4·3.3 / 0.056) 0.330(감속 0.404: 늦게 섬)
HALF_RULE = 0.5


def speed_response(doc: dict) -> dict:
    """차 자료의 속도 응답 -> 실행 방식마다 시뮬 값. {model, delay, tau, ramp_up, ramp_down, cfg: {actuator 필드}, response: {..}|None}
    - ramp_2lag(실측): delay = 명령 -> 바퀴 속도 전체, tau = 두 단 각각.
      실차 방식(동역학): 속도 채널 추가 지연 motor_delay = delay − 명령 지연 + τ/2, motor_tau = 1.5 τ, 설정값 기울기는 서버가
      명령에(ramp_up / ramp_down; `car_runtime.VescRamp`). 차의 응답 방식: exec_response의 speed.cmd_delay / ramp_up /
      ramp_down / loop_tau에 그대로(같은 구조). 이상 실행: 쓰지 않음(계획대로 정확히).
    - p_loop(옛 차 파일): speed_delay -> motor_delay, speed_tau -> motor_tau 그대로, 기울기는 0보다 크면 서버가."""
    g = lambda k, dflt=0.0: float((_get(doc, k) or {}).get("v") if (_get(doc, k) or {}).get("v") is not None else dflt)
    model = str((_get(doc, "drive.speed_model") or {}).get("v") or "p_loop")
    tau, delay = g("drive.speed_tau", 0.2), g("drive.speed_delay")
    up, dn = g("drive.speed_ramp_up"), g("drive.speed_ramp_down")
    out = {"model": model, "delay": delay, "tau": tau, "ramp_up": up, "ramp_down": dn, "response": None}
    if model == "ramp_2lag":
        cmd = g("steering.cmd_delay", 0.03)
        out["cfg"] = {"motor_tau": (1.0 + HALF_RULE) * tau, "motor_delay": max(0.0, delay - cmd + HALF_RULE * tau)}
        out["response"] = {"cmd_delay": delay, "loop_tau": tau}
        if up > 0 and dn > 0:
            out["response"].update(ramp_up=up, ramp_down=dn)
    else:
        out["cfg"] = {"motor_tau": tau, "motor_delay": delay}
    return out


def scan_model_cfg(doc: dict) -> Optional[dict]:
    """차 자료의 실측 잡음 표 -> `f1sim.scan_model.ScanModel` 설정(학습 레시피 "sensors"."scan"과 같은 꼴). 표가 없거나 3D면 None.
    가린 구간 없음, 빔마다 배수 없음(표가 빔을 모은 값), 채우기 'max'(학습·탑재 노드와 같음)."""
    rq, iq = _get(doc, "lidar.noise_range") or {}, _get(doc, "lidar.noise_incidence") or {}
    if str((_get(doc, "lidar.kind") or {}).get("v") or "2d") != "2d" or not rq.get("v"):
        return None
    sd = [float(x) for x in rq["v"]]
    edges = [float(x) for x in rq.get("edges_m") or []]
    if len(edges) != len(sd) + 1:
        raise LibraryError(f"lidar.noise_range: 구간 경계 {len(edges)}개, 값 {len(sd)}개(경계 = 값 + 1)")
    fac = [float(x) for x in (iq.get("v") or [1.0])]
    iedges = [float(x) for x in (iq.get("edges_deg") or [0.0, 90.0])]
    if len(iedges) != len(fac) + 1:
        raise LibraryError(f"lidar.noise_incidence: 구간 경계 {len(iedges)}개, 값 {len(fac)}개(경계 = 값 + 1)")
    iedges[-1] = max(iedges[-1], 90.01)                # 90°(벽을 스치는 빔)도 마지막 구간에
    return {"sectors_deg": [], "jitter_beams": 0, "p_drop_sector": 0.0, "p_add_sector": 0.0, "edge_dropout": 0.0,
            "noise": {"range_edges_m": edges, "range_sd_mm": sd, "incidence_edges_deg": iedges, "incidence_factor": fac,
                      "beam_lognormal_sigma": 0.0},
            "fill": "max"}


# ------------------------------------------------------------------ (11-30) 차 설정 지문
def _canon(x: Any) -> Any:
    """지문용 정규형: 사전은 키 순서, 튜플은 목록, 실수는 유효 숫자 9자리(같은 값이 표기만 달라 지문이 바뀌지 않게)"""
    if isinstance(x, dict):
        return {str(k): _canon(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, (int, float)):
        return float(f"{float(x):.9g}")
    return str(x)


def fingerprint(overrides: Optional[Dict[str, dict]], runtime: Optional[dict] = None) -> str:
    """차 설정 지문: 시뮬에 들어간 값 묶음(Config 덮어쓰기 + 서버가 넣는 실행 쪽 값: 관측 지연·스캔 모형)의 sha256 앞 12자리.
    이름·출처·메모는 들어가지 않는다(값이 같으면 같은 지문). 세션 씨앗도 들어가지 않는다(결과 파일에 따로)."""
    import hashlib
    import json
    rt = {k: v for k, v in (runtime or {}).items() if k in ("obs_delay", "scan_model") and v}
    body = json.dumps(_canon({"config": overrides or {}, "runtime": rt}), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:12]


def apply_config(cfg, overrides: Dict[str, dict]):
    for g, kv in overrides.items():
        grp = getattr(cfg, g)
        for k, v in kv.items():
            setattr(grp, k, v)
    return cfg


def applied_check(sim, overrides: Dict[str, dict]) -> dict:
    """세션을 만든 뒤 시뮬레이터가 실제로 가진 값을 다시 읽어 차 값과 비교(`sim.P`의 열, 없으면 `sim.cfg`)."""
    out = {"checked": 0, "same": 0, "differs": []}
    P_ = sim.P
    for g, kv in overrides.items():
        for k, v in kv.items():
            if k in P_:
                got = float(P_[k][0])
            elif not isinstance(v, (int, float)) or isinstance(v, bool):
                continue                                 # 가림 구간·센서 시계·종류 글: 숫자 비교 대상 아님
            else:
                got = float(getattr(getattr(sim.cfg, g), k))
            out["checked"] += 1
            if abs(got - float(v)) <= 1e-5 * max(1.0, abs(float(v))):
                out["same"] += 1
            else:
                out["differs"].append({"key": f"{g}.{k}", "car": float(v), "sim": got})
    return out


# ------------------------------------------------------------------ 화면용
def _detail(f: dict, q: dict) -> List[list]:
    rows = []
    if f["key"] in TABLES:                       # (M7-C) 구간 표 전체(값 칸에는 최소–최대만)
        t = table_detail(q, TABLES[f["key"]][0], TABLES[f["key"]][2])
        if t:
            rows.append(t)
    if q.get("v") is not None and not isinstance(q.get("v"), str):
        if "lo" in q and "hi" in q:
            rows.append(["범위", f"{_num(f, q['lo'])} – {_num(f, q['hi'])}" + _u(f)])
        elif "err" in q:
            rows.append(["오차", f"± {_num(f, q['err'])}" + _u(f)])
        elif q.get("range"):
            rows.append(["범위", f"{_num(f, q['range'][0])} – {_num(f, q['range'][1])}" + _u(f)])
    src = q.get("src")
    if q.get("status") == "lower_bound":
        rows.append(["출처", "하한만"])
    elif src:
        rows.append(["출처", SOURCES.get(src, src)])
    if q.get("status") == "unverified":
        rows.append(["상태", "미확인"])
    if f["ro"]:
        rows.append(["시뮬", "읽기 전용"])
    return rows


TEXTS = {"lidar.kind": {"2d": "2D", "3d": "3D"},
         "lidar.pattern": {"rotating": "회전형", "livox": "비반복 (Livox)", "mirror": "거울 주사"},
         "lidar.min_mode": {"clamp": "최소 거리로 붙임", "blind": "안 나옴 (사각)"},
         "drive.speed_model": {"ramp_2lag": "기울기 + 2단 지연", "p_loop": "1단 지연"},
         "imu.vibration": {"ground_fit2": "지상 주행 실측에 맞춤", "params": "시뮬 기본값"}}
#: (M7-C) 구간 표 줄: 키 -> (경계 키, 값 단위, 경계 단위). 값 칸에는 최소–최대만(줄 폭), 표 전체는 펼친 줄에
TABLES = {"lidar.noise_range": ("edges_m", " mm", " m"), "lidar.noise_incidence": ("edges_deg", "배", "°")}


def table_text(q: dict, unit: str) -> str:
    """(M7-C) 구간 표의 값 칸: '4.4–13.5 mm'. 비었으면 '없음'"""
    v = [float(x) for x in q.get("v") or []]
    if not v:
        return "없음"
    return f"{min(v):.1f}–{max(v):.1f}{unit}"


def table_detail(q: dict, edges_key: str, edge_unit: str) -> Optional[list]:
    """(M7-C) 펼친 줄 한 짝: [경계 '0·0.5·1·2·4·8 m', 값 '5.0·4.4·4.9·6.5·13.5']"""
    v = q.get("v") or []
    if not v:
        return None
    es = "·".join(f"{float(x):g}" for x in q.get(edges_key) or [])
    return [es + edge_unit, "·".join(f"{float(x):g}" for x in v)]


def mount_text(q: dict) -> str:
    v = q.get("v")
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        return "—"
    mm = ", ".join(_num({"scale": 1000, "dec": 0}, x) for x in v)
    return (f"LiDAR에서 ({mm}) mm" if q.get("frame") == "lidar" else f"뒤 차축에서 ({mm}) mm")


def value_text(f: dict, q: dict) -> str:
    v = q.get("v")
    if f["key"] == "lidar.occlusion":
        return occlusion_text(v)
    if f["key"] in TABLES:
        return table_text(q, TABLES[f["key"]][1])
    if f["key"] in TEXTS:
        return TEXTS[f["key"]].get(str(v), str(v))
    if f["key"] == "imu.mount":
        return mount_text(q)
    if f["kind"] in ("text", "preset"):
        return str(v)
    if v is None and q.get("range"):
        a, b = q["range"]
        return f"{_num(f, a)} – {_num(f, b)}" + _u(f)
    return _fmt_si(f, v) + _u(f)


def view(doc: dict) -> dict:
    """앱이 그릴 것: 갈래마다 줄(이름표·값 글·자세한 줄·바꾸는 법). 값 계산(포맷)은 서버가, 좌우 한 칸 바꾸기는 앱이(step)."""
    branches = []
    for bid, blabel in BRANCHES:
        rows = []
        for key, f in FIELDS.items():
            if f["branch"] != bid:
                continue
            q = _get(doc, key) or {}
            v = q.get("v")
            rows.append({
                "key": key, "label": f["label"], "text": value_text(f, q), "detail": _detail(f, q),
                "readonly": bool(f["ro"]), "why": f["ro"] or "", "kind": f["kind"], "unit": f["unit"], "scale": f["scale"],
                "dec": f["dec"], "step": f["step"], "lo": f["lo"], "hi": f["hi"],
                "v": (float(v) if isinstance(v, (int, float)) else (list(v) if isinstance(v, list) else v)),
                "range": q.get("range"), "src": q.get("src"), "edited": bool(q.get("edited")),
            })
        branches.append({"id": bid, "label": blabel, "rows": rows})
    return {"id": doc["id"], "name": doc["name"], "builtin": bool(doc.get("builtin")), "parts": doc.get("parts", {}),
            "based_on": doc.get("based_on", ""), "branches": branches,
            "presets": presets_view()}


def presets_view() -> Dict[str, list]:
    """기종 고르기 줄마다 고를 것들: {name, rows: {딸린 줄 키: {v, range, text, detail}}} -- 앱은 고른 것의 딸린 줄을 그대로 보여 줌."""
    def rows_of(sec: str, values: dict) -> dict:
        out = {}
        for k, q in values.items():
            f = FIELDS.get(f"{sec}.{k}")
            if f is None:
                continue
            v = q.get("v")
            out[f["key"]] = {"v": (float(v) if isinstance(v, (int, float)) else v), "range": q.get("range"),
                             "text": value_text(f, q), "detail": _detail(f, q)}
        return out
    comp = [{"name": p["name"], "range": p["range"],
             "rows": rows_of("compute", {"inference": _q(None, "s", "assumed", p["ref"], status="not_identified", rng=p["range"])})}
            for p in COMPUTE_PRESETS]
    out = {"compute.model": comp}
    for key in PART_FILES:
        sec = key.split(".")[0]
        lst = []
        for p in parts(key):
            rows = rows_of(sec, lidar_noise_tables(lidar_part_values(p), p["name"]) if sec == "lidar" else (p.get("values") or {}))
            imu = p.get("imu") if sec == "lidar" else None
            if imu:                                  # 3D LiDAR 내장 IMU: 함께 바뀌는 IMU 줄도 보여 줌
                iv = dict(imu.get("values") or {})
                if imu.get("mount"):
                    iv["mount"] = dict(imu["mount"], frame="lidar")
                rows.update(rows_of("imu", iv))
                rows["imu.model"] = {"v": imu["name"], "range": None, "text": imu["name"], "detail": [["출처", SOURCES["spec"]]]}
            lst.append({"name": p["name"], "rows": rows})
        out[key] = lst
    return out


# ------------------------------------------------------------------ 드라이버 호환(설계서 §3.4)
def sensor_of(doc: dict) -> dict:
    g = lambda k: (_get(doc, k) or {}).get("v")
    return {"kind": str(g("lidar.kind") or "2d"),
            "beams": int(g("lidar.beams")), "fov_deg": float(g("lidar.fov")) * 180 / math.pi, "rate_hz": float(g("lidar.rate")),
            "range_max_m": float(g("lidar.range_max")), "mount_x_m": float(g("lidar.mount_x")),
            "mount_z_m": float(g("lidar.mount_z")), "pitch_deg": float(g("lidar.mount_pitch")) * 180 / math.pi,
            "yaw_deg": float(g("lidar.mount_yaw")) * 180 / math.pi, "control_rate_hz": float(g("compute.control_rate"))}


def check_driver(doc: dict, driver: dict) -> dict:
    """{level: ok | adapt | warn | no, reasons: [문장]}. no = 고를 수 없음(학습 때와 센서 규격이 다름), warn = 달릴 수 있으나
    학습 범위 밖, adapt = 달릴 수 있고 센서를 바꿔 읽음(3D 차의 FTG: 수평 단면 -> 2D 부채꼴, server/scan_slice.py)."""
    from . import scan_slice as SL
    req = driver.get("requires") or {}
    s = sensor_of(doc)
    no, warn, adapt = [], [], []
    lid = req.get("lidar") or {}
    if req.get("control_rate_hz") and abs(s["control_rate_hz"] - float(req["control_rate_hz"])) > 1e-6:
        no.append(f"제어 주기 {req['control_rate_hz']:g} Hz로 학습함(지금 {s['control_rate_hz']:g} Hz)")
    # (M6-S 2단계) 2D / 3D: 요구 사항에 kind가 없으면 2D(지금 드라이버는 모두 2D 스캔을 읽음)
    k_req = str(lid.get("kind") or "2d").lower()
    kind_ok = k_req == s["kind"]
    # (M6-S 3단계) 방위로 읽는 기준선(FTG)은 3D 차에서 수평 단면을 2D 부채꼴로 받아 달림. 학습된 드라이버는 그대로 거절
    if not kind_ok and k_req == "2d" and s["kind"] == "3d" and SL.can_slice(driver):
        adapt.append(SL.slice_reason())
    elif not kind_ok:
        if k_req == "2d":
            no.append(f"2D {int(lid['beams'])}빔으로 학습함(지금 3D)" if lid.get("beams") else "2D LiDAR용(지금 3D)")
        else:
            no.append("3D LiDAR로 학습함(지금 2D)")
    if kind_ok and lid.get("adapt", "none") == "none":
        if lid.get("beams") and s["beams"] != int(lid["beams"]):
            no.append(f"빔 {int(lid['beams'])}개로 학습함(지금 {s['beams']})")
        if lid.get("fov_deg") and abs(s["fov_deg"] - float(lid["fov_deg"])) > 0.5:
            no.append(f"시야 {float(lid['fov_deg']):g}°로 학습함(지금 {s['fov_deg']:.0f}°)")
        if lid.get("rate_hz") and abs(s["rate_hz"] - float(lid["rate_hz"])) > 1e-6:
            no.append(f"주기 {float(lid['rate_hz']):g} Hz로 학습함(지금 {s['rate_hz']:g} Hz)")
    if lid.get("range_max_m") and abs(s["range_max_m"] - float(lid["range_max_m"])) > 1e-6:
        warn.append(f"거리 {float(lid['range_max_m']):g} m로 학습함(지금 {s['range_max_m']:g} m)")
    for k, name, unit in (("mount_x_m", "장착 위치", "m"), ("mount_z_m", "장착 높이", "m"), ("pitch_deg", "장착 기울기", "°"),
                          ("yaw_deg", "장착 방향", "°")):
        r = lid.get(k)
        if r is None:
            continue
        lo, hi = (float(r[0]), float(r[1])) if isinstance(r, (list, tuple)) else (float(r) - 1e-4, float(r) + 1e-4)
        if not (lo - 1e-9 <= s[k] <= hi + 1e-9):
            span = f"{lo:g}~{hi:g}" if hi - lo > 1e-3 else f"{(lo + hi) / 2:g}"
            warn.append(f"{name} {span} {unit}로 학습함(지금 {s[k]:.3g} {unit})")
    return {"level": "no" if no else ("warn" if warn else ("adapt" if adapt else "ok")), "reasons": no + warn + adapt}


def compat_table(doc: dict, drivers: List[dict]) -> Dict[str, dict]:
    return {d["id"]: check_driver(doc, d) for d in drivers}
