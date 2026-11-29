"""본선 세션(M7-A, 1대1): 차 두 대가 한 시뮬에서 달린다. 엔진(감싼 실행기, `engine.Engine(cars=2)`) + 차마다 계시(자기
출발선) + 차끼리 접촉 기록(누가 누구를 얼마나 세게) + 승자 판정(`race_rules`) + 기록(결과 json, 제어 주기 기록 npz).

규칙과 가정은 `race_rules.py` 머리말. 여기서는 세션을 짓는 길만:

차·드라이버 배치(행 0 = 내 차 A, 행 1 = 상대 B; 시뮬의 한 경주, 두 차는 서로의 LiDAR에 보이고 서로 닿는다)
  - 시뮬은 학습된 드라이버 하나의 저장 파일로 짓는다(관측 계약·추종기). 학습된 드라이버가 모는 행은 그 정책이 자기 행의
    관측(자기 스캔·자기 오도메트리)으로 몬다(두 행 모두 정책 행 = `self` 슬롯).
  - 학습되지 않은 드라이버(Follow-the-Gap, HYU_WS)가 모는 행은 외부 드라이버로 덮는다: 행 0은 실행기의 '내 차' 길
    (`F1VecEnv.set_ego_driver`), 행 1은 같은 일을 슬롯 1에(`install_slot_driver`, set_ego_driver를 그대로 옮김).
    외부 드라이버는 자기 행의 스캔·오도메트리만 받는다(`F1VecEnv._external_commands`: lr.scan[rows]; HYU_WS는 자기 행의
    스캔 + MCL 대역(참 자세 + 오차 모형)). 상대 차의 참 위치는 아무 드라이버에도 가지 않는다.
  - 학습된 드라이버 둘이 서로 다른 저장 파일이면 이번 단계에서는 거절(한 세션에 정책 하나: 다음 단계).
  - 이상 실행·차의 응답(학습된 드라이버만 해당)은 정책 행에만: 외부 드라이버 행이 정책의 이상 명령으로 덮이지 않게
    `env.ideal_learner = False`, `env.ideal_extra = 정책 행`(`F1VecEnv._ideal_mask`).
  - 차가 서로 다르면: 차 A의 값으로 시뮬을 짓고, 차 B의 값 중 시뮬이 차마다 따로 가진 값(`sim.P`의 열)은 행 1에 쓴다
    (리셋마다 다시). 차마다 따로 둘 수 없는 값(LiDAR 빔 수·시야·종류, 차체 크기, 제어 주기 ...)이 다르면 거절.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from . import race_rules as RR
from .library import Library, LibraryError
from .quali import (Gate, Progress, QualiSession, RESULTS, SpecError, _json_default, gate_ok, lane_half_widths,
                    resolve_boxes, resolve_spec)
from .rules import QualiScorer, describe_rules

FORMAT = "head_to_head"
CAR_NAMES = ("내 차", "상대")
#: 차마다 따로 둘 수 없는 시뮬 값(차 B가 다르면 거절): 시뮬 한 벌이 하나만 가진 것
NOT_PER_ROW = {"n_beams", "fov", "range_max", "rate", "kind", "pattern", "channels", "fov_v_min", "fov_v_max",
               "length", "width", "occlusion", "sensor_clock", "control_rate", "min_range"}


# ------------------------------------------------------------------ 구성
def resolve_race_spec(lib: Library, spec: dict) -> dict:
    """본선 구성: 예선 구성(코스·내 드라이버·내 차·규칙·실행·시간·상자) + 상대 드라이버(driver_b)·상대 차(car_b)·목표 바퀴(laps)."""
    from . import cars as CARS
    r = resolve_spec(lib, spec, formats=(FORMAT,))
    try:
        if r["car"] is None:
            r["car"] = CARS.default()
        drv_b = lib.get("driver", spec.get("driver_b") or r["driver"]["id"])
        car_b = CARS.get(str(spec["car_b"])) if spec.get("car_b") else r["car"]
    except LibraryError as exc:
        raise SpecError(str(exc)) from exc
    chk = CARS.check_driver(car_b, drv_b)
    if chk["level"] == "no":
        raise SpecError(f"{drv_b['name']}는 {car_b['name']}로 달릴 수 없습니다: " + "; ".join(chk["reasons"]))
    learned = [d for d in (r["driver"], drv_b) if d["kind"] == "learned"]
    if len(learned) == 2 and os.path.expanduser(learned[0]["checkpoint"]["path"]) != \
            os.path.expanduser(learned[1]["checkpoint"]["path"]):
        raise SpecError(f"학습된 드라이버 둘({learned[0]['name']}, {learned[1]['name']})은 아직 한 세션에서 달릴 수 없습니다. "
                        "같은 드라이버끼리이거나 한쪽이 학습되지 않은 드라이버면 됩니다.")
    win = dict(r["rules"].get("win") or {})
    laps = spec.get("laps")
    laps = int(laps) if laps not in (None, "") else int(win.get("first_to_laps", 10))
    if laps < 1:
        raise SpecError(f"목표 바퀴 {laps}는 1 이상이어야 합니다")
    if not learned:
        r["exec"] = "real"
    if not spec.get("plan_limits"):
        r["plan_limits"] = "trained" if learned else "car"
    r.update(driver_b=drv_b, car_b=car_b, laps=laps, tie_m=float(win.get("tie_within_m", 0.5)))
    return r


def baseline_ego(driver: dict, seed: int = 0) -> dict:
    """학습되지 않은 드라이버의 실행기 '내 차' 구성(예선 `QualiSession.__init__`과 같은 읽기). seed: HYU_WS의 MCL 오차 씨앗"""
    bl = driver.get("baseline") or {}
    st = bl.get("setting") or {}
    opts = dict(bl.get("options") or {})
    if st.get("from") == "baseline_settings":
        from ..learn import baseline_settings as BS
        found = BS.lookup(st.get("track", ""), bl.get("kind", "ftg"), solo=bool(st.get("solo", True)))
        opts = dict((found or {}).get("options") or {})
    if bl.get("kind") == "hyu_ws":
        opts.setdefault("seed", int(seed))
    return {"kind": bl.get("kind", "ftg"), "options": opts, "tuned": False}


def build_external(env, ego: dict, track_name: str):
    """학습되지 않은 드라이버 객체(실행기의 `learn.common.build_ego_driver`와 같은 길; HYU_WS는 엔진이 감싸는 길과 같은 함수)."""
    if ego["kind"] == "hyu_ws":
        from ..drivers.hyu_ws.driver import build_ego as _hyu
        return _hyu(env, {"kind": "hyu_ws", "options": dict(ego.get("options") or {})}, track_name)
    from ..learn import common as C
    return C.build_ego_driver(env, ego["kind"], "", dict(ego.get("options") or {}))


def install_slot_driver(env, slot: int, drv) -> None:
    """외부 드라이버를 그리드 슬롯 `slot`의 차들에(코어 `F1VecEnv.set_ego_driver`(슬롯 0)를 다른 슬롯에 그대로 옮긴 것; 읽기만)."""
    import torch
    rows = torch.nonzero(env.slot == slot).flatten()
    env.external_slot_rows[slot] = rows
    env.external_drivers[slot] = drv
    env.external_driven.index_fill_(0, rows, True)
    env._all_external = bool(env.external_driven.all())
    env.ext_mask.index_fill_(0, rows, False)
    env._ext_ids.difference_update(int(i) for i in rows.tolist())
    if hasattr(drv, "rows"):
        drv.rows = rows


def car_row_overrides(cfg_a: Dict[str, dict], cfg_b: Dict[str, dict], p_names) -> Dict[str, float]:
    """차 B가 차 A와 다른 값 중 행 1에 따로 쓸 것 {sim.P 이름: 값}. 시뮬이 차마다 따로 둘 수 없는 값이 다르면 SpecError."""
    out: Dict[str, float] = {}
    bad = []
    keys = {(g, k) for g, kv in cfg_a.items() for k in kv} | {(g, k) for g, kv in cfg_b.items() for k in kv}
    for g, k in sorted(keys):
        va, vb = (cfg_a.get(g) or {}).get(k), (cfg_b.get(g) or {}).get(k)
        if va == vb:
            continue
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(vb, bool) \
                and abs(float(va) - float(vb)) <= 1e-9 * max(1.0, abs(float(va))):
            continue
        if k in NOT_PER_ROW or k not in p_names or not isinstance(vb, (int, float)) or isinstance(vb, bool):
            bad.append(f"{g}.{k}")
            continue
        out[k] = float(vb)
    if bad:
        raise SpecError("두 차가 한 시뮬에서 달리려면 다음 값이 같아야 합니다(시뮬이 차마다 따로 둘 수 없음): " + ", ".join(bad))
    return out


def snap_line_s(sim, track, want_s: float, L: float, max_shift: float = 5.0) -> float:
    """want_s(시뮬 중심선 s)에서 가장 가까운, 곧고(앞뒤 1.5 m 방향 차이 < 15°) 계시선 양끝이 벽에 닿는 자리의 s.
    `quali.place_gate_s`와 같은 기준을 시뮬 중심선 위에서 잰다(예선은 지도 중심선 배열에서 잼). 없으면 want_s."""
    import torch
    dev = sim.device
    tid = torch.zeros(1, dtype=torch.long, device=dev)

    def pose(sv):
        xy, yaw = sim.track.pose_at_s(torch.tensor([sv % L], device=dev), tid)
        return float(xy[0, 0]), float(xy[0, 1]), float(yaw[0])
    for k in range(int(max_shift / 0.25) + 1):
        for sv in ((want_s + k * 0.25), (want_s - k * 0.25)):
            x, y, yaw = pose(sv)
            _, _, y1 = pose(sv - 1.5)
            _, _, y2 = pose(sv + 1.5)
            if abs((y2 - y1 + math.pi) % (2 * math.pi) - math.pi) > math.radians(15):
                continue
            if gate_ok(track, x, y, yaw) is None:
                continue
            return float(sv % L)
    return float(want_s % L)


# ------------------------------------------------------------------ 차 한 대의 계시
class RaceCar:
    """한 차의 계시: 자기 출발선 + 구간선(계시선, 예선과 같은 `Gate`), 예선 채점기(바퀴·구간·접촉·무충돌), 경주 거리, 스핀."""

    def __init__(self, idx: int, rules: dict, L: float, line_s: float, sector_s: List[float], gates: List[Gate]):
        self.idx = idx
        self.rules = rules
        self.L = float(L)
        self.line_s = float(line_s)            # 시뮬 중심선 s
        self.sector_s = list(sector_s)         # 자기 출발선 기준
        self.gates = gates
        self.reset()

    def reset(self) -> None:
        self.scorer = QualiScorer(self.rules, self.L, self.sector_s)
        self.sectors_passed = 0
        self.finish_t: Optional[float] = None
        self.spins: List[dict] = []
        self._spin_last_t = -1e9
        self.dist: Optional[RR.RaceDistance] = None
        self.prog: Optional[Progress] = None

    @property
    def laps(self) -> int:
        return len(self.scorer.laps)

    @property
    def d(self) -> float:
        return self.dist.d if self.dist is not None else 0.0


# ------------------------------------------------------------------ 세션
class RaceSession(QualiSession):
    format = FORMAT

    def __init__(self, lib: Library, spec: dict, device: str, stage: Optional[Callable[[str, str], None]] = None,
                 courses=None):
        from .courses import Courses
        from . import boxes as BX
        from . import cars as CARS
        self.lib = lib
        self.courses = courses or Courses(lib)
        self.spec_in = dict(spec)
        self.r = resolve_race_spec(lib, spec)
        self.stage = stage or (lambda a, b: None)
        r = self.r
        course = r["course"]
        self.drivers = [r["driver"], r["driver_b"]]
        self.car_docs = [r["car"], r["car_b"]]
        self.stage("layout", "상자 배치")
        track_for_layout = self.courses.track(course)
        lay = resolve_boxes(lib, course, r["boxes"], track_for_layout)
        self.layout = lay
        self.track0 = track_for_layout
        behind_m = float((r["rules"].get("start") or {}).get("behind_m", 1.0))
        self.behind_m = behind_m
        self.offset_frac = float((r["rules"].get("start") or {}).get("offset_lap_frac", 0.5))
        self.start = self.courses.start(course, behind_m)
        self.start_s = float(self.start["s"])
        self.box_times = BX.resolve_times(lay["boxes"], r["remove_at_s"], r["duration_s"])
        self.alive = [BX.alive_at(b, 0.0) for b in self.box_times]
        try:
            self.box_check = self.courses.checker(course, behind_m).check(lay["boxes"]) if lay["boxes"] else \
                {"status": "ok", "problems": []}
        except Exception as exc:
            self.box_check = {"status": "unknown", "problems": [], "error": str(exc)}
        # 시뮬을 지을 저장 파일과 행마다 드라이버
        self.policy_rows = [i for i in (0, 1) if self.drivers[i]["kind"] == "learned"]
        self.external_rows = [i for i in (0, 1) if i not in self.policy_rows]
        if self.policy_rows:
            ckpt = os.path.expanduser(self.drivers[self.policy_rows[0]]["checkpoint"]["path"])
        else:
            ckpt = os.path.expanduser(self.drivers[0].get("host_checkpoint") or "")
        if not os.path.isfile(ckpt):
            raise SpecError(f"{self.drivers[self.policy_rows[0] if self.policy_rows else 0]['name']}: 저장 파일이 이 PC에 없습니다")
        self.egos = [None if d["kind"] == "learned" else baseline_ego(d, seed=7 * i) for i, d in enumerate(self.drivers)]
        self.car_cfgs, self.car_rts = [], []
        for doc in self.car_docs:
            cfg, rt = CARS.compose(doc)
            self.car_cfgs.append(cfg)
            self.car_rts.append(rt)
        self.car_cfg, self.car_rt = self.car_cfgs[0], self.car_rts[0]
        from ..params import Config
        from ..randomization import ParamSet
        p_names = set()
        for g in ParamSet.GROUPS:
            from dataclasses import fields
            dc = getattr(Config(), g)
            p_names |= {f.name for f in fields(dc) if isinstance(getattr(dc, f.name), (int, float))
                        and not isinstance(getattr(dc, f.name), bool)}
        self.row1_params = car_row_overrides(self.car_cfgs[0], self.car_cfgs[1], p_names)
        self.id = time.strftime("%Y%m%d-%H%M%S") + f"-h2h-{self.drivers[0]['id']}-{self.drivers[1]['id']}"
        from .engine import Engine
        self.stage("engine", "세션 만들기")
        self.engine = Engine(ckpt=ckpt, track=course["track"], device=device, exec_mode=r["exec"], ego=self.egos[0],
                             profile=None, car_overrides=self.car_cfgs[0], boxes=lay["boxes"], initial_alive=self.alive,
                             start_behind_m=behind_m, start_xy=(self.start["x"], self.start["y"]), stage=self.stage,
                             lut_neutral=r["steer_table"] == "neutral", plan_limits=r["plan_limits"], cars=2,
                             opp_line=self._pick_opp_line)
        eng = self.engine
        env = eng.env
        # 상대 행의 드라이버(학습되지 않은 드라이버면 외부 드라이버로 덮음)
        self.ext_drivers: Dict[int, Any] = {}
        if 1 in self.external_rows:
            drv = build_external(env, self.egos[1], eng.track.name if hasattr(eng.track, "name") else course["track"])
            install_slot_driver(env, 1, drv)
            self.ext_drivers[1] = drv
        if 0 in self.external_rows:
            self.ext_drivers[0] = env.external_drivers.get(0)
        eng.session["policy_idle"] = not bool((env.learner & ~env.external_driven).any())
        # 이상 실행·차의 응답: 정책 행만
        if getattr(env, "ideal_cmd", None) is not None and self.external_rows:
            import torch
            env.ideal_learner = False
            env.ideal_extra = torch.zeros(env.B, dtype=torch.bool, device=env.device)
            if self.policy_rows:
                env.ideal_extra[self.policy_rows] = True
        self.sends_plan = [str((d.get("output") or {}).get("kind", "plan")) != "direct" for d in self.drivers]
        eng.worker._overlay["plan"] = bool(self.sends_plan[0])
        self.focus = 0
        self.car_check, self.delay = None, None
        self._apply_cars_after_build()
        self.stage("geometry", "코스 그리기")
        from . import course_geometry as CG
        dd = float((course.get("duct_diameter") or {}).get("v", 0.30))
        self.geom = CG.build(eng.track, duct_diameter=dd, n_sectors=int(course.get("sectors", 3)))
        self.L = Progress(eng.track.centerline).L
        self.L_sim = float(eng.L)
        nsec = int(course.get("sectors", 3))
        self.cars: List[RaceCar] = []
        for i in (0, 1):
            line_s = float(eng.line_s[i])
            secs = []
            for k in range(1, nsec):
                want = (line_s + self.L_sim * k / nsec) % self.L_sim
                got = snap_line_s(eng.sim, eng.track, want, self.L_sim)
                secs.append((got - line_s) % self.L_sim)
            gates = self._gates_at(line_s, secs)
            self.cars.append(RaceCar(i, r["rules"], self.L, line_s, secs, gates))
        self.gates = self.cars[0].gates
        self.sector_s = self.cars[0].sector_s
        g_b = self.cars[1].gates[0].as_dict(0, 0.0)
        g_b["car"] = 1
        self.geom["sectors"] = [g_b] + [dict(g.as_dict(k, ([0.0] + self.sector_s)[k]), car=0)
                                        for k, g in enumerate(self.gates)]
        # 상대 출발 자리와 겹치는 상자(내 출발 자리는 위 검사가 본다)
        self.box_check = self._check_b_start(lay["boxes"], self.box_check)
        self.boxes = [{"i": b["i"], "x": float(b["x"]), "y": float(b["y"]), "yaw": float(b["yaw"]), "w": float(b["w"]),
                       "d": float(b["d"]), "h": float(b["h"]), "cx": 0.0, "cy": 0.0, "on": float(b["on"]),
                       "off": b["off_t"], "style": "cardboard_box"} for b in self.box_times]
        self.check = eng.applied_check()
        self.lidar3d = getattr(eng.sim.lidar, "elevations", None) is not None
        self._pts3_sent = -1
        if self.lidar3d:
            eng.sim.lidar.keep_points = True
        self.restart()

    # ------------------------------------------------------------------ 짓기 도움
    def _pick_opp_line(self, eng) -> float:
        """상대 출발선(시뮬 s): 내 출발선에서 규칙의 offset_lap_frac(반 바퀴) 앞, 곧고 계시선을 놓을 수 있는 자리."""
        L = float(eng.sim.track.length[0])
        return snap_line_s(eng.sim, eng.track, eng.start_s + self.offset_frac * L, L)

    def _gates_at(self, line_s: float, sector_s: List[float]) -> List[Gate]:
        import torch
        tr = self.engine.sim.track
        out = []
        for srel in [0.0] + list(sector_s):
            xy, yaw = tr.pose_at_s(torch.tensor([(line_s + srel) % self.L_sim], device=self.engine.sim.device),
                                   torch.zeros(1, dtype=torch.long, device=self.engine.sim.device))
            x, y, a = float(xy[0, 0]), float(xy[0, 1]), float(yaw[0])
            wl, wr = lane_half_widths(self.engine.track, x, y, a)
            out.append(Gate(x, y, a, wl, wr))
        return out

    def _check_b_start(self, boxes: List[dict], chk: dict) -> dict:
        """상대 출발 자리(선 1 m 뒤, 차 길이 + 0.1 m × 차 폭 + 여유)와 겹치는 상자를 '출발 자리'로 더한다."""
        if not boxes:
            return chk
        from .boxes import CAR_MARGIN, _sat_overlap, corners
        g = self.cars[1].gates[0]
        yaw = math.atan2(g.t[1], g.t[0])
        sx, sy = g.c[0] - self.behind_m * math.cos(yaw), g.c[1] - self.behind_m * math.sin(yaw)
        cd = self.courses.car_dims()
        fp = corners({"x": sx, "y": sy, "yaw": yaw, "w": float(cd["length"]) + 0.10, "d": float(cd["width"]) + 2 * CAR_MARGIN})
        chk = json.loads(json.dumps(chk, default=_json_default))
        probs = chk.setdefault("problems", [])
        hit = False
        for i, b in enumerate(boxes):
            if _sat_overlap(corners(b), fp):
                hit = True
                probs.append({"i": i, "kinds": ["start_b"], "text": "상대 출발 자리"})
        if hit:
            chk["status"] = "blocked"
        return chk

    def _apply_cars_after_build(self) -> None:
        """예선 `_apply_car_after_build`와 같은 일 + 차 B의 행 1 값 + 차마다 관측 쪽 지연."""
        import torch
        from . import cars as CARS
        from .race_delay import RaceDelays
        eng = self.engine
        sim = eng.sim
        mx = (self.car_cfgs[0].get("lidar") or {}).get("mount_x")
        if mx is not None and abs(float(sim.P["mount_x"][0]) - float(mx)) > 1e-9:
            eng.env.cfg.lidar.mount_x = float(mx)
            sim.params.set_all("mount_x", float(mx))
        if self.row1_params:
            ps = sim.params
            vals = dict(self.row1_params)

            def write_row1():
                for k, v in vals.items():
                    ps.P[k][1] = float(v)
            write_row1()
            orig = ps.resample

            def resample(env_ids, _o=orig):                     # 리셋이 무작위 값을 다시 뽑아도 행 1은 차 B의 값
                _o(env_ids)
                write_row1()
            ps.resample = resample
        self.car_check = [CARS.applied_check(sim, self.car_cfgs[0])]
        chk_b = {"checked": 0, "same": 0, "differs": []}
        for g, kv in self.car_cfgs[1].items():
            for k, v in kv.items():
                if k in sim.P and isinstance(v, (int, float)) and not isinstance(v, bool):
                    got = float(sim.P[k][1])
                    chk_b["checked"] += 1
                    if abs(got - float(v)) <= 1e-5 * max(1.0, abs(float(v))):
                        chk_b["same"] += 1
                    else:
                        chk_b["differs"].append({"key": f"{g}.{k}", "car": float(v), "sim": got})
        self.car_check.append(chk_b)
        seed = int(sum(ord(c) for c in self.id))
        parts = {i: (self.car_rts[i] or {}).get("obs_delay") or {} for i in (0, 1)}
        d = RaceDelays(eng, parts, self.policy_rows, self.external_rows, seed=seed)
        self.delay = d if d.active else None

    def delay_info(self) -> dict:
        rt = [{k: [round(1000 * v[0], 2), round(1000 * v[1], 2)] for k, v in ((self.car_rts[i] or {}).get("obs_delay") or {}).items()}
              for i in (0, 1)]
        return {"car_ms": rt, "installed": self.delay.stats() if self.delay is not None else None}

    # ------------------------------------------------------------------ 세션 시계
    def restart(self) -> None:
        from . import boxes as BX
        self.alive = [BX.alive_at(b, 0.0) for b in self.box_times]
        self.engine.initial_alive = list(self.alive)
        self.engine.reset()                     # 외부 드라이버의 상태(MCL·추적·상태기계)는 env 리셋이 그 행만 되돌린다
        rows = self.engine.last_rows
        for c in self.cars:
            c.reset()
            c.prog = Progress(self.engine.track.centerline)
            st = rows[c.idx]
            st["s"] = c.prog.locate(st["x"], st["y"])
            g = c.gates[0]
            s_line = Progress(self.engine.track.centerline).locate(float(g.c[0]), float(g.c[1]))
            c.dist = RR.RaceDistance(self.L, s_line, st["s"])
        self.events: List[dict] = []
        self.done = False
        self.removed_at: Optional[float] = None
        self.verdict: Optional[dict] = None
        self.car_contacts: List[dict] = []
        self._car_in_contact = False
        self.prev_rows = rows
        self.log: Dict[str, list] = {k: [] for k in ("t", "x", "y", "yaw", "v", "steer", "cmd_steer", "cmd_v", "s", "d",
                                                     "counts", "c_kind", "c_sev", "car_hit", "car_sev", "boxes_on")}
        self._log(rows)
        self.wall_steps: List[float] = []

    def _log(self, rows: List[dict]) -> None:
        for k in self.log:
            if k == "t":
                self.log[k].append(rows[0]["t"])
            elif k == "boxes_on":
                self.log[k].append(bool(self.engine.boxes_on))
            elif k == "d":
                self.log[k].append([c.d for c in self.cars])
            elif k == "counts":
                self.log[k].append(np.stack([np.asarray(r["counts"], np.float32) for r in rows]))
            else:
                self.log[k].append([r[k] for r in rows])

    @property
    def t(self) -> float:
        return float(self.engine.last["t"])

    def step(self) -> List[dict]:
        """한 제어 주기. 새 사건 목록(바퀴·구간·접촉·차끼리 접촉·상자·목표 바퀴·경주 끝)."""
        if self.done:
            return []
        evs: List[dict] = []
        if self.box_times:
            from . import boxes as BX
            want = [BX.alive_at(b, self.t) for b in self.box_times]
            for j, b in enumerate(self.box_times):          # 놓일 자리에 어느 차든 있으면 비킬 때까지 기다림
                if want[j] and not self.alive[j] and any(
                        math.hypot(b["x"] - st["x"], b["y"] - st["y"]) < 0.6 for st in self.engine.last_rows):
                    want[j] = False
            if want != self.alive:
                went_off = [j for j in range(len(want)) if self.alive[j] and not want[j]]
                came_on = [j for j in range(len(want)) if want[j] and not self.alive[j]]
                self.engine.set_alive(want)
                self.alive = want
                for j in came_on:
                    evs.append({"type": "box_on", "t": self.t, "i": j})
                for j in went_off:
                    evs.append({"type": "box_off", "t": self.t, "i": j})
                if went_off:
                    self.removed_at = self.t
                    evs.append({"type": "boxes_removed", "t": self.t, "n": len(went_off), "left": sum(want)})
        a = time.perf_counter()
        prev_rows = self.engine.last_rows
        self.engine.step()
        rows = self.engine.last_rows
        self.wall_steps.append(time.perf_counter() - a)
        for c in self.cars:
            st = rows[c.idx]
            st["s"] = c.prog.locate(st["x"], st["y"])
            c.dist.update(st["s"])
        for c in self.cars:
            evs += self._timing(c, prev_rows[c.idx], rows[c.idx])
        evs += self._contacts(rows)
        for c in self.cars:
            ev = self._spin(c, rows[c.idx])
            if ev is not None:
                evs.append(ev)
        self._log(rows)
        # 목표 바퀴: 먼저 채운 차가 나오면 끝
        fin = [c.finish_t for c in self.cars]
        if any(f is not None for f in fin):
            self._finish(evs, "laps")
        elif self.t >= self.r["duration_s"] - 1e-9:
            self._finish(evs, "time")
        self.events += evs
        return evs

    def _finish(self, evs: List[dict], why: str) -> None:
        v = RR.decide([c.laps for c in self.cars], [c.d for c in self.cars], [c.finish_t for c in self.cars],
                      int(self.r["laps"]), tie_m=float(self.r["tie_m"]))
        self.verdict = dict(v, ended_by=why, t=self.t)
        self.done = True
        evs.append(dict({"type": "race_end", "t": self.t, "laps": [c.laps for c in self.cars],
                         "dist": [round(c.d, 2) for c in self.cars]}, **{k: v_ for k, v_ in v.items()}))
        evs.append({"type": "session_end", "t": self.t, "ended_by": why})

    def _timing(self, c: RaceCar, prev: dict, st: dict) -> List[dict]:
        """예선 `QualiSession.step`의 계시선 통과 그대로, 차마다 자기 계시선으로. 목표 바퀴를 채우면 finish."""
        evs: List[dict] = []
        dt = st["t"] - prev["t"]
        p0, p1 = (prev["x"], prev["y"]), (st["x"], st["y"])
        hits = []
        for k, g in enumerate(c.gates):
            x = g.cross(p0, p1)
            if x is not None and x[0] > 0:
                hits.append((x[1], k))
        sc = c.scorer
        for f, k in sorted(hits):
            tc = prev["t"] + f * dt
            if k == 0:
                if sc.t_lap0 is None:
                    sc.on_cross(tc, self.engine.boxes_on)
                    c.sectors_passed = 0
                    evs.append({"type": "timing_start", "t": tc, "car": c.idx})
                elif c.sectors_passed >= len(c.sector_s):
                    done = sc.on_cross(tc, self.engine.boxes_on)
                    c.sectors_passed = 0
                    lv = sc.live()
                    evs.append({"type": "lap", "car": c.idx, "t": tc, "lap": done.n, "time": done.time,
                                "clean": done.clean(sc.breaks_on), "contacts": done.contacts, "hard": done.hard,
                                "sectors": done.sectors, "is_best": abs(done.time - (sc.best_lap or -1)) < 1e-9,
                                "clean_streak": lv["clean_streak"], "best_streak": lv["best_streak"],
                                "of": int(self.r["laps"])})
                    if c.finish_t is None and done.n >= int(self.r["laps"]):
                        c.finish_t = tc
                        evs.append({"type": "finish", "car": c.idx, "t": tc, "laps": done.n})
            elif sc.t_lap0 is not None and k == c.sectors_passed + 1:
                v = sc.on_sector(tc)
                c.sectors_passed = k
                if v is not None:
                    best = sc.best_sectors[k - 1] if k - 1 < len(sc.best_sectors) else None
                    evs.append({"type": "sector", "car": c.idx, "t": tc, "sector": k, "time": v, "best": best})
        return evs

    def _contacts(self, rows: List[dict]) -> List[dict]:
        """벽·상자 접촉은 차마다(예선과 같음). 차끼리 접촉은 한 번(두 차가 같은 주기에 함께 시작)으로 묶어 책임·세기를 적는다."""
        evs: List[dict] = []
        for c in self.cars:
            st = rows[c.idx]
            new = st["new"]
            for j, kind in enumerate((1, 2)):
                for _ in range(int(round(new[j]))):
                    ev = c.scorer.on_contact(st["t"], kind, float(st["c_sev"]), float(st["c_x"]) or st["x"],
                                             float(st["c_y"]) or st["y"],
                                             float(c.sector_s[c.sectors_passed - 1]) if c.sectors_passed else 0.0)
                    evs.append(dict(ev, type="contact", car=c.idx))
        onset = any(int(round(rows[i]["new"][2])) > 0 for i in (0, 1))
        hit_now = rows[0]["car_hit"] or rows[1]["car_hit"]
        if onset and not self._car_in_contact:
            evs.append(self._car_contact(rows))
        self._car_in_contact = bool(hit_now) or onset
        return evs

    def _car_contact(self, rows: List[dict]) -> dict:
        a, b = rows
        gap = RR.wrap_gap(b["s"] - a["s"], self.L)              # A에서 본 B의 호 간격(+ = B가 앞)
        sev = max(float(a["car_sev"]), float(b["car_sev"]))
        if sev <= 0.0:                                          # 세기를 잴 수 없었던 주기: 접촉 프레임의 가장 센 접촉(차일 때)
            sev = max([float(r["c_sev"]) for r in rows if int(r["c_kind"]) == 3] or [0.0])
        hard_mps = float((self.r["rules"].get("clean_lap") or {}).get("hard_mps", 1.0))
        fault = RR.at_fault(gap)
        if int(a["c_kind"]) == 3 and (a["c_x"] or a["c_y"]):
            x, y = float(a["c_x"]), float(a["c_y"])
        else:
            x, y = 0.5 * (a["x"] + b["x"]), 0.5 * (a["y"] + b["y"])
        rec = {"t": float(a["t"]), "kind": "car", "kind_label": "차", "severity": sev, "hard": bool(sev >= hard_mps),
               "graze": bool(sev < 0.10), "x": x, "y": y, "gap_m": round(gap, 3), "at_fault": fault,
               "fault_label": RR.fault_label(fault), "laps": [c.laps for c in self.cars],
               "speeds": [round(math.hypot(r["v"], r["vy"]), 2) for r in rows]}
        from .rules import severity_label
        rec["severity_label"] = severity_label(sev, hard_mps)
        for c in self.cars:                                     # 두 차 모두 그 바퀴는 무충돌이 아님(규칙의 kinds에 차가 있으면)
            ev = c.scorer.on_contact(rec["t"], 3, sev, x, y,
                                     float(c.sector_s[c.sectors_passed - 1]) if c.sectors_passed else 0.0)
            rec.setdefault("lap_of", []).append(ev["lap"])
            rec["counted"] = bool(ev["counted"])
        self.car_contacts.append(rec)
        return dict(rec, type="contact", car=-1, pair=True)

    def _spin(self, c: RaceCar, st: dict) -> Optional[dict]:
        beta = self.slip_deg(float(st["v"]), float(st["vy"]))
        sp = math.hypot(float(st["v"]), float(st["vy"]))
        if abs(beta) <= self.SPIN_BETA_DEG or sp <= self.SPIN_MIN_SPEED:
            return None
        new = st["t"] - c._spin_last_t >= self.SPIN_GAP_S
        c._spin_last_t = st["t"]
        if not new:
            return None
        lap = c.laps + 1 if c.scorer.t_lap0 is not None else 0
        sp_ = {"t": float(st["t"]), "x": float(st["x"]), "y": float(st["y"]), "beta_deg": round(beta, 1),
               "speed": round(sp, 2), "lap": lap, "car": c.idx}
        c.spins.append(sp_)
        return dict(sp_, type="spin", n=len(c.spins))

    # ------------------------------------------------------------------ 앱에 보낼 것
    def set_focus(self, car: int) -> None:
        self.focus = 1 if int(car) == 1 else 0
        self.engine.session["focus"] = self.focus
        self.engine.worker._overlay["plan"] = bool(self.sends_plan[self.focus])

    def labels(self) -> dict:
        r = self.r
        execs = {"real": "실차 방식", "ideal": "이상 실행", "response": "차의 응답"}
        exec_label = execs[r["exec"]] if self.policy_rows else "직접 명령"
        return {"course": r["course"]["name"], "driver": self.drivers[0]["name"], "driver_kind": self.drivers[0]["kind"],
                "driver_b": self.drivers[1]["name"], "driver_b_kind": self.drivers[1]["kind"],
                "driver_summary": self.drivers[0].get("summary", ""), "exec": r["exec"], "exec_label": exec_label,
                "physics": "", "car": self.car_docs[0]["name"], "car_id": self.car_docs[0]["id"],
                "car_b": self.car_docs[1]["name"], "car_b_id": self.car_docs[1]["id"],
                "plan_limits": {"trained": "학습한 차", "car": "이 차"}[r["plan_limits"]] if self.policy_rows else "",
                "steer_table": "서보 보정 없음" if r["steer_table"] == "neutral" else "서보 보정 두 번(고치기 전)",
                "rules": r["rules"]["name"], "rules_short": "본선", "format": FORMAT,
                "rules_line": describe_rules(r["rules"], r["duration_s"], len(self.boxes), r["remove_at_s"])
                + f" · {int(r['laps'])}바퀴",
                "laps_target": int(r["laps"]), "names": list(CAR_NAMES),
                "layout": self.layout.get("name", ""), "layout_status": self.box_check.get("status", "ok"),
                "walls": "매끄러운 판" if self.engine.facts()["walls"] == "smooth" else "격자"}

    def session_message(self) -> dict:
        m = super().session_message()
        r = self.r
        m["format"] = FORMAT
        m["laps_target"] = int(r["laps"])
        m["assumptions"] = list(RR.ASSUMPTIONS)
        m["starts"] = [self._start_dict(c) for c in self.cars]
        m["drivers"] = [{"id": d["id"], "name": d["name"], "kind": d["kind"],
                         "output": str((d.get("output") or {}).get("kind", "plan"))} for d in self.drivers]
        m["facts"]["car_check"] = self.car_check
        m["spec"].update(driver_b=self.drivers[1]["id"], car_b=self.car_docs[1]["id"], laps=int(r["laps"]),
                         car=self.car_docs[0]["id"])
        m["detail"]["driver_b"] = {"run": (self.drivers[1].get("checkpoint") or {}).get("run", ""),
                                   "path": os.path.expanduser((self.drivers[1].get("checkpoint") or {}).get("path", "")
                                                              or self.drivers[1].get("host_checkpoint", ""))}
        m["detail"]["row1_params"] = self.row1_params
        return m

    def _start_dict(self, c: RaceCar) -> dict:
        g = c.gates[0]
        return {"car": c.idx, "x": float(g.c[0]), "y": float(g.c[1]), "yaw": float(math.atan2(g.t[1], g.t[0])),
                "wl": g.wl, "wr": g.wr, "s_sim": c.line_s}

    def track_message(self) -> dict:
        m = super().track_message()
        m["starts"] = [self._start_dict(c) for c in self.cars]
        m["format"] = FORMAT
        return m

    def car_states(self, snap: Optional[dict] = None) -> List[dict]:
        out = []
        rows = self.engine.last_rows
        lead = self.cars[0].d - self.cars[1].d
        for c in self.cars:
            st = rows[c.idx]
            lv = c.scorer.live()
            sc = c.scorer
            lap_t = (st["t"] - sc.t_lap0) if sc.t_lap0 is not None else None
            sec_t = (st["t"] - sc.t_sector0) if sc.t_sector0 is not None else None
            d = {"id": c.idx, "x": st["x"], "y": st["y"], "yaw": st["yaw"], "v": st["v"], "vy": st["vy"], "wz": st["wz"],
                 "steer": st["steer"], "cmd_steer": st["cmd_steer"], "cmd_v": st["cmd_v"], "ax": st["ax"], "ay": st["ay"],
                 "s": st["s"], "lap": lv["laps"], "lap_t": lap_t, "sector_t": sec_t, "sector": len(lv["cur_sectors"]) + 1,
                 "last_lap": lv["last_lap"], "best_lap": lv["best_lap"], "clean_streak": lv["clean_streak"],
                 "best_streak": lv["best_streak"], "cur_clean": lv["cur_clean"], "contacts": lv["contacts_total"],
                 "contact": int(st["c_kind"]) > 0, "cur_sectors": lv["cur_sectors"], "best_sectors": lv["best_sectors"],
                 "driver": self.drivers[c.idx]["id"], "speed": math.hypot(float(st["v"]), float(st["vy"])),
                 "slip_deg": self.slip_deg(float(st["v"]), float(st["vy"])), "spins": len(c.spins),
                 # 본선: 경주 거리(자기 출발선부터), 목표 바퀴, 채운 시각, 이 차에서 본 간격(+ = 앞섬)
                 "d": round(c.d, 3), "of": int(self.r["laps"]), "finish_t": c.finish_t,
                 "gap_m": round(lead if c.idx == 0 else -lead, 3)}
            d["wf"], d["wr"] = self.engine.wheel_speeds(st)
            if snap is not None:
                roll = np.asarray(snap.get("roll", [0.0]))
                pitch = np.asarray(snap.get("pitch", [0.0]))
                d["roll"] = float(roll[c.idx]) if roll.size > c.idx else 0.0
                d["pitch"] = float(pitch[c.idx]) if pitch.size > c.idx else 0.0
            out.append(d)
        return out

    def car_state(self, snap: Optional[dict] = None) -> dict:
        return self.car_states(snap)[0]

    def race_info(self) -> dict:
        lead = self.cars[0].d - self.cars[1].d
        return {"laps_target": int(self.r["laps"]), "gap_m": round(lead, 3), "leader": 0 if lead >= 0 else 1,
                "laps": [c.laps for c in self.cars], "d": [round(c.d, 3) for c in self.cars], "focus": self.focus,
                "car_contacts": len(self.car_contacts), "verdict": self.verdict}

    def scan_message(self, snap: dict) -> dict:
        """보는 차(focus)의 스캔: 실행기 스냅숏은 그 행의 스캔이다(session focus). 자세는 그 행의 것."""
        st = self.engine.last_rows[self.focus]
        P_ = snap.get("P") or {}
        x, y, yaw = st["x"], st["y"], st["yaw"]
        mx, my = float(P_.get("mount_x", 0.0)), float(P_.get("mount_y", 0.0))
        rng = np.asarray(snap["scan"], np.float32)
        rng = np.where(np.isfinite(rng), rng, 0.0).astype(np.float32)
        msg = {"car": self.focus, "pose": [x + mx * math.cos(yaw) - my * math.sin(yaw),
                                           y + mx * math.sin(yaw) + my * math.cos(yaw), yaw + float(P_.get("mount_yaw", 0.0))],
               "ranges": rng, "hit": np.asarray(snap["scan_type"]).astype(np.uint8)}
        if self.focus == 0:
            fp = self._frame_poses(P_)
            if fp is not None:
                msg["pose"], msg["pose0"] = fp[0], fp[1]
                msg["t_frame"] = round(self.t - fp[2], 6)
            if getattr(self, "lidar3d", False):
                msg["kind"] = "3d"
                msg.update(self.points3(rng))
        return msg

    def plan_message(self, snap: dict) -> Optional[np.ndarray]:
        p = snap.get("plan")
        if p is None or not self.sends_plan[self.focus]:
            return None
        return np.asarray(p, np.float32)

    # ------------------------------------------------------------------ 결과
    def car_result(self, c: RaceCar) -> dict:
        res = c.scorer.result()
        res["spins"] = len(c.spins)
        res["spin_list"] = list(c.spins)
        res["kinds"] = sorted(c.scorer.kinds)                  # 바퀴 무충돌을 끊는 접촉 종류(규칙의 clean_lap.kinds)
        for lp in res.get("laps") or []:
            lp["spins"] = sum(1 for x in c.spins if x["lap"] == lp["n"])
        res.update(car=c.idx, name=CAR_NAMES[c.idx], driver=self.drivers[c.idx]["name"], driver_id=self.drivers[c.idx]["id"],
                   car_name=self.car_docs[c.idx]["name"], car_id=self.car_docs[c.idx]["id"], finish_t=c.finish_t,
                   dist_m=round(c.d, 3), laps_done=c.laps, start=self._start_dict(c),
                   at_fault=sum(1 for x in self.car_contacts if c.idx in x["at_fault"]),
                   at_fault_hard=sum(1 for x in self.car_contacts if c.idx in x["at_fault"] and x["hard"]))
        return res

    def result(self, measured: Optional[dict] = None) -> dict:
        if self.verdict is None:                               # 끝내기 전에 멈춤(나가기): 지금까지로 판정
            v = RR.decide([c.laps for c in self.cars], [c.d for c in self.cars], [c.finish_t for c in self.cars],
                          int(self.r["laps"]), tie_m=float(self.r["tie_m"]))
            self.verdict = dict(v, ended_by="stopped", t=self.t)
        r = self.r
        sm = self.session_message()
        cars = [self.car_result(c) for c in self.cars]
        names = [f"{CAR_NAMES[i]} · {self.drivers[i]['name']}" for i in (0, 1)]
        out = {"schema": "tenth.result/1", "id": self.id, "format": FORMAT, "time_base": "sim",
               "finished": bool(self.done), "t_end": self.t, "labels": self.labels(), "spec": sm["spec"],
               "detail": sm["detail"], "boxes": self.boxes, "remove_at_s": r["remove_at_s"], "removed_at": self.removed_at,
               "duration_s": r["duration_s"], "physics_check": self.check, "remove_ticks": sm["remove_ticks"],
               "box_check": self.box_check, "track_xy": self._track_xy(), "facts": self.engine.facts(),
               "measured": measured or {}, "laps_target": int(r["laps"]), "tie_m": float(r["tie_m"]), "verdict": self.verdict,
               "winner": self.verdict.get("winner"), "winner_text": RR.verdict_text(self.verdict, names),
               "margin_text": RR.margin_text(self.verdict, [c.d for c in self.cars]),
               "cars": cars, "car_contacts": list(self.car_contacts), "assumptions": list(RR.ASSUMPTIONS),
               "starts": sm["starts"], "scoring": []}
        # 기록 목록·예선 화면이 읽는 자리(내 차 기준): 점수·바퀴·접촉
        a = cars[0]
        out.update({k: a[k] for k in ("score", "score_hard_only", "laps", "n_laps", "n_clean", "best_clean_lap", "contacts",
                                      "contacts_counted", "contacts_hard", "breaks_on", "hard_mps", "spins", "spin_list",
                                      "streak_check", "best_streak_end_lap", "best_lap_boxes", "best_lap_no_boxes")})
        return out

    def _track_xy(self) -> dict:
        """달린 선(0.1 s마다): 두 차의 x, y와 그때의 바퀴 번호(계시 전 0). x, y, lap = 내 차(예선과 같은 자리), *_b = 상대."""
        t = np.asarray(self.log["t"], float)
        if len(t) == 0:
            return {"t": [], "x": [], "y": [], "lap": [], "x_b": [], "y_b": [], "lap_b": []}
        k = max(1, int(round(0.1 / max(float(self.engine.sim.control_dt), 1e-3))))
        idx = np.arange(0, len(t), k)
        X = np.asarray(self.log["x"], float)
        Y = np.asarray(self.log["y"], float)
        out = {"t": np.round(t[idx], 2).tolist()}
        for c in self.cars:
            laps = np.zeros(len(t), np.int32)
            for lp in c.scorer.laps:
                laps[(t >= lp.t_start) & (t < lp.t_end)] = lp.n
            if c.scorer.t_lap0 is not None:
                m = t >= c.scorer.t_lap0
                laps[m] = np.where(laps[m] == 0, len(c.scorer.laps) + 1, laps[m])
            sfx = "" if c.idx == 0 else "_b"
            out["x" + sfx] = np.round(X[idx, c.idx], 3).tolist()
            out["y" + sfx] = np.round(Y[idx, c.idx], 3).tolist()
            out["lap" + sfx] = laps[idx].tolist()
        return out

    def save(self, result: dict) -> Dict[str, str]:
        os.makedirs(RESULTS, exist_ok=True)
        base = os.path.join(RESULTS, self.id)
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1, default=_json_default)
        gates = np.array([[*c.gates[0].c, math.atan2(c.gates[0].t[1], c.gates[0].t[0]), c.gates[0].wl, c.gates[0].wr]
                          for c in self.cars])
        np.savez_compressed(base + ".steps.npz", dt=np.array(float(self.engine.sim.control_dt)), L=np.array(self.L),
                            **{k: np.asarray(v) for k, v in self.log.items()},
                            sector_s=np.asarray([c.sector_s for c in self.cars], float),
                            line_s=np.asarray([c.line_s for c in self.cars], float), gates=gates, gate0=gates[0],
                            track=np.array(self.r["course"]["track"]), format=np.array(FORMAT),
                            laps_target=np.array(int(self.r["laps"])))
        return {"json": base + ".json", "steps": base + ".steps.npz"}
