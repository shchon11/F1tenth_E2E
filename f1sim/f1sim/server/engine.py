"""시뮬 엔진 어댑터(M1, 설계서 §4.2-1a): 옛 콘솔의 실행기 `viewer/sim_worker.SimWorker`를 **고치지 않고 감싸** 세션 하나를
만든다. 학습된 드라이버(체크포인트) · 기준선(Follow-the-Gap) 모두 같은 길(같은 env, 같은 상자, 같은 접촉 회계)로 달린다.

감싸면서 이 모듈이 더하는 것(모두 인스턴스 속성 바꿔 끼우기 · import만, 기존 파일 수정 없음)
1. 물리 프로필: `learn.watch.viewer_config`를 감싸 프로필 값(`f1sim.profiles.loader.overrides`)을 Config에 얹는다.
   세션을 만든 뒤 시뮬레이터 매개변수(`sim.P`)를 다시 읽어 프로필 값과 같은지 확인한다(`applied_check`).
2. 출발: 출발선 1 m 뒤, 차로 가운데, 정지. `env.sim.sample_spawn`을 이 세션의 인스턴스에서만 바꿔 끼운다.
3. 상자(M2): 학습 생성기 슬롯에 사람이 놓은 상자를 **정확한 크기**(가로·세로·높이)로 쓴다(`boxes.SlotWriter`).
   상자마다 놓이는 시각·치우는 시각에 그 슬롯만 살리거나 비운다(빔·접촉·관측이 모두 그 텐서를 읽는다).
4'. 메모리(M2, 11-29 측정): 실행기는 옛 콘솔에 보낼 3D 메시(`build_geometry`)를 만든다. ICCAS 2025에서 이 단계가 순간
   2.2 GB를 더 써서(최고 4.4 GB) 3 GB 상한에 걸렸다. 새 서버는 그 메시를 쓰지 않으므로 이 인스턴스에서만 빈 것으로 바꾼다.
4. 실행 방식: 실차 방식 = 추종기가 계획을 따라감 -- 기본 MAP(`plan_follower=map`) 또는 계획 추종(`plan_follower=track`,
   `plan_follow.PlanFollower`, 고를 수 있음; `follower`. 12-01 밤: 규칙 시험에서 벽 접촉이 MAP보다 많아 기본은 MAP으로 둠),
   이상 실행 = 계획대로 정확히(`plan_follower=ideal`),
   차의 응답(M5) = 이상 실행 + 학습 환경과 같은 차의 응답(`exec_response`: 조향·속도 지연과 응답, 속도 앞섬, 관측 지연).
   실행기는 이상 실행에서 `env.enable_ideal()`을 부르므로 세션을 만드는 동안만 그 함수를 감싸 응답 설정을 넘긴다. 설정은
   드라이버가 차의 응답으로 학습했으면 그 저장 파일에 든 설정, 아니면 학습 환경의 설정 파일(`RESPONSE_CONFIG`).

벽은 매끄러운 판이다: 실행기가 지도 이름에 `+smooth`를 붙인다(`maps.smooth_name`, 11-17). 이 모듈은 그 사실을
세션 정보(`facts.walls`)로 확인해 적는다.

5. 두 대(M7-A 본선, `cars=2`): 실행기의 한 경주에 차 두 대(`cars_per_race=2`). 두 번째 자리는 상대 슬롯 표의 `self`
   (학습 중인 가중치 = 이 세션의 정책) -- 그래서 두 행이 모두 정책의 행(learner)이고, 정책이 아닌 드라이버가 모는 행은
   `race.py`가 외부 드라이버로 덮는다. 두 차는 서로의 LiDAR에 보이고 서로 닿는다(코어 `Simulator(race_size=2)`).
   출발 자리는 행마다: 행 0 = 코스 출발선, 행 1 = `opp_line`이 고른 선(반 바퀴 앞), 각각 그 선 1 m 뒤.
   (M7-X) 학습된 드라이버는 race.py가 세션을 만든 뒤 행마다 자기 저장 파일의 실행기로 다시 넣는다(`race_drivers`): 그 실행기를
   만들 때도 세션을 만들 때와 같은 계획 한계를 쓰도록 `runner_patches()`.
6. (11-30 sim-stage) 준비 단계 알림(`stages.py`): 실행기의 단계 이름은 서버가 표(`stages.LEGACY`)로 옮기고, 실행기가 알리지 않는
   구간(정책 실행기 만들기 = "드라이버 불러오기", 상자 놓기)은 여기서 알린다. 그래프 캡처는 gc를 얼린 채(`_frozen_gc`).
"""
from __future__ import annotations

import contextlib
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

#: 실행 조건 '차의 응답'의 설정(학습 환경과 같은 파일; 코어 `exec_response`가 읽음)
#: (11-30 PM) la5_curr = 속도 응답을 대회 bag(08-26~27)에 맞춘 판(지연 0.05, 기울기 5.3 / 5.1, 루프 0.097 x2). 앱은 커리큘럼 없이
#: 배율 1로 쓴다(`response_config`가 커리큘럼을 뺌; learn/ 파일은 읽기만)
RESPONSE_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "learn", "configs",
                               "exec_response_la5_curr.json")
#: 판마다 뽑는 응답 값의 난수 씨앗(같은 세션을 다시 달리면 같은 값)
RESPONSE_SEED = 0
EXECS = ("real", "ideal", "response")
#: (12-01) 실차 방식의 추종기: map = MAP(기본), track = 계획 추종. 12-01 밤: 계획 추종은 규칙 시험의 닫힌 고리에서 벽 접촉이
#: MAP의 3~10배라 기본이 아님(책임자 결정)
FOLLOWERS = ("map", "track")
DEFAULT_FOLLOWER = "map"


def response_config(ckpt: str) -> dict:
    """차의 응답 설정 dict: 저장 파일이 차의 응답으로 학습했으면 그 설정(학습과 같은 값), 아니면 `RESPONSE_CONFIG`.
    {"config": dict, "source": "checkpoint" | 파일 경로}"""
    from ..exec_response import load_config
    try:
        import torch
        ck = torch.load(os.path.expanduser(ckpt), map_location="cpu", weights_only=False)
        from ..learn.plan_policy import exec_condition
        ec = exec_condition(ck if isinstance(ck, dict) else {})
        del ck
        if ec.get("exec") == "response" and isinstance(ec.get("config"), dict):
            return {"config": load_config(ec["config"]), "source": "checkpoint"}
    except Exception:
        pass
    cfg = load_config(RESPONSE_CONFIG)
    cfg.pop("curriculum", None)                   # 앱: 배율 1(학습의 커리큘럼은 쓰지 않음)
    return {"config": cfg, "source": RESPONSE_CONFIG}


CONTACT_COLS = ("kind", "x", "y", "severity", "held_s", "held_kind", "held_x", "held_y", "held_severity",
                "onsets_wall", "onsets_prop", "onsets_car", "hard_wall", "hard_prop", "hard_car")


class _Ctl:
    """SimWorker가 콘솔에 보내던 제어 메시지(단계·기록)를 받아 서버 로그·앱 단계 표시로 넘긴다."""

    def __init__(self, sink: Callable[[dict], None]):
        self.sink = sink
        self.log: List[str] = []

    def send(self, m: dict) -> None:
        kind = m.get("kind")
        if kind == "log":
            self.log.append(str(m.get("text", "")))
        self.sink(m)

    def poll(self) -> bool:
        return False


class _Frames:
    def send(self, m) -> None:
        pass


def _apply_profile(cfg, prof: Optional[dict]):
    if not prof:
        return cfg
    from ..profiles.loader import overrides
    d, _ = overrides(prof)
    for g, kv in d.items():
        if g == "rand":
            cfg.rand.ranges.update(kv["ranges"])
            continue
        grp = getattr(cfg, g)
        for k, v in kv.items():
            setattr(grp, k, v)
    return cfg


def _neutral_lut(sim, device=None):
    """`map_controller.nominal_lut`과 같되 서보 이득 1·트림 0인 차로 만든 조향표(이중 보정 방지, 위 설명)."""
    import torch
    from .. import map_controller as M
    nominal = dict(sim.params.nominal)
    nominal["steer_bias"] = 0.0
    nominal["steer_gain"] = 1.0
    P_row = {k: torch.tensor([float(v)]) for k, v in nominal.items()}
    mu_nom = float(nominal["mu"])
    return M.lut_for(P_row, [mu_nom * g for g in M.GRIP_LEVELS], wheel=bool(sim.wheel_model), dt=float(sim.dt),
                     s_max=float(nominal["s_max"]), device=device if device is not None else sim.state.device)


def _frozen_gc(prepare):
    """실행기의 `_prepare_fastpath`(CUDA 그래프 캡처)를 감싸: 한 번 다 모으고(gc.collect) 얼린 채(gc.freeze) 캡처, 끝나면 녹임.
    그래프마다의 gc.collect()는 그대로 돌지만 얼린 뒤 생긴 객체만 훑는다. 얼린 동안 죽은 옛 객체의 고리는 녹인 뒤의 다음 모음이
    치운다(캡처 중에는 graph_fastpath가 gc를 끄므로 캡처 안에서 치워지는 일은 원래도 없음)."""
    import gc

    def run(session, gen):
        if getattr(session.get("device"), "type", "") != "cuda":       # CPU 세션: 캡처할 그래프가 없다
            return prepare(session, gen)
        from . import stages as _ST
        _ST.step("graph")                     # 첫 모음도 캡처 단계의 시간으로(앞 단계 '드라이버 불러오기'에 섞이지 않게)
        gc.collect()
        gc.freeze()
        try:
            return prepare(session, gen)
        finally:
            gc.unfreeze()
    return run


def _trained_limits(orig_fn):
    """`plan_steps.Limits.from_nominal`을 감싸: 차의 명목값·조향표 대신 params.py 기본 차(학습한 차)의 것으로 한계를 만든다."""
    def from_trained(nominal, lut, grip_level, device, margin=None):
        from ..params import Config
        from .. import map_controller as M
        lut_t, nom_t = M.config_lut(Config(), device="cpu")
        return orig_fn(nom_t, lut_t, grip_level, device, margin=margin)
    return from_trained


def resolve_bank(path: str) -> str:
    """(12-01) 상자 배치 은행 경로를 이 설치에 맞게: 그 경로에 은행이 있으면 그대로, 없으면 서버 HOME(설치본의 서버 자료 폴더,
    설정 server_home)의 f1sim_runs/<같은 이름>, 그것도 없으면 "" = 은행 없이 무작위 배치(학습 생성기의 uniform).
    런의 args.json·옛 실행기 기본값에는 학습 PC의 절대 경로(/home/<사용자>/f1sim_runs/prop_banks_box2)가 박혀 있어, 서버 자료
    폴더가 다른 설치에서는 그 경로가 없어 예선이 시작되지 않았다(셋째 PC, 11-30)."""
    import glob

    def has(p: str) -> bool:
        return bool(p) and (os.path.isfile(p) or bool(glob.glob(os.path.join(p, "*.pt"))))
    p = os.path.expanduser(str(path or "").strip())
    if not p:
        return ""
    if has(p):
        return p
    alt = os.path.join(os.path.expanduser("~"), "f1sim_runs", os.path.basename(p.rstrip("/")))
    return alt if has(alt) else ""


def _install_bank_resolver(W) -> None:
    """실행기의 `procedural_settings`(런 설정·기본값에서 상자 생성기 인자)를 감싸 은행 경로만 `resolve_bank`로 바꾼다
    (실행기는 고치지 않음). 바뀌면 출처 글에 적는다."""
    if getattr(W.procedural_settings, "_tenth_bank", False):
        return
    orig = W.procedural_settings

    def settings(ckpt_path, collision_mode, _orig=orig):
        kw, src = _orig(ckpt_path, collision_mode)
        b = str(kw.get("procedural_bank") or "")
        r = resolve_bank(b)
        if r != b:
            kw["procedural_bank"] = r
            src = f"{src} · 상자 은행 " + ("서버 자료 폴더의 것" if r else "없음 -> 무작위 배치")
        return kw, src
    settings._tenth_bank = True
    W.procedural_settings = settings


class Engine:
    """세션 하나: 만들기, 한 제어 주기 진행, 상태 읽기, 상자 치우기, 처음부터."""

    def __init__(self, *, ckpt: str, track: str, device: str, exec_mode: str = "real", ego: Optional[dict] = None,
                 profile: Optional[str] = None, boxes: Optional[List[dict]] = None, start_behind_m: float = 1.0,
                 start_s: float = 0.0, stage: Optional[Callable[[str, str], None]] = None,
                 initial_alive: Optional[List[bool]] = None, start_xy: Optional[tuple] = None,
                 car_overrides: Optional[Dict[str, dict]] = None, lut_neutral: bool = True, plan_limits: str = "car",
                 cars: int = 1, opp_line: Optional[Callable[["Engine"], float]] = None, follower: str = DEFAULT_FOLLOWER):
        import torch
        from ..learn import watch as _watch
        from ..viewer import sim_worker as W
        from ..viewer.console import protocol as CP
        _install_bank_resolver(W)
        self.torch = torch
        if exec_mode not in EXECS:
            raise ValueError(f"실행 방식 {exec_mode!r}")
        if follower not in FOLLOWERS:
            raise ValueError(f"추종기 {follower!r}")
        self.exec_mode = exec_mode
        #: (12-01) 실차 방식의 추종기(이상 실행·차의 응답에는 추종기가 없음)
        self.follower = follower if exec_mode == "real" else None
        self.cars = max(1, int(cars))
        if self.cars > 2:
            raise ValueError("차는 두 대까지입니다")
        self.boxes = list(boxes or [])
        self.initial_alive = list(initial_alive) if initial_alive is not None else [True] * len(self.boxes)
        self.start_behind_m = float(start_behind_m)
        self.stage_cb = stage or (lambda name, note: None)
        self.profile_name = profile
        self.prof = None
        if profile:
            from ..profiles.loader import load_profile
            self.prof = load_profile(profile)

        def sink(m):
            if m.get("kind") == "stage":
                self.stage_cb(str(m.get("stage", "")), str(m.get("note", "")))
        self.ctl = _Ctl(sink)
        self.worker = W.SimWorker(self.ctl, _Frames())
        self.worker.gen = 1
        self.worker.build_geometry = lambda track, raceline=None: {}       # 옛 콘솔 메시: 안 씀(메모리 2.2 GB 순간 최고)
        self.worker.build_dyn_props = lambda proc: []
        ego = dict(ego or {})
        cfg = CP.SessionConfig(
            run=ckpt, map_name=track, device=device, randomize=False, collision_mode="soft",
            plan_follower=("ideal" if exec_mode in ("ideal", "response") else follower), mu_mode="random",
            procedural=bool(self.boxes), prop_layout=([] if self.boxes else None), episode_s=7200.0,
            ego_kind=ego.get("kind", "policy"), ego_options=dict(ego.get("options") or {}),
            ego_tuned=bool(ego.get("tuned", False)), max_render_cars=self.cars,
            # 두 대(본선): 두 번째 자리 = `self`(이 세션의 정책 가중치). 상자 세션에서 실행기가 상대를 학습 혼합 티처로
            # 바꾸는 길(`procedural_opponents`)은 `self`를 그대로 둔다(상자를 보는 종류)
            cars_per_race=self.cars, opponent_slots=([{"kind": "self"}] if self.cars > 1 else None))
        self.cfg = cfg
        orig = _watch.viewer_config
        prof = self.prof
        car_ov = dict(car_overrides or {})
        self.car_overrides = car_ov

        def _cfg(compile_enabled, randomize=True):
            c = _apply_profile(orig(compile_enabled, randomize), prof)
            if car_ov:
                from .cars import apply_config
                apply_config(c, car_ov)
            return c
        _watch.viewer_config = _cfg
        # (M6-S) 빔 수는 차가 정한다: 실행기는 고른 런(학습 정책)의 계약(`state_policy.contract`의 beams, 1081)으로 시뮬의 빔 수를
        # viewer_config 뒤에 다시 덮는다. 정책이 꺼진 세션(FTG 같은 다른 드라이버)에서도 그래서 S2(3200빔 360°)를 고른 차가
        # 1081빔으로 돌았다(11-29 흐름: car_check lidar.n_beams 차 3200 / 시뮬 1081). 학습 드라이버는 호환 검사가 빔 수가 같을
        # 때만 고르게 하므로 계약 값을 차 값으로 바꿔도 그 경우엔 같다. 세션을 만드는 동안만.
        from ..viewer import state_policy as _SPol
        orig_contract = _SPol.contract
        car_beams = (car_ov.get("lidar") or {}).get("n_beams")
        if car_beams is not None:
            def _contract(ck, kind, _o=orig_contract, _nb=int(car_beams)):
                c = dict(_o(ck, kind))
                c["beams"] = _nb
                return c
            _SPol.contract = _contract
        # 조향표(11-29 PM 진단 app-drive-diag): MAP의 조향표는 `nominal_lut`가 차의 명목 매개변수로 만든다. 프로필·차의 서보 이득
        # (1.035)과 트림(−0.023 rad)이 표에 들어가고, env의 `_calibrate_tracker`가 추종기 출력에서 같은 보정을 한 번 더 되돌려
        # 직진 부근 바퀴 각이 ±1.3° 계단이 됐다(2 Hz 흔들림 -> 헤어핀 조향 포화 -> 스핀). 서보 보정은 env가 맡으므로 표는 언제나
        # 이득 1·트림 0인 서보로 만든다(차 값이 무엇이든 이중 보정이 생기지 않는 구조). 물리는 그대로.
        from .. import map_controller as _M
        orig_lut = _M.nominal_lut
        self.lut_neutral = bool(lut_neutral)
        if self.lut_neutral:
            _M.nominal_lut = _neutral_lut
        # 계획 한계(선택, 기본 끔): 학습된 드라이버의 계획(-1..1 행동 -> 곡률·가감속)은 조향표 최대 횡가속과 차의 가속·제동
        # 한계로 풀린다. "trained" = 드라이버가 학습한 차(params.py 기본 차)의 한계로 푼다 -> 차 값이 바뀌어도 같은 출력이 같은 계획
        from .. import plan_steps as _PS
        orig_lim = _PS.Limits.__dict__["from_nominal"]
        self.plan_limits = str(plan_limits or "car")
        if self.plan_limits == "trained":
            _PS.Limits.from_nominal = staticmethod(_trained_limits(orig_lim.__func__))
        # 차의 응답(M5): 실행기가 부르는 `enable_ideal()`에 응답 설정을 넘김(그래프 캡처 전, 세션을 만드는 동안만)
        from .. import gym_env as _G
        orig_ei = _G.F1VecEnv.__dict__["enable_ideal"]
        self.response = None
        if exec_mode == "response":
            self.response = response_config(ckpt)
            rc = self.response["config"]

            def _enable_ideal(env_self, lag=False, turn=None, learner=True, resp=None, resp_nominal=False, resp_seed=None):
                if resp is None and not lag:
                    resp, resp_seed = rc, (RESPONSE_SEED if resp_seed is None else resp_seed)
                return orig_ei(env_self, lag=lag, turn=turn, learner=learner, resp=resp, resp_nominal=resp_nominal,
                               resp_seed=resp_seed)
            _G.F1VecEnv.enable_ideal = _enable_ideal
        # 다른 팀 스택 드라이버(`f1sim.drivers`): 실행기가 부르는 `learn.common.build_ego_driver`를 세션을 만드는 동안만 감싸
        # 그 종류(hyu_ws)를 만든다. 학습 코드(learn/)는 고치지 않는다
        from ..learn import common as _LC
        orig_bed = _LC.build_ego_driver
        track_name = track

        def _build_ego_driver(env_, kind, weights="", options=None, rls=None, limits=None, estimated=True,
                              stack_params=None):
            if kind == "hyu_ws":
                from ..drivers.hyu_ws.driver import build_ego as _hyu
                return _hyu(env_, {"kind": kind, "options": dict(options or {})}, track_name)
            return orig_bed(env_, kind, weights, options, rls=rls, limits=limits, estimated=estimated,
                            stack_params=stack_params)
        _LC.build_ego_driver = _build_ego_driver
        # (11-30 sim-stage) 준비 단계 알림: 실행기가 정책 실행기를 만드는 순간 "드라이버 불러오기"(실행기는 이 앞뒤에 단계를
        # 알리지 않아 시뮬 예열에 섞여 있었다). 한 번만 감싸고 곧바로 되돌린다(만들어지는 것은 원래 클래스의 객체 그대로)
        from . import stages as _ST
        orig_runner = _SPol.StatePolicyRunner

        def _runner(*a, **kw):
            _SPol.StatePolicyRunner = orig_runner
            _ST.step("drivers")
            return orig_runner(*a, **kw)
        _SPol.StatePolicyRunner = _runner
        # (11-30 sim-stage) 그래프 캡처 동안 gc.freeze: 캡처마다 하는 gc.collect()(graph_fastpath, 그래프 7개)가 매번 프로세스의
        # 모든 객체(torch·모듈·세션)를 훑어 한 번에 0.15 s였다. 캡처 앞에서 한 번 다 모은 뒤 얼려 두면 캡처마다의 모음은 그 뒤에
        # 생긴 객체만 본다(캡처 전에 죽은 고리를 치우는 일은 첫 모음이 그대로 한다). 끝나면 녹인다 -> 결과·메모리 해제 시점 같음
        if os.environ.get("TENTH_GC_FREEZE", "1") != "0":           # 끄기(전후 비교용): TENTH_GC_FREEZE=0
            self.worker._prepare_fastpath = _frozen_gc(self.worker._prepare_fastpath)
        t0 = time.perf_counter()
        from . import fast as _fast
        try:
            self.worker._build_hold(True)        # 이 프로세스에 다른 세션이 없음 -> CUDA 그래프 캡처 허용
            with _fast.box_slots(len(self.boxes)):   # (11-30) 상자 자리 = 상자 수(물리 그래프가 빈 자리를 돌지 않게)
                self.session = self.worker.build_session(cfg, 1)
        finally:
            self.worker._build_hold(False)
            _SPol.StatePolicyRunner = orig_runner
            _LC.build_ego_driver = orig_bed
            _watch.viewer_config = orig
            _SPol.contract = orig_contract
            _M.nominal_lut = orig_lut
            _PS.Limits.from_nominal = orig_lim
            _G.F1VecEnv.enable_ideal = orig_ei
        self.build_s = time.perf_counter() - t0
        s = self.session
        self.env = env = s["env"]
        self.sim = sim = env.sim
        if exec_mode == "response" and getattr(sim, "ideal_resp", None) is None:
            raise RuntimeError("차의 응답을 붙이지 못했습니다(궤적을 내는 드라이버만 됩니다)")
        self.device = str(s["device"])
        self.fastpath = s.get("fastpath") is not None
        # (M6-S 3단계) 3D LiDAR 차를 스캔 기준선(FTG)이 몰면: 3D 점의 수평 단면 -> 2D 부채꼴로 읽게 드라이버만 감쌈(server/scan_slice.py)
        from . import scan_slice as _SL
        self.scan_slice = _SL.install(env)
        # 바퀴 표시(앱): 뒤축 둘레 속도 = omega_r x r_w, 앞바퀴는 굴러가는 속도(앞 차축 속도의 바퀴 방향 성분)
        self.r_w = float(sim.P["r_w"][0]) if "r_w" in sim.P else 0.055
        self.lf = float(sim.P["lf"][0]) if "lf" in sim.P else 0.15875
        self.track = s["track"]
        # 출발 자세: 출발선(중심선 s = start_s) 1 m 뒤, 가운데, 정지
        L = float(sim.track.length[0])
        self.L = L
        e = env.ecfg
        e.spawn_lateral_std = 0.0
        e.spawn_yaw_std = 0.0
        e.spawn_speed_max = 0.0
        e.stagger_first_episode = False
        orig_spawn = sim.sample_spawn
        if start_xy is not None:
            start_s = self.sim_s_at(*start_xy)
        self.start_s = float(start_s) % L
        s_start = (self.start_s - self.start_behind_m) % L
        # 행마다의 출발선(시뮬 중심선 s): 행 0 = 코스 출발선, 행 1(본선) = opp_line이 고른 선(없으면 반 바퀴 앞)
        self.line_s = [self.start_s]
        if self.cars > 1:
            self.line_s.append(float(opp_line(self) if opp_line is not None else self.start_s + 0.5 * L) % L)
        self.spawn_s = torch.tensor([(ls - self.start_behind_m) % L for ls in self.line_s], device=sim.device,
                                    dtype=sim.track.cl_s.dtype)

        def spawn_at_start(n, lateral_std=0.0, yaw_std=0.0, s=None, **kw):
            kw.pop("lat", None)
            eid = kw.get("eid")
            if self.cars > 1 and eid is not None:
                s_ = self.spawn_s[torch.as_tensor(eid, device=sim.device).long() % self.cars]
            else:
                s_ = torch.full((n,), s_start, device=sim.device)
            return orig_spawn(n, 0.0, 0.0, s=s_, lat=torch.zeros(n, device=sim.device), **kw)
        sim.sample_spawn = spawn_at_start
        # 학습 env는 출발 자리 앞 spawn_runway[m]에 상자가 없어야 하고, 있으면 다른 곳에 차를 놓는다(11-29 확인: 출발선
        # 2.2 m 앞에 상자를 두니 차가 4 m 뒤쪽 다른 자리에서 출발). 대회는 정해진 출발선에서 출발하므로 앞길 검사는 0.3 m만
        # 남긴다. 출발 자리와 겹치는 상자는 배치 검사가 "막힘(출발 자리)"으로 알린다.
        sim.spawn_runway = min(float(getattr(sim, "spawn_runway", 0.0)), 0.3)
        self.hold = s.get("layout_hold")
        self.slots = None
        if self.boxes:
            from .boxes import SlotWriter
            _ST.step("boxes_place")
            if getattr(env, "procedural", None) is None:
                raise RuntimeError("상자 자리(학습 생성기 슬롯)를 만들지 못했습니다")
            self.slots = SlotWriter(env.procedural, self.boxes).install(self.initial_alive)
        self.boxes_on = any(self.initial_alive) if self.boxes else False
        # (11-30) 빠른 길: 결과 비트 동일, 한 주기의 파이썬 시간·동기화를 줄임(`fast.py`; TENTH_FAST=0으로 끔)
        self._fast = _fast
        self.fast_info = _fast.install(self)
        self.reset()

    def sim_s_at(self, x: float, y: float) -> float:
        """자리(x, y)를 시뮬레이터 자신의 중심선(`sim.track.cl`)에 투영한 s. 시뮬의 s는 지도 중심선 배열의 누적 거리와 시작점이
        다르다(11-29 확인: 같은 s가 3 m 넘게 다른 곳) -> 출발선·상대 출발선은 반드시 시뮬 쪽에서 잰다."""
        sim = self.sim
        cl = sim.track.cl[0, : int(sim.track.n_cl)].detach().cpu().numpy().astype(np.float64)
        cs_ = sim.track.cl_s[0, : int(sim.track.n_cl)].detach().cpu().numpy().astype(np.float64)
        p = np.asarray((x, y), np.float64)
        a, b = cl, np.roll(cl, -1, 0)
        ab = b - a
        tt = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
        j = int(np.argmin(np.linalg.norm(a + ab * tt[:, None] - p, axis=1)))
        return float(cs_[j] + tt[j] * np.linalg.norm(ab[j]))

    @contextlib.contextmanager
    def runner_patches(self):
        """(M7-X) 세션을 만든 뒤 정책 실행기를 새로 만들 때(행마다 드라이버, `race_drivers`): 세션을 만들 때와 같은 계획 한계
        (`plan_limits` trained = 학습한 차의 한계로 계획을 풂). 다른 감싸기(조향표·응답·계약)는 시뮬을 짓는 동안만의 일이라 해당 없음."""
        from .. import plan_steps as _PS
        orig_lim = _PS.Limits.__dict__["from_nominal"]
        if self.plan_limits == "trained":
            _PS.Limits.from_nominal = staticmethod(_trained_limits(orig_lim.__func__))
        try:
            yield
        finally:
            _PS.Limits.from_nominal = orig_lim

    # ------------------------------------------------------------------ 확인
    def applied_check(self) -> dict:
        """프로필 값이 시뮬레이터에 실제로 들어갔는지: 프로필이 Config에 넣는 값마다 `sim.P`를 다시 읽어 비교."""
        P_ = self.sim.P
        out = {"profile": self.profile_name or "params.py 기본값", "checked": 0, "same": 0, "differs": [], "not_in_P": []}
        if not self.prof:
            for k in ("mu", "B_f", "B_r", "h", "cmd_delay", "servo_tau"):
                if k in P_:
                    out.setdefault("values", {})[k] = float(P_[k][0])
            return out
        from ..profiles.loader import overrides
        d, skipped = overrides(self.prof)
        for g, kv in d.items():
            if g == "rand":
                continue
            for k, v in kv.items():
                if k not in P_:
                    out["not_in_P"].append(f"{g}.{k}")
                    continue
                got = float(P_[k][0])
                out["checked"] += 1
                if isinstance(v, bool) or abs(got - float(v)) <= 1e-5 * max(1.0, abs(float(v))):
                    out["same"] += 1
                else:
                    out["differs"].append({"key": f"{g}.{k}", "profile": float(v), "sim": got})
        out["skipped"] = skipped
        return out

    def facts(self) -> dict:
        s = self.session
        name = getattr(self.track, "name", "?")
        res = float(self.track.resolution)
        return {"track": name, "resolution_m": res, "walls": "smooth" if res < 0.02 else "grid",
                "device": self.device, "cuda_graphs": self.fastpath, "build_s": round(self.build_s, 2),
                "mode": s.get("mode"), "kind": s.get("state_kind"), "ego": s.get("ego_kind"),
                "policy_idle": bool(s.get("policy_idle")), "exec": self.exec_mode,
                "response": (self.sim.ideal_resp.describe() if self.response is not None else None),
                "response_source": (self.response["source"] if self.response is not None else None),
                "steer_table": "neutral" if self.lut_neutral else "car", "plan_limits": self.plan_limits,
                "scan_adapter": ({"kind": "slice3d", "band_m": self.scan_slice.band_m, "beams": self.scan_slice.n,
                                  "fov": self.scan_slice.fov} if getattr(self, "scan_slice", None) is not None else None),
                "info": s.get("info_line", ""), "log": list(self.ctl.log)[-12:],
                "fast": getattr(self, "fast_info", None), "follower": self.follower}

    # ------------------------------------------------------------------ 진행
    def reset(self) -> None:
        self.worker._reset_episode(self.session)
        if self.slots is not None:
            self.slots.write(self.initial_alive, reset_pose=True)
        self.boxes_on = any(self.initial_alive) if self.boxes else False
        self.t0 = float(self.env.last_result.t)
        self.prev_counts = np.zeros(6, np.float64)
        if self.cars > 1:
            self.prev_counts_rows = np.zeros((self.cars, 6), np.float64)
            self.last_rows = self.read_rows()
            self.last = self.last_rows[0]
        else:
            self.last = self.read()

    def step(self) -> dict:
        with self._fast.stepping():
            self.worker._step_once(self.session)
        if self.cars > 1:
            self.last_rows = self.read_rows()
            self.last = self.last_rows[0]
        else:
            self.last = self.read()
        return self.last

    def _counts_cols(self, n: int) -> list:
        """(11-30) 읽기 묶음 끝에 붙이는 행마다 에피소드 주기 수(`ep_step`)·결정 시계(`_dec_cnt`): 정책 실행기가 다음 주기에
        GPU에 물을 것을 이 한 번의 복사로 미리 가져온다(`fast.install`의 host_counts). 없으면 빈 목록."""
        env = self.env
        if getattr(env, "ep_step", None) is None or getattr(env, "_dec_cnt", None) is None:
            return []
        return [env.ep_step[:n].float(), env._dec_cnt[:n].float()]

    def _fetch(self, r, build):
        """읽기 묶음 -> numpy float64. 빠른 길이 이번 주기 env 안에서 미리 복사해 둔 것(같은 결과 객체 r)이 있으면 그것(동기화
        없음: env의 주기 끝 동기화가 복사까지 기다렸다), 아니면 지금 묶어 복사."""
        pre = getattr(self, "_prefetched", None)
        self._prefetched = None
        if pre is not None and pre[0] is r:
            pre[2].synchronize()                  # 이미 지난 사건(env가 주기 끝에서 기다렸음): GPU에 묻지 않음
            return pre[1].numpy().astype(np.float64)
        return build(r).cpu().numpy().astype(np.float64)

    def _pack_rows(self, r):
        torch = self.torch
        env, sim = self.env, self.sim
        n = self.cars
        cf = sim.contact_frame()[:n]
        if getattr(r, "car_collision", None) is not None:
            hit = r.car_collision[:n].float()
        else:
            hit = torch.zeros(n, device=cf.device)
        if getattr(r, "contact_impacts", None) is not None:
            sev = r.contact_impacts[:n, 2].float()
        elif getattr(r, "car_impact", None) is not None:
            sev = r.car_impact[:n].float()
        elif getattr(sim, "car_impact_roll", None) is not None:
            sev = sim.car_impact_roll[:n].float()
        else:
            sev = torch.zeros(n, device=cf.device)
        return torch.cat([r.state[:n, :7].float(), r.lap[:n, None].float(), r.s[:n, None].float(),
                          r.progress[:n, None].float(), cf.float(), env.last_cmd[:n, :2].float(), sim.ax[:n, None].float(),
                          sim.ay[:n, None].float(), r.state[:n, 7:8].float(), hit[:, None], sev[:, None].to(hit.dtype)]
                         + [c[:, None] for c in self._counts_cols(n)], 1)

    def _pack_one(self, r):
        torch = self.torch
        env, sim = self.env, self.sim
        cf = sim.contact_frame()[0]
        # 맨 끝 열: 뒤축 회전 속도 omega_r [rad/s](`dynamics.IOMEGA`, 바퀴 모델이 켜져 있으면 헛돎·잠김이 그대로 들어 있다)
        return torch.cat([r.state[0, :7].float(), r.lap[0:1].float(), r.s[0:1].float(), r.progress[0:1].float(),
                          cf.float(), env.last_cmd[0, :2].float(), sim.ax[0:1].float(), sim.ay[0:1].float(),
                          r.state[0, 7:8].float()] + self._counts_cols(1))

    def _keep_counts(self, V: np.ndarray, width: int) -> None:
        """읽기 묶음 끝의 주기 수·결정 시계를 정수로 들고 있는다(행 순서). 열이 없으면 None."""
        if V.shape[-1] >= width + 2:
            W = V.reshape(-1, V.shape[-1])
            self.host_counts_now = (W[:, width].astype(np.int64), W[:, width + 1].astype(np.int64))
        else:
            self.host_counts_now = None

    def read_rows(self) -> List[dict]:
        """(본선) 모든 행을 한 번의 장치->호스트 복사로: `read()`와 같은 사전을 행마다 + 차끼리 접촉(car_hit: 이번 주기
        닿아 있음, car_sev: 닫히는 속도 [m/s] -- 코어 `StepResult.contact_impacts`의 차 열, 없으면 `car_impact`,
        없으면 `Simulator.car_impact_roll`)."""
        env = self.env
        r = env.last_result
        n = self.cars
        V = self._fetch(r, self._pack_rows).reshape(n, -1)
        self._keep_counts(V, 10 + len(CONTACT_COLS) + 7)
        t = float(r.t) - self.t0 if hasattr(self, "t0") else 0.0
        return self._rows_from(V, n, t)

    def _rows_from(self, V, n, t) -> List[dict]:
        out = []
        for i in range(n):
            v = V[i]
            st = v[:7]
            c = v[10:10 + len(CONTACT_COLS)]
            k = 10 + len(CONTACT_COLS)
            counts = c[9:15]
            prev = self.prev_counts_rows[i] if hasattr(self, "prev_counts_rows") else counts
            new = np.clip(counts - prev, 0, None)
            if hasattr(self, "prev_counts_rows"):
                self.prev_counts_rows[i] = counts
            out.append({"t": t, "row": i,
                        "x": st[0], "y": st[1], "yaw": st[2], "v": st[3], "vy": st[4], "wz": st[5], "steer": st[6],
                        "lap_sim": int(round(v[7])), "s": v[8], "progress": v[9],
                        "c_kind": int(round(c[0])), "c_x": c[1], "c_y": c[2], "c_sev": max(c[3], c[8]),
                        "counts": counts, "new": new,
                        "cmd_steer": v[k], "cmd_v": v[k + 1], "ax": v[k + 2], "ay": v[k + 3], "omega_r": v[k + 4],
                        "car_hit": bool(v[k + 5] > 0.5), "car_sev": float(v[k + 6])})
        self.prev_counts = self.prev_counts_rows[0].copy() if hasattr(self, "prev_counts_rows") else self.prev_counts
        return out

    def read(self) -> dict:
        """한 번의 장치->호스트 복사로 채점·기록에 필요한 것(매 제어 주기)."""
        r = self.env.last_result
        v = self._fetch(r, self._pack_one)
        self._keep_counts(v, 10 + len(CONTACT_COLS) + 5)
        st = v[:7]
        c = v[10:10 + len(CONTACT_COLS)]
        k = 10 + len(CONTACT_COLS)
        counts = c[9:15]
        new = np.clip(counts - self.prev_counts, 0, None) if hasattr(self, "prev_counts") else np.zeros(6)
        self.prev_counts = counts.copy()
        return {"t": float(r.t) - self.t0 if hasattr(self, "t0") else 0.0,
                "x": st[0], "y": st[1], "yaw": st[2], "v": st[3], "vy": st[4], "wz": st[5], "steer": st[6],
                "lap_sim": int(round(v[7])), "s": v[8], "progress": v[9],
                "c_kind": int(round(c[0])), "c_x": c[1], "c_y": c[2],
                # 세기: 이번 주기의 가장 센 접촉과 머무는 기록(0.3 s) 중 큰 것 -- 벽 충격은 다음 주기로 넘겨 세는 경우가 있다
                "c_sev": max(c[3], c[8]),
                "counts": counts, "new": new,
                "cmd_steer": v[k], "cmd_v": v[k + 1], "ax": v[k + 2], "ay": v[k + 3], "omega_r": v[k + 4]}

    def wheel_speeds(self, st: dict) -> tuple:
        """(앞, 뒤) 바퀴 둘레 속도 [m/s]. 뒤 = omega_r x r_w(시뮬의 회전체: 급가속 헛돎·제동 잠김이 들어 있음).
        앞 = 굴러가는 바퀴(시뮬에 앞바퀴 회전 상태가 없다): 앞 차축 속도를 바퀴가 향한 방향으로 본 성분."""
        d = float(st["steer"])
        wf = float(st["v"]) * math.cos(d) + (float(st["vy"]) + self.lf * float(st["wz"])) * math.sin(d)
        return wf, float(st.get("omega_r", st["v"] / max(self.r_w, 1e-6))) * self.r_w

    def set_alive(self, alive: List[bool]) -> None:
        """상자마다 놓임/치움(그 슬롯만 다시 쓴다)."""
        if self.slots is not None:
            self.slots.write(alive)
        self.boxes_on = any(alive) if self.boxes else False
        self._snap_props = None

    def remove_boxes(self) -> None:
        self.set_alive([False] * len(self.boxes))

    def box_poses(self) -> List[list]:
        """지금 상자 자세(밀리면 움직인다): [[i, x, y, yaw], ...] -- 살아 있는 상자만.
        (11-30) 방금 찍은 스냅샷(같은 주기, 보는 차 0)에 생성기 슬롯의 자세가 이미 들어 있으면(`props_dyn`: 살아 있는 슬롯만
        슬롯 순서로, 같은 float32 값) 그것을 쓴다 -- 상태 프레임마다 따로 하던 장치->호스트 복사(동기화) 하나를 덜어냄."""
        if self.slots is None:
            return []
        c = getattr(self, "_snap_props", None)
        if c is not None and c[0] is self.env.last_result and c[1] == 0 and c[2] is not None:
            live = [j for j, a in enumerate(self.slots.alive) if a]
            P_ = c[2]
            if len(P_) == len(live):
                return [[j, float(P_[k, 1]), float(P_[k, 2]), float(P_[k, 3])] for k, j in enumerate(live)]
        return self.slots.poses()

    def snapshot(self) -> dict:
        """앱에 그릴 것: LiDAR, 궤적. 실행기의 `_snapshot`(한 번 복사)을 그대로 쓴다."""
        fr = self.worker._snapshot(self.session)
        self._snap_props = (self.env.last_result, int(self.session.get("focus", 0) or 0), fr.get("props_dyn"))
        return fr

    def close(self) -> None:
        try:
            self.worker._release_session(self.session, joined=True)
        except Exception:
            pass
