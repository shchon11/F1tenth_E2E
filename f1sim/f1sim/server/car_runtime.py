"""차 자료 중 세션을 만든 뒤 서버의 드라이버 감싸기 층에 넣는 것(M7-C, 2026-11-30). 코어(sim.py, learn/)는 고치지 않고 세션의
인스턴스만 바꿔 끼운다(`obs_delay.py`, `scan_slice.py`와 같은 방식).

1. 스캔 모형(LiDAR 실측 잡음): 학습 환경과 **같은 모형** `f1sim.scan_model.ScanModel`(레시피 "sensors"."scan"과 같은 꼴의 설정,
   `cars.scan_model_cfg`)을 드라이버가 읽는 스캔에 넣는다. 시뮬 LiDAR 자체 잡음은 차 자료에서 0(겹치지 않게).
   - 계획 드라이버(학습된 정책): 정책 관측(`PlanObs*`)에 붙임 -- 학습 코드가 붙이는 함수(`plan_policy.attach_scan_model`) 그대로.
     드라이버가 스캔 모형으로 학습해 저장 파일의 모형이 이미 붙어 있으면 차의 모형으로 바꾼다(차 = 실차의 센서).
   - 스캔 기준선(Follow-the-Gap 등, `adapt`로 스캔을 받음): 드라이버 감싸개가 `adapt` 앞에서 같은 모형을 거침.
   - 계획기 기준선(HYU_WS, `command_env`가 env.last_result.scan을 읽음): 부르는 동안만 그 행의 스캔을 모형을 거친 것으로 바꾼 결과를 봄.
   - 3D LiDAR 차: 넣지 않음(모형이 2D 부채꼴 기준).
   앱 화면의 LiDAR 점(스냅샷)은 시뮬 LiDAR 그대로(잡음 없는 쪽)다.
2. VESC 속도 설정값 기울기(실측 대회 bag 맞춤 가속 5.3 / 감속 5.1 m/s², PM 확정 11-30): 실차 방식(동역학)에서만, 차 행의 속도
   명령을 제어 주기마다 그 기울기 안으로 묶어 시뮬에 넘긴다(`sim.step`을 감쌈). 순수 지연과 기울기 제한은 순서를 바꿔도 같으므로
   명령 지연 앞에서 묶어도 실차(지연 뒤 VESC 안에서 묶음)와 같다. 그 뒤 1차 지연 두 단은 시뮬의 한 단(`cars.speed_response`, 반
   규칙)이 맡는다(대회 bag 4구간 RMSE 0.171 m/s, 두 단 모형 자체 0.164). 이상 실행에는 넣지 않는다(계획대로 정확히).
3. 차의 응답 방식의 속도 값: 세션을 만드는 동안 `engine.response_config`를 감싸 그 설정의 speed.cmd_delay / ramp_up / ramp_down /
   loop_tau를 차 값(한 값)으로 바꾼다. 기본 설정 자체는 `engine.RESPONSE_CONFIG`(exec_response_la5_curr, 커리큘럼 없음).
"""
from __future__ import annotations

import contextlib
import dataclasses
from typing import Optional

import numpy as np
import torch


def _model(cfg: dict, n: int, fov: float, range_max: float, B: int, device, seed: int):
    from ..scan_model import ScanModel
    return ScanModel(cfg, n, fov, range_max, B, device, seed=seed)


class ScanDriverProxy:
    """스캔 기준선 감싸개: `adapt(거리)` 앞에서 스캔 모형을 거침. 나머지 속성은 원래 드라이버 그대로(scan_slice.SliceDriver와 같은 꼴)."""

    def __init__(self, inner, cfg: dict, n: int, fov: float, range_max: float, seed: int):
        object.__setattr__(self, "inner", inner)
        self.cfg, self.n, self.fov, self.range_max, self.seed = cfg, int(n), float(fov), float(range_max), int(seed)
        self.sm = None
        self.calls = 0

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "inner"), k)

    def adapt(self, ranges_m):
        r = np.asarray(ranges_m, np.float32)
        two = r.ndim == 2
        rt = torch.from_numpy(r if two else r[None])
        if self.sm is None or self.sm.B != rt.shape[0]:
            self.sm = _model(self.cfg, self.n, self.fov, self.range_max, int(rt.shape[0]), "cpu", self.seed)
        self.calls += 1
        out = self.sm.apply(rt).numpy()
        return self.inner.adapt(out if two else out[0])


class PlannerScanProxy:
    """계획기 기준선 감싸개(`command_env`): 부르는 동안만 env.last_result를 그 행의 스캔에 모형의 잡음을 더한 사본으로 바꿈."""

    def __init__(self, inner, cfg: dict, n: int, fov: float, range_max: float, seed: int):
        object.__setattr__(self, "inner", inner)
        self.cfg, self.n, self.fov, self.range_max, self.seed = cfg, int(n), float(fov), float(range_max), int(seed)
        self.sm = None
        self.calls = 0

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "inner"), k)

    def command_env(self, env, rows):
        lr = env.last_result
        if lr is None:
            return self.inner.command_env(env, rows)
        if self.sm is None or self.sm.B != int(rows.numel()):
            self.sm = _model(self.cfg, self.n, self.fov, self.range_max, int(rows.numel()), lr.scan.device, self.seed)
        from ..scan_fill import invalid_mask
        raw = lr.scan[rows].float()
        # 잡음만: 무효 빔(응답 없음)은 그 값 그대로 둔다 -- 이 스택은 무효 값을 스스로 다룬다(실차 /scan의 65.533처럼)
        noisy = torch.where(invalid_mask(raw), raw, self.sm.apply(raw))
        scan = lr.scan.clone()
        scan[rows] = noisy.to(scan.dtype)
        self.calls += 1
        env.last_result = dataclasses.replace(lr, scan=scan)
        try:
            return self.inner.command_env(env, rows)
        finally:
            env.last_result = lr


def install_scan_model(engine, cfg: Optional[dict], seed: int = 0) -> Optional[dict]:
    """드라이버가 읽는 스캔에 차의 스캔 모형을 넣음. 넣은 곳 {kind, ...} 또는 None(모형 없음·3D·넣을 곳 없음)"""
    if not cfg:
        return None
    env, sim = engine.env, engine.sim
    if getattr(sim.lidar, "elevations", None) is not None:
        return {"kind": "none", "why": "3D LiDAR: 스캔 모형은 2D 부채꼴 기준"}
    L = sim.cfg.lidar
    n, fov, rmax = int(L.n_beams), float(L.fov), float(L.range_max)
    sess = engine.session
    if not sess.get("policy_idle"):
        obs = getattr(sess.get("act_fn"), "obs", None)
        if obs is None or not hasattr(obs, "reset_rows") or not hasattr(obs, "lid"):
            return {"kind": "none", "why": "정책 관측에 스캔 모형을 붙일 곳이 없음"}
        from ..learn.plan_policy import attach_scan_model
        had = getattr(obs, "scan_model", None) is not None
        attach_scan_model(obs, {"scan": cfg}, seed=seed)
        return {"kind": "policy", "replaced_checkpoint_model": had}
    drivers = getattr(env, "external_drivers", None) or {}
    drv = drivers.get(0)
    if drv is None:
        return {"kind": "none", "why": "드라이버 없음"}
    if isinstance(drv, (ScanDriverProxy, PlannerScanProxy)):
        return {"kind": "none", "why": "이미 넣음"}
    if hasattr(drv, "command_env"):
        env.external_drivers[0] = PlannerScanProxy(drv, cfg, n, fov, rmax, seed)
        return {"kind": "planner"}
    if hasattr(drv, "adapt"):
        env.external_drivers[0] = ScanDriverProxy(drv, cfg, n, fov, rmax, seed)
        return {"kind": "scan_baseline"}
    return {"kind": "none", "why": "스캔을 받는 곳을 모르는 드라이버"}


def reseed(engine, seed: int) -> None:
    """(11-30) 넣은 스캔 모형의 난수를 세션 씨앗의 처음으로(세션 '처음부터'): 정책 관측의 모형은 생성기를 다시 심고, 드라이버
    감싸개의 모형은 다음 부름에 새로 만든다(같은 씨앗)."""
    obs = getattr(engine.session.get("act_fn"), "obs", None)
    sm = getattr(obs, "scan_model", None)
    if sm is not None:
        sm.gen.manual_seed(int(seed) + 7027)            # ScanModel이 만들 때 심는 값과 같음
    for drv in (getattr(engine.env, "external_drivers", None) or {}).values():
        if isinstance(drv, (ScanDriverProxy, PlannerScanProxy)):
            drv.seed, drv.sm = int(seed), None


class VescRamp:
    """실차 방식: 차 행의 속도 명령을 VESC 설정값 기울기(가속 up, 감속 down [m/s²]) 안으로 묶어 시뮬에 넘김(`sim.step` 감쌈).
    판이 새로 시작한 행(env.ep_step == 0)은 설정값을 그 차의 지금 속도에서 다시 시작. `rows`: 묶을 행(기본: 경주마다 0번 자리 =
    예선의 차; 본선은 기울기가 같은 행끼리 하나)."""

    def __init__(self, engine, up: float, down: float, rows: Optional[torch.Tensor] = None):
        from .. import dynamics as dyn
        self.env, self.sim = engine.env, engine.sim
        self.up, self.down = float(up), float(down)
        self.dt = float(self.sim.control_dt)
        slot = getattr(self.env, "slot", None)
        if rows is not None:
            self.rows = torch.as_tensor(rows, device=self.sim.device).long().flatten()
        else:
            self.rows = torch.nonzero(slot == 0).flatten() if slot is not None else torch.arange(self.env.B, device=self.sim.device)
        self.ivx = dyn.IVX
        self.vr: Optional[torch.Tensor] = None
        self.steps = 0
        self.limited = 0
        self._orig = self.sim.step
        self.sim.step = self

    def __call__(self, cmd: torch.Tensor):
        rows = self.rows
        v_now = self.sim.state[rows, self.ivx].to(cmd.dtype)
        fresh = self.env.ep_step[rows] == 0
        vr = v_now.clone() if self.vr is None else torch.where(fresh, v_now, self.vr.to(cmd.dtype))
        want = cmd[rows, 1]
        new = torch.minimum(torch.maximum(want, vr - self.down * self.dt), vr + self.up * self.dt)
        self.vr = new
        self.steps += 1
        self.limited += int((new != want).sum())
        cmd = cmd.clone()
        cmd[rows, 1] = new
        return self._orig(cmd)

    def stats(self) -> dict:
        return {"up": self.up, "down": self.down, "steps": self.steps,
                "limited_frac": round(self.limited / max(1, self.steps * int(self.rows.numel())), 4)}


def install(engine, rt: Optional[dict], seed: int = 0) -> dict:
    """세션 엔진에 차 자료의 실행 쪽 값(스캔 모형, 실차 방식의 VESC 기울기)을 넣는다. 넣은 것의 설명 사전."""
    rt = rt or {}
    info = {"scan_model": install_scan_model(engine, rt.get("scan_model"), seed=seed), "vesc_ramp": None,
            "response_speed": None, "seed": int(seed)}
    ramp = rt.get("vesc_ramp")
    if ramp and engine.exec_mode == "real":
        info["vesc_ramp"] = VescRamp(engine, ramp[0], ramp[1])
    resp = getattr(engine, "response", None)
    if engine.exec_mode == "response" and isinstance(resp, dict):
        info["response_speed"] = resp.get("car_speed")          # `response_patch`가 넣은 차 값(없으면 설정 파일 그대로)
    return info


def describe(info: Optional[dict]) -> Optional[dict]:
    """세션 정보(facts)에 적을 것"""
    if info is None:
        return None
    vr = info.get("vesc_ramp")
    return {"scan_model": info.get("scan_model"), "vesc_ramp": vr.stats() if vr is not None else None,
            "response_speed": info.get("response_speed"), "seed": info.get("seed")}


@contextlib.contextmanager
def response_patch(rt: Optional[dict]):
    """세션을 만드는 동안: 차의 응답 방식 설정의 속도 값을 차 값(한 값)으로. 차 자료에 없으면 그대로"""
    sp = (rt or {}).get("response_speed")
    if not sp:
        yield
        return
    from . import engine as E
    from ..exec_response import check_config
    orig = E.response_config

    def patched(ckpt, _o=orig, _sp=dict(sp)):
        d = _o(ckpt)
        cfg = d["config"]
        for k, v in _sp.items():
            cfg["speed"][k] = {"nominal": float(v), "range": [float(v), float(v)]}
        check_config(cfg)
        return dict(d, car_speed=dict(_sp))             # source(설정 파일·저장 파일)는 그대로: 속도 값만 차 자료

    E.response_config = patched
    try:
        yield
    finally:
        E.response_config = orig
