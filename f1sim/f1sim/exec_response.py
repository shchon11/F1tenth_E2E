"""'이상 실행 + 차의 응답' (P1, 2026-11-29): 계획의 명령을 차의 성질만 거쳐 실행한다. 특정 추종기는 넣지 않는다.

학습 차는 지금처럼 운동학 자전거로 덮어쓰지만(`Sim.ideal_rows`), 명령과 그 운동학 모형 사이에 차의 응답이 끼어 있다.

조향  명령 -> 순수 지연 `steer.cmd_delay` -> VESC 서보 PWM 50 Hz 표본-유지(판마다 위상 무작위 = 명령마다 0~20 ms 대기)
      -> 서보 1차 응답 `servo_tau` + 속도 제한 `servo_rate` -> 타이어·요 응답(유효 조향 tan의 1차 지연 `yaw_tau`)
      -> 운동학 자전거(무게중심 기준, 시뮬레이터의 이상 실행과 같은 식)
속도  명령 -> 순수 지연 `speed.cmd_delay` -> 속도 설정값 기울기 제한(`ramp_up` / `ramp_down`)
      -> 속도 루프(1차 지연 두 단, 각 `loop_tau`; 저항은 루프가 메움) -> 모터·제동 한계(차의 a_max, v_switch, a_brake)
관측  결정 k의 계획은 관측 시각 t_k 기준의 명령 시간표. 관측 지연 d(스캔 수신 + 추론 + 고정분) 동안은 직전 계획의 다음 명령이
      계속 나간다(`new_plan` / `on_step`). d는 제어 주기 단위로 확률 반올림(평균이 정확히 d), 새 시뮬 서버의 `server/obs_delay.py`와
      같은 방식.

타이어·요 응답을 어떻게 다루나 (P1_ENV.md 2절): 운동학 모형에 유효 조향의 1차 지연 하나를 더한다. 동역학 모형 + 이상적 추종은
특정 추종기(역동역학)를 만들어 넣는 셈이고 아직 불확실한 타이어 모형을 함께 외우게 한다. 지연 없이 운동학만 두면 실차의 S자
계단응답을 못 맞춘다(50 %가 이르고 90 %가 늦음). 순수 지연에는 PWM 대기의 평균(10 ms)을 넣지 않는다 -- PWM을 따로 두므로
같은 몫을 두 번 세지 않게.

상태는 모두 (B,) 텐서이고 제자리 갱신만 한다: `Sim._roll_physics`가 CUDA 그래프로 캡처되어도 같은 저장소를 읽고 쓴다. 장면
재시작(`learn/scene_replay.py`)은 env를 따라가며 (B, ...) 텐서를 모두 저장·복원하므로 이 객체의 상태와 판마다 뽑은 값도 함께
돌아온다. 배율 `scale`(커리큘럼)은 0차원이라 장면이 덮어쓰지 않는다.
"""
from __future__ import annotations

import copy
import json
import math
import os
from typing import Dict, Optional

import torch

from . import dynamics as dyn

DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "learn", "configs", "exec_response.json")

#: 계획 하나의 제어 주기 수(0.1 s 결정 / 0.025 s 제어) -- `plan_steps.SUB`와 같아야 함(만들 때 확인)
SUB = 4
#: 계획 하나의 명령 수 -- `plan_steps.N_STEP * SUB`
PLAN_CMDS = 40

#: 판마다 뽑는 값: (설정 경로, 속성 이름)
_DRAWN = (("steer.cmd_delay", "d_s"), ("steer.servo_tau", "tau_s"), ("steer.servo_rate", "sv"), ("steer.yaw_tau", "tau_y"),
          ("steer.gain", "gain"), ("steer.trim", "trim"), ("speed.cmd_delay", "d_v"), ("speed.ramp_up", "r_up"),
          ("speed.ramp_down", "r_dn"), ("speed.loop_tau", "tau_v"), ("obs.inference", "d_inf"))
#: (11-30, la3) drawn only when the config has them -- a config without them draws exactly what it drew before (bit-identical):
#: the servo as a second-order (underdamped) system with a rate limit (`steer.servo_model` "second_order": natural frequency
#: `servo_wn` [rad/s], damping `servo_zeta`; the existing `servo_rate` is its rate limit) and the linkage's play `backlash` [rad]
_DRAWN_OPT = (("steer.servo_wn", "wn_s"), ("steer.servo_zeta", "z_s"), ("steer.backlash", "bl"), ("steer.servo_span.lambda", "span_l"))
#: (11-30, la3) `steer.servo_span`: where the loaded servo lies between two ends is not known (the 120 fps video was taken with
#: the car lifted: the unloaded, fastest end), so each car draws lambda in [0, 1] and its servo time constant, rate limit and
#: yaw lag are interpolated between the ends {"servo_tau": [a, b], "servo_rate": [a, b], "yaw_tau": [a, b]} -- every pair fitted
#: so that the command -> yaw rate response stays on the driving bags' 10/50/90 % (the yaw lag takes what the servo gives up)
_SPAN_KEYS = (("servo_tau", "tau_s"), ("servo_rate", "sv"), ("yaw_tau", "tau_y"))


def load_config(spec=None) -> Dict:
    """설정 dict. `spec`: None / "" = 기본 파일, 경로 = 그 파일, dict = 그대로(복사). 검사까지."""
    if spec is None or spec == "" or spec is True:
        spec = DEFAULT_CONFIG
    if isinstance(spec, dict):
        cfg = copy.deepcopy(spec)
    else:
        with open(spec) as f:
            cfg = json.load(f)
        cfg["_path"] = os.path.abspath(spec)
    check_config(cfg)
    return cfg


def _get(cfg: Dict, path: str):
    o = cfg
    for k in path.split("."):
        o = o[k]
    return o


def check_config(cfg: Dict) -> None:
    for path, _ in _DRAWN:
        e = _get(cfg, path)
        lo, hi = (float(x) for x in e["range"])
        if not (lo <= hi):
            raise ValueError(f"exec_response {path}: range lo > hi ({lo}, {hi})")
        if path.endswith(("delay", "tau", "inference")) and lo < 0:
            raise ValueError(f"exec_response {path}: negative time {lo}")
        if path.endswith(("rate", "ramp_up", "ramp_down")) and lo <= 0:
            raise ValueError(f"exec_response {path}: must be > 0")
    if float(cfg["steer"]["pwm_period"]) < 0:
        raise ValueError("exec_response steer.pwm_period < 0")
    rx = [float(x) for x in cfg["obs"]["scan_rx"]]
    worst = rx[1] + float(cfg["obs"]["inference"]["range"][1]) + float(cfg["obs"].get("fixed", 0.0))
    # 관측 지연이 3 제어 주기(75 ms) 이상이면 결정 k의 시각에 계획 k-1이 아직 적용되지 않았을 수 있다: 그때 '직전 계획'은 적용 중인
    # 계획(k-2)과 대기 중인 계획(k-1) 둘이 되는데, 이 구현은 그 경우를 다루지 않으므로 받지 않는다 (P1_ENV.md 5절)
    if worst >= (SUB - 1) * 0.025 - 1e-9:
        raise ValueError(f"exec_response obs: worst-case observation delay {worst * 1e3:.1f} ms >= {(SUB - 1) * 25} ms "
                         "(a plan would not be in effect by the next decision; not supported)")
    c = cfg.get("curriculum", {})
    if not 0.0 <= float(c.get("s0", 1.0)) <= 1.0:
        raise ValueError("exec_response curriculum.s0 in [0, 1]")
    la = float(cfg["speed"].get("lookahead", 0.0))
    if not 0.0 <= la <= 0.5:
        raise ValueError(f"exec_response speed.lookahead {la} s: in [0, 0.5]")
    sm = str(cfg["steer"].get("servo_model", "first_order"))
    if sm not in ("first_order", "second_order"):
        raise ValueError(f"exec_response steer.servo_model {sm}: first_order / second_order")
    if sm == "second_order":
        for path in ("steer.servo_wn", "steer.servo_zeta"):
            e = _get(cfg, path)
            if not 0 < float(e["range"][0]) <= float(e["range"][1]):
                raise ValueError(f"exec_response {path}: range must be > 0 and lo <= hi")
    if "servo_span" in cfg["steer"]:
        sp_ = cfg["steer"]["servo_span"]
        lo, hi = (float(x) for x in sp_["lambda"]["range"])
        if not 0.0 <= lo <= hi <= 1.0:
            raise ValueError("exec_response steer.servo_span.lambda: range in [0, 1]")
        for k_, _ in _SPAN_KEYS:
            if len(sp_[k_]) != 2 or min(float(x) for x in sp_[k_]) <= 0:
                raise ValueError(f"exec_response steer.servo_span.{k_}: two positive ends")
    if "backlash" in cfg["steer"]:
        e = cfg["steer"]["backlash"]
        if not 0 <= float(e["range"][0]) <= float(e["range"][1]) < 0.2:
            raise ValueError("exec_response steer.backlash: range in [0, 0.2) rad, lo <= hi")


def _read_ahead(sched: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """(B,) the schedule (B, PLAN_CMDS) at the fractional index k (B,), linear between control steps, clamped to its ends"""
    k = k.clamp(0.0, float(sched.shape[1] - 1))
    i0 = torch.floor(k).long().clamp(max=sched.shape[1] - 1)
    i1 = (i0 + 1).clamp(max=sched.shape[1] - 1)
    w = (k - i0.to(k.dtype)).to(sched.dtype)
    return sched.gather(1, i0[:, None])[:, 0] * (1.0 - w) + sched.gather(1, i1[:, None])[:, 0] * w


def curriculum_scale(cfg: Dict, update: int) -> float:
    """update u의 배율 s: u <= u0 에서 s0, u0..u1 선형, u >= u1 에서 1"""
    c = cfg.get("curriculum", {}) or {}
    s0, u0, u1 = float(c.get("s0", 1.0)), int(c.get("u0", 0)), int(c.get("u1", 0))
    if u1 <= u0:
        return 1.0 if update > u0 or s0 >= 1.0 else s0
    if update <= u0:
        return s0
    if update >= u1:
        return 1.0
    return s0 + (1.0 - s0) * (update - u0) / float(u1 - u0)


class CarResponse:
    """B대 차의 응답 모형과 관측 지연 시간표. `Sim.set_ideal_response`로 붙이고, `GymEnv.enable_ideal(resp=...)`가 만든다."""

    def __init__(self, cfg: Dict, B: int, device, physics_dt: float, control_dt: float, seed: int = 0,
                 nominal: bool = False):
        check_config(cfg)
        self.cfg = cfg
        self.B = int(B)
        self.device = torch.device(device)
        self.dt = float(physics_dt)
        self.cdt = float(control_dt)
        if abs(self.cdt * SUB - 0.1) > 1e-9:
            raise ValueError(f"exec_response: a decision is {SUB} control steps of 25 ms (got control_dt {self.cdt})")
        self.nominal = bool(nominal)                  # True: 모든 차가 nominal 값(무작위화 끔)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed) + 104729)
        z = lambda: torch.zeros(self.B, device=self.device)
        for _, name in _DRAWN:
            setattr(self, name, z())
        self.pwm_period = float(cfg["steer"]["pwm_period"])
        self.rx = tuple(float(x) for x in cfg["obs"]["scan_rx"])
        self.obs_fixed = float(cfg["obs"].get("fixed", 0.0))
        #: (11-29) [s] the speed command is read this far ahead on the plan's speed profile (the controller's fixed, known
        #: lead -- like MAP's tw_speed_lead 0.141 s -- not a per-car draw); 0 = the profile's own time, as before
        self.v_la = float(cfg["speed"].get("lookahead", 0.0))
        # 상태 (판마다 reset)
        self.pwm_t = z()                              # 마지막 PWM 주기 시작 뒤 지난 시간 [s]
        self.pwm_hold = z()                           # 서보가 받는 펄스의 조향각 [rad]
        self.teff = z()                               # 유효 조향의 tan (타이어·요 응답 뒤)
        #: (11-30) the second-order servo's own states: its position / rate, and the wheel angle behind the play (used only
        #: with `steer.servo_model` "second_order"; the first-order servo reads the sim's steering state as before)
        self.so2 = str(cfg["steer"].get("servo_model", "first_order")) == "second_order"
        self.opt_drawn = tuple((p_, n_) for p_, n_ in _DRAWN_OPT if p_.split(".")[1] in cfg["steer"])
        for _, name in _DRAWN_OPT:
            setattr(self, name, z())
        self.sp = z(); self.sd = z(); self.wh = z()
        self.has_bl = "backlash" in cfg["steer"]
        self.span = cfg["steer"].get("servo_span")
        #: (11-30) speed lookahead's direction rule: "stop_ok" = a lead that reads the plan's stop (0) or past it into the other
        #: direction commands 0 (a stop first); absent = the rule of before (the lead dropped whenever its sign differs, which
        #: also dropped it on a planned stop)
        self.v_la_stop = bool(cfg["speed"].get("lookahead_stop_ok", False))
        #: (11-30) the VESC releases the motor for a speed command under `speed.zero_release` [m/s] (300 ERPM on the real car):
        #: the car rolls out on its resistance alone, and the speed loop restarts from the speed it then has. Absent = a zero
        #: command is a speed set point like any other (before)
        self.v_rel = float(cfg["speed"].get("zero_release", 0.0))
        self.v_ref = z()                              # VESC 속도 설정값(기울기 제한 뒤) [m/s]
        self.v_f = z()                                # 속도 루프 첫 단 [m/s]
        #: 0차원 배율(커리큘럼): 지연·시간상수 x s, 기울기 제한 / s. 장면 재시작이 덮어쓰지 않게 0차원
        self.scale = torch.ones((), device=self.device)
        # 관측 지연 시간표 (학습 차 행만 씀; 그 밖은 늘 비어 있음)
        self.cur_d = torch.zeros(self.B, PLAN_CMDS, device=self.device)
        self.cur_v = torch.zeros(self.B, PLAN_CMDS, device=self.device)
        self.prev_d = torch.zeros(self.B, PLAN_CMDS, device=self.device)
        self.prev_v = torch.zeros(self.B, PLAN_CMDS, device=self.device)
        self.has_cur = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        self.has_prev = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        self.n_obs = torch.zeros(self.B, dtype=torch.long, device=self.device)     # 이번 결정에서 직전 계획이 더 나가는 제어 주기 수
        self.j = torch.zeros(self.B, dtype=torch.long, device=self.device)         # 이번 결정 안의 제어 주기 번호
        self.obs_log = torch.zeros(3, device=self.device)                          # 뽑은 관측 지연: 결정 수, 합 [s], n 합

    # ------------------------------------------------------------------ 범위
    def max_delay(self) -> float:
        """명령 이력에서 읽는 가장 긴 순수 지연 [s] (배율 1)"""
        return max(float(self.cfg["steer"]["cmd_delay"]["range"][1]), float(self.cfg["speed"]["cmd_delay"]["range"][1]))

    def set_scale(self, s: float) -> None:
        self.scale.fill_(float(min(1.0, max(0.0, s))))

    # ------------------------------------------------------------------ 판 시작
    def reset(self, env_ids: torch.Tensor, state: torch.Tensor) -> None:
        """env_ids 차들의 값을 새로 뽑고 상태를 그 차의 지금 상태(`state` (n, STATE_DIM))에 맞춤. 시간표도 비움(첫 결정은 지연 없이)."""
        n = int(env_ids.numel())
        if n == 0:
            return
        for path, name in _DRAWN:
            e = _get(self.cfg, path)
            lo, hi = (float(x) for x in e["range"])
            if self.nominal or hi <= lo:
                v = torch.full((n,), float(e["nominal"]) if self.nominal else lo, device=self.device)
            else:
                v = lo + (hi - lo) * torch.rand(n, device=self.device, generator=self.gen)
            getattr(self, name)[env_ids] = v
        for path, name in self.opt_drawn:                   # (11-30) only the ones the config has, after the old draws
            e = _get(self.cfg, path)
            lo, hi = (float(x) for x in e["range"])
            if self.nominal or hi <= lo:
                v = torch.full((n,), float(e["nominal"]) if self.nominal else lo, device=self.device)
            else:
                v = lo + (hi - lo) * torch.rand(n, device=self.device, generator=self.gen)
            getattr(self, name)[env_ids] = v
        if self.span is not None:                           # (11-30) the servo / yaw split interpolated by the car's lambda
            lam = self.span_l[env_ids]
            for k_, name in _SPAN_KEYS:
                a_, b_ = (float(x) for x in self.span[k_])
                getattr(self, name)[env_ids] = a_ + (b_ - a_) * lam
        per = self.pwm_period
        if self.nominal:
            self.pwm_t[env_ids] = 0.5 * per
        else:
            self.pwm_t[env_ids] = per * torch.rand(n, device=self.device, generator=self.gen)
        st = state.to(self.device).float()
        self.pwm_hold[env_ids] = st[:, dyn.ISTEER]
        self.teff[env_ids] = torch.tan(st[:, dyn.ISTEER])
        self.sp[env_ids] = st[:, dyn.ISTEER]; self.wh[env_ids] = st[:, dyn.ISTEER]; self.sd[env_ids] = 0.0
        self.v_ref[env_ids] = st[:, dyn.IVX]
        self.v_f[env_ids] = st[:, dyn.IVX]
        self.has_cur[env_ids] = False
        self.has_prev[env_ids] = False
        self.n_obs[env_ids] = 0
        self.j[env_ids] = 0
        self.cur_d[env_ids] = 0.0; self.cur_v[env_ids] = 0.0; self.prev_d[env_ids] = 0.0; self.prev_v[env_ids] = 0.0

    def state_tensors(self) -> Dict[str, torch.Tensor]:
        """`Sim.warmup`이 되돌릴 상태"""
        return {k: getattr(self, k) for k in ("pwm_t", "pwm_hold", "teff", "sp", "sd", "wh", "v_ref", "v_f", "cur_d", "cur_v", "prev_d", "prev_v",
                                               "has_cur", "has_prev", "n_obs", "j")}

    # ------------------------------------------------------------------ 물리 부분걸음 (Sim._roll_physics 안)
    def substep(self, k: int, st_prev: torch.Tensor, cmd_hist: torch.Tensor, P: Dict[str, torch.Tensor], hist_len: int,
                ar: torch.Tensor):
        """제어 주기 안의 k번째 부분걸음(1 ms): (서보 각 d (B,), 속도 v (B,), 유효 조향 tan (B,)). 상태는 제자리 갱신."""
        dt, s = self.dt, self.scale
        t_sub = (k + 1) * dt
        # --- 조향: 순수 지연 (명령 이력은 제어 주기마다 일정한 값, 0 = 이번 주기)
        idx = torch.ceil((self.d_s * s - t_sub) / self.cdt).long().clamp(0, hist_len - 1)
        c_s = cmd_hist[ar, idx, 0] * self.gain + self.trim
        # --- VESC 서보 PWM 50 Hz: 주기가 시작될 때의 값을 다음 주기까지 유지
        per = (self.pwm_period * s).clamp_min(dt)
        t_new = self.pwm_t + dt
        edge = t_new >= per - 1e-9
        self.pwm_t.copy_(torch.where(edge, t_new - per, t_new))
        hold = torch.where(edge, c_s, self.pwm_hold)
        self.pwm_hold.copy_(hold)
        if self.so2:
            # --- (11-30) 서보: 2차(감쇠 부족) + 속도 제한, 120 fps 영상의 계단에 맞춤; 그 뒤 링크 유격(바퀴는 서보에서 반 유격
            # 넘게 벌어질 때만 따라감). 배율 s가 작아 이산화가 불안정해지는 곳(wn/s x dt > 0.5)은 명령 그대로(이상 실행 쪽)
            wn = self.wn_s / s.clamp_min(1e-6)
            acc = wn * wn * (hold - self.sp) - 2.0 * self.z_s * wn * self.sd
            sd = torch.maximum(torch.minimum(self.sd + acc * dt, self.sv), -self.sv)
            sp = self.sp + sd * dt
            fast = (wn * dt) > 0.5
            sp = torch.where(fast, hold, sp); sd = torch.where(fast, torch.zeros_like(sd), sd)
            stop = sp.abs() > P["s_max"]                               # the mechanical end: held there, its rate gone
            sp = torch.maximum(torch.minimum(sp, P["s_max"]), -P["s_max"]); sd = torch.where(stop, torch.zeros_like(sd), sd)
            half = 0.5 * self.bl
            wh = torch.minimum(torch.maximum(self.wh, sp - half), sp + half)
            self.sp.copy_(sp); self.sd.copy_(sd); self.wh.copy_(wh)
            d_i = torch.maximum(torch.minimum(wh, P["s_max"]), -P["s_max"])
        elif self.has_bl:
            # --- (11-30) 서보: 1차 응답 + 속도 제한, 그 뒤 링크 유격 (서보 위치는 따로 둠)
            s0 = self.sp
            a_s = (dt / (self.tau_s * s).clamp_min(1e-9)).clamp(max=1.0)
            lim = self.sv * dt
            sp = s0 + torch.maximum(torch.minimum((hold - s0) * a_s, lim), -lim)
            sp = torch.maximum(torch.minimum(sp, P["s_max"]), -P["s_max"])
            half = 0.5 * self.bl
            wh = torch.minimum(torch.maximum(self.wh, sp - half), sp + half)
            self.sp.copy_(sp); self.wh.copy_(wh)
            d_i = torch.maximum(torch.minimum(wh, P["s_max"]), -P["s_max"])
        else:
            # --- 서보: 1차 응답 + 속도 제한
            s0 = st_prev[:, dyn.ISTEER]
            a_s = (dt / (self.tau_s * s).clamp_min(1e-9)).clamp(max=1.0)
            lim = self.sv * dt
            d_i = s0 + torch.maximum(torch.minimum((hold - s0) * a_s, lim), -lim)
            d_i = torch.maximum(torch.minimum(d_i, P["s_max"]), -P["s_max"])
        # --- 타이어·요 응답: 유효 조향(tan)의 1차 지연
        a_y = (dt / (self.tau_y * s).clamp_min(1e-9)).clamp(max=1.0)
        teff = self.teff + (torch.tan(d_i) - self.teff) * a_y
        self.teff.copy_(teff)
        # --- 속도: 순수 지연 -> 설정값 기울기 제한 -> 루프 두 단 -> 모터·제동 한계
        idx_v = torch.ceil((self.d_v * s - t_sub) / self.cdt).long().clamp(0, hist_len - 1)
        c_v = cmd_hist[ar, idx_v, 1]
        vr = self.v_ref
        dirn = torch.where(vr.abs() > 1e-6, torch.sign(vr), torch.sign(c_v))
        grow = (c_v - vr) * dirn > 0                                  # 크기가 커지는 쪽(가속)
        rate = torch.where(grow, self.r_up, self.r_dn) / s.clamp_min(1e-6) * dt
        vr = vr + torch.maximum(torch.minimum(c_v - vr, rate), -rate)
        self.v_ref.copy_(vr)
        tau_v = (self.tau_v * s)
        a_v = (dt / tau_v.clamp_min(1e-9)).clamp(max=1.0)
        vf = self.v_f + (vr - self.v_f) * a_v
        self.v_f.copy_(vf)
        v0 = st_prev[:, dyn.IVX]
        res = P["c_roll"] * torch.tanh(v0 / 0.05) + P["c_drag"] * v0 * v0.abs()
        a_cmd = (vf - v0) / tau_v.clamp_min(dt) + res                 # 루프 + 저항 메움(적분기의 정상 상태)
        a = dyn.motor_accel(a_cmd, v0, P)
        res = torch.sign(v0) * torch.minimum(res.abs(), v0.abs() / dt)
        if self.v_rel > 0:
            # (11-30) 모터 해제: 명령이 해제 문턱 아래면 구동·제동 없이 저항만으로 굴러감; 루프는 그때 속도에서 다시 시작
            rel = c_v.abs() < self.v_rel
            a = torch.where(rel, torch.zeros_like(a), a)
            self.v_ref.copy_(torch.where(rel, v0, self.v_ref)); self.v_f.copy_(torch.where(rel, v0, self.v_f))
        v_i = v0 + (a - res) * dt
        return d_i, v_i, teff

    # ------------------------------------------------------------------ 관측 지연 시간표 (결정 / 제어 주기)
    def new_plan(self, rows: torch.Tensor, cmd_d: torch.Tensor, cmd_v: torch.Tensor) -> None:
        """결정마다: `rows`(env 행) 차들이 새 계획을 냈다. 계획의 명령 40개(0.025 s마다, 관측 시각 기준). 관측 지연을 뽑고, 그동안
        직전 계획의 다음 명령이 나가도록 시간표를 옮긴다. 직전 계획이 없는 차(판의 첫 결정)는 지연 없이 바로."""
        rows = rows.to(self.device)
        n = int(rows.numel())
        if n == 0:
            return
        self.prev_d[rows] = self.cur_d[rows]; self.prev_v[rows] = self.cur_v[rows]
        self.has_prev[rows] = self.has_cur[rows]
        self.cur_d[rows] = cmd_d.to(self.cur_d.dtype)[:, :PLAN_CMDS]
        self.cur_v[rows] = cmd_v.to(self.cur_v.dtype)[:, :PLAN_CMDS]
        self.has_cur[rows] = True
        self.j[rows] = 0
        lo, hi = self.rx
        rx = lo + (hi - lo) * torch.rand(n, device=self.device, generator=self.gen)
        d = (rx + self.d_inf[rows] + self.obs_fixed) * self.scale
        x = d / self.cdt
        nn_ = torch.floor(x)
        nn_ = nn_ + (torch.rand(n, device=self.device, generator=self.gen) < (x - nn_)).float()
        nn_ = torch.where(self.has_prev[rows], nn_, torch.zeros_like(nn_)).long().clamp(0, SUB - 1)
        self.n_obs[rows] = nn_
        self.obs_log += torch.stack([torch.tensor(float(n), device=self.device), d.sum(), nn_.float().sum()])

    def on_step(self, cmd: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """제어 주기마다(`GymEnv.step`, 이상 실행 행 `mask`): 관측 지연 안의 행은 직전 계획의 그 시각 명령(인덱스 SUB + j)으로 바꿈"""
        use = mask & self.has_prev & (self.j < self.n_obs)
        jj = (SUB + self.j).clamp(max=PLAN_CMDS - 1)[:, None]
        alt = torch.stack([self.prev_d.gather(1, jj)[:, 0], self.prev_v.gather(1, jj)[:, 0]], 1).to(cmd.dtype)
        out = torch.where(use[:, None], alt, cmd)
        if self.v_la > 0:
            # (11-29) the speed read `v_la` (x the curriculum scale) ahead on the plan in effect -- the previous plan during
            # the observation delay, this one after -- linear between control steps, the last command past the plan's end;
            # kept on the command's own value where the lead would change the direction (a change of direction stops first,
            # as MAP's lead)
            la = self.v_la * self.scale / self.cdt
            k_cur = self.j.to(self.cur_v.dtype) + la
            k_prev = (SUB + self.j).to(self.cur_v.dtype) + la
            v_cur = _read_ahead(self.cur_v, k_cur)
            v_prv = _read_ahead(self.prev_v, k_prev)
            v_la = torch.where(use, v_prv, v_cur).to(out.dtype)
            v_now = out[:, 1]
            if self.v_la_stop:                                    # (11-30) a planned stop is led too; past it: 0 first
                v_la = torch.where(torch.sign(v_la) * torch.sign(v_now) < 0, torch.zeros_like(v_la), v_la)
            else:
                v_la = torch.where(torch.sign(v_la) == torch.sign(v_now), v_la, v_now)
            out = torch.stack([out[:, 0], torch.where(mask & self.has_cur, v_la, v_now)], 1)
        self.j += 1
        return out

    def obs_stats(self) -> Dict[str, float]:
        n, ds, ns = (float(x) for x in self.obs_log.tolist())
        return {"decisions": n, "obs_delay_ms_mean": 1e3 * ds / max(n, 1.0), "obs_steps_mean": ns / max(n, 1.0)}

    def describe(self) -> str:
        c = self.cfg
        f = lambda p: _get(c, p)["range"]
        servo = (f"서보 2차 wn {f('steer.servo_wn')} rad/s, 감쇠 {f('steer.servo_zeta')}" if self.so2 else f"서보 {f('steer.servo_tau')} s")
        servo += f"(속도 {f('steer.servo_rate')} rad/s)"
        if self.span is not None:
            sp_ = self.span
            servo = (f"서보·요 나눔 lambda {sp_['lambda']['range']}: 서보 {sp_['servo_tau']} s(속도 {sp_['servo_rate']} rad/s), "
                     f"요 {sp_['yaw_tau']} s 사이")
        servo += f" + 유격 {f('steer.backlash')} rad" if "backlash" in c["steer"] else ""
        return (f"조향 순수지연 {f('steer.cmd_delay')} s + PWM {self.pwm_period * 1e3:g} ms 표본-유지 + {servo}"
                + ("" if self.span is not None else f" + 요 {f('steer.yaw_tau')} s") + f"; 속도 순수지연 {f('speed.cmd_delay')} s, 기울기 "
                f"{f('speed.ramp_up')}/{f('speed.ramp_down')} m/s^2, 루프 {f('speed.loop_tau')} s x2; 관측 수신 {list(self.rx)} + 추론 "
                f"{f('obs.inference')} + {self.obs_fixed} s" + (f"; 속도 명령은 계획에서 {self.v_la:g} s 앞을 읽음" if self.v_la > 0 else "")
                + ("(멈춤도 앞섬)" if self.v_la_stop else "") + (f"; 명령 {self.v_rel:g} m/s 아래 = 모터 해제" if self.v_rel > 0 else "")
                + (" [nominal]" if self.nominal else ""))
