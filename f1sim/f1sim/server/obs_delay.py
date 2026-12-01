"""관측 쪽 지연(M3, 지연 예산 보고서 2026-11-29 §판단 재료 5): 정책이 스캔을 받아 계획을 내놓기까지의 시간(스캔 수신 + 추론)을
서버의 드라이버 감싸기 층에서 넣는다. 코어(gym_env, map_controller)는 고치지 않고, 세션의 인스턴스만 바꿔 끼운다.

계획 드라이버(학습된 드라이버, 실차 방식 = MAP 추종기)
- 정책은 지금처럼 결정 시각 k(0.1 s마다)의 스캔·자세로 계획을 만든다. 그 계획은 k의 차 자세를 기준으로 한 길이다.
- 계획은 지연 d 뒤의 제어 주기 k + n(n = d / 25 ms를 확률 반올림: 평균이 정확히 d)에 추종기에 넘어간다. 그 전까지 추종기는
  직전 계획을 그 계획이 나온 자세 기준으로 계속 따라간다(추종기의 "계획 유지" 경로 그대로).
- 넘어간 계획은 k의 자세를 기준으로 따라간다(그 사이 차가 움직인 만큼 계획이 차 뒤에 남는다 = 실차의 지연과 같음).
- 지연이 0이면 아무것도 바꿔 끼우지 않는다(지금까지와 같은 동작).
- 이상 실행(계획대로 정확히)에는 넣지 않는다(추종기가 없음).
- (12-01) 실차 방식의 기본 추종기(계획 추종, `plan_follow.PlanFollower`)는 `FollowerDelay`: 같은 지연 n 뒤에 계획을 넘기되
  계획의 시계를 n에서 시작한다(계획의 t = 0 = 관측 시각). 원점은 관측 시각의 추종기 자신의 추측 항법(바퀴 속도·자이로) 자세.

명령 드라이버(기준선: Follow-the-Gap 등) — 그 주기의 스캔으로 낸 (조향, 속도)를 n 주기 뒤에 적용한다.

d = 추론 시간 + 스캔 수신. 각각 차 자료의 한 값이거나 가정 범위 [lo, hi]이고, 범위면 결정마다 고르게 뽑는다.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import torch


class DelaySampler:
    def __init__(self, parts: dict, dt: float, seed: int = 0):
        self.parts = {k: (float(v[0]), float(v[1])) for k, v in (parts or {}).items()}
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)
        self.log: List[float] = []

    @property
    def active(self) -> bool:
        return any(hi > 0.0 for _, hi in self.parts.values())

    def mean_s(self) -> float:
        return sum(0.5 * (lo + hi) for lo, hi in self.parts.values())

    def steps(self) -> int:
        """이번 결정의 지연을 제어 주기 수로(확률 반올림)."""
        d = 0.0
        for lo, hi in self.parts.values():
            d += lo if hi <= lo else float(self.rng.uniform(lo, hi))
        self.log.append(d)
        x = d / self.dt
        n = int(math.floor(x))
        if self.rng.random() < x - n:
            n += 1
        return n


class _TrackerProxy:
    """env.tracker 자리에 넣는 감싸개: 속성 읽기·쓰기는 그대로 넘기고, 부를 때만 늦게 도착한 계획을 '유지 계획'으로 넣는다."""

    def __init__(self, tracker, owner: "PlanDelay"):
        object.__setattr__(self, "_tr", tracker)
        object.__setattr__(self, "_owner", owner)

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "_tr"), k)

    def __setattr__(self, k, v):
        setattr(object.__getattribute__(self, "_tr"), k, v)

    def __call__(self, action, v_meas, speed_cap, yaw_rate=None, delay=None):
        own = object.__getattribute__(self, "_owner")
        tr = object.__getattribute__(self, "_tr")
        own.before_tracker(tr)
        out = tr(action, v_meas, speed_cap, yaw_rate, delay)
        own.k += 1
        return out


class PlanDelay:
    """계획 드라이버(PlanRunner + MAP)에 관측 쪽 지연을 넣는다."""

    def __init__(self, engine, sampler: DelaySampler):
        self.eng = engine
        self.env = engine.env
        self.s = sampler
        self.runner = engine.session["act_fn"]
        self.lid = self.env.learner_ids
        self.k = 0                         # 추종기 호출 수 = 제어 주기
        self.pending: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.kk_act = None                 # 지금 따라가는 계획(곡률, 속도) — env.ext_plan_kv가 가리키는 버퍼
        self.vv_act = None
        self.released = 0
        self.delays_steps: List[int] = []
        engine.session["act_fn"] = self
        self.env.tracker = _TrackerProxy(self.env.tracker, self)

    # 정책 실행기 자리(콘솔 실행기가 매 주기 부름)
    def __call__(self, scan=None, ego=None):
        from ..plan_steps import SUB
        env = self.env
        due = (env._dec_cnt[self.lid] % SUB) == 0
        pose = env.sim.state[:, :3].clone()
        kv_before = env.ext_plan_kv
        out = self.runner(scan, ego)
        kv = env.ext_plan_kv
        # 이번 주기에 결정한 행이 있는가 = 실행기가 계획 묶음을 새로 걸었는가(`PlanRunner`는 결정한 행이 있을 때만
        # `env.ext_plan_kv = (kk, vv)`를 새 tuple로 건다: 같은 `_dec_cnt`로 같은 판단). 11-30: 전에는 `bool(due.any())`로
        # GPU에 물었다(매 주기 동기화 하나 -- GPU를 다른 일과 나눠 쓸 때 한 번에 수 ms)
        if kv is not None and kv is not kv_before:
            n = self.s.steps()
            self.delays_steps.append(n)
            # 결정한 행의 표(env 행 B개): 행 번호 목록(`lid[due]`, 동기화) 대신 장치 위의 표로 들고 있다가 그대로 씀
            rows = torch.zeros(env.B, dtype=torch.bool, device=env.device).index_copy_(0, self.lid, due)
            self.pending.append((self.k + n, rows, kv[0].clone(), kv[1].clone(), pose))
        if self.kk_act is None and kv is not None:
            self.kk_act, self.vv_act = kv[0].clone(), kv[1].clone()
            self._first = True
        if self.kk_act is not None:
            env.ext_plan_kv = (self.kk_act, self.vv_act)
        return out

    def __getattr__(self, k):                 # 실행기의 다른 속성(그림·상태)은 그대로
        return getattr(self.runner, k)

    def before_tracker(self, tr) -> None:
        from .. import map_controller as M
        from .. import plan_tw
        if self.kk_act is None:
            return
        ready = [p for p in self.pending if p[0] <= self.k]
        if ready:
            self.pending = [p for p in self.pending if p[0] > self.k]
            _, rows, kk, vv, pose = ready[-1]          # 같은 주기에 둘이 도착하면 나중 것
            # 결정한 행(`rows`, env 행 표)만 제자리에서 바꾼다(env와 추종기가 이 텐서를 들고 있음)
            self.kk_act.copy_(torch.where(rows[:, None], kk, self.kk_act))
            self.vv_act.copy_(torch.where(rows[:, None], vv, self.vv_act))
            self.released += 1
        if getattr(self, "_first", False):
            self._first = False                       # 첫 계획은 지금 자세에서(지연 없이 출발: 정지 상태)
            return
        if not ready or tr._held is None:
            hold = tr.hold_rows if tr.hold_rows is not None else torch.zeros(self.env.B, dtype=torch.bool, device=self.env.device)
            tr.hold_rows = hold | self.env.learner     # 새로 도착한 계획이 없으면 결정 주기에도 직전 계획을 유지
            return
        # 도착한 계획: 결정 시각 k의 자세 기준 길로 '유지 계획'에 넣는다(추종기는 유지 계획을 그 기준 자세에서 따라감)
        n_tw = int(math.ceil((self.kk_act.shape[1] * plan_tw.TW_DT * plan_tw.V_FWD + M.PLAN_WP_EXTRA_M) / M.PLAN_WP_SPACING)) + 1
        path, pv, pk, d_tw, tot_tw = plan_tw.run_path(self.kk_act, self.vv_act, M.PLAN_WP_SPACING, n_tw)
        v1 = torch.where(self.vv_act[:, 0].abs() < plan_tw.V_STOP, torch.zeros_like(self.vv_act[:, 0]), self.vv_act[:, 0])
        hp, hv, hk, h0 = tr._held
        m = rows
        if hp.shape == path.shape:
            tr._held = (torch.where(m[:, None, None], path.to(hp.dtype), hp), torch.where(m[:, None], pv.to(hv.dtype), hv),
                        torch.where(m[:, None], pk.to(hk.dtype), hk), torch.where(m[:, None], pose.to(h0.dtype), h0))
            if tr._held_tw is not None:
                a, b, c = tr._held_tw
                tr._held_tw = (torch.where(m, d_tw.to(a.dtype), a), torch.where(m, tot_tw.to(b.dtype), b), torch.where(m, v1.to(c.dtype), c))
            tr._held_ref = None
        hold = tr.hold_rows if tr.hold_rows is not None else torch.zeros(self.env.B, dtype=torch.bool, device=self.env.device)
        tr.hold_rows = hold | self.env.learner

    def stats(self) -> dict:
        d = np.asarray(self.s.log or [0.0]) * 1000
        n = np.asarray(self.delays_steps or [0])
        return {"kind": "plan", "decisions": len(self.delays_steps), "released": self.released,
                "delay_ms_mean": round(float(d.mean()), 2), "delay_ms_min": round(float(d.min()), 2),
                "delay_ms_max": round(float(d.max()), 2), "steps_mean": round(float(n.mean()), 3)}


class FollowerDelay:
    """(12-01) 계획 드라이버 + 계획 추종기(실차 방식의 기본, `plan_follow.PlanFollower`): 결정 시각 k의 계획을 지연 n 주기 뒤에
    추종기에 넘긴다. 그 전까지 추종기는 직전 계획을 그 계획의 시계대로 계속 따라간다. 넘어간 계획의 시계는 n에서 시작한다(계획의
    t = 0은 관측 = 정책이 본 스캔의 시각, `set_plan(k0=n)`), 원점은 관측 시각의 추종기 추측 항법 자세(실행기가 결정 때 잡아 둔 것).
    실행기(`PlanRunner`)의 추종기 자리에 넣는다: set_plan은 줄에 넣고, 주기마다 command_dr 앞에서 도착한 것을 넘긴다.
    첫 계획(직전 계획이 없음)은 지연 없이 넘긴다(MAP 쪽 `PlanDelay`와 같음: 정지 상태에서 출발). `sampler.steps()`는 결정마다 한 번."""

    def __init__(self, runner, sampler: DelaySampler):
        object.__setattr__(self, "_f", runner.follower)
        object.__setattr__(self, "s", sampler)
        object.__setattr__(self, "k", 0)                      # command_dr 호출 수 = 제어 주기
        object.__setattr__(self, "pending", [])
        object.__setattr__(self, "seen", None)                # 계획을 받은 적이 있는 행(첫 계획은 바로)
        object.__setattr__(self, "released", 0)
        object.__setattr__(self, "delays_steps", [])
        runner.follower = self

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "_f"), k)

    def __setattr__(self, k, v):
        setattr(object.__getattribute__(self, "_f"), k, v)

    def set_plan(self, rows, x, y, psi, v, delta, cmd_d=None, cmd_v=None, k0=0, origin=None) -> None:
        f = object.__getattribute__(self, "_f")
        m = torch.zeros(f.n, dtype=torch.bool, device=f.k.device)
        m[rows] = True
        seen = object.__getattribute__(self, "seen")
        if seen is None:
            seen = torch.zeros(f.n, dtype=torch.bool, device=f.k.device)
            object.__setattr__(self, "seen", seen)
        n = object.__getattribute__(self, "s").steps()
        object.__getattribute__(self, "delays_steps").append(n)
        first = not bool((m & seen).any())                    # 이 결정의 행 중 계획을 받은 적이 있는 행이 없다
        seen |= m
        if first:
            n = 0
        args = (x.clone(), y.clone(), psi.clone(), v.clone(), delta.clone(), None if origin is None else origin.clone())
        # 첫 계획(그 행들이 처음 받는 계획)은 바로(지연 0), 나머지는 n 주기 뒤. 한 결정의 행들은 같은 n(예선 한 대; 본선은 행마다
        # 실행기)
        object.__getattribute__(self, "pending").append((object.__getattribute__(self, "k") + n, m, args, n))

    def reset_rows(self, rows) -> None:
        """판이 다시 시작한 행: 줄에 있던 그 행의 계획은 버린다(새 판의 첫 계획은 바로)"""
        f = object.__getattribute__(self, "_f")
        r = torch.zeros(f.n, dtype=torch.bool, device=f.k.device)
        r[rows] = True
        keep = []
        for due_k, m, args, n in object.__getattribute__(self, "pending"):
            m2 = m & ~r
            if bool(m2.any()):
                sel = m2[m]                                       # 이 계획에 든 행 중 남는 행
                keep.append((due_k, m2, tuple(a[sel] if a is not None else None for a in args), n))
        object.__setattr__(self, "pending", keep)
        seen = object.__getattribute__(self, "seen")
        if seen is not None:
            seen &= ~r
        if hasattr(f, "reset_rows"):
            f.reset_rows(rows)

    def _release(self) -> None:
        f = object.__getattribute__(self, "_f")
        k_now = object.__getattribute__(self, "k")
        pend = object.__getattribute__(self, "pending")
        ready = [p for p in pend if p[0] <= k_now]
        if not ready:
            return
        object.__setattr__(self, "pending", [p for p in pend if p[0] > k_now])
        for _, m, (x, y, psi, v, d, o), n in ready:                # 차례대로: 같은 행이 둘이면 나중 것
            f.set_plan(m, x, y, psi, v, d, k0=n, origin=o)
            object.__setattr__(self, "released", object.__getattribute__(self, "released") + 1)

    def command_dr(self):
        self._release()
        out = object.__getattribute__(self, "_f").command_dr()
        object.__setattr__(self, "k", object.__getattribute__(self, "k") + 1)
        return out

    def command(self, st):
        self._release()
        out = object.__getattribute__(self, "_f").command(st)
        object.__setattr__(self, "k", object.__getattribute__(self, "k") + 1)
        return out

    def stats(self) -> dict:
        s = object.__getattribute__(self, "s")
        d = np.asarray(s.log or [0.0]) * 1000
        n = np.asarray(object.__getattribute__(self, "delays_steps") or [0])
        return {"kind": "plan_follower", "decisions": len(object.__getattribute__(self, "delays_steps")),
                "released": object.__getattribute__(self, "released"),
                "delay_ms_mean": round(float(d.mean()), 2), "delay_ms_min": round(float(d.min()), 2),
                "delay_ms_max": round(float(d.max()), 2), "steps_mean": round(float(n.mean()), 3)}


class CommandDelay:
    """명령 드라이버(기준선): 그 주기의 스캔으로 낸 명령을 n 주기 뒤에 적용(늦게 낸 명령이 먼저 도착하면 버림)."""

    def __init__(self, engine, sampler: DelaySampler):
        self.env = engine.env
        self.s = sampler
        self.k = 0
        self.queue: List[Tuple[int, torch.Tensor]] = []
        self.cur: Optional[torch.Tensor] = None
        self.delays_steps: List[int] = []
        orig = self.env._external_commands

        def delayed(cmd):
            out = orig(cmd)
            n = self.s.steps()
            self.delays_steps.append(n)
            self.queue.append((self.k + n, out.clone()))
            ready = [q for q in self.queue if q[0] <= self.k]
            if ready:
                self.cur = ready[-1][1]
                self.queue = [q for q in self.queue if q[0] > self.k]
            self.k += 1
            return self.cur if self.cur is not None else out
        self.env._external_commands = delayed

    def stats(self) -> dict:
        d = np.asarray(self.s.log or [0.0]) * 1000
        return {"kind": "command", "steps": len(self.delays_steps), "delay_ms_mean": round(float(d.mean()), 2),
                "steps_mean": round(float(np.mean(self.delays_steps or [0])), 3)}


def install(engine, parts: dict, seed: int = 0):
    """세션 엔진에 관측 쪽 지연을 넣는다. 지연이 0이거나 넣을 수 없는 방식이면 None(그대로)."""
    s = DelaySampler(parts, float(engine.sim.control_dt), seed)
    if not s.active:
        return None
    sess = engine.session
    if sess.get("policy_idle"):                         # 기준선이 차를 몬다(정책은 돌지 않음)
        return CommandDelay(engine, s)
    if sess.get("state_kind") == "plan" and engine.exec_mode == "real":
        runner = sess.get("act_fn")
        if getattr(runner, "follower_dr", False):        # (12-01) 계획 추종기(실차 방식의 기본)
            return FollowerDelay(runner, s)
        if getattr(engine.env, "tracker", None) is not None:
            return PlanDelay(engine, s)
    return None
