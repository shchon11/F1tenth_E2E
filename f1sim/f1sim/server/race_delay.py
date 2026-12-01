"""본선(두 대)의 관측 쪽 지연: `obs_delay.py`(예선, 차 한 대)와 같은 지연을 차마다 따로 넣는다(차 자료가 차마다 다를 수
있고, 한 차는 정책·다른 차는 명령 드라이버일 수 있다). 지연 값·뽑는 법은 `obs_delay.DelaySampler` 그대로.

- 계획 드라이버(정책이 모는 행, 실차 방식): `obs_delay.PlanDelay`와 같은 길에 행마다 자기 지연(행마다 자기 뽑기).
  예선 쪽은 결정 주기에 모든 행이 한 번에 같은 지연을 받고, 같은 주기에 둘이 도착하면 나중 것만 넣는다(한 대라 같음) --
  여기서는 행마다 따로 도착하므로 그 주기에 도착한 것을 모두 넣는다.
- 명령 드라이버(기준선·HYU_WS가 모는 행): `obs_delay.CommandDelay`와 같되 그 행의 명령만 늦춘다(정책 행의 추종기 명령은
  그대로 지나간다 -- 예선 쪽은 모든 행의 명령을 늦춰서, 두 대에 그대로 쓰면 정책 행이 두 번 늦어진다).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .obs_delay import DelaySampler, PlanDelay, _TrackerProxy


class RowPlanDelay(PlanDelay):
    """정책이 모는 행들(rows)에 행마다 자기 지연."""

    def __init__(self, engine, samplers: Dict[int, DelaySampler], rows: List[int]):
        self.eng = engine
        self.env = engine.env
        self.samplers = dict(samplers)
        self.s = next(iter(self.samplers.values()))          # 부모의 stats()가 읽는 것(첫 행)
        self.runner = engine.session["act_fn"]
        self.lid = self.env.learner_ids
        self.rows = [int(r) for r in rows]
        self.row_mask = torch.zeros(self.env.B, dtype=torch.bool, device=self.env.device)
        self.row_mask[self.rows] = True
        self.k = 0
        self.pending: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.kk_act = None
        self.vv_act = None
        self.released = 0
        self.delays_steps: List[int] = []
        self.delays_by_row: Dict[int, List[int]] = {r: [] for r in self.rows}
        engine.session["act_fn"] = self
        self.env.tracker = _TrackerProxy(self.env.tracker, self)

    def __call__(self, scan=None, ego=None):
        from ..plan_steps import SUB
        env = self.env
        due = (env._dec_cnt % SUB) == 0
        pose = env.sim.state[:, :3].clone()
        kv_before = env.ext_plan_kv
        out = self.runner(scan, ego)
        kv = env.ext_plan_kv
        # 결정한 행이 없으면(실행기가 계획 묶음을 새로 걸지 않음, `obs_delay.PlanDelay`와 같은 판단) 물을 것이 없다(11-30)
        if kv is not None and kv is not kv_before:
            hc = getattr(self.eng, "host_counts_now", None)     # 서버가 지난 주기 끝에 읽어 둔 결정 시계(같은 값, `fast.py`)
            if hc is not None:
                flags = [int(hc[1][r]) % SUB == 0 for r in self.rows]
            else:
                flags = due[self.rows].tolist()                 # 장치->호스트 한 번(결정한 주기만)
            due_rows = [r for r, f in zip(self.rows, flags) if f]
            for r in due_rows:
                n = self.samplers[r].steps()
                self.delays_steps.append(n)
                self.delays_by_row[r].append(n)
                self.pending.append((self.k + n, self._row_index(r), kv[0].clone(), kv[1].clone(), pose))
        if self.kk_act is None and kv is not None:
            self.kk_act, self.vv_act = kv[0].clone(), kv[1].clone()
            self._first = True
        if self.kk_act is not None:
            env.ext_plan_kv = (self.kk_act, self.vv_act)
        return out

    def _row_index(self, r: int):
        """행 r의 장치 위 번호 텐서(한 번 만들어 둠: 매번 `torch.tensor([r], device=...)`는 호스트->장치 복사)"""
        c = getattr(self, "_row_idx", None)
        if c is None:
            c = self._row_idx = {}
        if r not in c:
            c[r] = torch.tensor([r], device=self.env.device)
        return c[r]

    def before_tracker(self, tr) -> None:
        from .. import map_controller as M
        from .. import plan_tw
        if self.kk_act is None:
            return
        ready = [p for p in self.pending if p[0] <= self.k]
        hold_base = tr.hold_rows if tr.hold_rows is not None else torch.zeros(self.env.B, dtype=torch.bool,
                                                                               device=self.env.device)
        m = torch.zeros(self.env.B, dtype=torch.bool, device=self.env.device)
        pose_c = None
        if ready:
            self.pending = [p for p in self.pending if p[0] > self.k]
            for _, rows, kk, vv, pose in ready:                 # 차례대로: 같은 행이 둘이면 나중 것
                self.kk_act[rows] = kk[rows]
                self.vv_act[rows] = vv[rows]
                m.index_fill_(0, rows, True)
                pose_c = pose.clone() if pose_c is None else pose_c
                pose_c[rows] = pose[rows]
                self.released += 1
        if getattr(self, "_first", False):
            self._first = False
            return
        if not ready or tr._held is None:
            tr.hold_rows = hold_base | self.row_mask
            return
        n_tw = int(math.ceil((self.kk_act.shape[1] * plan_tw.TW_DT * plan_tw.V_FWD + M.PLAN_WP_EXTRA_M)
                             / M.PLAN_WP_SPACING)) + 1
        path, pv, pk, d_tw, tot_tw = plan_tw.run_path(self.kk_act, self.vv_act, M.PLAN_WP_SPACING, n_tw)
        v1 = torch.where(self.vv_act[:, 0].abs() < plan_tw.V_STOP, torch.zeros_like(self.vv_act[:, 0]), self.vv_act[:, 0])
        hp, hv, hk, h0 = tr._held
        if hp.shape == path.shape:
            tr._held = (torch.where(m[:, None, None], path.to(hp.dtype), hp), torch.where(m[:, None], pv.to(hv.dtype), hv),
                        torch.where(m[:, None], pk.to(hk.dtype), hk), torch.where(m[:, None], pose_c.to(h0.dtype), h0))
            if tr._held_tw is not None:
                a, b, c = tr._held_tw
                tr._held_tw = (torch.where(m, d_tw.to(a.dtype), a), torch.where(m, tot_tw.to(b.dtype), b),
                               torch.where(m, v1.to(c.dtype), c))
            tr._held_ref = None
        tr.hold_rows = hold_base | self.row_mask

    def stats(self) -> dict:
        out = {"kind": "plan", "rows": {}}
        for r, s in self.samplers.items():
            d = np.asarray(s.log or [0.0]) * 1000
            n = np.asarray(self.delays_by_row.get(r) or [0])
            out["rows"][str(r)] = {"decisions": len(self.delays_by_row.get(r) or []), "delay_ms_mean": round(float(d.mean()), 2),
                                   "delay_ms_max": round(float(d.max()), 2), "steps_mean": round(float(n.mean()), 3)}
        out["released"] = self.released
        return out


class RowCommandDelay:
    """명령 드라이버가 모는 행들에 행마다 자기 지연(그 행의 명령만)."""

    def __init__(self, engine, samplers: Dict[int, DelaySampler], rows: List[int]):
        self.env = engine.env
        self.samplers = dict(samplers)
        self.rows = [int(r) for r in rows]
        self.k = 0
        self.queue: Dict[int, List[Tuple[int, torch.Tensor]]] = {r: [] for r in self.rows}
        self.cur: Dict[int, Optional[torch.Tensor]] = {r: None for r in self.rows}
        self.delays_by_row: Dict[int, List[int]] = {r: [] for r in self.rows}
        orig = self.env._external_commands

        def delayed(cmd):
            out = orig(cmd)
            res = out.clone()
            for r in self.rows:
                n = self.samplers[r].steps()
                self.delays_by_row[r].append(n)
                self.queue[r].append((self.k + n, out[r].clone()))
                ready = [q for q in self.queue[r] if q[0] <= self.k]
                if ready:
                    self.cur[r] = ready[-1][1]
                    self.queue[r] = [q for q in self.queue[r] if q[0] > self.k]
                if self.cur[r] is not None:
                    res[r] = self.cur[r]
            self.k += 1
            return res
        self.env._external_commands = delayed

    def stats(self) -> dict:
        out = {"kind": "command", "rows": {}}
        for r, s in self.samplers.items():
            d = np.asarray(s.log or [0.0]) * 1000
            out["rows"][str(r)] = {"steps": len(self.delays_by_row.get(r) or []), "delay_ms_mean": round(float(d.mean()), 2),
                                   "steps_mean": round(float(np.mean(self.delays_by_row.get(r) or [0])), 3)}
        return out


class RaceDelays:
    """두 차의 지연을 한데: 정책 행(실차 방식일 때) + 명령 행."""

    def __init__(self, engine, parts_by_row: Dict[int, dict], policy_rows: List[int], command_rows: List[int], seed: int = 0):
        dt = float(engine.sim.control_dt)
        self.plan = self.cmd = None
        samp = {r: DelaySampler(parts_by_row.get(r) or {}, dt, seed + 7 * r) for r in (list(policy_rows) + list(command_rows))}
        pr = [r for r in policy_rows if samp[r].active]
        cr = [r for r in command_rows if samp[r].active]
        self.follow = {}
        runners = getattr(engine.session.get("act_fn"), "runners", None) or {}
        if pr and engine.exec_mode == "real" and engine.session.get("state_kind") == "plan" \
                and not engine.session.get("policy_idle") and any(getattr(runners.get(r), "follower_dr", False) for r in pr):
            # (12-01) 계획 추종기(실차 방식의 기본): 행마다 자기 실행기의 추종기에 자기 지연(`obs_delay.FollowerDelay`)
            from .obs_delay import FollowerDelay
            self.follow = {r: FollowerDelay(runners[r], samp[r]) for r in pr if getattr(runners.get(r), "follower_dr", False)}
        elif pr and engine.exec_mode == "real" and engine.session.get("state_kind") == "plan" \
                and getattr(engine.env, "tracker", None) is not None and not engine.session.get("policy_idle"):
            self.plan = RowPlanDelay(engine, {r: samp[r] for r in pr}, pr)
        if cr:
            self.cmd = RowCommandDelay(engine, {r: samp[r] for r in cr}, cr)

    @property
    def active(self) -> bool:
        return self.plan is not None or self.cmd is not None or bool(self.follow)

    def stats(self) -> dict:
        plan = self.plan.stats() if self.plan is not None else None
        if self.follow:
            plan = {"kind": "plan_follower", "rows": {str(r): d.stats() for r, d in self.follow.items()}}
        return {"plan": plan, "command": self.cmd.stats() if self.cmd is not None else None}
