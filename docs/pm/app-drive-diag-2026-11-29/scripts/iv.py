"""계획 전환 개입(PM 추가 과제 3, 2026-11-29). run_app.py --iv 로 켠다. 학습 없음, 기존 파일 수정 없음: 클래스·모듈 함수 바꿔 끼우기.

모든 차가 같은 제어 주기에 결정한다(세션 시작이 같고 다시 출발이 없음). 결정 = 0.1 s(제어 4주기)마다.

  hold2 / hold3   추종기가 새 계획을 2번 / 3번에 한 번만 받음(받지 않은 결정은 이전 계획을 그 계획이 나온 자리 기준으로 계속 따라감).
                  정책은 매 결정 그대로 돌고(관측·기억 주기는 학습과 같음) 추종기만 버린다. 속도 명령은 기준과 같은 규칙
                  (계획 시작 + 0.1 s 블록 + 속도 앞당김 0.141 s 지점의 계획 속도)을 받은 계획에서 계속 읽는다.
                  이상 실행에서는 받은 계획의 명령 열(1.0 s, 40칸)을 계속 읽는다.
  blend2          새 계획과 직전 계획을 같은 시각끼리 0.5 : 0.5 로 섞음(겹치는 0.9 s; 그 뒤는 새 계획)
  blend3g         최근 계획 3개를 같은 시각끼리 1 : 0.5 : 0.25(새 것이 무거움)
  blend3e         최근 계획 3개를 같은 시각끼리 1 : 1 : 1
                  (로봇 조작의 temporal ensembling: 같은 시각을 덮는 예측들의 가중 평균. 위치·속도를 섞고, 원래 계획은 섞기 전
                  것을 보관 = ACT 방식)
  splice          새 계획의 출발 자세를 차의 지금 자세가 아니라 '따라가던 계획 위의 지금 시각 점'(위치·방향)으로 옮김. 그 점이
                  차에서 0.3 m 넘게 떨어지면 차 자세에서 출발(기록에 횟수)
  (지연 보상 dcomp 는 MAP 매개변수라 run_app.py 가 F1SIM_MAP_OVERRIDE 로 넣는다)
"""
import math

import torch

from f1sim import map_controller as M
from f1sim import plan_tw
from f1sim.learn import plan_policy as PPm

STATS = {"decisions": 0, "accepted": 0, "splice_reset": 0, "splice_used": 0, "run_path_calls": 0}
DT_C = 0.025
N_PER = 4                                 # dense points per 0.1 s segment = control grid


def _world(D, pose):
    """body-frame dense (B, n, 5) [x, y, psi, v, t] at pose (B, 3) -> world (B, n, 4) [x, y, psi, v]"""
    c, s = torch.cos(pose[:, 2])[:, None], torch.sin(pose[:, 2])[:, None]
    x = pose[:, 0:1] + D[..., 0] * c - D[..., 1] * s
    y = pose[:, 1:2] + D[..., 0] * s + D[..., 1] * c
    return torch.stack([x, y, D[..., 2] + pose[:, 2:3], D[..., 3]], -1)


def _body(W, pose):
    c, s = torch.cos(pose[:, 2])[:, None], torch.sin(pose[:, 2])[:, None]
    dx, dy = W[..., 0] - pose[:, 0:1], W[..., 1] - pose[:, 1:2]
    return torch.stack([dx * c + dy * s, -dx * s + dy * c, W[..., 2] - pose[:, 2:3], W[..., 3]], -1)


def _resample(Wb, spacing, n):
    """body-frame time path (B, m, 4) -> waypoints every `spacing` m of arc: (B, n, 2), speed (B, n), curvature (B, n), total (B,)"""
    B, m, _ = Wb.shape
    d = (Wb[:, 1:, :2] - Wb[:, :-1, :2]).norm(dim=-1)
    s = torch.cat([torch.zeros(B, 1, device=Wb.device, dtype=Wb.dtype), torch.cumsum(d, 1)], 1)      # (B, m)
    tot = s[:, -1]
    sg = torch.arange(n, device=Wb.device, dtype=Wb.dtype)[None] * spacing
    sq = torch.minimum(sg, tot[:, None])
    idx = torch.searchsorted(s.contiguous(), sq.contiguous()).clamp(1, m - 1)
    s0, s1 = s.gather(1, idx - 1), s.gather(1, idx)
    w = ((sq - s0) / (s1 - s0).clamp_min(1e-6)).clamp(0, 1)
    g = lambda a: a.gather(1, idx - 1) * (1 - w) + a.gather(1, idx) * w
    px, py, pv = g(Wb[..., 0]), g(Wb[..., 1]), g(Wb[..., 3])
    # heading from the path itself (smooth), curvature = d heading / d s
    hx = torch.cat([Wb[:, 1:, 0] - Wb[:, :-1, 0], Wb[:, -1:, 0] - Wb[:, -2:-1, 0]], 1)
    hy = torch.cat([Wb[:, 1:, 1] - Wb[:, :-1, 1], Wb[:, -1:, 1] - Wb[:, -2:-1, 1]], 1)
    psi = torch.atan2(hy, hx)
    psi = psi[:, :1] + torch.cumsum(torch.cat([torch.zeros_like(psi[:, :1]), torch.atan2(torch.sin(psi[:, 1:] - psi[:, :-1]),
                                                                                         torch.cos(psi[:, 1:] - psi[:, :-1]))], 1), 1)
    kap_t = torch.cat([(psi[:, 1:] - psi[:, :-1]) / d.clamp_min(1e-4), torch.zeros_like(psi[:, :1])], 1)
    kap_t = torch.where(torch.cat([d, d[:, -1:]], 1) < 1e-4, torch.zeros_like(kap_t), kap_t)
    pk = g(kap_t)
    pe = g(psi)[:, -1:]
    over = (sg - tot[:, None]).clamp_min(0)
    px = px + over * torch.cos(pe); py = py + over * torch.sin(pe)
    pk = torch.where(sg > tot[:, None], torch.zeros_like(pk), pk)
    return torch.stack([px, py], -1), pv, pk, tot


class IV:
    def __init__(self, mode):
        self.mode = mode
        self.hold_m = {"hold2": 2, "hold3": 3}.get(mode, 1)
        self.hist = []                       # world dense plans (B, 41, 4) newest last, raw (as issued)
        self.follow = None                   # world dense plan (B, 41, 4) the car follows (after the intervention)
        self.age = 0                         # control steps since the followed plan was issued
        self.dec_i = 0
        self.tracker = None
        self.pose = None
        self.acc_dense = None                # hold: the accepted plan's dense (B, 121, 5) for the speed rule

    # ------------------------------------------------------------------ MAP side
    def install_map(self):
        iv = self
        _call = M.MAPPlanTracker.__call__
        _run_path = plan_tw.run_path
        _dense = plan_tw.dense

        def run_path(kappa, v, spacing, n):
            out = _run_path(kappa, v, spacing, n)
            STATS["run_path_calls"] += 1
            if iv.mode not in ("blend2", "blend3g", "blend3e", "splice") or iv.pose is None:
                return out
            path, pv, pk, d, total = out
            pose = iv.pose
            D = _dense(kappa, v, N_PER)                              # (B, 41, 5) body frame at the issue pose
            Wn = _world(D, pose)
            if iv.mode == "splice":
                W = Wn
                if iv.follow is not None:
                    j = min(iv.age, iv.follow.shape[1] - 1)
                    A = iv.follow[:, j, :3]                           # the followed plan's point at this time
                    far = (A[:, :2] - pose[:, :2]).norm(dim=1) > 0.3
                    STATS["splice_reset"] += int(far.sum()); STATS["splice_used"] += int((~far).sum())
                    anchor = torch.where(far[:, None], pose, A)
                    W = _world(D, anchor)
            else:
                ws = {"blend2": [1.0, 1.0], "blend3g": [1.0, 0.5, 0.25], "blend3e": [1.0, 1.0, 1.0]}[iv.mode]
                num = Wn[..., [0, 1, 3]] * ws[0]
                den = torch.full_like(Wn[..., 0], ws[0])
                for k, wk in enumerate(ws[1:], start=1):
                    if len(iv.hist) < k:
                        break
                    old = iv.hist[-k]                                  # issued k decisions (0.1 k s) ago
                    sh = 4 * k
                    seg = old[:, sh:, :]                               # its points from now on
                    L = seg.shape[1]
                    num[:, :L] += seg[..., [0, 1, 3]] * wk
                    den[:, :L] += wk
                bl = num / den[..., None]
                W = torch.stack([bl[..., 0], bl[..., 1], Wn[..., 2], bl[..., 2]], -1)
            iv.hist.append(Wn); iv.hist = iv.hist[-3:]
            iv.follow = W; iv.age = 0
            Wb = _body(W, pose)
            path2, pv2, pk2, tot2 = _resample(Wb, spacing, n)
            # speed past the run's end as the original rule
            pv2 = torch.where(torch.arange(n, device=pv.device)[None] * spacing > tot2[:, None], pv[:, -1:].expand_as(pv2), pv2)
            keep = (d <= 0) | (tot2 < 0.05) | (total < 0.05)          # backing / standing plans: the original path
            STATS["kept_orig"] = STATS.get("kept_orig", 0) + int(keep.sum())
            path2 = torch.where(keep[:, None, None], path, path2.to(path.dtype))
            pv2 = torch.where(keep[:, None], pv, pv2.to(pv.dtype)); pk2 = torch.where(keep[:, None], pk, pk2.to(pk.dtype))
            tot2 = torch.where(keep, total, tot2.to(total.dtype))
            iv._dense_override = (W, pose, keep)
            return path2.to(path.dtype), pv2.to(pv.dtype), pk2.to(pk.dtype), d, tot2.to(total.dtype)

        def dense(kappa, v, n_per=12):
            D = _dense(kappa, v, n_per)
            ov = getattr(iv, "_dense_override", None)
            if ov is None or iv.mode not in ("blend2", "blend3g", "blend3e", "splice"):
                return D
            W, pose, keep = ov
            iv._dense_override = None
            # the speed column the speed rule reads: the intervention's plan speed at D's times
            t = D[..., 4]
            pos = (t / DT_C).clamp(0, W.shape[1] - 1)
            i0 = pos.floor().long().clamp(max=W.shape[1] - 2); w = pos - i0.to(pos.dtype)
            vv = W[..., 3].gather(1, i0) * (1 - w) + W[..., 3].gather(1, i0 + 1) * w
            Wb = _body(W, pose)
            xb = Wb[..., 0].gather(1, i0) * (1 - w) + Wb[..., 0].gather(1, i0 + 1) * w
            yb = Wb[..., 1].gather(1, i0) * (1 - w) + Wb[..., 1].gather(1, i0 + 1) * w
            out_ = torch.stack([xb, yb, D[..., 2], vv, t], -1)
            return torch.where(keep[:, None, None], D, out_.to(D.dtype))        # backing / standing plans: as issued

        plan_tw.run_path = run_path
        plan_tw.dense = dense

        def call(self_, action, v_meas, speed_cap, yaw_rate=None, delay=None):
            iv.tracker = self_
            iv.age += 1                                  # control steps since the followed plan was issued (reset in run_path)
            decide = self_.hold_rows is not None and self_.map_rows.any() and not bool((self_.hold_rows & self_.map_rows).any())
            if self_.pose_now is not None:
                iv.pose = self_.pose_now.clone()
            skip = False
            if decide:
                STATS["decisions"] += 1
                iv.dec_i += 1
                if iv.hold_m > 1 and (iv.dec_i - 1) % iv.hold_m != 0 and self_._held is not None:
                    skip = True
                    self_.hold_rows = self_.hold_rows | self_.map_rows
                else:
                    STATS["accepted"] += 1
                    if iv.hold_m > 1:
                        iv.age = 0
            out = _call(self_, action, v_meas, speed_cap, yaw_rate, delay)
            if iv.hold_m > 1:
                if decide and not skip:
                    iv.acc_dense = self_.tw_plan.clone() if self_.tw_plan is not None else None
                    iv.acc_age = 0
                else:
                    iv.acc_age = getattr(iv, "acc_age", 0) + 1
                if iv.acc_dense is not None and self_.tw_speed_lead > 0:
                    tp = iv.acc_dense
                    tq = 0.1 * (iv.acc_age // 4) + self_.tw_speed_lead
                    j_ = int(round(tq / float(tp[0, -1, 4]) * (tp.shape[1] - 1)))
                    v_ = tp[:, min(j_, tp.shape[1] - 1), 3].to(out.dtype)
                    # the base rule: the lead only on a run that keeps its direction (signed speeds: a backing plan backs)
                    jb = int(round(0.1 * (iv.acc_age // 4) / float(tp[0, -1, 4]) * (tp.shape[1] - 1)))
                    v_b = tp[:, min(jb, tp.shape[1] - 1), 3].to(out.dtype)
                    v_ = torch.where(torch.sign(v_) == torch.sign(v_b), v_, v_b)
                    sp = torch.minimum(v_, speed_cap)
                    out = torch.where(self_.map_rows[:, None], torch.stack([out[:, 0], sp], 1), out)
            return out

        M.MAPPlanTracker.__call__ = call

    # ------------------------------------------------------------------ ideal execution side (hold only)
    def install_ideal(self):
        iv = self
        _pr = PPm.PlanRunner.__call__

        def pr_call(self_, scan=None, ego=None):
            if self_.mode != "ideal" or iv.hold_m <= 1:
                return _pr(self_, scan, ego)
            env, lid = self_.env, self_.lid
            due = bool(((env._dec_cnt[lid] % PPm.PS.SUB) == 0).all())
            cd, cv = self_.cmd_d.clone(), self_.cmd_v.clone()
            out = _pr(self_, scan, ego)
            if due:
                iv.dec_i += 1
                STATS["decisions"] += 1
                if (iv.dec_i - 1) % iv.hold_m != 0 and getattr(iv, "ideal_has", False):
                    self_.cmd_d.copy_(cd); self_.cmd_v.copy_(cv)       # keep the accepted plan's command rows
                    iv.ideal_age += 1
                else:
                    STATS["accepted"] += 1
                    iv.ideal_age = 0; iv.ideal_has = True
                    iv.ideal_k = 0
            jj = min(iv.ideal_age * PPm.PS.SUB + int((env._dec_cnt[lid] % PPm.PS.SUB)[0]), self_.cmd_d.shape[1] - 1)
            env.ideal_cmd[lid, 0] = self_.cmd_d[:, jj]
            env.ideal_cmd[lid, 1] = self_.cmd_v[:, jj]
            return out

        PPm.PlanRunner.__call__ = pr_call
