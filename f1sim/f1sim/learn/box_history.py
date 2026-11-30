"""상자 만남 이력 (2026-11-29, 반복 충돌 대책 4번 + 측정): 학습 차마다, 상자 칸마다 "지난 만남의 결과와 그 뒤 지난 시간".

만남 = 차 중심이 상자 중심 `near_m`(2 m) 안에 든 구간(기억 사용 분석 `docs/pm/memory-use-2026-11-29`과 같은 정의). 결과 = 그 구간에
상자 접촉이 시작됐나: 0 아직 만난 적 없음, 1 안 닿음, 2 스침(세지 않은 접촉), 3 세게(`contact_severity.HARD_MPS` 이상). 상자 접촉은
그 결정에 차 2 m 안의 가장 가까운 상자에 돌림(상자들은 서로 그보다 멀리 놓임). 상자가 치워지면 그 칸은 비움, 판이 바뀌면 그 차 전부 비움.

두 가지 쓰임
  - critic 전용 입력(`critic_cols`): 트랙을 따라 앞의 상자 K개(critic의 기존 상자 칸 `track_boxes`와 같은 순서)마다 지난 결과(안 닿음 /
    스침 / 세게, 원-핫; 모두 0 = 만난 적 없음)와 지난 뒤 시간(/ time_scale, 1에서 자름). actor에는 절대 주지 않음.
  - 측정(`stats`): "직전 만남에서 닿은 상자를 다시 만나는" 사건 수(만남 시작 중 직전 결과가 스침·세게인 것)와, 그런 상자가 트랙 따라
    `approach_m` 앞 안에 있는 결정의 몫(다시 만남에 다가가는 결정).
  - (2026-11-29 구조 심사, 레시피 net.critic_plus) `step`에 차-상자 참 여유를 주면 만남마다 가장 좁은 여유와 이 판의 만난 횟수도 남김
    (`critic_cols_plus`: 같은 K개 상자, 같은 순서). 안 주면 나머지는 그대로."""
from __future__ import annotations

from typing import Dict

import torch

NEVER, CLEAN, GRAZE, HARD = 0, 1, 2, 3


class BoxHistory:
    def __init__(self, Bl: int, C: int, device, near_m: float = 2.0, approach_m: float = 8.0, time_scale_s: float = 10.0,
                 dt: float = 0.1):
        self.Bl, self.C, self.dev = int(Bl), int(C), torch.device(device)
        self.near, self.approach, self.tscale, self.dt = float(near_m), float(approach_m), float(time_scale_s), float(dt)
        self.last = torch.zeros(self.Bl, self.C, dtype=torch.long, device=self.dev)      # the last finished encounter's result
        self.t_since = torch.full((self.Bl, self.C), 1e6, device=self.dev)               # [s] since it ended
        self.in_enc = torch.zeros(self.Bl, self.C, dtype=torch.bool, device=self.dev)
        self.cur = torch.zeros(self.Bl, self.C, dtype=torch.long, device=self.dev)       # the encounter in progress
        # (2026-11-29, architecture review; recipe net.critic_plus) when `step` is given the clearances: the smallest clearance
        # [m] of the last finished encounter, of the one in progress, and the encounters finished with each box this episode
        self.last_clr = torch.full((self.Bl, self.C), float("inf"), device=self.dev)
        self.cur_clr = torch.full((self.Bl, self.C), float("inf"), device=self.dev)
        self.n_met = torch.zeros(self.Bl, self.C, device=self.dev)
        # (11-30) encounters finished with each box this episode (whatever `step` is given), for the contact rate by the
        # encounter's order with the same box (1st, 2nd-5th) -- a log only
        self.n_fin = torch.zeros(self.Bl, self.C, device=self.dev)
        # (11-30) the plan drawn crossed this box while it was ahead (within `approach_m` along the track) or being passed,
        # this approach (`mark_cross`; a log only)
        self.cr = torch.zeros(self.Bl, self.C, dtype=torch.bool, device=self.dev)
        self.reset_counts()

    def reset_counts(self) -> None:
        z = lambda: torch.zeros((), device=self.dev)
        self.n_enc, self.n_reenc_hit, self.n_reenc_hit_hit, self.n_reenc_clean, self.n_reenc_clean_hit = z(), z(), z(), z(), z()
        self.n_dec, self.n_dec_appr = z(), z()
        self.n_enc_ord = z()                                     # (11-30) encounters on the `count_ord` rows (ContactLagrange)
        self.ord_n = torch.zeros(2, device=self.dev)             # (11-30) finished encounters: the 1st with that box, 2nd-5th
        self.ord_hit = torch.zeros(2, device=self.dev)           # ... of them with a contact (graze or hard)
        self.ord_cross = torch.zeros(2, device=self.dev)         # ... of them whose approach had a plan crossing the box

    def reset_rows(self, rows_mask: torch.Tensor) -> None:
        m = rows_mask[:, None]
        self.last = torch.where(m, torch.zeros_like(self.last), self.last)
        self.cur = torch.where(m, torch.zeros_like(self.cur), self.cur)
        self.in_enc = self.in_enc & ~m
        self.t_since = torch.where(m, torch.full_like(self.t_since, 1e6), self.t_since)
        self.n_fin = torch.where(m, torch.zeros_like(self.n_fin), self.n_fin)
        self.cr = self.cr & ~m
        self._forget_clr(m)

    def _forget_clr(self, m: torch.Tensor) -> None:
        """the clearance history of the (row, box) pairs in the mask `m` (broadcast to (Bl, C)) forgotten"""
        self.last_clr = torch.where(m, torch.full_like(self.last_clr, float("inf")), self.last_clr)
        self.cur_clr = torch.where(m, torch.full_like(self.cur_clr, float("inf")), self.cur_clr)
        self.n_met = torch.where(m, torch.zeros_like(self.n_met), self.n_met)

    @torch.no_grad()
    def step(self, ds: torch.Tensor, live: torch.Tensor, pos: torch.Tensor, car_xy: torch.Tensor, prop_on: torch.Tensor,
             prop_hard: torch.Tensor, restarted: torch.Tensor, count: torch.Tensor, clr: torch.Tensor = None,
             count_ord: torch.Tensor = None) -> None:
        """one decision, after it was driven: `ds` (Bl, C) along-track distance ahead, `live` (Bl, C), `pos` (Bl, C, 2) box
        centres, `car_xy` (Bl, 2), `prop_on` / `prop_hard` (Bl,) a box contact began in this decision / a hard one, `restarted`
        (Bl,) the row began a new episode in it, `count` (Bl,) rows whose events are counted (the ordinary races). `clr` (Bl, C)
        (recipe net.critic_plus): the car's true clearance to each box now [m] -- each encounter's smallest is kept
        (`critic_cols_plus`); None = not kept (everything else the same). `count_ord` (Bl,) bool (11-30): encounters on these rows
        are also counted in `n_enc_ord` -- the passes `ContactLagrange` divides by, on the rows whose contacts it counts"""
        if clr is not None:
            # the encounter's smallest clearance over its decisions (those with the car within `near_m` of the box's centre)
            d_ = (pos - car_xy[:, None, :]).norm(dim=-1)
            near_ = live & (d_ < self.near)
            self.cur_clr = torch.where(near_ & ~self.in_enc, clr,
                                       torch.where(near_, torch.minimum(self.cur_clr, clr), self.cur_clr))
            end_ = self.in_enc & ~near_
            self.last_clr = torch.where(end_, self.cur_clr, self.last_clr)
            self.n_met = self.n_met + end_.float()
        d = (pos - car_xy[:, None, :]).norm(dim=-1)
        near = live & (d < self.near)
        # the box a contact of this decision belongs to: the nearest live one within reach
        dn = torch.where(near, d, torch.full_like(d, float("inf")))
        nb = dn.argmin(1)
        has = torch.isfinite(dn.min(1).values)
        hitc = torch.zeros_like(self.cur)
        res = torch.where(prop_hard, torch.full_like(nb, HARD), torch.full_like(nb, GRAZE))
        hitc.scatter_(1, nb[:, None], torch.where(prop_on & has, res, torch.zeros_like(res))[:, None])
        start = near & ~self.in_enc
        cnt = count[:, None]
        # a new encounter: its predecessor's result decides what kind of re-encounter it is (counted at its end)
        self.n_enc += (start & cnt).sum()
        if count_ord is not None:
            self.n_enc_ord += (start & count_ord[:, None]).sum()
        self.cur = torch.where(start, torch.full_like(self.cur, CLEAN), self.cur)
        self.cur = torch.where(self.in_enc | start, torch.maximum(self.cur, hitc), self.cur)
        end = self.in_enc & ~near
        prev_hit = (self.last == GRAZE) | (self.last == HARD)
        this_hit = (self.cur == GRAZE) | (self.cur == HARD)
        self.n_reenc_hit += (end & prev_hit & cnt).sum()
        self.n_reenc_hit_hit += (end & prev_hit & this_hit & cnt).sum()
        self.n_reenc_clean += (end & (self.last == CLEAN) & cnt).sum()
        self.n_reenc_clean_hit += (end & (self.last == CLEAN) & this_hit & cnt).sum()
        e1, e25 = end & cnt & (self.n_fin == 0), end & cnt & (self.n_fin >= 1) & (self.n_fin <= 4)
        self.ord_n += torch.stack([e1.sum(), e25.sum()]).float()
        self.ord_hit += torch.stack([(e1 & this_hit).sum(), (e25 & this_hit).sum()]).float()
        self.ord_cross += torch.stack([(e1 & self.cr).sum(), (e25 & self.cr).sum()]).float()
        self.cr = self.cr & ~end
        self.n_fin = self.n_fin + end.float()
        self.last = torch.where(end, self.cur, self.last)
        self.t_since = torch.where(end, torch.zeros_like(self.t_since), self.t_since + self.dt)
        self.in_enc = near
        # decisions closing on a box this car touched at its last encounter
        appr = live & prev_hit & ~near & (ds > 0.0) & (ds <= self.approach)
        self.n_dec += count.float().sum()
        self.n_dec_appr += (appr.any(1) & count).float().sum()
        # a box taken away: its slot forgets; a new episode: the row forgets
        gone = ~live
        self.last = torch.where(gone, torch.zeros_like(self.last), self.last)
        self.n_fin = torch.where(gone, torch.zeros_like(self.n_fin), self.n_fin)
        self.cr = self.cr & live
        self.in_enc = self.in_enc & live
        if clr is not None:
            self._forget_clr(gone)
        self.reset_rows(restarted)

    @torch.no_grad()
    def mark_cross(self, cross: torch.Tensor, ds: torch.Tensor, live: torch.Tensor) -> None:
        """(11-30, a log only) `cross` (Bl, C) bool: the plan drawn this decision crosses that box (its band -- the plan's
        line +- the car's half width -- meets the box); counted for the approach when the box is live and ahead within
        `approach_m` along the track or being passed (ds > -1 m)"""
        self.cr = self.cr | (cross & live & (ds > -1.0) & (ds <= self.approach))

    def critic_cols(self, ds: torch.Tensor, live: torch.Tensor, R: float, K: int) -> torch.Tensor:
        """(Bl, K*4): for the K boxes ahead along the track within R m (the order of `plan_rl.track_boxes`): the last
        encounter's result one-hot (clean, graze, hard; all 0 = never met) and the time since it / time_scale (clipped to 1)"""
        lv = live & (ds > -1.0) & (ds <= R)
        oh = torch.stack([(self.last == k).float() for k in (CLEAN, GRAZE, HARD)], 2)
        ts = (self.t_since / self.tscale).clamp(max=1.0) * (self.last > NEVER).float()
        blk = torch.cat([oh, ts[..., None]], 2) * lv[..., None].float()
        order = torch.where(lv, ds, torch.full_like(ds, 1e6)).argsort(1)
        blk = blk.gather(1, order[..., None].expand(-1, -1, 4))
        out = torch.zeros(self.Bl, K, 4, device=self.dev)
        n = min(K, self.C)
        out[:, :n] = blk[:, :n]
        return out.reshape(self.Bl, -1)

    #: `critic_cols_plus`: an encounter's smallest clearance is clipped to [CLR_LO, CLR_HI] m; a box never met reads CLR_HI
    #: (the architecture review's critic test: -0.5 .. 1.0, unmet 1.0); the count is min(n, N_MAX) / N_MAX
    CLR_LO, CLR_HI, N_MAX = -0.5, 1.0, 5.0

    def critic_cols_plus(self, ds: torch.Tensor, live: torch.Tensor, R: float, K: int) -> torch.Tensor:
        """(Bl, K*2) (recipe net.critic_plus; `step` given the clearances): for the same K boxes in the same order as
        `critic_cols` -- the smallest clearance of the last encounter with it [m] and how many encounters with it this episode.
        Zeros where no box. The critic's only, never an actor input"""
        lv = live & (ds > -1.0) & (ds <= R)
        clr = torch.where(self.n_met > 0, self.last_clr.clamp(self.CLR_LO, self.CLR_HI), torch.full_like(self.last_clr, self.CLR_HI))
        blk = torch.stack([clr, self.n_met.clamp(max=self.N_MAX) / self.N_MAX], 2) * lv[..., None].float()
        order = torch.where(lv, ds, torch.full_like(ds, 1e6)).argsort(1)
        blk = blk.gather(1, order[..., None].expand(-1, -1, 2))
        out = torch.zeros(self.Bl, K, 2, device=self.dev)
        n = min(K, self.C)
        out[:, :n] = blk[:, :n]
        return out.reshape(self.Bl, -1)

    def stats(self) -> Dict[str, float]:
        f = lambda t: float(t)
        nh, nc = f(self.n_reenc_hit), f(self.n_reenc_clean)
        p_hh = f(self.n_reenc_hit_hit) / nh if nh > 0 else float("nan")
        p_ch = f(self.n_reenc_clean_hit) / nc if nc > 0 else float("nan")
        return {"encounters": f(self.n_enc), "reenc_after_hit": nh, "reenc_after_clean": nc,
                "p_hit_after_hit": p_hh, "p_hit_after_clean": p_ch,
                "rehit_ratio": (p_hh / p_ch) if (p_ch == p_ch and p_ch > 0 and p_hh == p_hh) else float("nan"),
                "decisions": f(self.n_dec), "approach_share": f(self.n_dec_appr) / max(f(self.n_dec), 1.0),
                # (11-30) contact rate by the encounter's order with the same box this episode
                "hit_first": (f(self.ord_hit[0]) / f(self.ord_n[0])) if f(self.ord_n[0]) > 0 else float("nan"),
                "hit_2to5": (f(self.ord_hit[1]) / f(self.ord_n[1])) if f(self.ord_n[1]) > 0 else float("nan"),
                "cross_first": (f(self.ord_cross[0]) / f(self.ord_n[0])) if f(self.ord_n[0]) > 0 else float("nan"),
                "cross_2to5": (f(self.ord_cross[1]) / f(self.ord_n[1])) if f(self.ord_n[1]) > 0 else float("nan"),
                "n_first": f(self.ord_n[0]), "n_2to5": f(self.ord_n[1])}


class ContactLagrange:
    """(recipe "contact_lagrange", 2026-11-29; prepared, off in p1_base) hard wall / box contacts priced by a multiplier instead
    of ending the return, the multiplier moved every update toward a target contact rate -- the same rule as `plan_rl
    --car-lagrange` for car contacts: lam <- clip(lam + lr (rate / target - 1), 0, max). Rates: walls per reference lap driven
    (`ref_m` metres along the track), boxes per pass (a `BoxHistory` encounter). A contact costs lam x `base` reference laps
    (`base` = the hard contact's time price at 1 m/s, `plan_reward`'s units). With contacts under the target the price falls
    by itself, which is what undoes over-caution -- the ended return cannot fall."""

    def __init__(self, cfg: Dict, base: float, ref_m: float, device):
        self.base, self.ref_m, self.dev = float(base), float(ref_m), torch.device(device)
        w, b = dict(cfg["wall"]), dict(cfg["box"])
        #: (11-30) "calibrate_updates" K > 0: the targets are the rates measured over this run's first K updates (x
        #: "calibrate_factor", floored at "target_floor"), the multipliers held at their start until then -- "hold the contacts at
        #: the level the policy has now" without guessing it; the targets given are then unused (may be null)
        self.calib_k = int(cfg.get("calibrate_updates", 0) or 0)
        self.calib_f = float(cfg.get("calibrate_factor", 1.0))
        self.t_floor = float(cfg.get("target_floor", 1e-4))
        self.n_upd = 0
        self.calib = [0.0, 0.0, 0.0, 0.0]                       # wall contacts, reference laps, box contacts, passes
        self.t_w = float(w["target_per_ref_lap"]) if w.get("target_per_ref_lap") is not None else float("nan")
        self.t_b = float(b["target_per_pass"]) if b.get("target_per_pass") is not None else float("nan")
        if self.calib_k <= 0 and not (self.t_w > 0 and self.t_b > 0):
            raise ValueError("contact_lagrange: wall.target_per_ref_lap and box.target_per_pass > 0, or calibrate_updates > 0")
        self.lam = [float(w.get("init", 0.0)), float(b.get("init", 0.0))]
        self.lr = [float(w.get("lr", 1.0)), float(b.get("lr", 1.0))]
        self.mx = [float(w.get("max", 100.0)), float(b.get("max", 100.0))]
        self.ev = torch.zeros(2, device=self.dev)
        self.dist = torch.zeros((), device=self.dev)

    def price(self, wall_hard: torch.Tensor, box_hard: torch.Tensor) -> torch.Tensor:
        return self.base * (self.lam[0] * wall_hard + self.lam[1] * box_hard)

    def count(self, wall_hard: torch.Tensor, box_hard: torch.Tensor, rows: torch.Tensor) -> None:
        self.ev += torch.stack([(wall_hard * rows.float()).sum(), (box_hard * rows.float()).sum()])

    def drive(self, progress: torch.Tensor, rows: torch.Tensor) -> None:
        self.dist += (progress.clamp_min(0.0) * rows.float()).sum()

    def update(self, passes: float) -> Dict[str, float]:
        """end of an update: the rates, the multipliers used and the next ones"""
        ev_w, ev_b = (float(x) for x in self.ev.tolist())
        laps = float(self.dist) / self.ref_m
        r_w = ev_w / max(laps, 1e-6)
        r_b = ev_b / max(float(passes), 1e-6)
        used = list(self.lam)
        self.n_upd += 1
        calibrating = self.n_upd <= self.calib_k
        if calibrating:                                         # (11-30) measure the targets first, the multipliers held
            for i, x in enumerate((ev_w, laps, ev_b, float(passes))):
                self.calib[i] += x
            if self.n_upd == self.calib_k:
                cw, cl, cb, cp = self.calib
                self.t_w = max(self.t_floor, self.calib_f * cw / max(cl, 1e-6))
                self.t_b = max(self.t_floor, self.calib_f * cb / max(cp, 1e-6))
        else:
            for k, (r, t) in enumerate(((r_w, self.t_w), (r_b, self.t_b))):
                if (laps if k == 0 else passes) > 0:
                    self.lam[k] = min(self.mx[k], max(0.0, self.lam[k] + self.lr[k] * (r / t - 1.0)))
        self.ev.zero_(); self.dist.zero_()
        return {"wall_per_ref_lap": r_w, "box_per_pass": r_b, "lam_wall": used[0], "lam_box": used[1],
                "lam_wall_next": self.lam[0], "lam_box_next": self.lam[1], "ref_laps": laps, "passes": float(passes),
                "target_wall": self.t_w, "target_box": self.t_b, "calibrating": calibrating}


class SlowWatch:
    """(recipe "monitor", 2026-11-29) is the policy slowing down for the boxes -- what decides whether a measure goes in (the
    reward checks: under the real-car condition the current reward's best answer is to be slow through the box sections).
    Per update:
      - lap_ratio: mean lap time with a live box during the lap / without, per track then averaged over tracks with both
        (only laps that began at a line crossing)
      - approach speed: mean speed on decisions with a live box 0..approach_m ahead along the track, and the mean over all
      - after a box contact: the approach speed to ANOTHER box within after_hit_s, minus the approach speed with no box
        contact in after_hit_s (falls by > 0.2 m/s = general caution, the shortcut the re-hit check warned about)
      - pass margin: the smallest footprint-to-box distance [m] of each pass (a run of decisions with a box within near_m),
        quantiles and the share under 5 cm
      - (the project lead's rule, 11-29: "not hitting comes first; caution where none is needed is wrong") EMPTY-SECTION
        speed: decisions with no live box from 1 m behind to `empty_m` ahead along the track and no other car within
        `empty_m`; the mean speed in 0.5 m bins of the lap, per track, and the lap they make (sum of bin / bin speed, with
        how much of the lap the bins cover)
      - the general caution after a box contact, location-controlled: on decisions within after_hit_s of a box contact and
        not closing on that box (not within 1 m behind .. empty_m ahead), the speed minus the same bin's speed on decisions
        with no box contact in after_hit_s, averaged (falls by > 0.2 m/s = the shortcut)"""

    BIN = 0.5                                                    # [m] along the lap

    def __init__(self, Bl: int, n_tracks: int, device, after_hit_s: float = 9.0, approach_m: float = 8.0, near_m: float = 2.0,
                 dt: float = 0.1, lap_m=None, empty_m: float = 10.0):
        self.Bl, self.T, self.dev = int(Bl), int(n_tracks), torch.device(device)
        self.empty = float(empty_m)
        self.lapL = (torch.as_tensor(lap_m, dtype=torch.float32, device=self.dev) if lap_m is not None
                     else torch.full((self.T,), 50.0, device=self.dev))
        self.NB = int(torch.ceil(self.lapL.max() / self.BIN).item()) + 1
        self.after, self.appr, self.near, self.dt = float(after_hit_s), float(approach_m), float(near_m), float(dt)
        self.t_lap = torch.zeros(self.Bl, device=self.dev)
        self.lap_box = torch.zeros(self.Bl, dtype=torch.bool, device=self.dev)
        self.lap_ok = torch.zeros(self.Bl, dtype=torch.bool, device=self.dev)
        self.t_hit = torch.full((self.Bl,), 1e6, device=self.dev)
        self.hit_box = torch.full((self.Bl,), -1, dtype=torch.long, device=self.dev)
        self.in_pass = torch.zeros(self.Bl, dtype=torch.bool, device=self.dev)
        self.pass_min = torch.full((self.Bl,), float("inf"), device=self.dev)
        self.reset_counts()

    def reset_counts(self) -> None:
        self.lap_sum = torch.zeros(self.T, 2, device=self.dev)        # [track, (empty, box)] seconds
        self.lap_n = torch.zeros(self.T, 2, device=self.dev)
        self.v = torch.zeros(4, 2, device=self.dev)                   # (all, approach, after-hit, no-hit) x (sum, n)
        self.margins = []
        z = lambda: torch.zeros(self.T * self.NB, 2, device=self.dev)    # (track x bin) x (sum, n)
        self.b_empty, self.b_nohit, self.b_after = z(), z(), z()

    @torch.no_grad()
    def step(self, ds, live, pos, car_xy, speed, lap, tid, restarted, prop_on, clear, s_pos=None, car_near=None) -> None:
        """one decision after it was driven: `lap` (Bl,) the lap signal (+1 forwards), `clear` (Bl,) the footprint's
        distance to the nearest live box [m] (inf: none) or None, `s_pos` (Bl,) [m] the car's place along the lap (None: no
        bins), `car_near` (Bl,) another car within empty_m"""
        dt = self.dt
        self.t_lap += dt
        self.lap_box |= live.any(1)
        done = (lap > 0) & ~restarted
        ok = done & self.lap_ok
        if bool(ok.any()):
            kind = self.lap_box.long()
            idx = tid[ok] * 2 + kind[ok]
            self.lap_sum.view(-1).index_add_(0, idx, self.t_lap[ok])
            self.lap_n.view(-1).index_add_(0, idx, torch.ones_like(self.t_lap[ok]))
        self.t_lap = torch.where(done, torch.zeros_like(self.t_lap), self.t_lap)
        self.lap_box = torch.where(done, torch.zeros_like(self.lap_box), self.lap_box)   # the next lap's own from its next step
        self.lap_ok = self.lap_ok | done
        ahead = live & (ds > 0.0) & (ds <= self.appr)
        appr = ahead.any(1)
        tgt = torch.where(ahead, ds, torch.full_like(ds, float("inf"))).argmin(1)
        d = (pos - car_xy[:, None, :]).norm(dim=-1)
        dn = torch.where(live, d, torch.full_like(d, float("inf")))
        near_b = dn.argmin(1)
        hit_now = prop_on & torch.isfinite(dn.min(1).values)
        self.hit_box = torch.where(hit_now, near_b, self.hit_box)
        self.t_hit = torch.where(hit_now, torch.zeros_like(self.t_hit), self.t_hit + dt)
        other = appr & (self.t_hit <= self.after) & (tgt != self.hit_box)
        clean = appr & (self.t_hit > self.after)
        sp = speed.abs()
        for k, m in enumerate((torch.ones_like(appr), appr, other, clean)):
            self.v[k, 0] += (sp * m.float()).sum(); self.v[k, 1] += m.float().sum()
        if s_pos is not None:
            ok_ = ~restarted & torch.isfinite(s_pos)
            near_box = (live & (ds > -1.0) & (ds <= self.empty)).any(1)
            empty = ok_ & ~near_box & (torch.ones_like(near_box) if car_near is None else ~car_near)
            b = (tid * self.NB + (s_pos.clamp(min=0.0) / self.BIN).long().clamp(0, self.NB - 1))
            # closing on the box hit last: not "elsewhere"
            on_hit = (ds.gather(1, self.hit_box.clamp_min(0)[:, None])[:, 0] > -1.0) & \
                     (ds.gather(1, self.hit_box.clamp_min(0)[:, None])[:, 0] <= self.empty) & (self.hit_box >= 0)
            recent = self.t_hit <= self.after
            for acc, m in ((self.b_empty, empty), (self.b_nohit, ok_ & ~recent), (self.b_after, ok_ & recent & ~on_hit)):
                acc.index_add_(0, b, torch.stack([sp * m.float(), m.float()], 1))
        if clear is not None:
            near = (dn.min(1).values < self.near)
            self.pass_min = torch.where(near, torch.minimum(self.pass_min, clear), self.pass_min)
            end = self.in_pass & ~near
            if bool(end.any()):
                self.margins.append(self.pass_min[end].clone())
            self.pass_min = torch.where(near, self.pass_min, torch.full_like(self.pass_min, float("inf")))
            self.in_pass = near
        r = restarted
        self.lap_ok = self.lap_ok & ~r
        self.t_lap = torch.where(r, torch.zeros_like(self.t_lap), self.t_lap)
        self.lap_box = torch.where(r, torch.zeros_like(self.lap_box), self.lap_box)
        self.t_hit = torch.where(r, torch.full_like(self.t_hit, 1e6), self.t_hit)
        self.hit_box = torch.where(r, torch.full_like(self.hit_box, -1), self.hit_box)
        self.in_pass = self.in_pass & ~r
        self.pass_min = torch.where(r, torch.full_like(self.pass_min, float("inf")), self.pass_min)

    def stats(self) -> Dict[str, float]:
        m = self.lap_sum / self.lap_n.clamp_min(1.0)
        both = (self.lap_n > 0).all(1)
        ratio = float((m[both, 1] / m[both, 0]).mean()) if bool(both.any()) else float("nan")
        mv = lambda k: float(self.v[k, 0] / self.v[k, 1]) if float(self.v[k, 1]) > 0 else float("nan")
        out = {"lap_box_over_empty": ratio, "laps_box": float(self.lap_n[:, 1].sum()), "laps_empty": float(self.lap_n[:, 0].sum()),
               "speed_all": mv(0), "speed_approach": mv(1), "speed_approach_after_hit": mv(2), "speed_approach_no_hit": mv(3),
               "after_hit_minus_no_hit": mv(2) - mv(3), "approach_after_hit_n": float(self.v[2, 1])}
        be = self.b_empty.view(self.T, self.NB, 2)
        ve = be[..., 0] / be[..., 1].clamp_min(1.0)
        nb_t = torch.ceil(self.lapL / self.BIN).long()
        laps, covs = [], []
        for t in range(self.T):
            m = be[t, :int(nb_t[t]), 1] > 0
            if bool(m.any()):
                covs.append(float(m.float().mean()))
                laps.append(float((self.BIN / ve[t, :int(nb_t[t])][m].clamp_min(0.05)).sum() / m.float().mean()))
        n_e = float(be[..., 1].sum())
        out.update(speed_empty=(float(be[..., 0].sum()) / n_e if n_e > 0 else float("nan")),
                   empty_share=n_e / max(float(self.v[0, 1]), 1.0),
                   empty_lap_s=(sum(laps) / len(laps) if laps else float("nan")),
                   empty_lap_cover=(sum(covs) / len(covs) if covs else float("nan")))
        bn, ba = self.b_nohit, self.b_after
        both = (bn[:, 1] > 0) & (ba[:, 1] > 0)
        if bool(both.any()):
            d_ = ba[both, 0] / ba[both, 1] - bn[both, 0] / bn[both, 1]
            out.update(after_hit_elsewhere_dv=float((d_ * ba[both, 1]).sum() / ba[both, 1].sum()),
                       after_hit_elsewhere_n=float(ba[both, 1].sum()))
        else:
            out.update(after_hit_elsewhere_dv=float("nan"), after_hit_elsewhere_n=0.0)
        if self.margins:
            x = torch.cat(self.margins)
            x = x[torch.isfinite(x)]
            if x.numel():
                q = torch.quantile(x.float(), torch.tensor([0.1, 0.5, 0.9], device=x.device))
                out.update(margin_p10=float(q[0]), margin_p50=float(q[1]), margin_p90=float(q[2]),
                           margin_under_5cm=float((x < 0.05).float().mean()), passes=float(x.numel()))
        return out
