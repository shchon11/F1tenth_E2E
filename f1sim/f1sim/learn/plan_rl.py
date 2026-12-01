"""PPO for the redesigned planner (11-07, every choice agreed with the user step by step; see plan_steps, plan_reward,
plan_policy). A new, plain trainer -- none of state_rl's switches (spawn behind boxes, stall price,
exploration floors, correlated noise, KL leashes): the world, the plan format, the reward, and PPO.

* World: `configs/plan_world_korea25.json` -- Korea 2025 and 16 warped variants, the four cases (empty, opponent,
  boxes, boxes + opponent) about 25 % each, box layouts drawn per episode (1..all), half of them removed at 10-30 s,
  ForzaETH opponents at 0.4-1.2x, 40 s episodes.
* Every 0.1 s each learner car draws a plan and drives its first 0.1 s exactly (`GymEnv.enable_ideal`); contacts are the
  simulator's own.
* PPO: gamma 0.995 per decision (a ~20 s horizon, about three laps), lambda 0.95, 4 epochs x 8 minibatches, clip 0.2,
  lr 3e-4 -> 1e-4, exploration std 0.6 at the start and learned.
* `--hold-p` (11-09, agreed with the user): that share of new plans is driven 0.2-0.4 s (`--hold-len`) without a new
  one, from where the car is (`plan_steps.shift_plan`). Re-planning every 0.1 s, only a plan's first 0.1 s was ever
  driven, and its later points were a rough shape (0.3 / 0.5 s on, 12 / 44 cm off where the car went) that MAP and
  the real car's controller follow. The policy cannot tell which plan will be held; the critic is told how many
  decisions the plan in hand still drives; held decisions are left out of the policy loss and the advantage runs
  through them undiscounted by lambda. Drive time (evaluation, console, car) re-plans every 0.1 s as before.
* `--level-replay` (11-12, opt-in): that share of race resets replays a race this seat has had before, picked by what
  went wrong in it (`HitLevels`). Measured on plan25r u300 before it was built (`tools/level_repeat.py`, 512 races
  driven twice, only the exploration noise differing): a race with a hard contact has one again 59 % of the time,
  one without 13 %; the 20 % of races that scored highest hold 55-59 % of the second drive's hard contacts.
* `--branches 2` (11-13, the user: "2는 괜찮네."): two plans and a choice (`plan_policy.Actor2`). Training samples the
  choice from its probabilities, never below `--branch-floor` each, and keeps a sampled choice from decision to decision
  the way a held random number does (`--branch-keep`: the number is redrawn with 1 - keep; with it fixed the choice
  changes only when the probabilities cross it) -- a choice redrawn every 0.1 s would never drive one side long enough
  to learn what that side is worth. The policy's log-probability is the chosen plan's + the choice's.
* `--scene-replay` (11-13, the user: "1도 같이 해야하는거 아님?"): that share of the races restart from the state 1-3 s
  before a past hard contact and drive 5 s from it (`scene_replay`); the other races are as they were and are where the
  scenes come from. The regular statistics count the other races only.
* `--commit-plan W` (11-25): the plan as a commitment (`plan_commit`). The whole plan is the action -- exploration noise on
  the smooth shapes of its turn and speed profiles (an orthonormal polynomial basis per channel), the log-probability the
  sum over the 20 coefficients -- and the reward charges every new plan's 0.1-0.9 s for leaving the previous plan's
  0.2-1.0 s (positions and speeds, W laps at the reference gap). No tail loss: the tail is an action now.

* `--recipe NAME` (2026-11-29 redesign; learn/configs/recipes.json, `apply_recipe`): one named configuration instead of more
  flags -- ideal execution + the car's response (P1, `exec_response`), the previous-plan input (P3), the exploration fixes,
  session episodes, re-encounter / wedged scenes, the memory's long time scales, the critic's box history. Without it
  everything drives exactly as before (docs/pm/redesign-2026-11-29/P1_ENV.md).

usage: python -m f1sim.learn.plan_rl --name NAME [--updates 2000] [--envs 1024] [--seed 1] [--recipe p1_base]"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import time
from typing import Optional

import torch
import torch.nn as nn

from .. import plan_steps as PS
from .. import dynamics as dyn
from .. import map_controller as M
from . import state_rl as SR
from .plan_policy import Actor, Critic, PlanObs, plan_world, tanh_logp, PT_IDX, Actor2, PlanObs2, FORMAT2, ROLL_IDX, roll_shift, \
    roll_shift_c, commit_masks, tanh_logp_m
from .plan_policy import PlanObs3, FORMAT3, STATE_DIM3, plan3_models, PRED_N, PRED_SCALE, PRED_OUT, PRED_W_POSE, PRED_W_HEAD, \
    pred_zigzag, PC_N, PC_SCALE
from .plan_policy import scan_encoder_of, set_enc_chunk, RIMG, critic_lap_ref
from . import scan3d as S3
from .. import plan_steps3 as P3
from ..gym_env import PRIV_V2_PROP_KEYS, PRIV_V2_PROP_SLOTS
from .plan_reward import CONTACT_S, CONTACT_S_PER_MPS, LapKnown, PlanReward, SEEN_S, T_REF, hard_end_shaping, ww_totals
from .plan_reward import BoxLapPrice, StopLap
from .plan_policy import EpiBank
from . import plan_car_cost as PCC
from . import plan_grad_cost as PG
from . import plan_commit as PC
from . import plan_intent as IN
from .pred_oracle import copy_oracle
from .level_replay import LevelReplay
from .scene_replay import SceneReplay

WORLD = os.path.join(os.path.dirname(__file__), "configs", "plan_world_korea25.json")


def build(world: str, envs: int, seed: int, device, overrides=None, fmt: str = "v2", resp=None, resp_nominal: bool = False):
    """`resp` (P1, 2026-11-29): None = ideal execution as before; a response config (`exec_response.load_config`) = ideal
    execution + the car's response (`GymEnv.enable_ideal(resp=...)`), set before the graphs are captured"""
    a = argparse.Namespace(**json.load(open(world)))
    a.envs, a.seed, a.device = envs, seed, str(device)
    for k, v in (overrides or {}).items():
        setattr(a, k, v)
    # the scanner's place (`--lidar-mount-x` -> F1SIM_LIDAR_MOUNT_X) is read by `state_rl.build_env` itself
    env = SR.build_env(a, device)
    if fmt == "v3":
        # the plan knows the control delay (11-09): the training's execution goes through the same delay, lags and table;
        # set before the graphs are captured (the roll reads it then)
        _lim = PS.Limits.from_nominal(env.tracker.nominal, env.tracker.map.lut, M.GRIP_LEVELS.index(1.0), device)
        env.enable_ideal(lag=True, turn=plan3_models(env, _lim, device)[1])
    elif resp is not None:
        env.enable_ideal(resp=resp, resp_nominal=resp_nominal, resp_seed=seed)
        print(f"[plan_rl] 실행 조건: 이상 실행 + 차의 응답 ({env.sim.ideal_resp.describe()})", flush=True)
    else:
        env.enable_ideal()
    if getattr(a, "align_episodes", False):
        env.ep_align = PS.SUB                     # first episodes in whole decisions (`F1VecEnv.reset`, 11-14)
    from .graph_runtime import prepare_graph_runtime
    prepare_graph_runtime(env, log=lambda _t: print(f"[graph] {_t}", flush=True) if ("eager" in _t or "goes back" in _t or "captured in" in _t) else None)
    env.reset(seed=seed)
    lim = PS.Limits.from_nominal(env.tracker.nominal, env.tracker.map.lut, M.GRIP_LEVELS.index(1.0), device)
    return env, lim, a


@torch.no_grad()
def gsde_fit_sigma(actor, phi: torch.Tensor, std0: float, dist=None):
    """(12-01 review, recipe explore gsde) sigma, every entry the same, so the std over the states `phi` (n, hidden) is `std0` in
    root mean square -- once, from the first decision's states, then frozen (the optimizer moves it). --dist-world: the sums
    over every process (one all_reduce), so every process holds the same sigma -> (sigma, states, mean |phi|^2)"""
    c = torch.stack([phi.float().pow(2).sum(1).sum(), torch.tensor(float(phi.shape[0]), device=phi.device)])
    if dist is not None:
        dist.all_reduce(c)
    m = float(c[0] / c[1].clamp_min(1.0))
    sig = float(std0) / math.sqrt(max(m, 1e-12))
    actor.gsde_log_sigma.fill_(math.log(sig))
    actor.gsde_calib.fill_(1.0)
    return sig, float(c[1]), m


def corr_beta_at(u: float, ramp) -> float:
    """(12-01 night, recipe explore corr) beta at update u: 0 up to ramp[0], 1 from ramp[1], linear between"""
    a_, b_ = float(ramp[0]), float(ramp[1])
    if u <= a_:
        return 0.0
    return 1.0 if u >= b_ else (u - a_) / max(b_ - a_, 1e-9)


@torch.no_grad()
def corr_draw(z_white: torch.Tensor, w: torch.Tensor, f: torch.Tensor, beta: float, still: Optional[torch.Tensor] = None):
    """(12-01 night, recipe explore corr) the RL outputs' standard-normal draw (n, k): sqrt(1 - beta) z_white + sqrt(beta) w . phi^,
    phi^ = f / |f| (f (n, h) the mean head's input), w (n, k, h) the episode's N(0, I) draw -- w_i . phi^ is N(0, 1) whatever
    |f|, so each output stays N(0, 1); `still` (n,) rows (a stopped car) keep z_white"""
    zh = torch.einsum("nkh,nh->nk", w, f.float() / f.float().norm(dim=1, keepdim=True).clamp_min(1e-6)).to(z_white.dtype)
    z = math.sqrt(1.0 - beta) * z_white + math.sqrt(beta) * zh
    return z if still is None else torch.where(still[:, None], z_white, z)


def box_along(env, goal, lid: torch.Tensor):
    """each box slot of the learner rows: (along-track distance ahead (B_l, C) in (-L/2, L/2], live (B_l, C), xy (B_l, C, 2)),
    measured on the reward's walls-only distance field (`plan_reward.GoalField`) like `track_boxes`"""
    po = env.procedural
    st = env.sim.state[lid].float()
    tid = env.sim.tid[lid]
    pos = po.p_poses[lid, :, :2].float()                                   # (B_l, C, 2)
    Bl, C = pos.shape[:2]
    r_car = goal.remaining(st[:, :2], tid)
    r_box = goal.remaining(pos.reshape(-1, 2), tid.repeat_interleave(C)).view(Bl, C)
    L = goal.lap[tid].float()[:, None]
    ds = torch.remainder(r_car[:, None] - r_box + 0.5 * L, L) - 0.5 * L     # ahead along the track, in (-L/2, L/2]
    return ds, (po.p_sid[lid] >= 0) & torch.isfinite(ds), pos


#: (2026-11-29, architecture review; recipe net.critic_plus) the critic's true clearances [m] are clipped to this range (the
#: review's critic test: -1 .. 3)
CP_LO, CP_HI = -1.0, 3.0
CP_DIM = 2 * (PS.N_STEP + 1)                     # the plan's 10 points and the car, to the walls and to the boxes


def critic_plus_cols(env, lid: torch.Tensor, plan_xy: torch.Tensor, car_r: float) -> torch.Tensor:
    """(B_l, CP_DIM) the critic's true clearances (recipe net.critic_plus; never an actor input): to the walls at the plan in
    force's 10 points (`plan_xy` (B_l, 10, 2), world -- the plan drawn at the decision before: this decision's own plan would
    make the value depend on the action it scores) and at the car, then the same to the nearest box -- the distance field /
    the box's faces minus `car_r`, clipped to CP_LO..CP_HI (no box: CP_HI)"""
    st = env.sim.state[lid].float()
    pts = torch.cat([plan_xy.float(), st[:, None, :2]], 1)                           # (B_l, 11, 2)
    Bl, n = pts.shape[:2]
    flat = pts.reshape(-1, 2)
    w = env.sim.track.sample_edt(flat, env.sim.tid[lid].repeat_interleave(n)).float().view(Bl, n) - car_r
    po = env.procedural
    if po is not None and po.C > 0:
        b = po.clearance(flat, env.sim.eid[lid].repeat_interleave(n)).float().view(Bl, n) - car_r
        b = torch.nan_to_num(b, posinf=CP_HI)
    else:
        b = torch.full_like(w, CP_HI)
    return torch.cat([w, b], 1).clamp(CP_LO, CP_HI)


def boxes_in_view(env, lid: torch.Tensor, pos: torch.Tensor, live: torch.Tensor, mount_x: float, rmax: float,
                  fov: float = math.radians(135.0), step: float = 0.1) -> torch.Tensor:
    """(B_l, C) bool: box slots whose centre the LiDAR sees now -- within `rmax` and the field of view, and no wall cell on
    the line from the scanner to 0.35 m short of the centre (a duct hose counts as a wall: never more seen than there is)"""
    st = env.sim.state[lid].float()
    sx = st[:, 0] + mount_x * torch.cos(st[:, 2]); sy = st[:, 1] + mount_x * torch.sin(st[:, 2])
    dx, dy = pos[..., 0] - sx[:, None], pos[..., 1] - sy[:, None]
    d = torch.sqrt(dx * dx + dy * dy)
    rel = torch.remainder(torch.atan2(dy, dx) - st[:, 2:3] + math.pi, 2.0 * math.pi) - math.pi
    ok = live & (d <= rmax) & (rel.abs() <= fov)
    n = max(1, int(math.ceil(rmax / step)))
    t = torch.arange(1, n + 1, device=pos.device, dtype=pos.dtype) * step                        # (n,) along the line
    ux, uy = dx / d.clamp_min(1e-6), dy / d.clamp_min(1e-6)
    px = sx[:, None, None] + ux[..., None] * t; py = sy[:, None, None] + uy[..., None] * t     # (B_l, C, n)
    tid = env.sim.tid[lid][:, None, None].expand(px.shape)
    wall = env.sim.track.sample_edt(torch.stack([px, py], -1), tid) <= 0.0
    wall = wall & (t[None, None, :] < (d - 0.35)[..., None])
    return ok & ~wall.any(-1)


def points_in_view(env, lid: torch.Tensor, sxy: torch.Tensor, syaw: torch.Tensor, pts: torch.Tensor, ok: torch.Tensor,
                   rmax: float, fov: float = math.radians(135.0), step: float = 0.1, short: float = 0.35) -> torch.Tensor:
    """(B_l,) bool: `pts` (B_l, 2) seen from a scanner at `sxy` (B_l, 2) heading `syaw` (B_l,) -- within `rmax` and the field
    of view, no wall cell on the line to `short` m before it (`boxes_in_view`'s test from any pose)"""
    dx, dy = pts[:, 0] - sxy[:, 0], pts[:, 1] - sxy[:, 1]
    d = torch.sqrt(dx * dx + dy * dy)
    rel = torch.remainder(torch.atan2(dy, dx) - syaw + math.pi, 2.0 * math.pi) - math.pi
    ok = ok & (d <= rmax) & (rel.abs() <= fov)
    n = max(1, int(math.ceil(rmax / step)))
    t = torch.arange(1, n + 1, device=pts.device, dtype=pts.dtype) * step
    ux, uy = dx / d.clamp_min(1e-6), dy / d.clamp_min(1e-6)
    px = sxy[:, 0:1] + ux[:, None] * t; py = sxy[:, 1:2] + uy[:, None] * t
    tid = env.sim.tid[lid][:, None].expand(px.shape)
    wall = (env.sim.track.sample_edt(torch.stack([px, py], -1), tid) <= 0.0) & (t[None, :] < (d - short)[:, None])
    return ok & ~wall.any(-1)


def held_blocked(env, lid: torch.Tensor, pr, xw: torch.Tensor, yw: torch.Tensor, pw: torch.Tensor, k_done: torch.Tensor,
                 st_plan: torch.Tensor, known_plan: torch.Tensor, view_now: torch.Tensor, mount_x: float, rmax: float):
    """--hold-new-block: two (B_l,) bools -- the held plan's points still ahead run into (a) a wall whose face there was out of
    view when the plan was drawn and is in view now, (b) a box in view now that was neither in view nor passed when it was
    drawn (`known_plan`). xw, yw, pw: the held plans' dense poses in the world; k_done: the plan point the car is at (whole
    steps driven - 1). What a plan was drawn through knowingly is not here: that one is driven on"""
    dev = xw.device
    ii = PT_IDX.to(dev)
    X, Y, Pz = xw[:, ii], yw[:, ii], pw[:, ii]                           # (B_l, 10)
    ahead = torch.arange(PS.N_STEP, device=dev)[None, :] > k_done[:, None]
    c, s = torch.cos(Pz)[..., None], torch.sin(Pz)[..., None]
    place = lambda Q: torch.stack([X[..., None] + Q[:, 0] * c - Q[:, 1] * s, Y[..., None] + Q[:, 0] * s + Q[:, 1] * c], -1)
    tid = env.sim.tid[lid]
    cr = place(pr.corners)                                              # (B_l, 10, 4, 2)
    inw = env.sim.track.sample_edt(cr, tid[:, None, None].expand(cr.shape[:-1])) <= 0.0
    hitp = inw.any(-1) & ahead
    anyw = hitp.any(1)
    rows = torch.arange(X.shape[0], device=dev)
    k = hitp.float().argmax(1)
    ci = inw[rows, k].float().argmax(1)
    hi = cr[rows, k, ci]; lo = cr[rows, (k - 1).clamp_min(0), ci]       # that corner one point earlier: outside the wall
    for _ in range(8):                                                  # the wall face on the way between
        mid = 0.5 * (lo + hi)
        inside = env.sim.track.sample_edt(mid, tid) <= 0.0
        hi = torch.where(inside[:, None], mid, hi); lo = torch.where(inside[:, None], lo, mid)
    sp, sn = st_plan[:, :3].float(), env.sim.state[lid, :3].float()
    scan = lambda q: torch.stack([q[:, 0] + mount_x * torch.cos(q[:, 2]), q[:, 1] + mount_x * torch.sin(q[:, 2])], 1)
    wall_new = (anyw & ~points_in_view(env, lid, scan(sp), sp[:, 2], lo, anyw, rmax)
                & points_in_view(env, lid, scan(sn), sn[:, 2], lo, anyw, rmax))
    box_new = torch.zeros_like(anyw)
    new = view_now & ~known_plan
    proc = getattr(env, "procedural", None)
    if proc is not None and bool(new.any()):
        ol = place(pr.outline)                                          # (B_l, 10, n, 2)
        C = new.shape[1]
        km = new[:, None, None, :].expand(*ol.shape[:-1], C).reshape(-1, C)
        eid = env.sim.eid[lid][:, None, None].expand(ol.shape[:-1]).reshape(-1)
        cl = proc.clearance(ol.reshape(-1, 2), eid, slot_mask=km).reshape(ol.shape[:-1])
        box_new = ((cl <= 0.0).any(-1) & ahead).any(1)
    return wall_new, box_new


def roll_blocked(env, lid: torch.Tensor, pr, W: torch.Tensor, add_seen: torch.Tensor, add_scan: torch.Tensor,
                 view_now: torch.Tensor, mount_x: float, rmax: float, any_seen: bool = False):
    """--plan-roll: two (B_l,) bools -- the committed path runs into (a) a wall whose face there was out of view when that
    part of the path was added and is in view now, (b) a box in view now that was neither in view nor passed then. W (B_l,
    K, 3): the car now (index 0), then the committed points (x, y, psi) in the world; add_seen (B_l, K, C) / add_scan (B_l,
    K, 3): the known boxes and the scanner (x, y, yaw) when each point's step was added. What a part was added through
    knowingly is not here: that part is driven. `any_seen` (--roll-replan-seen): (a) a wall whose face there is in view now,
    (b) a box in view now or known (`add_seen`'s rows are then the boxes known now) -- whenever its part was added"""
    dev = W.device
    X, Y, Pz = W[..., 0], W[..., 1], W[..., 2]
    Bn, K = X.shape
    ahead = torch.arange(K, device=dev)[None, :] >= 1
    c, s = torch.cos(Pz)[..., None], torch.sin(Pz)[..., None]
    place = lambda Q: torch.stack([X[..., None] + Q[:, 0] * c - Q[:, 1] * s, Y[..., None] + Q[:, 0] * s + Q[:, 1] * c], -1)
    tid = env.sim.tid[lid]
    cr = place(pr.corners)                                              # (B_l, K, 4, 2)
    inw = env.sim.track.sample_edt(cr, tid[:, None, None].expand(cr.shape[:-1])) <= 0.0
    hitp = inw.any(-1) & ahead
    anyw = hitp.any(1)
    rows = torch.arange(Bn, device=dev)
    k = hitp.float().argmax(1)
    ci = inw[rows, k].float().argmax(1)
    hi = cr[rows, k, ci]; lo = cr[rows, (k - 1).clamp_min(0), ci]       # that corner one point earlier: outside the wall
    for _ in range(8):                                                  # the wall face on the way between
        mid = 0.5 * (lo + hi)
        inside = env.sim.track.sample_edt(mid, tid) <= 0.0
        hi = torch.where(inside[:, None], mid, hi); lo = torch.where(inside[:, None], lo, mid)
    sk = add_scan[rows, k]
    sn = env.sim.state[lid, :3].float()
    sxy = torch.stack([sn[:, 0] + mount_x * torch.cos(sn[:, 2]), sn[:, 1] + mount_x * torch.sin(sn[:, 2])], 1)
    seen_now = points_in_view(env, lid, sxy, sn[:, 2], lo, anyw, rmax)
    wall_new = anyw & seen_now if any_seen else anyw & ~points_in_view(env, lid, sk[:, :2], sk[:, 2], lo, anyw, rmax) & seen_now
    box_new = torch.zeros_like(anyw)
    new_k = ((view_now[:, None, :] | add_seen) if any_seen else view_now[:, None, :] & ~add_seen)   # (B_l, K, C)
    proc = getattr(env, "procedural", None)
    if proc is not None and bool(new_k[:, 1:].any()):
        ol = place(pr.outline)                                          # (B_l, K, n, 2)
        C = new_k.shape[-1]
        km = new_k[:, :, None, :].expand(*ol.shape[:-1], C).reshape(-1, C)
        eid = env.sim.eid[lid][:, None, None].expand(ol.shape[:-1]).reshape(-1)
        cl = proc.clearance(ol.reshape(-1, 2), eid, slot_mask=km).reshape(ol.shape[:-1])
        box_new = ((cl <= 0.0).any(-1) & ahead).any(1)
    return wall_new, box_new


def first_wall_seen(env, lid: torch.Tensor, pr, x: torch.Tensor, y: torch.Tensor, psi: torch.Tensor, first: torch.Tensor,
                    mount_x: float, rmax: float):
    """(11-23, --plan-hit-wall-seen) a plan just drawn (dense poses x, y, psi (B_l, n)) whose first hit is at pose `first`:
    (B_l,) the hit there is a wall, (B_l,) that wall's face there is in view from the scanner now (the face found as in
    `roll_blocked`: the inside corner bisected toward the same corner one pose earlier)"""
    rows = torch.arange(x.shape[0], device=x.device)
    tid = env.sim.tid[lid]
    P = pr.corners

    def corners(i):
        c, s = torch.cos(psi[rows, i])[:, None], torch.sin(psi[rows, i])[:, None]
        return torch.stack([x[rows, i][:, None] + P[:, 0] * c - P[:, 1] * s, y[rows, i][:, None] + P[:, 0] * s + P[:, 1] * c], -1)
    hi_c, lo_c = corners(first), corners((first - 1).clamp_min(0))      # (B_l, 4, 2)
    inw = env.sim.track.sample_edt(hi_c, tid[:, None].expand(-1, hi_c.shape[1])) <= 0.0
    is_wall = inw.any(-1)
    ci = inw.float().argmax(1)
    hi, lo = hi_c[rows, ci], lo_c[rows, ci]
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        inside = env.sim.track.sample_edt(mid, tid) <= 0.0
        hi = torch.where(inside[:, None], mid, hi); lo = torch.where(inside[:, None], lo, mid)
    sn = env.sim.state[lid, :3].float()
    sxy = torch.stack([sn[:, 0] + mount_x * torch.cos(sn[:, 2]), sn[:, 1] + mount_x * torch.sin(sn[:, 2])], 1)
    return is_wall, points_in_view(env, lid, sxy, sn[:, 2], lo, is_wall, rmax)


def first_hit_slots(env, lid: torch.Tensor, pr, x: torch.Tensor, y: torch.Tensor, psi: torch.Tensor, pc: dict) -> torch.Tensor:
    """(12-01, --plan-hit-lap's log) (B_l, C) bool: the box slots the car's outline (`PlanReward.outline`) is in at the pose
    of a plan's first hit (`plan_cost`'s "first"); all False for a plan that hits nothing. x, y, psi (B_l, n): the plan's
    dense poses in the world, as `plan_cost` read them"""
    rows = torch.arange(x.shape[0], device=x.device)
    f = pc["first"]
    X, Y, Pz = x[rows, f], y[rows, f], psi[rows, f]
    c, s = torch.cos(Pz)[:, None], torch.sin(Pz)[:, None]
    O = pr.outline
    pts = torch.stack([X[:, None] + O[:, 0] * c - O[:, 1] * s, Y[:, None] + O[:, 0] * s + O[:, 1] * c], -1)   # (B_l, k, 2)
    k = O.shape[0]
    cl = env.procedural.slot_clearance(pts.reshape(-1, 2), env.sim.eid[lid].repeat_interleave(k)).view(x.shape[0], k, -1)
    return (cl <= 0.0).any(1) & pc["hit"][:, None]


def boxes_passed(seen, prev_ds, prev_pos, ds, live, pos):
    """--mem-aux-seen, one decision: (seen, prev_ds, prev_pos) brought up to now from `box_along`'s (ds, live, pos). A box slot
    counts as passed once the car went by it (0..3 m ahead at the last decision, 0..3 m behind now); a slot whose box moved (a
    new draw, a scene) or went is cleared"""
    moved = ((pos - prev_pos).abs().sum(-1) > 0.05) | ~live
    seen = (seen & ~moved) | (live & ~moved & (prev_ds > 0.0) & (prev_ds <= 3.0) & (ds <= 0.0) & (ds > -3.0))
    return seen, torch.where(live, ds, torch.full_like(ds, float("nan"))), pos


def track_boxes(env, goal, lid: torch.Tensor, K: int, R: float, known: Optional[torch.Tensor] = None) -> torch.Tensor:
    """(B_l, K*4) the boxes ahead ALONG THE TRACK (11-10, the user, of the straight-line block that also lists the boxes behind
    a wall on the opposite straight: \"이건 아니지\"): live boxes whose walls-only distance to go (`plan_reward.GoalField`, the
    reward's own field -- no centerline) is 0..R m less than the car's (from -1 m: beside it), nearest along the track first:
    present, dx/5, dy/5 in the car's frame, the along-track distance/5 -- hidden ones too. The lap's wrap is taken care of.
    `known` (B_l, C): only these slots count (--mem-aux-seen: the boxes the car has already passed in this race)."""
    po = env.procedural
    Bl = int(lid.numel())
    out = torch.zeros(Bl, K, 4, device=lid.device)
    if po is None or po.C == 0:
        return out.reshape(Bl, -1)
    st = env.sim.state[lid].float()
    ds, live, pos = box_along(env, goal, lid)
    C = pos.shape[1]
    live = live & (ds > -1.0) & (ds <= R)
    if known is not None:
        live = live & known
    d = pos - st[:, None, :2]
    c, s_ = torch.cos(st[:, 2])[:, None], torch.sin(st[:, 2])[:, None]
    dx, dy = d[..., 0] * c + d[..., 1] * s_, -d[..., 0] * s_ + d[..., 1] * c
    blk = torch.stack([live.float(), dx / 5.0, dy / 5.0, torch.nan_to_num(ds) / 5.0], 2) * live[..., None].float()
    order = torch.where(live, ds, torch.full_like(ds, 1e6)).argsort(1)
    blk = blk.gather(1, order[..., None].expand(-1, -1, 4))
    n = min(K, C)
    out[:, :n] = blk[:, :n]
    return out.reshape(Bl, -1)


def track_opp(env, goal, lid: torch.Tensor, ahead: float, behind: float = 3.0) -> torch.Tensor:
    """(B_l, 5) the nearest other car ALONG THE TRACK within -behind..ahead m (11-10: the plans drove through slower cars ahead --
    the driving features explained only 0.21-0.47 of where they are and how fast they close, `opp_probe.py`): measured like
    `track_boxes` (no car behind a wall on the opposite straight), its seat picked by the smallest |along-track distance|:
    present, dx/5, dy/5 in the car's frame, the relative speed dvx/5, dvy/5 (the critic's `_opp_rel` arithmetic)."""
    Bl = int(lid.numel())
    out = torch.zeros(Bl, 5, device=lid.device)
    if env.sim.other_idx is None:
        return out
    st = env.sim.state.float()
    dx, dy, _, dvx, dvy, _, present = env._opp_rel(st)
    dx, dy, dvx, dvy, present = dx[lid], dy[lid], dvx[lid], dvy[lid], present[lid]
    o = env.sim.other_idx[lid]
    tid = env.sim.tid[lid]
    C = o.shape[1]
    r_car = goal.remaining(st[lid, :2], tid)
    r_o = goal.remaining(st[o.reshape(-1), :2], tid.repeat_interleave(C)).view(Bl, C)
    L = goal.lap[tid].float()[:, None]
    ds = torch.remainder(r_car[:, None] - r_o + 0.5 * L, L) - 0.5 * L
    ok = present & torch.isfinite(ds) & (ds > -behind) & (ds <= ahead)
    j = torch.where(ok, ds.abs(), torch.full_like(ds, 1e6)).argmin(1, keepdim=True)
    okj = ok.gather(1, j)[:, 0].float()
    sel = lambda v: v.gather(1, j)[:, 0] / 5.0 * okj
    return torch.stack([okj, sel(dx), sel(dy), sel(dvx), sel(dvy)], 1)


class SelfOpponents:
    """A share of the other cars is driven by frozen copies of the policy (11-12). Measured that day (`opp_encounters.py`,
    `opp_audit_scenes.py`): the four scripted kinds are one line follower (same line, same speed profile, 7-8 % off our lap
    at scale 1.0, no perception), the training mix leaves the car near ours at 2.8 m/s against our 4.7, and our car is
    passed 0.04 times a minute -- it never races a car of its own pace. A copy drives at our pace by construction and sees
    with its own LiDAR.

    Each race, with probability `share`, the other car is handed to one of `pool` (the learner's weights at earlier
    updates, `add`): its inputs are its own row's LiDAR / IMU (`PlanObs2` on that row), it draws the plan's mean, and the
    plan's first 0.1 s is driven exactly, like the learner's (`env.ideal_extra`). The scripted driver's command for such a
    row is computed and not used (its speed scale and injected events with it). `Driver` calls `plan` / `command` /
    `stepped` / `after` around a decision's control steps."""

    #: (11-24, --self-opp-pace) the race phase agreed with the user: most copy-driven races are against a slower car (catch
    #: it up, follow, pass when there is room, sprint on). A per-race factor f < 1 slows the copy everywhere the same: it
    #: plans as if at its own pace -- from (its true speed) / f -- and the plan's speeds are driven x f. The path it drew is
    #: the same (the kinematic turn per metre does not depend on speed) and covered f times as fast, so it neither
    #: compounds down decision after decision (a scaled command would: every plan starts from the car's own speed) nor
    #: drives the fast corners at full speed (a top-speed cap would). Lap-time ratios measured: tools/self_pace_laps.py
    PACE_KEYS = ("on", "tag", "pace", "cap", "scans", "rel", "rel_v", "cmd_d", "cmd_v", "plan_xy", "plan_v", "mem", "imu",
                 "rel_psi", "prev_ok", "intent_z", "intent_left")

    def __init__(self, env, lim, share: float, seed: int = 0, max_pool: int = 4, p_newest: float = 0.5, vcap=None,
                 pace=None):
        self.env, self.lim, self.share = env, lim, float(share)
        self.rows = torch.nonzero(~env.learner).flatten()
        dev = env.device
        Bo = int(self.rows.numel())
        self.obs = PlanObs2(env, lim, None, rows=self.rows)
        self.on = torch.zeros(Bo, dtype=torch.bool, device=dev)       # driven by a copy this race
        self.which = torch.zeros(Bo, dtype=torch.long, device=dev)    # by which of the pool
        # `vcap` (lo, hi) [m/s]: each copy-driven race draws a top speed for its copy (11-12: copies of our own pace gave
        # 0.00-0.02 passes a minute either way, `out/self_meas_summary.txt`). The cap is on the speed driven
        # (`sim.ideal_vcap`), not on the command: a command scaled down would shrink the speed decision after decision,
        # since a plan's speeds start from the car's own
        self.vcap_range = None if vcap is None else (float(vcap[0]), float(vcap[1]))
        self.cap = torch.full((Bo,), 1e3, device=dev)
        # `pace` (lo, hi, p_full): the race's pace factor (see PACE_KEYS' note), 1 for a share p_full of the races, else
        # drawn in [lo, hi]; None = every copy at its own pace (and no draw: the random streams as before)
        self.pace_range = None if pace is None else (float(pace[0]), float(pace[1]), float(pace[2]))
        self.pace = torch.ones(Bo, device=dev)
        # which copy drives each row, by the update it was taken at: a race keeps its copy when the pool moves on (a copy
        # that left the pool is kept in `archive` while a race or a stored scene still uses it -- `keep_tags`)
        self.row_tag = torch.full((Bo,), -1, dtype=torch.long, device=dev)
        self.archive = {}
        self.keep_tags = None                                       # () -> set of tags a caller still needs (stored scenes)
        self.pool, self.tags, self.newest = [], [], -1
        self.max_pool, self.p_newest = int(max_pool), float(p_newest)
        self.gen = torch.Generator(device="cpu"); self.gen.manual_seed(int(seed) + 7717)
        self.p = None
        self.restarted = torch.zeros(Bo, dtype=torch.bool, device=dev)
        self.xy = env.sim.state[self.rows, :2].clone()
        env.ideal_extra = torch.zeros(env.B, dtype=torch.bool, device=dev)

    def add(self, actor, tag) -> None:
        """a frozen copy of `actor` joins the pool; a full pool gives up a random one of its older copies"""
        import copy
        # (11-26) an intent actor keeps the update's last pi_high logits and trunk pre-activation (tensors in the graph, which
        # deepcopy refuses): not part of the copy
        _kept = {k_: getattr(actor, k_, None) for k_ in ("intent_logits_out", "trunk_a1")}
        for k_, v_ in _kept.items():
            if v_ is not None:
                setattr(actor, k_, None)
        try:
            a = copy.deepcopy(actor).eval()
        finally:
            for k_, v_ in _kept.items():
                if v_ is not None:
                    setattr(actor, k_, v_)
        for q in a.parameters():
            q.requires_grad_(False)
        if len(self.pool) < self.max_pool:
            self.pool.append(a); self.tags.append(tag); self.newest = len(self.pool) - 1
        else:
            old = [k for k in range(len(self.pool)) if k != self.newest]
            k = old[int(torch.randint(len(old), (1,), generator=self.gen))] if old else self.newest
            self.archive[int(self.tags[k])] = self.pool[k]          # races under way keep driving it
            self.pool[k], self.tags[k], self.newest = a, tag, k
        self.prune()
        if getattr(self.obs, "mem_h", None) is None and getattr(a, "memory", 0):
            self.obs.mem_h = torch.zeros(self.on.numel(), a.memory, device=self.on.device)
        if getattr(a, "intent_k", 0) and getattr(self.obs, "intent_z", None) is None:
            self.obs.intent_on(a.intent_k, a.intent_hold)          # (11-26) each copy-driven car carries its own intent
        if len(self.pool) == 1:
            every = torch.arange(self.on.numel(), device=self.on.device)
            self.obs.reset_rows(every)
            self.draw(every)

    def prune(self) -> None:
        """drop the archived copies no race and no stored scene uses any more"""
        if not self.archive:
            return
        used = set(int(t) for t in self.row_tag[self.on].tolist())
        if self.keep_tags is not None:
            used |= set(int(t) for t in self.keep_tags())
        for t in [t for t in self.archive if t not in used]:
            del self.archive[t]

    def model(self, tag: int):
        """the frozen copy taken at update `tag` (in the pool or archived)"""
        tag = int(tag)
        if tag in self.tags:
            return self.pool[self.tags.index(tag)]
        return self.archive.get(tag)

    def draw(self, rows: torch.Tensor) -> None:
        """rows (into the opponent rows) whose race just started: a copy or the scripted driver, and which copy"""
        n = int(rows.numel())
        if n == 0:
            return
        dev = self.on.device
        if not self.pool:
            self.on[rows] = False
            return
        u = torch.rand(n, 3, generator=self.gen)
        up = torch.rand(n, generator=self.gen) if self.vcap_range is not None else None
        upc = torch.rand(n, 2, generator=self.gen) if self.pace_range is not None else None
        # a race with a name (level replay, `env.level_seed`) draws the same every time it is played: the replay is of the
        # race as it was, a copy at the wheel included (which of the pool's copies moves on with the pool)
        seed = getattr(self.env, "level_seed", None)
        if seed is not None:
            seed = seed[self.rows[rows]].tolist()
            for i, sd in enumerate(seed):
                if sd >= 0:
                    g = torch.Generator(device="cpu"); g.manual_seed(int(sd) + 7717)
                    u[i] = torch.rand(3, generator=g)
                    if up is not None:
                        up[i] = torch.rand(1, generator=g)
                    if upc is not None:
                        upc[i] = torch.rand(2, generator=g)
        u = u.to(dev)
        self.on[rows] = u[:, 0] < self.share
        k = (u[:, 2] * len(self.pool)).long().clamp_max(len(self.pool) - 1)
        self.which[rows] = torch.where(u[:, 1] < self.p_newest, torch.full_like(k, self.newest), k)
        self.row_tag[rows] = torch.tensor(self.tags, dtype=torch.long, device=dev)[self.which[rows]]
        if up is not None:
            lo, hi = self.vcap_range
            self.cap[rows] = lo + (hi - lo) * up.to(dev)
        if upc is not None:
            lo, hi, p_full = self.pace_range
            upc = upc.to(dev)
            self.pace[rows] = torch.where(upc[:, 0] < p_full, torch.ones_like(upc[:, 0]), lo + (hi - lo) * upc[:, 1])

    @torch.no_grad()
    def plan(self) -> None:
        """before a decision's control steps: each copy-driven car's plan from its own inputs"""
        env, obs = self.env, self.obs
        Bo = int(self.on.numel())
        dev = self.on.device
        # a car put somewhere else since the last decision (`state_rl.OppRestart` runs after it): its scans, last plan and
        # memory are of the old place, and it would drive one decision on them
        xy = env.sim.state[self.rows, :2]
        moved = (xy - self.xy).norm(dim=1) > 2.0
        if bool(moved.any()):
            obs.reset_rows(torch.nonzero(moved).flatten())
            self.xy = xy.clone()
        live = self.on & ~env.sim.absent[self.rows] if getattr(env.sim, "absent_any", False) else self.on
        mean = torch.zeros(Bo, PS.ACT_DIM, device=dev)
        v_hat = torch.zeros(Bo, device=dev)
        if bool(live.any()):
            s = obs.state()
            prev = None
            for tag in sorted(set(int(t) for t in self.row_tag[live].tolist())):
                actor = self.model(tag)
                idx = torch.nonzero(live & (self.row_tag == tag)).flatten()
                if idx.numel() == 0 or actor is None:
                    continue
                h = None
                if getattr(actor, "memory", 0):
                    if getattr(obs, "mem_h", None) is None or obs.mem_h.shape[1] != actor.memory:
                        obs.mem_h = torch.zeros(Bo, actor.memory, device=dev)
                    h = obs.mem_h[idx]
                if getattr(actor, "pred_clear", False):         # (11-25) a --pred-clear copy reads its own last plan
                    if prev is None:
                        prev = obs.prev_poses()
                    m, _, vh = actor(obs.scans[idx], s[idx], h, prev=(prev[0][idx], prev[1][idx]))
                else:
                    m, _, vh = actor(obs.scans[idx], s[idx], h)
                if getattr(actor, "intent_k", 0):
                    # (11-26) a copy's intent: the likeliest at its redraws (it drives its mean plan), held as trained
                    z_, l_, _ = IN.step(actor.intent_logits_out, obs.intent_z[idx], obs.intent_left[idx], actor.intent_hold,
                                        actor.intent_eps, "argmax")
                    obs.intent_z[idx] = z_; obs.intent_left[idx] = l_
                    m = actor.intent_mean(m, z_)
                if h is not None:
                    obs.mem_h[idx] = actor.h_out
                mean[idx] = m.float(); v_hat[idx] = vh.float()
        self.live = live
        v0 = v_hat.clamp(-PS.V_REV, PS.V_FWD)
        if self.pace_range is not None:
            # a slowed copy (PACE_KEYS' note) plans from the speed it would have at its own pace
            slow = live & (self.pace < 1.0)
            v_true = env.sim.state[self.rows, dyn.IVX].float()
            v0 = torch.where(slow, (v_true / self.pace).clamp(-PS.V_REV, PS.V_FWD), v0)
        self.p = PS.roll(torch.tanh(mean), v0, obs.cmd_d, self.lim)
        self.st_plan = env.sim.state[self.rows, :3].clone()          # (11-24) where its plan starts (the live view draws it)
        self.cmd_v_driven = self.p["cmd_v"] * self.pace[:, None] if self.pace_range is not None else self.p["cmd_v"]
        self.restarted.zero_()
        env.sim.ideal_vcap[self.rows[live]] = self.cap[live]
        env.ideal_extra.zero_()
        env.ideal_extra[self.rows] = live

    def command(self, j: int) -> None:
        go = self.live & ~self.restarted
        z = torch.zeros_like(self.p["cmd_d"][:, j])
        self.env.ideal_cmd[self.rows, 0] = torch.where(go, self.p["cmd_d"][:, j], z)
        self.env.ideal_cmd[self.rows, 1] = torch.where(go, self.cmd_v_driven[:, j], z)

    def stepped(self, done: torch.Tensor) -> None:
        self.restarted |= done[self.rows]

    def after(self) -> None:
        obs = self.obs
        obs.push_scan()
        obs.set_plan2(self.p)
        # a car put somewhere else without a new race (`state_rl.OppRestart`): its scans and last plan are of the old place
        xy = self.env.sim.state[self.rows, :2]
        moved = (xy - self.xy).norm(dim=1) > 2.0
        self.xy = xy.clone()
        new = self.restarted | moved
        if bool(new.any()):
            obs.reset_rows(torch.nonzero(new).flatten())
        if bool(self.restarted.any()):
            self.draw(torch.nonzero(self.restarted).flatten())

    def snapshot(self, oi: torch.Tensor) -> dict:
        """(11-24, --scene-copies) what the copy driving opponent rows `oi` carries from one decision to the next, for a
        scene: whether a copy drives, which one (its tag), its pace and cap, its own inputs and memory, its IMU reading"""
        o, n = self.obs, int(oi.numel())
        dev = self.on.device
        mem = (o.mem_h[oi].clone() if getattr(o, "mem_h", None) is not None
               else torch.zeros(n, max(1, int(getattr(self.pool[0], "memory", 1)) if self.pool else 1), device=dev))
        r = self.env.last_result
        iz = getattr(o, "intent_z", None)                          # (11-26) its intent and hold (zeros without one)
        return {"on": self.on[oi].clone(), "tag": self.row_tag[oi].clone(), "pace": self.pace[oi].clone(),
                "cap": self.cap[oi].clone(), "scans": o.scans[oi].clone(), "rel": o.rel[oi].clone(),
                "rel_v": o.rel_v[oi].clone(), "cmd_d": o.cmd_d[oi].clone(), "cmd_v": o.cmd_v[oi].clone(),
                "plan_xy": o.plan_xy[oi].clone(), "plan_v": o.plan_v[oi].clone(), "mem": mem,
                "imu": r.imu[self.rows[oi]].float().mean(1), "rel_psi": o.rel_psi[oi].clone(), "prev_ok": o.prev_ok[oi].clone(),
                "intent_z": iz[oi].clone() if iz is not None else torch.zeros(n, dtype=torch.long, device=dev),
                "intent_left": o.intent_left[oi].clone() if iz is not None else torch.zeros(n, dtype=torch.long, device=dev)}

    def restore(self, oi: torch.Tensor, d: dict) -> None:
        """put a `snapshot` back on opponent rows `oi` (their race has just been loaded from a scene): the same copy at the
        same pace with the inputs and memory it had -- or the scripted driver if a copy did not drive then (or its copy is
        gone)"""
        if oi.numel() == 0:
            return
        o = self.obs
        have = torch.tensor([self.model(int(t)) is not None for t in d["tag"].tolist()], dtype=torch.bool, device=oi.device)
        self.on[oi] = d["on"] & have
        self.row_tag[oi] = d["tag"]
        k_ = torch.tensor([self.tags.index(int(t)) if int(t) in self.tags else 0 for t in d["tag"].tolist()],
                          dtype=torch.long, device=oi.device)
        self.which[oi] = k_
        self.pace[oi] = d["pace"]; self.cap[oi] = d["cap"]
        o.scans[oi] = d["scans"]; o.rel[oi] = d["rel"]; o.rel_v[oi] = d["rel_v"]
        o.cmd_d[oi] = d["cmd_d"]; o.cmd_v[oi] = d["cmd_v"]; o.plan_xy[oi] = d["plan_xy"]; o.plan_v[oi] = d["plan_v"]
        o.rel_psi[oi] = d["rel_psi"]; o.prev_ok[oi] = d["prev_ok"]
        if getattr(o, "mem_h", None) is not None and o.mem_h.shape[1] == d["mem"].shape[1]:
            o.mem_h[oi] = d["mem"]
        if getattr(o, "intent_z", None) is not None and "intent_z" in d:
            o.intent_z[oi] = d["intent_z"]; o.intent_left[oi] = d["intent_left"]
        r = self.env.last_result
        r.imu[self.rows[oi]] = d["imu"][:, None, :].to(r.imu.dtype)
        self.xy[oi] = self.env.sim.state[self.rows[oi], :2]          # where it is now is where the scene put it

    def share_on(self) -> float:
        """the share of the other cars in a race that a copy drives now"""
        pres = ~self.env.sim.absent[self.rows] if getattr(self.env.sim, "absent_any", False) else torch.ones_like(self.on)
        return float((self.on & pres).float().sum() / pres.float().sum().clamp_min(1.0))


class HitLevels(LevelReplay):
    """Level replay (`learn.level_replay`, one buffer per race seat) scored by what went wrong in the race instead of by
    |advantage|: per decision played, the learner's hard contacts (walls, boxes, and cars the reward charges: seen
    within `plan_reward.SEEN_S`) + 0.05 for a decision that ends standing (2 s standing = one hard contact). This is
    the score `tools/level_repeat.py` ranked the races by. A race replayed keeps half of its old score (one clean
    drive of a race the car hit in is no proof), so a race is replayed until it is driven clean a few times.

    `add` after every decision (sums per seat on the GPU), `choose` (called by the env when a race resets whole) hands
    the seat's sums over first. A race that began before the replay was switched on has no name and is not stored."""

    STAND = 0.05

    def __init__(self, env, lid, **kw):
        super().__init__(env.B // env.M, **kw)
        self.seat = env.race[lid]
        self.sum = torch.zeros(self.n, device=env.device)
        self.cnt = torch.zeros(self.n, device=env.device)
        self.ended, self.ended_hit = 0, 0                      # races handed over / of them with a score above 0

    def add(self, score: torch.Tensor, live: torch.Tensor) -> None:
        """score (B_l,) of the decision just driven; live (B_l,) bool = rows whose race did not reset in it"""
        self.sum.index_add_(0, self.seat[live], score[live].float())
        self.cnt.index_add_(0, self.seat[live], torch.ones_like(score[live], dtype=torch.float))

    def choose(self, seat: int) -> int:
        n = int(self.cnt[seat])
        if self.cur[seat] >= 0 and n > 0:
            sm = float(self.sum[seat])
            self.accumulate(seat, self.cur[seat], sm, n)
            self.ended += 1; self.ended_hit += int(sm > 0)
        self.sum[seat] = 0.0; self.cnt[seat] = 0.0
        return super().choose(seat)

    def _commit(self, seat: int) -> None:
        s = self.cur[seat]
        if s < 0 or self.play_cnt[seat] == 0:
            return
        b = self.buf[seat]
        new = self.play_sum[seat] / self.play_cnt[seat]
        b[s] = [0.5 * b[s][0] + 0.5 * new if s in b else new, self.tick]
        if len(b) > self.size:
            del b[min(b, key=lambda k: b[k][0])]


class Driver:
    """drives the learner rows one decision: plan from the action, the 4 control steps, the reward"""

    def __init__(self, env, lim, pr: PlanReward, obs: PlanObs):
        self.env, self.lim, self.pr, self.obs = env, lim, pr, obs
        self.lid = env.learner_ids
        self.opp = None                                        # `SelfOpponents`: other cars driven by copies of the policy
        self.scene = None                                      # `SceneReplay`: told where in the decision each step is
        self.wall_seen = None                                  # --plan-hit-wall-seen: (mount_x, range_max) of the scanner
        self.n_wall_hidden = 0.0                               # ... plan hits it did not charge (a wall out of view)
        self.hit_slots = False                                 # (12-01) --plan-hit-lap's log: the slots of each plan's first hit
        self.last_hit_slots = None                             # ... (B_l, C), as the plan was drawn (`first_hit_slots`)
        self.act0 = torch.zeros(env.B, env.act_dim, device=env.device)
        from ..lidar import HIT_CAR
        self._hit_car = HIT_CAR
        self.near_on = False                                   # --scene-near-miss: the closest the bodies came this decision
        self.near_gap = None
        #: (recipe reward.lap "distance") [m] the reference lap: a lap of length L is worth L / lap_ref (the lap bonus and the
        #: progress shaping; contact prices are in reference laps already, T_REF). None = +1 a lap, as before
        self.lap_ref = None
        self.lap_scale = None                                  # (B_l,) the last decision's L / lap_ref

    def decision(self, a: torch.Tensor, p=None, charge=None, charge_from=None, charge_to=None, opp_planned: bool = False):
        """drive one decision: `p` a plan already made (v2: from the policy's speed estimate and last command), else
        made from `a` at the car's true state (v1). `charge` (B_l,) bool: rows whose plan is new this decision -- the
        plan-hit cost is charged once, when a plan is drawn (a held plan's later decisions pay none). `opp_planned`
        (--pred-clear-oracle): the copies' plans of this decision are drawn already (before ours)"""
        env, lid = self.env, self.lid
        st = env.sim.state[lid].clone()
        if p is None:
            p = PS.roll(a, st[:, dyn.IVX], st[:, dyn.ISTEER], self.lim)
        x, y, psi = plan_world(p, st)
        pc = self.pr.plan_cost(x, y, psi, p["v"])
        if self.hit_slots:                                     # (12-01, a log only) before the boxes can move
            self.last_hit_slots = first_hit_slots(env, lid, self.pr, x, y, psi, pc)
        wall_hidden = None
        if self.wall_seen is not None and charge_from is not None and bool(pc["hit"].any()):
            # (11-23) a wall out of view where the plan first meets it is not charged: the policy could not see it
            w_, v_ = first_wall_seen(env, lid, self.pr, x, y, psi, pc["first"], *self.wall_seen)
            wall_hidden = w_ & ~v_
        idx = PT_IDX.to(a.device)
        pts = torch.stack([x[:, idx], y[:, idx]], -1)
        env.sim.ideal_vcap[lid] = 1e3
        if getattr(env.sim, "ideal_resp", None) is not None:
            # (P1) the car's response: the plan reaches the car after the observation delay, the last plan's next commands
            # go on until then (`exec_response.CarResponse.new_plan` / `on_step`)
            env.sim.ideal_resp.new_plan(lid, p["cmd_d"], p["cmd_v"])
        restarted = torch.zeros(lid.numel(), dtype=torch.bool, device=a.device)
        if self.opp is not None and not opp_planned:
            self.opp.plan()
        if self.near_on:
            self.near_gap = torch.full((lid.numel(),), float("inf"), device=a.device)
        for j in range(PS.SUB):
            cmd_d = torch.where(restarted, torch.zeros_like(p["cmd_d"][:, j]), p["cmd_d"][:, j])
            cmd_v = torch.where(restarted, torch.zeros_like(p["cmd_v"][:, j]), p["cmd_v"][:, j])
            env.ideal_cmd[lid, 0] = cmd_d; env.ideal_cmd[lid, 1] = cmd_v
            if self.opp is not None:
                self.opp.command(j)
            if self.scene is not None:
                self.scene.to_boundary = PS.SUB - 1 - j        # a scene starts on a decision, never inside one
            _, _, te, trc, _ = env.step(self.act0)
            restarted |= (te | trc)[lid]
            if self.near_on:
                g_, _ = env.car_gap_closing(env.sim.state.float())
                g_ = g_[lid, 0]
                if getattr(env.sim, "absent_any", False):
                    g_ = torch.where(env.sim.absent[env.sim.other_idx[lid, 0]], torch.full_like(g_, float("inf")), g_)
                self.near_gap = torch.minimum(self.near_gap, torch.where(restarted, torch.full_like(g_, float("inf")), g_))
            if self.opp is not None:
                self.opp.stepped(te | trc)
            r = env.last_result
            self.pr.control_step((r.scan_type[lid] == self._hit_car).any(1), (te | trc)[lid])     # a beam ended on a car
        price, hit = pc["price"], pc["hit"].float()
        if charge is not None:
            price, hit = torch.where(charge, price, torch.zeros_like(price)), hit * charge.float()
        if charge_from is not None:                            # --plan-roll: a hit in the part added now (a new plan: anywhere)
            ok_ = pc["hit"] & (pc["first"] >= charge_from)
            if charge_to is not None:                          # --roll-grow: ... and not in the forecast after it
                ok_ = ok_ & (pc["first"] <= charge_to)
            if wall_hidden is not None:                        # --plan-hit-wall-seen
                self.n_wall_hidden += float((ok_ & wall_hidden).sum())
                ok_ = ok_ & ~wall_hidden
            price, hit = torch.where(ok_, price, torch.zeros_like(price)), ok_.float()
        out = self.pr.decision(pts, price, restarted)
        if self.lap_ref is not None:
            # (recipe) the lap bonus and the progress shaping per reference length: a lap of L metres is worth L / lap_ref
            # (exactly 1 where L is the reference lap itself: (1 - 1) x ... adds 0)
            sc_ = self.pr.goal.lap[env.sim.tid[lid]].float() / self.lap_ref
            self.lap_scale = sc_
            out["reward"] = out["reward"] + (sc_ - 1.0) * (out["lap_value"] + out["shaping"])
            out["shaping"] = out["shaping"] * sc_
        out["plan_hit_price"] = out.pop("plan_hit")
        out["plan_hit"] = hit
        self.obs.push_scan()
        self.obs.set_plan(pts, p["pv"])
        if hasattr(self.obs, "set_plan2"):
            self.obs.set_plan2(p)
        if bool(restarted.any()):
            rows = torch.nonzero(restarted)[:, 0]
            self.obs.reset_rows(rows)
        if self.opp is not None:
            self.opp.after()
        out["restarted"] = restarted
        return out, p, (x, y, psi)


def horizon_k(k: int, k_low: int, b_noise: float, per_k: float, kmax: int, kmin: int, mult: float, down: bool,
              patience: int):
    """--horizon-auto: (K, updates running that asked for less) for the next rollout of K x --horizon decisions per car.
    The smallest K in [kmin, kmax] whose rollout over all cars (`per_k` decisions a unit) covers `mult` x the noise scale; a
    larger K is taken at once, a smaller one (with `down`) only one step after `patience` updates in a row asked for it"""
    need = min(kmax, max(kmin, math.ceil(mult * b_noise / per_k)))
    if need > k:
        return need, 0
    if down and need < k:
        k_low += 1
        return (k - 1, 0) if k_low >= patience else (k, k_low)
    return k, 0


def mem_prefix(gru, pF: torch.Tensor, pHM: torch.Tensor, pD: torch.Tensor, cars: torch.Tensor,
               h_now: torch.Tensor) -> torch.Tensor:
    """--mem-prev: the state each car began this rollout with, replayed through the previous rollout's last K decisions --
    `pF` (K, B, F) their features, `pHM` (K, B, memory) the state each was driven from, `pD` (K, B) a restart after it --
    so the loss on this rollout reaches what the memory stored then. A restart inside sets the state to the one the next
    decision was driven from; one after the last decision leaves `h_now` (zero, or a scene's memory)"""
    h = pHM[0][cars]
    for i in range(pF.shape[0]):
        if i > 0:
            h = torch.where(pD[i - 1][cars][:, None] > 0, pHM[i][cars], h)
        h = gru(pF[i][cars].to(h.dtype), h)
    return torch.where(pD[-1][cars][:, None] > 0, h_now, h)


def mem_prefix_seq(gru, pF: torch.Tensor, pHM: torch.Tensor, pD: torch.Tensor, cars: torch.Tensor, h_now: torch.Tensor):
    """(2026-12-01, recipe memory.write_grad) `mem_prefix` that also returns the state after each prefix decision (K, n,
    memory) -- what each of those decisions wrote into the stored-decision ring, with its gradient"""
    h = pHM[0][cars]
    hs = []
    for i in range(pF.shape[0]):
        if i > 0:
            h = torch.where(pD[i - 1][cars][:, None] > 0, pHM[i][cars], h)
        h = gru(pF[i][cars].to(h.dtype), h)
        hs.append(h)
    return torch.where(pD[-1][cars][:, None] > 0, h_now, h), torch.stack(hs)


ENC_OUT = 256                 # the scan encoder's output: the first part of every input that reads the normalised state after it


def zero_cols(w: torch.Tensor, at: int, n: int) -> torch.Tensor:
    """`w` (out, in) with n zero columns inserted before column `at`"""
    return torch.cat([w[:, :at], torch.zeros(w.shape[0], n, dtype=w.dtype, device=w.device), w[:, at:]], 1)


def widen_state(sd: dict, actor, s0: int) -> list:
    """(11-26, --contact-cond from a checkpoint without it) the actor's state has inputs past the checkpoint's `s0` (log(c),
    last): every weight that reads the normalised state -- right after the scan encoding, before the memory and the other
    inputs appended after it -- gets zero columns there: the trunk's first layer, the GRUs' inputs (`mem_front`: they read the
    trunk's inputs), the prediction head's first layer. The speed estimate, the memory's value read-out and the side task's
    read the trunk's features / the memory's state, not the state. `sd` changed in place; returns the keys widened"""
    n = int(actor.norm.mean.numel()) - int(s0)
    if n <= 0:
        return []
    at = ENC_OUT + int(s0)
    own_sd = actor.state_dict()
    out = []
    for k_ in ("trunk.0.weight", "gru.weight_ih", "gru_box.weight_ih", "pred.mlp.0.weight"):
        w = sd.get(k_)
        own = own_sd.get(k_)
        if w is None or own is None or w.dim() != 2 or w.shape[1] < at:
            continue
        if k_ != "trunk.0.weight" and own.shape[1] != w.shape[1] + n:
            continue                                     # (a GRU after the trunk reads its features, not the state)
        sd[k_] = zero_cols(w, at, n)
        out.append(k_)
    return out


def widen_critic_state(c_sd: dict, s0: int, n: int) -> dict:
    """(11-26) the critic's side of `widen_state`: its input is (scan encoding, state, privileged) and its statistics cover
    (state, privileged) -- n zero columns after the checkpoint's state (`s0`) in its first layer, statistics mean 0 /
    variance 1 there, everything else as saved"""
    out = dict(c_sd)
    for k_, fill in (("norm.mean", 0.0), ("norm.var", 1.0)):
        v_ = c_sd[k_]
        out[k_] = torch.cat([v_[:s0], torch.full((n,), fill, dtype=v_.dtype, device=v_.device), v_[s0:]])
    w0 = "mlp.0.weight" if "mlp.0.weight" in c_sd else "head.inp.weight"      # (2026-11-29) the residual head's first layer
    out[w0] = zero_cols(c_sd[w0], ENC_OUT + int(s0), n)
    return out


def init_actor(actor, sd0: dict) -> str:
    """--init: `actor` from a checkpoint's actor weights `sd0` -- the trunk's first layer widened with zero columns for inputs
    the checkpoint had none of (the memory, the box memory, the other car's prediction: all appended last), the input
    statistics widened, every weight the checkpoint lacks left as built (a fresh GRU, a fresh prediction head) -- so the
    actor drives exactly as the checkpoint did. Returns "new" when a prediction head (`Actor2.pred_opp`) was added: its scan
    encoder then starts as a copy of the policy's (11-24); "smooth" when the checkpoint's head was the old kind and the actor's
    is `pred_smooth` (11-25): the head's encoder, hidden layers and 'visible' row are kept, its position outputs start afresh
    (`OppPredictor.kin_reset`, as built), and the trunk's 20 columns that read the predicted points start at zero (the
    column of P(visible) kept) -- the plan learns to read the new paths from scratch. The fork then drives as its parent
    except for what the parent's plan took from its old points (those weights are gone; race32c u800: rms 0.007 against
    0.04 for the trunk's other inputs). Measured (`tools/pred_zero_init_check.py <ck> 8 100 cuda smooth`, race32c u800,
    800 decisions in races against copies): the plan's 1.0 s point moved 5.3 cm median / 19 cm p90 / 33 cm max where the
    parent's head said the car was there (22 %), 0.2 / 0.9 cm elsewhere; against the parent with its point columns zeroed
    the fork is bit-identical (cuda). "" otherwise.
    (11-25) `pred_clear`: its PC_N columns are the trunk's last -- zero from a checkpoint without them, as every input added;
    the clearance geometry (`pc_geom`) is the actor's own (this run's car and margin), never the checkpoint's.
    (11-26) a state with more inputs than the checkpoint's (--contact-cond's log(c), last): zero columns right after the
    parent's state wherever the state is read (`widen_state`), its statistics mean 0 / variance 1 -- the fork's outputs do
    not depend on those inputs until their weights move"""
    sd = dict(sd0)
    if scan_encoder_of(sd0) != getattr(actor, "scan_enc", "conv"):
        raise ValueError(f"--init: the checkpoint's scan encoder is {scan_encoder_of(sd0)}, the actor's "
                         f"{getattr(actor, 'scan_enc', 'conv')}; train from scratch")
    if scan_encoder_of(sd0) == RIMG and not S3.same_input(S3.scan_input_of(sd0), getattr(actor, "scan_in", None)):
        # (2026-11-29, `scan3d`) the same kind on another grid: the same shapes can mean other cells -- refused
        raise ValueError(f"--init: the checkpoint reads another range image ({S3.scan_input_of(sd0)}) than this actor "
                         f"({getattr(actor, 'scan_in', None)}); train from scratch")
    if "pc_geom" in sd0 and not getattr(actor, "pred_clear", False):
        raise ValueError("--init: the checkpoint's trunk reads the plan clearances: add --pred-clear")
    if getattr(actor, "pred_clear", False):
        sd["pc_geom"] = actor.pc_geom.detach().clone()
    if int(actor.norm.mean.numel()) < int(sd0["norm.mean"].numel()):
        raise ValueError("--init: the checkpoint's state has more inputs than this actor's (a --contact-cond checkpoint: give "
                         "--contact-cond)")
    widen_state(sd, actor, int(sd0["norm.mean"].numel()))
    w = sd["trunk.0.weight"]
    sd["trunk.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], actor.trunk[0].in_features - w.shape[1], device=w.device)], 1)
    head = getattr(actor, "pred", None)
    smooth_ck = "pred.kin_k" in sd0
    if smooth_ck and not getattr(head, "smooth", False):
        raise ValueError("--init: the checkpoint's prediction head is the smooth kind: add --pred-smooth")
    to_smooth = bool(getattr(head, "smooth", False) and "pred.mlp.4.weight" in sd0 and not smooth_ck)
    if to_smooth:
        if sd0["pred.mlp.4.weight"].shape[0] != PRED_OUT:
            raise ValueError("--init: the checkpoint's prediction head has an unknown output size")
        own = actor.state_dict()
        w4, b4 = own["pred.mlp.4.weight"].clone(), own["pred.mlp.4.bias"].clone()
        w4[-1] = sd0["pred.mlp.4.weight"][-1].to(w4); b4[-1] = sd0["pred.mlp.4.bias"][-1].to(b4)
        sd["pred.mlp.4.weight"], sd["pred.mlp.4.bias"] = w4, b4
        tw = sd["trunk.0.weight"].clone()
        n_pc_ = PC_N if getattr(actor, "pred_clear", False) else 0       # the clearances' columns come after the prediction's
        tw[:, tw.shape[1] - n_pc_ - 2 * PRED_N:tw.shape[1] - n_pc_] = 0.0   # the points x P(visible); P(visible) is the column before
        sd["trunk.0.weight"] = tw
    for k_, fill in (("norm.mean", 0.0), ("norm.var", 1.0)):
        v_ = sd[k_]
        sd[k_] = torch.cat([v_, torch.full((actor.norm.mean.numel() - v_.numel(),), fill, device=v_.device)])
    for k_, v_ in actor.state_dict().items():
        if k_ not in sd:                                    # a memory actor from one without: its GRU fresh, output zero
            sd[k_] = v_
        elif k_ in ("aux.weight", "aux.bias") and sd[k_].shape != v_.shape:
            # a wider read-out (--aux-opp) from a boxes-only one: the boxes' rows kept, the new ones fresh
            nv = v_.clone(); nv[: sd[k_].shape[0]] = sd[k_]; sd[k_] = nv
    actor.load_state_dict(sd)
    if head is not None and not any(k_.startswith("pred.") for k_ in sd0):
        actor.pred.enc.load_state_dict(actor.enc.state_dict())
        return "new"
    return "smooth" if to_smooth else ""


RECIPES = os.path.join(os.path.dirname(__file__), "configs", "recipes.json")
#: what a recipe's sections set, and the old behaviour without one (every run before 2026-11-29)
RECIPE_DEFAULTS = dict(exec="ideal", exec_config="", exec_nominal=False, prev_plan_in="off", plan_start="estimate",
                       std_param="max", mean_bound=0.0, session=None, reenc=None, box_hist=None, recipe_dict=None,
                       lap_reward=None, monitor=None, contact_lg=None,
                       # (2026-11-30, recipe section "sensors") the real sensors: {"lidar": LidarParams overrides, "imu": ImuParams
                       # overrides, "scan": scan_model.ScanModel (the policy input's occluded beams / range noise / fill)}
                       sensors=None,
                       # (2026-11-29, architecture review; recipe section "net") the networks' structure options
                       actor_enc="conv", critic_enc="conv", critic_head="mlp", critic_head_width=1024, critic_head_blocks=4,
                       critic_plus=False, enc_chunk=0,
                       # (2026-11-29, `scan3d`) the scan input: "beams" = the 2D scan (every run before), "range_image" = a 3D
                       # LiDAR's range image on the grid `range_grid` (a scan3d.PRESETS name or a dict of RangeGrid's fields)
                       # from `range_source` ("standin": the fake image from the 2D scan -- smoke tests only; "sensor": the 3D
                       # sensor model, not there yet)
                       scan_input="beams", range_grid=None, range_source="standin",
                       # (11-30) recipe net.epi_mem (None = none) and section "vehicle" ({VehicleParams field: value}, e.g. the
                       # steering lock s_max -- the plan's limits, the car's response and the servo read the same value)
                       epi_mem=None, vehicle=None,
                       # (2026-12-01, recipe p3_a) sections "contact" (box contacts priced as the IFAC 2026 rules void laps),
                       # "explore" (gSDE on the two RL outputs), "memory" (the stored decisions' write path in the BPTT window,
                       # its size), "venue" (the constants tied to a lap, scaled by the course's lap); None = as before. The
                       # venue's lap and scale (`apply_venue`) are kept for the log and the checkpoint
                       contact_price=None, explore=None, mem_cfg=None, venue=None, venue_lap_m=None, venue_scale=None,
                       venue_prop_keep=None)
#: (2026-12-01) recipe sections' keys (`apply_recipe` refuses others)
RECIPE_CONTACT = {"_doc", "box", "box_hard_lap", "stop_lap", "return_cut"}
RECIPE_EXPLORE = {"_doc", "kind", "steer_floor", "speed_floor", "features", "stopped", "beta_ramp"}
RECIPE_MEMORY = {"_doc", "write_grad", "window", "window_lap_factor", "window_v_ref", "scene_slots"}
RECIPE_VENUE = {"_doc", "relative"}
#: recipe "net" keys -> (args field, type)
RECIPE_NET = {"actor_scan_encoder": ("actor_enc", str), "critic_scan_encoder": ("critic_enc", str),
              "critic_head": ("critic_head", str), "critic_head_width": ("critic_head_width", int),
              "critic_head_blocks": ("critic_head_blocks", int), "critic_plus": ("critic_plus", bool),
              "enc_chunk": ("enc_chunk", int), "scan_input": ("scan_input", str),
              "range_grid": ("range_grid", lambda v: v), "range_source": ("range_source", str),
              # (11-30, docs/pm/memory-design-2026-11-30) the stored-decision read (`plan_policy.Actor2.epi_mem`)
              "epi_mem": ("epi_mem", lambda v: dict(v) if v else None)}
SCAN_INPUTS = ("beams", "range_image")


def range_scan_in(args) -> Optional[dict]:
    """(2026-11-29, `scan3d`) the range-image input this run's policy reads (`scan3d.scan_input_spec`), None for the 2D scan"""
    if getattr(args, "scan_input", "beams") != "range_image":
        return None
    return S3.scan_input_spec(S3.resolve_grid(args.range_grid if args.range_grid is not None else S3.DEFAULT_PRESET),
                              args.range_source)


#: (11-29) --dump-rollout measurements only: "speed0" = no speed exploration noise, "none" = no exploration noise
_DUMP_NOISE = os.environ.get("F1SIM_DUMP_NOISE", "")
#: (12-01) --dump-rollout measurements only: F1SIM_DUMP_BOXES=1 also saves every box slot's along-track distance, life and place
#: per decision (box_ds, box_live, box_xy; tools/gsde_reach.py) -- off: the dump as before
_DUMP_BOXES = os.environ.get("F1SIM_DUMP_BOXES", "") == "1"


def apply_recipe(args, ap=None) -> str:
    """(2026-11-29) `--recipe NAME`: the named configuration (learn/configs/recipes.json, or a json file holding one) onto
    `args`, in place: the execution condition (P1), the actor's options (P3, the exploration fixes, the memory's start), the
    session episodes, the re-encounter / stuck scenes and the critic's box history. The flags a recipe sets for existing
    options (--mem-keep-s, --mem-keep-log, --removal-p, --scene-replay, --scene-episode-s) must be left at their defaults
    on the command line -- the recipe is the one place. Returns what is wrong ('' = fine). Without a recipe every new
    field takes its old behaviour (RECIPE_DEFAULTS)."""
    for k, v in RECIPE_DEFAULTS.items():
        if not hasattr(args, k):
            setattr(args, k, v)
    name = str(getattr(args, "recipe", "") or "")
    if not name:
        return ""
    if os.path.isfile(name):
        rec = json.load(open(name))
    else:
        allr = json.load(open(RECIPES))
        if name not in allr or name.startswith("_"):
            return f"--recipe {name}: not in {RECIPES} (have: {', '.join(k for k in allr if not k.startswith('_'))})"
        rec = dict(allr[name])
        seen = {name}
        while rec.get("extends"):                               # a recipe on another: its sections, these over them
            base = str(rec.pop("extends"))
            if base in seen or base not in allr:
                return f"--recipe {name}: extends {base} (unknown or a loop)"
            seen.add(base)
            rec = {**allr[base], **{k: v for k, v in rec.items() if k != "_doc"}, "_doc": rec.get("_doc", "")}
    args.recipe_dict = rec
    known = {"_doc", "exec", "actor", "session", "reencounter", "box_history", "reward", "monitor", "contact_lagrange", "net",
             "sensors", "vehicle", "plan_hit", "contact", "explore", "memory", "venue"}
    if set(rec) - known:
        return f"--recipe {name}: unknown sections {sorted(set(rec) - known)}"
    net = rec.get("net") or {}
    if set(net) - set(RECIPE_NET) - {"_doc"}:
        return f"--recipe {name}: net has unknown keys {sorted(set(net) - set(RECIPE_NET) - {'_doc'})}"
    for k, (field, typ) in RECIPE_NET.items():
        if k in net:
            setattr(args, field, typ(net[k]))
    from .plan_policy import SCAN_ENCODERS, CRITIC_HEADS
    if args.actor_enc not in SCAN_ENCODERS or args.critic_enc not in SCAN_ENCODERS or args.critic_head not in CRITIC_HEADS:
        return f"--recipe {name}: net scan encoders one of {SCAN_ENCODERS}, critic_head one of {CRITIC_HEADS}"
    if args.enc_chunk < 0 or args.critic_head_width < 1 or args.critic_head_blocks < 1:
        return f"--recipe {name}: net enc_chunk >= 0, critic_head_width / blocks >= 1"
    # (2026-11-29, `scan3d`) a 3D LiDAR's range image: the actor and the critic both read it through the range-image encoder
    if args.scan_input not in SCAN_INPUTS:
        return f"--recipe {name}: net.scan_input one of {SCAN_INPUTS}"
    if args.scan_input == "range_image":
        if "actor_scan_encoder" in net or "critic_scan_encoder" in net:
            return (f"--recipe {name}: net.scan_input range_image takes the range-image encoder for the actor and the critic; "
                    "leave actor_scan_encoder / critic_scan_encoder out")
        try:
            range_scan_in(args)
        except ValueError as e:
            return f"--recipe {name}: net.range_grid / range_source: {e}"
        if args.enc_chunk <= 0:
            return (f"--recipe {name}: net.scan_input range_image needs net.enc_chunk > 0 (the image's activations, ~2-4 MB a "
                    "decision, are recomputed a chunk at a time)")
        args.actor_enc = args.critic_enc = RIMG
    elif args.range_grid is not None or "range_source" in net:
        return f"--recipe {name}: net.range_grid / range_source go with net.scan_input range_image"
    sets = {}                                                   # existing flags the recipe sets
    ex = rec.get("exec")
    if ex:
        args.exec = str(ex.get("mode", "ideal"))
        cfgp = str(ex.get("config", "") or "")
        if cfgp and not os.path.isabs(cfgp):
            cfgp = os.path.join(os.path.dirname(RECIPES), cfgp)
        args.exec_config = cfgp
        args.exec_nominal = bool(ex.get("nominal", False))
    act = rec.get("actor") or {}
    args.prev_plan_in = "on" if act.get("prev_plan_in") else "off"
    args.plan_start = str(act.get("plan_start", "estimate"))
    args.std_param = str(act.get("std_param", "max"))
    args.mean_bound = float(act.get("mean_bound", 0.0))
    if "mem_keep_s" in act and not getattr(args, "init", ""):
        # the memory's long time scales are a starting value: a run continued from a checkpoint (--init) keeps its GRU
        sets["mem_keep_s"] = float(act["mem_keep_s"]); sets["mem_keep_log"] = bool(act.get("mem_keep_log", False))
    if rec.get("session"):
        args.session = dict(rec["session"])
        sets["removal_p"] = 1.0
    if rec.get("reencounter"):
        args.reenc = dict(rec["reencounter"])
        sets["scene_replay"] = float(args.reenc["share"]); sets["scene_episode_s"] = float(args.reenc["episode_s"])
    if rec.get("box_history"):
        args.box_hist = dict(rec["box_history"])
    if rec.get("plan_hit"):
        # (12-01) the plan-hit price: "lap" = --plan-hit-lap, "share" = --plan-hit-share, "ramp" = --plan-hit-ramp
        ph = dict(rec["plan_hit"])
        if set(ph) - {"_doc", "lap", "share", "ramp"}:
            return f"--recipe {name}: plan_hit has unknown keys {sorted(set(ph) - {'_doc', 'lap', 'share', 'ramp'})}"
        if "lap" in ph:
            sets["plan_hit_lap"] = bool(ph["lap"])
        if "share" in ph:
            sets["plan_hit_share"] = float(ph["share"])
        if "ramp" in ph:
            sets["plan_hit_ramp"] = str(ph["ramp"])
    if rec.get("reward"):
        rw = dict(rec["reward"])
        if str(rw.get("lap", "lap")) not in ("lap", "distance"):
            return f"--recipe {name}: reward.lap 'lap' or 'distance'"
        # (11-30) the lap's worth: "count" = +1 (before), "laptime" = (t_ref / T)^p capped, 0 for a lap that touched a box
        # (`PlanReward.set_lap_reward`); reward.line "car" = laps counted from where each car began, not the finish line
        if str(rw.get("lap_value", "count")) not in ("count", "laptime") or str(rw.get("line", "fixed")) not in ("fixed", "car"):
            return f"--recipe {name}: reward.lap_value 'count' or 'laptime', reward.line 'fixed' or 'car'"
        if (rw.get("lap_value", "count") != "count" or rw.get("line", "fixed") != "fixed") and rw.get("lap") != "distance":
            return f"--recipe {name}: reward.lap_value / line need reward.lap 'distance' (its ref_m scales each track's reference lap)"
        if rw.get("lap_value") == "laptime" and not (float(rw.get("t_ref_s", 0)) > 0 and float(rw.get("p", 0)) > 0
                                                    and float(rw.get("cap", 0)) > 0):
            return f"--recipe {name}: reward.lap_value 'laptime' needs t_ref_s, p and cap > 0"
        args.lap_reward = rw if rw.get("lap") == "distance" else None
    if rec.get("monitor"):
        args.monitor = dict(rec["monitor"])
        if args.box_hist is None:
            return f"--recipe {name}: monitor needs box_history (the encounters it reads)"
    if rec.get("sensors"):
        args.sensors = dict(rec["sensors"])
    if rec.get("vehicle"):                                      # (11-30) the car's settings, e.g. the steering lock s_max
        args.vehicle = {k: v for k, v in dict(rec["vehicle"]).items() if not str(k).startswith("_")}
        from ..params import VehicleParams
        bad = [k for k in args.vehicle if not hasattr(VehicleParams, k)]
        if bad:
            return f"--recipe {name}: vehicle has unknown fields {bad}"
    if args.epi_mem is not None:
        from .plan_policy import epi_config
        try:
            args.epi_mem = epi_config(args.epi_mem)
        except ValueError as e_:
            return f"--recipe {name}: net.epi_mem: {e_}"
    if rec.get("contact_lagrange"):
        args.contact_lg = dict(rec["contact_lagrange"])
        if args.box_hist is None or args.lap_reward is None:
            return f"--recipe {name}: contact_lagrange needs box_history (passes) and reward.lap distance (ref laps)"
    if args.reenc is not None and str(args.reenc.get("memory_start", "zero")) not in ("zero", "kept"):
        return f"--recipe {name}: reencounter.memory_start 'zero' or 'kept'"
    # (2026-12-01, recipe p3_a) the contact prices, the exploration, the memory's write path and window, the venue's scale
    for sec, keys in (("contact", RECIPE_CONTACT), ("explore", RECIPE_EXPLORE), ("memory", RECIPE_MEMORY), ("venue", RECIPE_VENUE)):
        if rec.get(sec) and set(rec[sec]) - keys:
            return f"--recipe {name}: {sec} has unknown keys {sorted(set(rec[sec]) - keys)}"
    if rec.get("contact"):
        cp = dict(rec["contact"])
        if str(cp.get("box", "impact")) not in ("impact", "venue_lap"):
            return f"--recipe {name}: contact.box 'impact' or 'venue_lap'"
        if cp.get("box") == "venue_lap" and (args.lap_reward is None or args.box_hist is None):
            return f"--recipe {name}: contact.box venue_lap needs reward.lap distance (its laps) and box_history (its passes)"
        if (cp.get("box_hard_lap") or cp.get("stop_lap")) and cp.get("box") != "venue_lap":
            return f"--recipe {name}: contact.box_hard_lap / stop_lap go with contact.box venue_lap"
        if cp.get("stop_lap") and not (args.reenc or {}).get("stuck"):
            return f"--recipe {name}: contact.stop_lap reads the stop from reencounter.stuck"
        args.contact_price = cp
        if cp.get("return_cut") is False:                       # the return goes on through a hard contact
            sets["hard_contact_ends"] = False
    if rec.get("explore"):
        ex_ = dict(rec["explore"])
        if str(ex_.get("kind", "")) not in ("gsde", "corr"):
            return f"--recipe {name}: explore.kind 'gsde' or 'corr'"
        if ex_["kind"] == "corr":
            # (12-01 night, recipe p3_b) p1's exploration -- its state-independent std, floors and noise flags as given --
            # with the standard-normal draw of the two RL outputs made consistent within an episode from u A..B on
            # (beta_ramp; `corr_beta`): z = sqrt(1 - beta) z_white + sqrt(beta) w . phi^ (see corr_on in main)
            br_ = ex_.get("beta_ramp")
            if not (isinstance(br_, (list, tuple)) and len(br_) == 2 and 0 <= float(br_[0]) <= float(br_[1])):
                return f"--recipe {name}: explore.beta_ramp [A, B] updates, 0 <= A <= B"
            if str(ex_.get("stopped", "episode")) not in ("episode", "independent"):
                return f"--recipe {name}: explore.stopped 'episode' or 'independent'"
            if set(ex_) - {"_doc", "kind", "beta_ramp", "stopped"}:
                return f"--recipe {name}: explore 'corr' takes beta_ramp and stopped only (its std is p1's)"
            args.explore = ex_
            ex_ = None
    if rec.get("explore") and ex_ is not None:
        if str(ex_.get("features", "raw")) not in ("raw", "unit"):
            return f"--recipe {name}: explore.features 'raw' (the trunk's features) or 'unit' (unit-normalised)"
        if str(ex_.get("stopped", "episode")) not in ("episode", "independent"):
            return (f"--recipe {name}: explore.stopped 'episode' (W phi in every state) or 'independent' (a stopped car's noise "
                    f"drawn afresh every decision)")
        args.explore = ex_
        # the floors on the two outputs' std (today's), and no held noise of any kind: the draw per episode holds it
        sets.update(steer_std_floor=float(ex_.get("steer_floor", 0.3)), speed_std_floor=float(ex_.get("speed_floor", 0.4)),
                    noise_corr=0.0, noise_corr_steer=False, noise_corr_box="", noise_corr_car="", noise_corr_ramp="",
                    noise_corr_free=0.0, noise_corr_stall="", stuck_noise=0.0, noise_corr_known="")
    if rec.get("memory"):
        mc_ = dict(rec["memory"])
        w_ = mc_.get("window", None)
        if not (w_ is None or w_ == "lap" or (isinstance(w_, int) and w_ > 0)):
            return f"--recipe {name}: memory.window 'lap' or a number of decisions > 0"
        if mc_.get("scene_slots") is not None and not (isinstance(mc_["scene_slots"], int) and mc_["scene_slots"] > 0):
            return f"--recipe {name}: memory.scene_slots a number of decisions > 0 (null = the whole episode)"
        args.mem_cfg = mc_
        if w_ is not None:
            # the BPTT window is the replayed prefix (--mem-prev): the recipe's (a lap of the venue: set by `apply_venue`)
            sets["mem_prev"] = int(w_) if w_ != "lap" else 0
    if rec.get("venue"):
        args.venue = dict(rec["venue"])
        if args.venue.get("relative") and (args.lap_reward is None or args.session is None):
            return f"--recipe {name}: venue.relative scales by reward.ref_m and needs a session"
    for k, v in sets.items():
        default = ap.get_default(k) if ap is not None else getattr(args, k)
        have = getattr(args, k)
        if have != default and have != v:
            return f"--recipe {name} sets --{k.replace('_', '-')} = {v}; the command line gave {have} (leave it to the recipe)"
        setattr(args, k, v)
    return ""


def venue_lap_m(world: str) -> float:
    """(2026-12-01) [m] a single-venue world's lap as the reward measures it: the walls-only distance field's lap
    (`plan_reward.GoalField`) of its base map (the first of `tracks`; its hose / warp variants are the same venue)"""
    w = json.load(open(world))
    bases = [t_.strip() for t_ in str(w.get("tracks", "") or "").split(",") if t_.strip()]
    if len(bases) != 1:
        raise ValueError(f"{os.path.basename(world)} has {len(bases)} venues ({', '.join(bases)}): the venue's constants need "
                         "a single-venue world (multi-venue balancing is not built)")
    from .. import maps
    from ..track import TrackTensors
    from .plan_reward import GoalField
    return float(GoalField(TrackTensors([maps.load(bases[0])], "cpu"), "cpu").lap[0])


def apply_venue(args) -> str:
    """(2026-12-01, recipe p3_a sections "venue" / "memory") the constants that stood for one IFAC 2026 lap (41.8 m, ~9 s),
    scaled by the course's lap: s_v = L_v / reward.ref_m (L_v = `venue_lap_m`, the reward's own lap) -- the session and its
    boxes' removal, the re-encounter scenes' length and history, the boxes a session holds at most (the world's max<N>), the
    critic's box-history time scale, the memory's longest keep time at the start; the memory's BPTT window (memory.window
    "lap": ceil(factor x L_v / v_ref / 0.1 s) decisions, the replayed prefix --mem-prev); the stored-decision ring (net.epi_mem
    cap) sized for an episode, a rollout and, with scenes that keep the memory, the stored past a scene starts with. Seconds
    rounded to 0.1 s (IFAC: s_v = 1, every value as before). In place on `args`; '' = fine. Nothing without those sections"""
    rel = bool((args.venue or {}).get("relative"))
    lap_w = (args.mem_cfg or {}).get("window") == "lap"
    kept = (args.reenc or {}).get("memory_start") == "kept"
    if not (rel or lap_w or kept):
        return ""
    if args.lap_reward is None:
        return "--recipe venue / memory window 'lap': needs reward.lap distance (its ref_m)"
    try:
        L = venue_lap_m(args.world)
    except (ValueError, OSError, KeyError) as e_:
        return f"--recipe venue: {e_}"
    s = L / float(args.lap_reward["ref_m"])
    args.venue_lap_m, args.venue_scale = L, s
    r1 = lambda x_: round(float(x_) * s, 1)
    if rel:
        args.session = dict(args.session, episode_s=r1(args.session["episode_s"]), remove_at_s=r1(args.session["remove_at_s"]))
        if args.reenc is not None:
            args.reenc = dict(args.reenc, episode_s=r1(args.reenc["episode_s"]), history_s=r1(args.reenc["history_s"]))
            args.scene_episode_s = float(args.reenc["episode_s"])
        if args.box_hist is not None:
            args.box_hist = dict(args.box_hist, time_scale_s=r1(args.box_hist.get("time_scale_s", 10.0)))
        if getattr(args, "mem_keep_s", 0.0) > 0:                 # (from scratch only: --init keeps the checkpoint's GRU)
            args.mem_keep_s = r1(args.mem_keep_s)
        pc_ = str(json.load(open(args.world)).get("prop_count", "") or "")
        if pc_.startswith("max") and pc_[3:].isdigit():
            args.venue_prop_keep = max(1, int(round(int(pc_[3:]) * s)))
    if lap_w:
        mc_ = args.mem_cfg
        args.mem_prev = int(math.ceil(float(mc_.get("window_lap_factor", 1.2)) * L / float(mc_.get("window_v_ref", 3.0))
                                      / PS.DT - 1e-6))
    if args.epi_mem is not None and args.session is not None and (rel or kept):
        # the ring: an episode's decisions (a scene episode's: the past it starts with + its own) + the longest rollout + (kept)
        # the past the next scene writes at its start -- every slot a rollout decision read is still there at the update
        ep_dec = int(math.ceil(round(float(args.session["episode_s"]) / PS.DT, 6)))
        t_max = int(args.horizon) * max(1, int(args.horizon_auto))
        snap = 0
        if kept:
            snap = min(ep_dec, int((args.mem_cfg or {}).get("scene_slots") or ep_dec))
        sc_dec = int(math.ceil(round(float(args.scene_episode_s) / PS.DT, 6))) if kept else 0
        need = max(ep_dec, snap + sc_dec) + t_max + snap
        if int(args.epi_mem["cap"]) < need:
            args.epi_mem = dict(args.epi_mem, cap=need)
    return ""


def p1_resolve(args) -> str:
    """(P1/P3, 2026-11-29) what the recipe's options do not go with ('' = fine)"""
    for k, v in RECIPE_DEFAULTS.items():
        if not hasattr(args, k):
            setattr(args, k, v)
    resp = getattr(args, "exec", "ideal") == "response"
    new = args.prev_plan_in == "on" or args.plan_start == "command" or args.std_param != "max" or args.mean_bound > 0
    # (2026-11-29, architecture review) the networks' structure options (recipe "net")
    if args.actor_enc != "conv" and args.format != "v2":
        return "--recipe net.actor_scan_encoder: --format v2 only (Actor2)"
    if args.critic_plus and not (args.box_hist is not None and args.box_hist.get("critic_input") and args.box_range > 0):
        return ("--recipe net.critic_plus: with box_history.critic_input and --box-range (its box encounters follow the critic's "
                "boxes along the track)")
    if args.critic_head != "mlp" and getattr(args, "term_split", ""):
        return "--recipe net.critic_head res: not with --term-split (it copies the 256 x 2 head)"
    if args.scan_input == "range_image" and args.self_opp > 0:
        # (2026-11-29, `scan3d`) the policy-driven opponents keep observations of their own (2D scans): not wired
        return "--recipe net.scan_input range_image: not wired for --self-opp (the copies' own inputs are 2D scans)"
    if args.init and args.format == "v2":
        from .plan_policy import scan_encoder_of
        ck0 = torch.load(args.init, map_location="cpu", weights_only=False)
        if scan_encoder_of(ck0["actor"]) != args.actor_enc:
            return (f"--init: the checkpoint's scan encoder is {scan_encoder_of(ck0['actor'])}, this run's "
                    f"{args.actor_enc}; train from scratch")
        if args.actor_enc == RIMG and not S3.same_input(S3.scan_input_of(ck0["actor"]), range_scan_in(args)):
            return (f"--init: the checkpoint reads another range image ({S3.scan_input_of(ck0['actor'])['grid']}) than this "
                    f"run ({range_scan_in(args)['grid']}); train from scratch")
    if args.session is not None or args.reenc is not None or args.box_hist is not None:
        if args.format != "v2" or args.session_groups or args.level_replay > 0:
            return "--recipe session / re-encounter / box history: --format v2, without --session-groups / --level-replay"
        if args.reenc is not None and not args.memory:
            return "--recipe re-encounter scenes: with --memory (what they are for)"
    if not (resp or new):
        return ""
    if args.format != "v2":
        return "--recipe (the response execution / previous-plan input / command start / exploration fixes): --format v2 only"
    if args.exec_nominal and not resp:
        return "--recipe exec.nominal goes with exec.mode response"
    bad = [n for n, on in (("--self-opp", args.self_opp > 0), ("--plan-roll", args.plan_roll), ("--roll-grow", args.roll_grow),
                           ("--branches 2", args.branches == 2), ("--intent", bool(args.intent)), ("--hold-p", args.hold_p > 0),
                           ("--pace-caps / --line-shifts", bool(args.pace_caps or args.line_shifts)),
                           ("--commit-plan", args.commit_plan > 0)) if on]
    if bad:
        return ("--recipe: not wired for " + ", ".join(bad) +
                " (the observation-delay schedule, the previous-plan input and the command start assume one plan a decision)")
    if args.init and (args.prev_plan_in == "on" or args.plan_start == "command"):
        ck0 = torch.load(args.init, map_location="cpu", weights_only=False)
        a0 = ck0.get("args") or {}
        if ("pp_flag" in ck0["actor"]) != (args.prev_plan_in == "on") or str(a0.get("plan_start", "estimate")) != args.plan_start:
            return ("--init: the checkpoint's previous-plan input / plan start differ from this run's (a different state or "
                    "action meaning); train from scratch")
    if args.explore is not None:
        # (2026-12-01) gSDE acts on the first step's steering and speed alone: the plan's tail is the mean (--tail-consistency)
        if not getattr(args, "tail_consistency", 0.0) > 0 or args.branches != 1 or bool(getattr(args, "intent", "")):
            return "--recipe explore gsde: with --tail-consistency (the two RL outputs), one plan, no --intent"
    if (args.mem_cfg or {}).get("write_grad") and not (args.epi_mem and args.memory and args.mem_chunk_rollout):
        return "--recipe memory.write_grad: with net.epi_mem, --memory and --mem-chunk-rollout (the replayed sequence)"
    if (args.mem_cfg or {}).get("write_grad") and getattr(args, "term_split", ""):
        # (12-01 review) --term-split's warm-up rollouts carry the GRU prefix (prev_mem) to the measured one but not the
        # store's write slots (prev_epi): the measured rollout's replay would read the prefix's slots as stored numbers
        return ("--recipe memory.write_grad: not with --term-split (its warm-up rollouts keep the memory prefix but not the "
                "prefix's store slots; measure a recipe without memory.write_grad)")
    return ""


def _arg_problem(args) -> str:
    """(11-24, --check-args) the refusals below in main() that need only the arguments (and the world / checkpoint
    files), in one place, so the console's training queue can say why before it stops anything or starts a GPU job.
    '' = none found. main() keeps its own checks; this list mirrors them."""
    v3 = args.format == "v3"
    v2 = args.format == "v2" or v3
    if not os.path.isfile(args.world):
        return f"--world {args.world}: no such file"
    try:
        json.load(open(args.world))
    except ValueError as e:
        return f"--world {args.world}: not JSON ({e})"
    if args.init:
        if not os.path.isfile(args.init):
            return f"--init {args.init}: no such file"
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        if "pred.kin_k" in (ck.get("actor") or {}) and not args.pred_smooth:
            return "--init: the checkpoint's prediction head is the smooth kind: add --pred-smooth"
        if "pc_geom" in (ck.get("actor") or {}) and not args.pred_clear:
            return "--init: the checkpoint's trunk reads the plan clearances: add --pred-clear"
        if bool((ck.get("args") or {}).get("mem_front", False)) != bool(args.mem_front):
            return "--init: the checkpoint's memory sits elsewhere (--mem-front differs); train from scratch"
        if (ck.get("args") or {}).get("contact_cond") and not args.contact_cond:
            return "--init: the checkpoint reads log(c) as its last state input: give --contact-cond"
    rules = (
        (args.dist_world > 1 and (args.dump_rollout or args.track_steps or args.level_replay > 0
                                  or args.branches == 2 or args.accum > 1),
         "--dist-world: not with --dump-rollout / --track-steps / --level-replay / --branches 2 / --accum"),
        (bool(args.self_opp_pace) and not args.self_opp > 0, "--self-opp-pace needs --self-opp"),
        (args.self_opp_init and not (args.self_opp > 0 and args.init), "--self-opp-init needs --self-opp and --init"),
        (args.scene_copies and not (args.scene_replay > 0 and args.self_opp > 0), "--scene-copies needs --scene-replay and --self-opp"),
        (args.scene_near_miss and not args.scene_replay > 0, "--scene-near-miss needs --scene-replay"),
        (args.pred_opp and not (args.memory and args.mem_front and v2 and not v3), "--pred-opp needs --memory --mem-front (v2)"),
        (args.pred_smooth and not args.pred_opp, "--pred-smooth needs --pred-opp"),
        (args.pred_clear and not args.pred_opp, "--pred-clear needs --pred-opp"),
        (args.pred_clear_oracle and not (args.pred_clear and args.self_opp > 0), "--pred-clear-oracle needs --pred-clear and --self-opp"),
        (args.plan_car_cost > 0 and (not v2 or v3 or args.hold_p > 0 or bool(args.plan_roll) or bool(args.roll_grow)
                                     or args.branches == 2),
         "--plan-car-cost needs --format v2 without --hold-p / --plan-roll / --roll-grow / --branches 2"),
        (args.plan_car_cost > 0 and not 0.0 <= args.plan_car_w_end <= 1.0, "--plan-car-w-end: in [0, 1]"),
        (args.plan_grad_cost > 0 and not (args.plan_car_cost > 0 and args.tail_consistency > 0),
         "--plan-grad-cost needs --plan-car-cost (its record and gates) and --tail-consistency (the decisions' start speed, "
         "steering and pose)"),
        (args.plan_grad_cost > 0 and (len(args.plan_grad_w.split(",")) != 3 or len(args.plan_grad_soft.split(",")) != 3
                                      or len(args.plan_grad_clear.split(",")) != 2),
         "--plan-grad-w / --plan-grad-soft: 3 numbers, --plan-grad-clear: 2"),
        (args.branches == 2 and (not v2 or v3 or args.tail_consistency <= 0 or args.hold_p > 0 or args.self_opp > 0
                                 or bool(args.init)),
         "--branches 2 needs --format v2 with --tail-consistency, from scratch, without --hold-p / --self-opp"),
        (args.branches == 2 and not 0.0 <= args.branch_floor < 0.5, "--branch-floor: in [0, 0.5)"),
        (args.hold_p > 0 and not v2, "--hold-p needs --format v2 or v3"),
        (args.hold_new_block and not (args.hold_p > 0 and args.plan_hit_seen),
         "--hold-new-block needs --hold-p and --plan-hit-seen"),
        (args.scene_replay > 0 and (not v2 or v3 or args.level_replay > 0),
         "--scene-replay needs --format v2, without --level-replay"),
        (bool(args.noise_corr_box) and not args.box_range > 0, "--noise-corr-box reads the critic's box column: needs --box-range"),
        (args.noise_corr_free > 0 and not (args.noise_corr_box or args.noise_corr_car),
         "--noise-corr-free is for the rows away from --noise-corr-box/-car"),
        (args.stuck_noise > 0 and bool(args.noise_corr_stall), "--stuck-noise or --noise-corr-stall, not both"),
        (args.memory and (not v2 or v3), "--memory needs --format v2"),
        (args.mem_front and not args.memory, "--mem-front needs --memory"),
        (args.mem_aux > 0 and not args.memory, "--mem-aux needs --memory"),
        (args.mem_aux_seen and not (args.mem_aux > 0 and args.box_range > 0), "--mem-aux-seen needs --mem-aux and --box-range"),
        (args.plan_hit_known and not (args.mem_aux_seen and args.plan_hit_share > 0),
         "--plan-hit-known needs --mem-aux-seen and --plan-hit-share > 0"),
        (args.plan_hit_seen and (args.plan_hit_known or not args.plan_hit_share > 0),
         "--plan-hit-seen: --plan-hit-share > 0, not with --plan-hit-known"),
        (args.plan_hit_seen and args.plan_hit_wall_s is None, "--plan-hit-seen: give --plan-hit-wall-s"),
        (args.plan_hit_lap and (args.plan_hit_known or args.plan_hit_seen or not args.plan_hit_share > 0),
         "--plan-hit-lap: --plan-hit-share > 0, not with --plan-hit-known / --plan-hit-seen"),
        (bool(args.noise_corr_known) and not args.mem_aux_seen, "--noise-corr-known needs --mem-aux-seen"),
        ((args.mem_value > 0 or args.mem_keep_s > 0) and not args.memory, "--mem-value / --mem-keep-s need --memory"),
        (args.mem_keep_s > 0 and bool(args.init), "--mem-keep-s is a starting value: it has no meaning with --init"),
        (args.mem_prev > 0 and not (args.memory and args.mem_chunk_rollout), "--mem-prev needs --memory and --mem-chunk-rollout"),
        (args.tail_consistency > 0 and (not v2 or v3 or args.hold_p > 0), "--tail-consistency needs --format v2 and no holding"),
        (bool(args.plan_roll) and bool(args.roll_grow), "--plan-roll or --roll-grow, not both"),
        (args.plan_hit_wall_seen and not ((args.plan_roll or args.roll_grow) and args.plan_hit_seen),
         "--plan-hit-wall-seen: with --plan-roll / --roll-grow and --plan-hit-seen"),
        (args.box_memory and not (args.memory and args.mem_front and v2), "--box-memory needs --memory --mem-front (v2)"),
        (args.mem_aux_in and not (args.box_memory and args.mem_aux > 0 and args.mem_aux_seen),
         "--mem-aux-in needs --box-memory --mem-aux --mem-aux-seen"),
        (bool(args.pace_caps) and bool(args.init), "--pace-caps: from scratch"),
        (args.accum_actor > 1 and args.accum > 1, "--accum and --accum-actor: one or the other"),
        (args.mem_aux_lr > 0 and not args.mem_aux > 0, "--mem-aux-lr needs --mem-aux"),
        (args.horizon_auto > 1 and not args.accum_actor_auto, "--horizon-auto needs --accum-actor-auto"),
        (args.commit_plan > 0 and _commit_problem(args) != "", _commit_problem(args)),
        (args.wrong_way_cost < 0, "--wrong-way-cost: K >= 0"),
        (bool(args.wrong_way_ramp) and not args.wrong_way_cost > 0, "--wrong-way-ramp needs --wrong-way-cost"),
        (bool(args.wrong_way_ramp) and ramp_w(1, args.wrong_way_ramp) is None, "--wrong-way-ramp U0,U1 with U0 <= U1"),
        (_rq_problem(args) != "", _rq_problem(args)),
        (bool(args.intent) and _intent_problem(args) != "", _intent_problem(args)),
    )
    return next((why for bad, why in rules if bad), "")


def _rq_problem(args) -> str:
    """(11-26) --contact-cond / --term-split / the T-maze world's refusals ('' = none)"""
    if args.contact_cond:
        try:
            lo, hi = (float(x) for x in args.contact_cond.split(","))
        except ValueError:
            return "--contact-cond LO,HI: two numbers"
        if not 0.0 < lo <= hi:
            return "--contact-cond LO,HI: 0 < LO <= HI"
        if args.format != "v2" or args.pace_caps or args.line_shifts or args.self_opp > 0 or args.commit_plan > 0:
            return "--contact-cond: --format v2, without --pace-caps / --line-shifts / --self-opp / --commit-plan"
        if args.init:
            # (11-26) from a checkpoint without it: a fork, log(c)'s weights start at zero (`widen_state`); with it: the same range
            ck = torch.load(args.init, map_location="cpu", weights_only=False)
            have = str((ck.get("args") or {}).get("contact_cond") or "")
            if have and have != args.contact_cond:
                return f"--contact-cond: the checkpoint was trained with --contact-cond {have}: the same range (or a checkpoint without it)"
    if args.term_split:
        if not args.init:
            return "--term-split measures a checkpoint: give --init (and --init-critic)"
        if (args.dist_world > 1 or args.branches == 2 or args.pace_caps or args.line_shifts or args.plan_roll or args.roll_grow
                or args.commit_plan > 0 or args.hold_p > 0 or args.dump_rollout or args.format != "v2"
                or getattr(args, "intent", "")):
            return ("--term-split: one process, --format v2, without --branches 2 / --pace-caps / --line-shifts / --plan-roll / "
                    "--roll-grow / --commit-plan / --hold-p / --dump-rollout / --intent (its log-probability is not scored here)")
    if os.path.isfile(args.world) and json.load(open(args.world)).get("tmaze") and args.scene_replay > 0:
        return "the T-maze world runs without scene replay: --scene-replay 0"
    return ""


def _intent_problem(args) -> str:
    """(11-26) --intent's refusals ('' = none): one plan with its first 0.1 s the action (or all 20), v2; nothing else that
    owns the plan's outputs or holds a choice of its own"""
    try:
        IN.parse(args.intent)
    except ValueError as e:
        return str(e)
    if args.format != "v2":
        return "--intent needs --format v2"
    if args.commit_plan > 0:
        return "--intent: not with --commit-plan (the whole plan as the action has its own noise and promise)"
    if (args.hold_p > 0 or args.plan_roll or args.roll_grow or args.branches == 2 or args.pace_caps or args.line_shifts
            or args.dump_rollout):
        return "--intent: not with --hold-p / --plan-roll / --roll-grow / --branches 2 / --pace-caps / --line-shifts / --dump-rollout"
    if args.intent_ent < 0 or args.intent_lat < 0:
        return "--intent-ent, --intent-lat: >= 0"
    if getattr(args, "intent_trunk", False) and args.memory and not args.mem_front:
        return "--intent-trunk: a memory actor needs --mem-front (or --no-intent-trunk)"
    return ""


def ramp_w(upd: int, spec: str) -> Optional[float]:
    """(11-25) a weight's share at update `upd` for a ramp 'U0,U1': 0 until U0, linear to 1 at U1 ('' = 1; a bad spec = None)"""
    if not spec:
        return 1.0
    try:
        u0, u1 = (float(x) for x in spec.split(","))
    except ValueError:
        return None
    if u1 < u0:
        return None
    return 1.0 if u1 == u0 and upd >= u0 else min(1.0, max(0.0, (upd - u0) / max(1e-9, u1 - u0)))


def _commit_problem(args) -> str:
    """(11-25) --commit-plan's refusals ('' = none): the whole plan is the action and the reward prices leaving it, so nothing
    else may own the plan's outputs or hold its noise"""
    v3 = args.format == "v3"
    if args.format != "v2" or v3:
        return "--commit-plan needs --format v2"
    if (args.hold_p > 0 or args.plan_roll or args.roll_grow or args.branches == 2 or args.pace_caps or args.line_shifts
            or args.plan_grad_cost > 0 or args.dump_rollout or args.noise_corr_known or args.track_steps):
        return ("--commit-plan: not with --hold-p / --plan-roll / --roll-grow / --branches 2 / --pace-caps / --line-shifts / "
                "--plan-grad-cost / --dump-rollout / --noise-corr-known / --track-steps")
    if args.noise_corr > 0 or args.noise_corr_stall or args.stuck_noise > 0:
        # a promise-keeping mean already carries the last decision's noise in its promise; noise held on top of it is charged
        # again every decision and adds up (a random walk of the plan), so each decision's noise is a fresh proposal
        return "--commit-plan: no held noise (--noise-corr 0, no --noise-corr-stall / --stuck-noise)"
    try:
        s_ = [float(x) for x in args.commit_std.split(",")]
        f_ = [float(x) for x in args.commit_floor.split(",")]
    except ValueError:
        return "--commit-std / --commit-floor: 3 numbers each (turn, speed, rest)"
    if len(s_) != 3 or len(f_) != 3 or min(s_) <= 0 or min(f_) < 0:
        return "--commit-std: 3 numbers > 0, --commit-floor: 3 numbers >= 0 (turn, speed, rest)"
    if not 1 <= args.commit_smooth <= PS.N_STEP or args.commit_ref <= 0 or args.commit_v_s < 0 or args.commit_off_m <= 0 \
            or args.commit_v_min < 0:
        return "--commit-smooth in 1..10, --commit-ref > 0, --commit-v-s >= 0, --commit-off-m > 0, --commit-v-min >= 0"
    if args.commit_ramp:
        try:
            r_ = [float(x) for x in args.commit_ramp.split(",")]
        except ValueError:
            r_ = []
        if len(r_) != 2 or r_[1] < r_[0]:
            return "--commit-ramp U0,U1 with U0 <= U1"
    return ""


def pg_line(row: dict) -> str:
    """(11-25) --plan-grad-cost's part of the update's log line (Korean, as the rest of it)"""
    pc = lambda k, d=1: "-" if row.get(k) is None else f"{row[k] * 100:.{d}f}"
    g = lambda k: "-" if row.get(k) is None else f"{row[k]:.3g}"
    return (f"plan 직접 gradient: 람다 {g('pg_lambda')} | 결정당 비용 차 {g('pg_cost_car')} 벽 {g('pg_cost_wall')} 상자 "
            f"{g('pg_cost_box')} m, 0 아닌 결정 차 {pc('pg_near_car')} % (실제 겹침 {pc('pg_hard_car')} %, 앞차 겹침 비용 "
            f"{pc('pg_overlap_cost_share')} %) 벽 {pc('pg_near_wall')} % (가리지 않으면 {pc('pg_near_wall_all')} %) 상자 "
            f"{pc('pg_near_box')} % (가리지 않으면 {pc('pg_near_box_all')} %) | gradient 크기 PPO "
            f"{g('pg_g_ppo')} 직접 {g('pg_g_direct')} (비 {g('pg_ratio')}, 한 걸음 어림 {g('pg_ratio_step_est')}; 차 {g('pg_g_car')} 벽 "
            f"{g('pg_g_wall')} 상자 {g('pg_g_box')}), 뒷부분 손실 {g('pg_g_tail')} (직접 항과 cos {g('pg_cos_tail')}), PPO와 cos "
            f"{g('pg_cos_ppo')} | 앞 4 m 안 차 결정 {pc('pg_rel_dec_share')} % -> PPO gradient의 {pc('pg_rel_grad_share', 0)} %, "
            f"앞차 겹침 비용의 advantage 분산 몫 {pc('pg_adv_var_share', 2)} % (가치 0으로 어림)"
            + (f", 해독 차이 {row['pg_dec_err']:.1e}" if row.get("pg_dec_err") is not None else "") + " | ")


def cm_line(row: dict) -> str:
    """(11-25) --commit-plan's part of the update's log line (Korean): the promise's gap at its 0.5 / 1.0 s points (median / p90,
    the mean plan's median), the cost against the lap reward, honesty at 0.5 / 1.0 s, the noise in metres, the std"""
    cm = lambda k: "-" if row.get(k) is None else f"{row[k] * 100:.1f}"       # [m] -> cm; shares -> %
    pc = cm
    ms = lambda k: "-" if row.get(k) is None else f"{row[k]:.2f}"
    sc = row.get("std_coef") or []
    st = (f"조향 {sc[0]:.2f}/{sc[1]:.2f}/{sc[2]:.2f} 속도 {sc[10]:.2f}/{sc[11]:.2f}/{sc[12]:.2f}" if len(sc) == 20 else "-")
    wv = "-" if row.get("cm_w") is None else f"{row['cm_w']:.3g}"
    return (f"plan 약속(W {wv}): 어긋남 0.5 s {cm('cm_dev05_p50')}/{cm('cm_dev05_p90')} cm 1.0 s {cm('cm_dev10_p50')}/{cm('cm_dev10_p90')} cm "
            f"(평균 plan {cm('cm_mdev05_p50')}/{cm('cm_mdev10_p50')} cm, 1.0 s 속도 {ms('cm_dv10_p50')} m/s), "
            f"비용 바퀴 보상의 {pc('cm_cost_share')} % (평균 plan이면 {pc('cm_cost_mean_share')} %, 매긴 결정 {pc('cm_ok_share')} %), "
            f"정직 0.5 s {cm('cm_honest05_p50')}/{cm('cm_honest05_p90')} cm 1.0 s {cm('cm_honest10_p50')}/{cm('cm_honest10_p90')} cm "
            f"(평균 plan {cm('cm_mhonest05_p50')}/{cm('cm_mhonest10_p50')} cm), 탐색 잡음 0.5 s {cm('cm_noise05')} 1.0 s "
            f"{cm('cm_noise10')} cm, 계수 std {st} | ")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--world", default=WORLD)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--updates", type=int, default=2000)
    ap.add_argument("--horizon", type=int, default=64, help="decisions per rollout (0.1 s each)")
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="minibatches whose gradients are summed into one optimizer step "
                    "(1 = a step per minibatch, as before; = --minibatches: one step per epoch over the whole rollout)")
    ap.add_argument("--accum-actor", type=int, default=1, help="as --accum for the actor only: the critic keeps its own optimizer "
                    "and steps every minibatch (11-14: per-minibatch actor steps flip sign along the direction the whole rollout "
                    "points to and the actor churns ~1.0 per update; one step per epoch halved the churn's damage)")
    ap.add_argument("--accum-actor-auto", action="store_true", help="the actor's minibatches per step chosen every update from the "
                    "policy gradient's noise scale (McCandlish et al. 2018: B_noise = tr(Sigma)/|G|^2, the decisions a step must "
                    "average for its signal to match its noise), measured on the rollout before the epochs and smoothed over updates: "
                    "the smallest power of two of minibatches covering it, up to --minibatches (11-14: plan25y's noise scale grew from "
                    "~5k decisions at u25 to 25k-1.4M at u150; a minibatch is 4k)")
    ap.add_argument("--auto-hold", type=int, default=0,
                    help="U (11-21): with --accum-actor-auto / --horizon-auto, --accum-actor and the rollout length stay as given "
                         "until update U (the noise scale is still measured): a fork's first probe has no smoothing behind it and set "
                         "values its parent never used (actor K: qual26w 16 -> 2, qual27d 1 -> 2; rollout: qual27e 128 -> 256), a "
                         "second difference in every fork-vs-parent comparison")
    ap.add_argument("--accum-ratchet", action="store_true",
                    help="with --accum-actor-auto: the minibatches per actor step never go back down (11-14, plan26i: at u236 the "
                         "noise scale read 190k -> 56k -> 15k as the policy got worse, the rule dropped 16 -> 4 -> 1 minibatches, "
                         "4-16x the actor steps per update, KL 3-8x, contacts 3x, training reward down -- a feedback loop)")
    ap.add_argument("--horizon-auto-mult", type=float, default=1.0,
                    help="--horizon-auto grows K once the noise scale passes 1/MULT of a rollout (11-18, the user: '업데이트 주기가 너무 "
                         "짧다': qual26c's noise scale went 5k -> 50k decisions by u195 while a minibatch step held 16k and the rollout "
                         "131k, so K never grew; 1 = the 11-16 rule)")
    ap.add_argument("--horizon-auto", type=int, default=1,
                    help="KMAX: the decisions per update grow with the policy gradient's noise scale -- each update collects "
                         "K x --horizon decisions per car, K the smallest whole number whose rollout covers the measured noise scale, "
                         "1 <= K <= KMAX, never going back down (as --accum-ratchet); the minibatches scale with K so one minibatch "
                         "keeps its size (11-16, the user: 'update당 결정 수를 유동적으로 늘릴 수 있게': kr26e stalled with a noise scale "
                         "of ~58k decisions against a 32.8k rollout, the actor capped at one step per rollout). Needs --accum-actor-auto")
    ap.add_argument("--horizon-auto-min", type=int, default=1,
                    help="--horizon-auto: K never below this (11-18, the user: '잡음 크기에 따라서 update당 주행 rollout수를 유동적으로 "
                         "하라는거지. 무작정 2배 하지 말고' -- a short --horizon unit with this floor moves the rollout in small steps: "
                         "--horizon 64 --horizon-auto 4 --horizon-auto-min 2 = 12.8-25.6 s in 6.4 s steps)")
    ap.add_argument("--horizon-auto-down", action="store_true",
                    help="--horizon-auto: K also comes back down when the noise scale falls, one step at a time after it has asked for "
                         "less over two noise measurements running (without it K only grows: the 11-16 rule)")
    ap.add_argument("--mem-chunk-rollout", action="store_true",
                    help="the memory's update replays each car's whole rollout as one sequence (--mem-chunk = the rollout, whatever "
                         "--horizon-auto makes it): the memory learns over everything an update collected (11-18)")
    ap.add_argument("--mem-prev", type=int, default=0,
                    help="(11-19) with --mem-chunk-rollout: the memory's update first replays the previous rollout's last N decisions "
                         "(their features stored after the previous update, no gradient into the encoder), so the loss on this "
                         "rollout reaches what the memory stored then. Why: qual26q hit the same box again on the next pass in about "
                         "half of its exam hits; at 12.8 s rollouts and 7.8 s laps a hit and the next approach to it share one "
                         "learning window ~40 %% of the time. 80 = 8 s covers a lap. 0 = off")
    ap.add_argument("--noise-probe-every", type=int, default=1,
                    help="with --accum-actor-auto: measure the noise scale every N updates (it is smoothed over updates and moves "
                         "slowly; the measurement is one more forward/backward over the whole rollout, ~1/5 of an update)")
    ap.add_argument("--opp-every", type=int, default=0,
                    help="(11-14) the scripted opponents' planners every N control steps, their command held in between "
                         "(GymEnv.opp_every; 0 = leave the env's, F1SIM_OPP_EVERY or 1). Exam on plan26f u150: opponents' speed, "
                         "stops, restarts and our results unchanged at 2 and 4; rollout -37 % at 4")
    ap.add_argument("--accum-auto-frac", type=float, default=0.0, help="with --accum-actor-auto: instead of the smallest power of two "
                    "covering the noise scale, the largest one whose decisions stay within FRAC x the noise scale (1 below that); "
                    "0.5 = steps a little smaller than the noise scale, the sample-efficient side (11-14: plan26e's covering rule "
                    "took 2-4 minibatches at 6-13k and its u25 drove half as far as plan25y's)")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-end", type=float, default=1e-4)
    ap.add_argument("--std0", type=float, default=0.6)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--max-grad", type=float, default=0.5)
    ap.add_argument("--format", default="v2", choices=("v1", "v2", "v3"),
                    help="v2 (11-08): raw sensors only, the plan starts from the policy's own speed estimate")
    ap.add_argument("--vest-coef", type=float, default=1.0, help="v2: weight of the speed estimate's loss [per (m/s)^2]")
    # (2026-11-29 redesign) one named configuration instead of more flags: learn/configs/recipes.json (`apply_recipe`); without
    # it everything drives exactly as before
    ap.add_argument("--recipe", default="",
                    help="a named configuration in learn/configs/recipes.json (or a json file holding one): the execution "
                         "condition (P1), the actor's options (P3, the exploration fixes, the memory's start), the session "
                         "episodes, the re-encounter / stuck scenes and the critic's box history. '' = none (as before)")
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--init", default="", help="v3: start the actor from this v2 checkpoint (its 36 inputs + the servo angle at 0), "
                    "the critic's scan encoder too")
    ap.add_argument("--noise-corr", type=float, default=0.0,
                    help="exploration noise that stays over decisions: AR(1) coefficient per decision (0 = a fresh draw every "
                         "decision; 0.8 = half gone after 0.3 s). The size of the noise at one decision is unchanged")
    ap.add_argument("--noise-corr-steer", action="store_true",
                    help="--noise-corr on the steering outputs only; the speed outputs draw afresh every decision (11-14: held speed "
                         "noise stood the cars still 1 s at a time -- 68 %% of plan26m's rollout stopped at u28 vs 6 %% white)")
    ap.add_argument("--noise-corr-box", default="",
                    help="LO,HI [m]: --noise-corr only while the nearest box ahead along the track (critic's column, training only) is "
                         "LO..HI m ahead and within 1 m of the car's side; elsewhere a fresh draw every decision (11-15: cloned cars "
                         "steered 2 deg away for 0.3 s at 1.5-4 m from a box hit it half as often at no cost; held noise everywhere "
                         "(plan26o) added wall hits and lost speed)")
    ap.add_argument("--noise-corr-stall", default="",
                    help="S,RHO: while the car has stood (|v| < 0.3 m/s) for S s, the first step's SPEED noise is held with RHO "
                         "(11-16: a stalled car's speed noise drawn afresh every 0.1 s moves it cm and the advantage slope on it was "
                         "0 +- 0.005 over 4838 stalled decisions; cloned stalled cars backed 1 m/s x 1.5 s were driving on 4 s later "
                         "91 %% vs 21 %% left as they were)")
    ap.add_argument("--online-late", type=float, default=0.0,
                    help="M [m] (11-23, the user: \"박는 장면을 흔하게\" -> \"ㅇㅋㅇㅋ\"): with --online-boxes, the pieces on the own line that the "
                         "car sees for less than M m of its line before reaching them (a tall wall cuts the sight line: behind a corner) "
                         "are kept first of all; 0 = off")
    ap.add_argument("--online-boxes", type=float, default=0.0,
                    help="P: that share of box draws keeps the bank layout's pieces on the policy's own empty-track line first "
                         "(the line: where the learner cars drive with no box on the track, per 0.25 m of lap, fading 0.8 an update); "
                         "the layout, its count and the empty-track share as always (11-18, the user: '나머지 절반의 상자 에피소드에는 "
                         "내 길 위 만드는거 굿. 너무 자주하진 말자'); 0 = off")
    ap.add_argument("--line3-boxes", action="store_true",
                    help="every box draw = three pieces of the whole bank on the policy's own empty-track line (the --online-boxes "
                         "measure), one from each third of the lap, within 0.4 m, weighted to the line (procedural `line3`; 11-18, the "
                         "user: '이런 특정 라인에 장애물이 몰려있으니 그 라인을 피해버리네' -- boxes on a fixed line made qual26o leave it); "
                         "a track whose line is not measured yet draws as the world says (use count max3)")
    ap.add_argument("--stuck-noise", type=float, default=0.0,
                    help="RHO: while the car is stuck -- less than 1 m along the track over the last 2 s, whatever its speed -- the "
                         "first step's SPEED noise is held with RHO (11-18: --noise-corr-stall's |v| < 0.3 m/s missed cars rocking "
                         "in front of a box); 0 = off")
    ap.add_argument("--noise-corr-car", default="",
                    help="LO,HI [m]: as --noise-corr-box for the nearest other car (critic's column: LO..HI m ahead in the car's "
                         "frame, within 1.5 m of its side); with both, the noise is held when either holds (11-15: cloned cars "
                         "behind a lane_switch car 2-4 m ahead hit it 22 %% as they were, 14 %% steered 2 deg away for 0.3 s)")
    ap.add_argument("--update-offset", type=int, default=0,
                    help="with --init --init-critic: count updates on from this one (11-14: a run forked from a checkpoint numbers its "
                         "updates and checkpoints as the parent did, the lr schedule continues where it was; no optimizer state is "
                         "saved, so Adam starts afresh)")
    ap.add_argument("--noise-corr-free", type=float, default=0.0,
                    help="with --noise-corr-box/-car: the steering noise everywhere else is held with this AR(1) coefficient "
                         "(0 = a fresh draw every decision, as before). 11-20: the line froze by u100 and training's noise moved "
                         "the driven line only +-0.15 m; 0.95 = half gone after 1.4 s, about one corner")
    ap.add_argument("--noise-corr-ramp", default="",
                    help="U0,U1: --noise-corr starts at 0 (white) and reaches its value linearly from update U0 to U1 (11-14: held "
                         "noise from update 1 stood a fresh policy still -- plan26m u25 drove 1 m in 90 s; at u150 it costs only "
                         "+40 %% training hits, 1 %% stopped)")
    ap.add_argument("--dump-rollout", default="", help="measurement only (with --init --init-critic: a checkpoint's own training "
                    "batches): every update's rollout is saved here as u<N>.npz -- per decision the first step's noise, the "
                    "steering it gave, advantage, value, reward parts, hard contacts, the boxes ahead, the pose -- and NO update "
                    "is made")
    ap.add_argument("--track-steps", default="", help="measurement (11-14): an npz of directions in the actor's weight space (names, "
                    "sizes, dir_<key> unit vectors over its trainable weights, + = the way that drove better). Every optimizer step's "
                    "move of the actor is projected on each, and in the first epoch each loss term's gradient too; saved per update "
                    "as <run>/track/t<N>.npz. Training itself is unchanged")
    ap.add_argument("--lr-warmup", type=int, default=0,
                    help="the first N updates of this run (a fork's too) step at k/N of the learning rate, k = 1..N (11-16: a fork "
                         "starts Adam from nothing -- its first update moved the policy KL 0.11-0.18 against 0.006-0.01 after, "
                         "and the exam after kr26e3's fork was worse until the next one)")
    ap.add_argument("--actor-freeze", type=int, default=0, help="updates in which only the critic learns (a started actor)")
    ap.add_argument("--epi-chunk", type=int, default=64,
                    help="(11-30, recipe net.epi_mem) the update reads the store this many decisions of a sequence at a time "
                         "(the score table is decisions x cars x heads x slots)")
    ap.add_argument("--actor-warmup", type=int, default=0,
                    help="(11-30) after --actor-freeze: the actor's learning rate rises from 0 to its schedule over this many updates "
                         "(k/N on update freeze + k), whatever --lr-warmup did meanwhile. p1r2 / p1r3 (a fork onto the lap-time reward) "
                         "unfroze at full rate: KL 0.35 / clip 46 % on the first actor update, walls x10. 0 = off (as before)")
    ap.add_argument("--plan-hit-share", type=float, default=0.1, help="the plan-hit cost's share of a contact (0 = off)")
    ap.add_argument("--stall-s", type=float, default=0.0,
                    help="the stall price of 11-06, back (11-13): [s] per second the progress over the last --stall-window "
                         "falls short of --stall-vmin, x the shortfall's share; 0 = off")
    ap.add_argument("--stall-vmin", type=float, default=1.0, help="[m/s] --stall-s charges a progress rate below this")
    ap.add_argument("--stall-window", type=float, default=2.0, help="[s] --stall-s: the progress window")
    ap.add_argument("--contact-scale", type=float, default=None,
                    help="a factor on every contact's time penalty, (0.5 s + 1 s per m/s of impact) x this (11-13; 1 = the 11-07 prices); "
                         "default: the world json's \"contact_scale\" (6.59 s / the map's raceline lap, 11-15), else 1")
    ap.add_argument("--plan-hit-s", type=float, default=1.0, help="the plan-hit cost looks this far into the plan [s]")
    ap.add_argument("--plan-hit-seen", action="store_true",
                    help="(11-21, the user \"이렇게 밀어붙이자\") the plan-hit cost for every obstacle the policy can know: the boxes "
                         "this car has seen (centre in the LiDAR's view, no wall between) or passed this episode, and the walls within "
                         "--plan-hit-wall-s of the plan (its far end grazes walls on 7 %% of empty-track decisions -- pricing that slowed "
                         "every 11-17/18 run); boxes never seen are left out")
    ap.add_argument("--plan-hit-ramp", default="",
                    help="U0,U1 (11-22): --plan-hit-share is 0 until update U0 and reaches its value at U1 -- the plan cost once the "
                         "car drives (qual28d with it from the start stood 29-64 %% of the time at u20-54 where qual27c stood 4-45 %%)")
    ap.add_argument("--plan-hit-known", action="store_true",
                    help="(11-21, the user \"좋다이거\") the plan-hit cost only for the boxes this car has already passed (--mem-aux-seen) "
                         "-- no walls, no unseen boxes. A box hit is paid once, 1 s and more after the line was chosen; its memory "
                         "already knows it 4-8 m ahead (97 % in the exam) yet the same blind box is hit lap after lap. A plan drawn "
                         "through a known box pays at the decision that drew it (--plan-hit-share of a contact)")
    ap.add_argument("--plan-hit-lap", action="store_true",
                    help="(12-01, set by the person in charge) the plan-hit cost only for the boxes this car knows by a lap of its "
                         "own driving (`plan_reward.LapKnown`): a box is known once the car has driven forward the course's lap since "
                         "it was placed (since the episode began, for a box there from its start; driving backwards is taken off; "
                         "a restart, a scene's too, begins at 0). A plan drawn through a known box pays at the decision that drew "
                         "it, in view now or hidden (--plan-hit-share of a contact; --plan-hit-ramp applies). Nothing in a session's "
                         "first lap; no walls (11-22: every wall charge was the plan tail's prediction error), no cars, no removed "
                         "boxes; no side task needed (not --mem-aux-seen). Logged: the charged plans' share by whether the box hit "
                         "is in view now (`boxes_in_view`), the share of decisions with a known box")
    ap.add_argument("--plan-hit-wall-s", type=float, default=None,
                    help="(11-18) walls only this far into the plan [s] (boxes still --plan-hit-s); default: as --plan-hit-s")
    ap.add_argument("--hold-p", type=float, default=0.0,
                    help="v2/v3: the share of new plans driven longer than 0.1 s without a new one (11-09, the user: 0.2)")
    ap.add_argument("--hold-len", default="2,4", help="a held plan drives this many decisions, drawn uniformly (2,4 = 0.2-0.4 s)")
    ap.add_argument("--hold-clear", type=float, default=0.0,
                    help="hold only when no other car and no box is within this many metres; one that comes inside it ends a "
                         "hold at once (11-09, the user: racing needs the reaction -- holds near them teach timid plans). 0 = anywhere")
    ap.add_argument("--plan-roll", action="store_true",
                    help="(11-22, the user: \"0.1초가 지났어. 나머지 0.9초짜리는 그대로 유지하면서 새로운 0.1초짜리를 ... 점점 이어나가게\") "
                         "every decision keeps the committed plan's next 0.9 s and the policy adds the 0.1 s after it (its last "
                         "step's turn and speed are the decision, scored by PPO); a whole new plan only at a start or when "
                         "something out of view (a box: nor passed) when a part was added now blocks the committed path "
                         "(`roll_blocked`), or after a contact (the car is off the path). The plan-hit price is charged for a "
                         "hit in the part added now (a new plan: anywhere): that part is driven. Needs --plan-hit-seen, "
                         "--tail-consistency 0")
    ap.add_argument("--roll-grow", action="store_true",
                    help="(11-22) --plan-roll's commitment grown a step at a time: each decision keeps the committed plan's next c "
                         "steps and draws the rest; it commits its step c+1 (scored by PPO; a whole new plan: steps 1..c+1), "
                         "the steps after it are a forecast (its mean, taught by the tail loss as with --tail-consistency). c "
                         "starts at --roll-grow-start (0 = every decision a whole new plan, as the policy resumed was trained) "
                         "and grows by one when laps/min over the last 3 updates is back to --roll-grow-keep x its level before "
                         "the last step (at least --roll-grow-dwell updates per step), up to 9 (= --plan-roll). The plan-hit "
                         "price: a hit in the part committed now. The distance shaping stays on until c = 9 is passed, then "
                         "fades over --roll-grow-fade updates. Why: roll29a-e (c = 9 from the start or from qual28f u100) all "
                         "learnt to stand still. Needs --tail-consistency > 0, --plan-hit-seen")
    ap.add_argument("--roll-replan-seen", action="store_true",
                    help="(11-23) with --plan-roll / --roll-grow: a whole new plan also when the committed path runs into a wall "
                         "whose face is in view now or a box in view now or known (seen / passed) -- not only into what was "
                         "out of view when its part was added. The decision that drew that part paid the plan-hit price then. "
                         "Why: grow30a (0.9 s committed) stopped dodging boxes it saw 1.5-3 s ahead (hard 2.6 -> 50 %, moved "
                         "aside 0.37 -> 0.05 m): a dodge had to start ~2 s ahead and no signal reached those decisions")
    ap.add_argument("--roll-grow-start", type=int, default=0,
                    help="the steps kept at the start: 0 from a policy trained without --roll-grow (the step committed at each "
                         "growth starts as a copy of the last one's output row); a --roll-grow checkpoint's own roll_c to resume it")
    ap.add_argument("--plan-hit-wall-seen", action="store_true",
                    help="(11-23) with --plan-roll / --roll-grow: a plan hit on a wall is charged only if that wall's face was in "
                         "view from the scanner when the part was drawn (boxes are already priced only when seen or passed). Why: "
                         "grow30b crept through the bottom U-turn exit (2 m/s, nearly stopping at 8-9 m, qual26r 7 m/s): there it "
                         "sees 3.4-4.3 m of its path and kept its committed 0.9 s inside that (1.9-2.4 m); a hidden wall that "
                         "comes into view across the committed path still makes a whole new plan (--roll-replan-seen)")
    ap.add_argument("--roll-grow-done", type=int, default=None,
                    help="resuming a --roll-grow run that already passed 9 (with --roll-grow-start 9): the update it did, so the "
                         "shaping stays faded out from there instead of coming back on")
    ap.add_argument("--roll-grow-max", type=int, default=None,
                    help="(11-23) the steps kept at most (default 9 = --plan-roll's 0.9 s); with --roll-grow-start the same "
                         "number, a run resumed from a longer commitment stays at this one. Why: grow30c (0.9 s) crept through "
                         "the bottom U-turn exit at 2.5 m/s (qual26r 7.15): 3.4-4.3 m of road in view there, 0.9 s at 7 m/s is 6.3 m")
    ap.add_argument("--roll-grow-dwell", type=int, default=3)
    ap.add_argument("--roll-grow-keep", type=float, default=0.95)
    ap.add_argument("--roll-grow-fade", type=int, default=50)
    ap.add_argument("--hold-new-block", action="store_true",
                    help="(11-22, the user: the plan as the drive -- \"그냥 싹 다 이동해도 되지 않아?\", \"이 방향으로\") with --hold-p: a "
                         "held plan ends early when what is still ahead of it runs into something out of view when it was drawn "
                         "and in view now -- a wall face, or a box neither in view nor passed then (needs --plan-hit-seen). What it "
                         "was drawn through knowingly it drives on. exam2 records, every plan kept to its end: things out of view at "
                         "the drawing came into view 0.70 s (median) before the plan reached them -- when a plan re-drawn every "
                         "0.1 s first sees them too")
    ap.add_argument("--init-critic", action="store_true", help="with --init: the critic too, when its inputs match (a run continued)")
    ap.add_argument("--tail-consistency", type=float, default=0.0,
                    help="v2: only the plan's first 0.1 s is the RL action (its noise and log-probability); the other 18 outputs are "
                         "taught, with this weight, to say what the NEXT plan says for the same moments (11-09, the user chose (가): "
                         "the previous plan's 0.1-1.0 s pulled toward the new plan's 0-0.9 s, never the other way). The output layer "
                         "alone learns it: nothing that drives is touched. 0 = off (all 20 outputs are actions)")
    ap.add_argument("--tail-target", default="next", choices=("next", "driven"),
                    help="what the plan's 0.2-1.0 s points learn: 'next' = the next plan's same moments (11-09 (가)); 'driven' "
                         "(11-14, the user chose 2) = where the car actually was 0.2-1.0 s after the decision (positions and "
                         "speeds from the rollout; points past a restart or the rollout's end are left out). 11-13: with 'next' the "
                         "1.0 s point was 63 cm beside the driven path while a fresh net on the same inputs got 5 cm")
    ap.add_argument("--tail-trunk", action="store_true",
                    help="the tail's loss also trains the trunk, scan encoder and memory (default: the output layer alone on "
                         "detached features). Logged per update: its trunk gradient / the policy's")
    ap.add_argument("--tail-trunk-ratio", type=float, default=0.0,
                    help="with --tail-trunk: keep the tail's gradient on the shared weights (encoder, trunk, memory) at about this "
                         "fraction of the policy's, by scaling only what flows into them (the output layer always learns the tail "
                         "fully); measured each update, adjusted between updates. 0 = no scaling (11-14 small test at weight 1: "
                         "0.7-3.4x the policy's)")
    ap.add_argument("--memory", type=int, default=0,
                    help="v2: a GRU of this size in the actor (11-09, the user: \"A1\" -- adapt by remembering); 0 = none")
    ap.add_argument("--mem-chunk", type=int, default=32, help="the memory's update replays sequences of this many decisions")
    ap.add_argument("--mem-front", action="store_true",
                    help="with --memory: the memory before the trunk (`Actor2.mem_front`; 11-11, the user: \"앞쪽으로 가자\") -- the"
                         " GRU reads the LiDAR encoding and the state, the trunk reads them plus the memory's state. From scratch,"
                         " or continued from a run that had it")
    ap.add_argument("--plan-lat-margin", type=float, default=1.0,
                    help="the plans' tyre limit as this share of the steering table's highest steady-state lateral acceleration"
                         " (11-10, the user: \"ㅇㅋ\" to 0.95): at 1 the policy drove >= 95 %% of it 29 %% of the time, where the table's"
                         " flat top needs 18 -> 24 deg (lock) for the last 5 %% -- a real car's follower had no steering left to correct"
                         " with and the car wobbled. Every Limits of this run (and its evaluations, read from the checkpoint) use it")
    ap.add_argument("--opp-box-corridor", action="store_true",
                    help="races with an opponent keep their boxes out of the opponents' racing-line corridor (11-16: the "
                         "opponents' planners hit ~0.55 boxes a minute per box on their line; restarts 2.66/min -> 0.06)")
    ap.add_argument("--opp-box-keep", type=int, default=0, help="at most this many boxes in a race with an opponent (0 = no cap)")
    ap.add_argument("--opp-scale", default="",
                    help="LO,HI: the opponents' speed scale range over the world's (11-16: the world's 0.4-1.2 put 64 %% of the "
                         "opponents under 0.7x our pace; at 1.0 they run 0.77x, above 1.1 they crash into walls)")
    ap.add_argument("--box-range", type=float, default=0.0,
                    help="> 0: the boxes ahead -- the critic's box block and --mem-aux's target -- counted ALONG THE TRACK within this many"
                         " metres (`track_boxes`) instead of the straight-line 12 m that also lists boxes behind a wall (11-10). 0 = as before")
    ap.add_argument("--smooth-reg", type=float, default=0.0,
                    help="with --memory: the weight of a cost on the plans' zigzag (11-10, the user approved a small cost on the"
                         " executed first step's steering change between decisions: the car wobbled more and more in the console, the"
                         " plans' first-step steering reversed every ~8th decision, 14 %% at u300, and the tyre table near the limit made"
                         " that 3-4x). On the policy's mean, along each replayed sequence: the change of the first step's steering"
                         " action between consecutive decisions (a reversal of the steering rate, not the rate itself, so a steady"
                         " turn-in costs nothing), in lateral-jerk units v^2 ds/L (ds = the servo's 0.1 s range), over 4 m/s^2, squared."
                         " Not in the reward: there the exploration noise's own reversals were twice the policy's and would pull the"
                         " noise down. 0 = off")
    ap.add_argument("--aux-opp", type=float, default=0.0,
                    help="> 0, with --mem-aux: the memory's side task also says where the nearest other car is along the track"
                         " (-3 .. this many m) and how fast it closes (`track_opp`; 11-10). 0 = boxes only")
    ap.add_argument("--grad-split", action="store_true",
                    help="a measurement, nothing learns from it: in each update's first pass, what the policy loss and the speed "
                         "estimate's loss each send to the memory's weights (progress.jsonl: g_mem_*). 11-12: the GRU has these "
                         "two teachers and nobody had measured which one moves it")
    ap.add_argument("--mem-aux", type=float, default=0.0,
                    help="with --memory: the weight of a side task for the memory alone -- from its state, say where the boxes ahead are"
                         " (the critic's privileged block: the nearest 3 live boxes not behind the car within 12 m, hidden ones too) every"
                         " decision (11-10, the user: \"기억은 필요해 ... 사각지대에 장애물이 있어서 사고나는거\"; --mem-chunk 128 alone left"
                         " the memory unused for 100 updates). The LiDAR features feed it detached; driving never reads it. 0 = off")
    ap.add_argument("--mem-aux-seen", action="store_true",
                    help="(11-19) with --mem-aux and --box-range: the side task lists only the boxes the car has already passed in this "
                         "race (a box slot counts once the car's along-track distance to it went from 0..3 m ahead to 0..3 m behind; "
                         "a restart or a moved or removed box clears it -- with --removal-p the boxes that went are missing from "
                         "the target at once, before the car can see their places empty; a stored scene keeps its own). Why: the policy's memory knows where the car is (decoder: 0.32 m) but "
                         "not that a box passed a lap ago is ahead (AUC 0.57 one second before it shows); a GRU of the same size "
                         "taught exactly this on the policy's own features gets it on unseen layouts (AUC 0.96, `tools/gru_bind_test2.py`)")
    ap.add_argument("--box-memory", type=int, default=0,
                    help="> 0, with --memory --mem-front: a second GRU of this size for the side task (`Actor2.box_memory`): the "
                         "trunk reads it (from a checkpoint without it: its columns start at zero), --mem-aux reads and teaches only it, "
                         "the first GRU stays the policy's own. 0 = one memory")
    ap.add_argument("--mem-aux-in", action="store_true",
                    help="with --box-memory --mem-aux --mem-aux-seen: the trunk also reads the box memory's answer (3 boxes: P(present), "
                         "position x P; detached, Actor2.aux_in). 11-20: the memory knew the passed boxes (98-100 %% in training) but "
                         "driving weighted its 128 values a tenth of the rest and re-hits swung 17 %% <-> 44-63 %% between checkpoints")
    ap.add_argument("--mem-aux-lr", type=float, default=0.0,
                    help="> 0, with --mem-aux: the side task trains the memory (GRU) and its read-out with an Adam of its own at this "
                         "learning rate, a step every minibatch, outside the policy's loss (the policy's accumulated step and its Adam "
                         "state still move the GRU too). 11-19: inside the policy's step (4-8 minibatches a step, one Adam state shared "
                         "with the PPO gradient) the side task taught nothing in 60 updates of qual26s -- its read-out on exam memory "
                         "states AUC 0.50 -- while the same task alone teaches the policy's own GRU in 100 steps at 3e-4 "
                         "(tools/gru_bind_test2.py gru128p: A 0.89, B 0.82). 0 = in the policy's loss, as before")
    ap.add_argument("--mem-value", type=float, default=0.0,
                    help="with --memory: the weight of a value read-out of the memory's state (`Actor2.mem_value`; 11-12, the user:"
                         " \"ㅇㅋ\") -- taught this update's returns, each update's scaled to mean 0 and spread 1, so the logged loss is"
                         " the share of the returns' spread it does not explain. The features feed it detached; driving never reads"
                         " it; the privileged critic still makes the advantages. 0 = off")
    ap.add_argument("--mem-keep-s", type=float, default=0.0,
                    help="with --memory, from scratch: the GRU's update gate starts holding, keep times spread over 0.2 s .. this many"
                         " seconds (`Actor2.keep_init`). 0 = PyTorch's default (every value ~0.2 s)")
    ap.add_argument("--mem-keep-log", action="store_true", help="with --mem-keep-s: as many values per octave of keep time")
    ap.add_argument("--speed-std-floor", type=float, default=0.0,
                    help="v2: the exploration noise's floor on the first step's speed output (11-09: it had shrunk to 0.17)")
    ap.add_argument("--steer-std-floor", type=float, default=0.0,
                    help="v2: the exploration noise's floor on the first step's turn output (11-20, the user: '한번 편향이 잡히면 거기서 "
                         "엎치락뒤치락'; it had shrunk 0.31 (u100) -> 0.06 (qual26v u725) and the driven line moved only +-0.15 m under "
                         "training's noise). 0 = none")
    ap.add_argument("--shaping-fade", default="",
                    help="U0,U1 (11-21, the user: \"랩타임 보상으로 갈아끼우기로 하지않았나\" -> \"ㅇㅇ\"): the distance shaping keeps its "
                         "weight until update U0 and fades linearly to 0 at U1 -- after that the reward is the lap bonus (lap time) and "
                         "the contact costs only")
    ap.add_argument("--session-groups", default="",
                    help="EMPTY,BOX,LONG_S,RM_LO,RM_HI (11-21, the user: \"빈 트랙만 계속 달리는 차들도 있고 에피소드 존나 길게 가져가서 "
                         "장애물 몇분 치우고나서 몇분인 차들도 있고\", \"시간배분도 차마다 다르게\"; the goal: \"미리 알고 미리 라인 다르게 "
                         "가져가서 여러 상황에서도 가장 빠르고 안박게\"): that share of the races drives LONG_S-second episodes on the empty "
                         "track, that share LONG_S-second episodes whose boxes go at a time drawn per race in RM_LO..RM_HI s, the rest "
                         "the world's episodes as before (boxes as drawn, scene replay only there). e.g. 0.333,0.333,300,60,240")
    ap.add_argument("--removal-p", type=float, default=-1.0,
                    help="the share of races whose obstacles are taken away mid-episode (-1 = the world's `removal_p`; 0 = none). "
                         "11-09: plan_rl never ran it, so no plan policy had seen the competition's removal")
    ap.add_argument("--opp-restart-s", type=float, default=-1.0,
                    help="an opponent that has stood still this long restarts half a lap away (-1 = the world's `opp_restart_s`; "
                         "0 = never). 11-11: the opponents stood against boxes 18 % of a box race (`state_rl.OppRestart`)")
    ap.add_argument("--level-replay", type=float, default=0.0,
                    help="share of race resets that replay a race this seat had before, picked by its hard contacts and "
                         "standing time (`HitLevels`); 0 = every race new")
    ap.add_argument("--level-replay-size", type=int, default=24, help="races kept per seat")
    ap.add_argument("--level-replay-from", type=int, default=0,
                    help="switch the replay on at this update: before the car laps, the standing-time score ranks the "
                         "races by how badly the policy drives everywhere, not by the race")
    ap.add_argument("--self-opp", type=float, default=0.0,
                    help="share of races whose other car is driven by a frozen copy of this policy (`SelfOpponents`, v2); "
                         "0 = the world's scripted cars only. 11-12: the scripted kinds are one line follower 7-8 %% off our "
                         "lap, and the car near ours runs 2.8 m/s against our 4.7 (`tools/opp_encounters.py`)")
    ap.add_argument("--self-opp-every", type=int, default=25, help="a copy of the learner joins the pool every this many updates")
    ap.add_argument("--self-opp-from", type=int, default=0,
                    help="the first copy joins at this update (0 = at the first --self-opp-every); a copy of a policy that "
                         "does not lap yet is a car standing on the track")
    ap.add_argument("--self-opp-pool", type=int, default=4, help="copies kept; a full pool gives up a random one of its older copies")
    ap.add_argument("--self-opp-newest", type=float, default=0.5, help="share of the copy-driven cars that get the newest copy")
    ap.add_argument("--self-opp-vcap", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="each copy-driven race draws its copy's top speed from [LO, HI] m/s (a cap on the speed driven); "
                         "off = copies at their own pace, which gives almost no passing either way")
    ap.add_argument("--self-opp-pace", default="",
                    help="LO,HI,P (11-24, the race phase agreed with the user): each copy-driven race draws its copy's pace -- its own "
                         "(uncapped) with probability P, else a factor in [LO, HI] that slows it everywhere alike (it plans from "
                         "its true speed / f and drives the plan's speeds x f: `SelfOpponents` PACE_KEYS' note; lap-time ratios "
                         "measured by tools/self_pace_laps.py). '' = every copy at its own pace")
    ap.add_argument("--self-opp-init", action="store_true",
                    help="(11-24) the policy this run starts from (--init) joins the copy pool before the first update, so copies "
                         "drive from the first rollout on (without it the first copy joins after --self-opp-every updates)")
    ap.add_argument("--scene-copies", action="store_true",
                    help="(11-24) with --scene-replay --self-opp: scenes are also taken from races a copy drives in, and a replayed "
                         "scene puts the copy back as it was -- which copy (by the update it was taken at; one that left the pool "
                         "is kept while a stored scene needs it), its pace, its own inputs and its memory (`SelfOpponents."
                         "snapshot`). Without it scenes come from races without a copy and replay with the scripted driver")
    ap.add_argument("--scene-near-miss", action="store_true",
                    help="(11-24) with --scene-replay: near misses with the other car give scenes too ('near' in --scene-kinds' "
                         "counts): the two bodies within 10 cm without touching, or a hard brake of ours (>= 0.35 m/s in a "
                         "decision, 70 %% of the brakes' limit) with the other car within 3 m ahead and 1 m to the side")
    ap.add_argument("--car-fault", action="store_true",
                    help="(11-24, the race phase) a car contact costs only when this car is responsible by the env's rule "
                         "(`GymEnv.car_contact_charge`: the car behind, or alongside within a car length), as much as a wall "
                         "(0.5 s + 1 s per m/s of impact, x --contact-scale); being hit from behind costs nothing; a car not "
                         "seen within 1 s still costs nothing. Off: every seen car contact costs")
    ap.add_argument("--pred-opp", action="store_true",
                    help="(11-24, the race phase) a head on the policy (`Actor2.pred`, its own scan encoder started as the "
                         "policy's) predicts the nearest other car's positions over the next 1 s (10 points, the car's frame at "
                         "the decision) and whether it is there, from the policy's own inputs only; taught supervised (Huber on "
                         "the positions, BCE on 'there') by an optimizer of its own; the plan reads the answer detached through "
                         "new trunk weights that start at zero (a fork drives exactly as its parent at first)")
    ap.add_argument("--pred-smooth", action="store_true",
                    help="(11-25, the user: the predicted points zig-zagged, '기이하게 예측되면 안되잖어') --pred-opp's head outputs the "
                         "other car's pose now (x, y, heading in our frame) and its speed (>= 0) and curvature (within the car's "
                         "own limit: steering lock and tyres, `plan_steps.Limits` at full grip) over the next second as cubics in "
                         "time; the 10 points are that path integrated (same format, same trunk inputs). Loss: the same Huber on "
                         "the points + a small one on the pose now. From a checkpoint with the old head: its encoder and "
                         "'there' branch kept, the position outputs fresh, the trunk's 20 point columns zero (drives as its parent "
                         "but for what its plan took from the old points)")
    ap.add_argument("--pred-clear", action="store_true",
                    help="(11-25, agreed with the user: the policy detoured around where the other car IS, decision after decision) "
                         "with --pred-opp: the trunk also reads 10 clearances [m] -- at t = 0.1 .. 1.0 s, the smallest free "
                         "distance between our car where its PREVIOUS plan puts it and every predicted car that counts "
                         "(P(there) >= 0.5), the plan-car cost's 3 discs and --plan-car-margin; 3 m with nothing predicted or no "
                         "previous plan, clipped to [-1, 3] m, / 3. Count-agnostic (`plan_car_cost.clearance`: any number of "
                         "predicted things, the minimum). Its 10 trunk columns start at zero (a fork drives as its parent); the "
                         "values are stored per decision, so the update reads exactly what the rollout did")
    ap.add_argument("--pred-clear-oracle", action="store_true",
                    help="(11-25, the ORACLE gate, agreed with the user) with --pred-clear and --self-opp: the 10 clearances are "
                         "measured against the other car's OWN plan of this decision (a frozen copy drives its plan exactly: "
                         "0.07 m off at 0.5 s, 0.27 m at 1 s) instead of the head's prediction -- its points at t_k (a copy at "
                         "pace f: the plan's pose at f t_k), the same 3 discs, 'there' rule (P = 1 / 0) and far value "
                         "(`pred_oracle`). The copies' plans are drawn before our decision (they do not read ours). Rows whose "
                         "other car a scripted driver drives keep the head's clearances. The copies themselves read their own "
                         "head. Stored per decision as --pred-clear's; the exam: F1SIM_EXAM_PRED_CLEAR_ORACLE=1")
    ap.add_argument("--pred-lr", type=float, default=3e-4, help="--pred-opp: the head's own Adam learning rate")
    ap.add_argument("--pred-range", type=float, default=10.0,
                    help="--pred-opp: [m] the other car counts as there (target 'visible', and the positions taught) within "
                         "this distance of our car at the decision and seen by a LiDAR beam within the last 1 s")
    ap.add_argument("--plan-car-cost", type=float, default=0.0,
                    help="SHARE (11-24, the race phase, agreed with the user): a plan whose points run into the other car's REAL "
                         "future -- point k against where that car really was 0.1 k s after the decision (the simulator's truth, "
                         "never the prediction head), both cars as 3 discs along their true length -- costs SHARE of the contact "
                         "it would be (x --contact-scale, as --plan-hit-share prices a plan through a box): the first overlapping "
                         "point, weighted 1.0 at 0.1 s down to --plan-car-w-end at 1.0 s, at the relative speed there. Only a car "
                         "knowable at the decision (within --pred-range, a LiDAR beam on it within 1 s), only up to a restart of "
                         "either car, only when the env's fault rule (--car-fault's: the other car ahead or less than a car length "
                         "behind) puts the contact on us at the point before the overlap. The last decisions of a rollout compare "
                         "only the points inside it (`learn.plan_car_cost`). Why: race32c u1000 drew 15 %% of its plans through "
                         "where a 0.6x car really was (5 %% at 0.8x) and rear-ended it 5-6 times a session. 0 = off")
    ap.add_argument("--plan-car-margin", type=float, default=0.05,
                    help="--plan-car-cost: [m] the disc overlap allowed (an overlap = a disc pair closer than 2 r - this): a tight "
                         "side-by-side pass at 0.35 m between centres is not one")
    ap.add_argument("--plan-car-w-end", type=float, default=0.3,
                    help="--plan-car-cost: the weight of the plan's last point (the first is 1.0, linear between)")
    ap.add_argument("--plan-grad-cost", type=float, default=0.0,
                    help="LAMBDA (11-25, the user: \"그려\"): a DIRECT gradient on the whole plan (`learn.plan_grad_cost`). In the PPO "
                         "update every minibatch decision's plan from the policy's MEAN outputs (all 20, decoded exactly as the env "
                         "decodes them) is priced against the rollout's record -- (a) our 3 discs against the other car's 3 at its "
                         "REAL pose at t + t_k (--plan-car-cost's knowable / at-fault / prefix gates), (b) the footprint against "
                         "the walls (the reward's track EDT made signed, bilinear), (c) against the boxes seen this episode -- a "
                         "soft penetration in metres, weighted like the plan-car cost's points -- and LAMBDA x its mean is added to "
                         "the actor's loss, so the gradient reaches every output and through them the trunk (the critic and the "
                         "prediction head untouched). Why: with --tail-consistency PPO acts on the first 0.1 s only, the plan-car "
                         "cost lands on the 0.2-1 s points, is ~1 %% of the lap reward and fires on 1-2 %% of decisions; the "
                         "oracle gate (orc34a) did not move the 0.6x overlap. With --plan-grad-ratio > 0 LAMBDA is the start and is "
                         "re-set at the first measured minibatch. Needs --plan-car-cost and --tail-consistency. 0 = off")
    ap.add_argument("--plan-grad-ratio", type=float, default=0.5,
                    help="--plan-grad-cost: auto-LAMBDA -- the direct term's gradient norm on the actor this many times the PPO "
                         "term's (per minibatch, measured on --plan-grad-measure minibatches of the first epoch, all processes; "
                         "set at once at the first measurement, then moved toward it every update, x (target / measured)^0.5 "
                         "within x0.5..2). 0 = LAMBDA fixed")
    ap.add_argument("--plan-grad-w", default="1,1,1", help="--plan-grad-cost: the weights of the car, wall and box terms")
    ap.add_argument("--plan-grad-soft", default="0.05,0.02,0.02",
                    help="--plan-grad-cost: [m] the soft widths s of the car, wall and box penetrations (s softplus((m - d) / s), 0 "
                         "past m + 4 s)")
    ap.add_argument("--plan-grad-clear", default="0.02,0.02",
                    help="--plan-grad-cost: [m] the clearance the wall and box terms start at (the car term's limit is the "
                         "plan-car cost's: 2 r - --plan-car-margin)")
    ap.add_argument("--plan-grad-guard", default="car", choices=("car", "all"),
                    help="--plan-grad-cost: where the wall and box terms price the plan -- 'car': only the decisions whose car "
                         "term is on (they guard the dodge: the plan must not leave the other car's future into a wall or a box); "
                         "'all': every decision. Why 'car' (11-25 smoke from race33b u975): priced everywhere the wall term was on "
                         "in 30-33 %% of the decisions (plan tails grazing walls the car never touches), gave 90-99 %% of the "
                         "direct gradient (car 0-0.4 vs wall 1.1-2.6) and pointed against the tail loss (cos -0.31 on one rank) "
                         "-- a wall experiment instead of the car one")
    ap.add_argument("--plan-grad-boxes", type=int, default=4,
                    help="--plan-grad-cost: the nearest seen boxes within 12 m kept per decision")
    ap.add_argument("--plan-grad-measure", type=int, default=2,
                    help="--plan-grad-cost: minibatches of the first epoch whose separate gradients (PPO, direct by term, tail, "
                         "PPO of the decisions with a car within 4 m ahead) are measured each update")
    ap.add_argument("--commit-plan", type=float, default=0.0,
                    help="W [laps] (11-25, the plan as a COMMITMENT, `learn.plan_commit`): the whole plan is the action -- noise on "
                         "the smooth shapes of its turn and speed profiles (orthonormal polynomials per channel, --commit-smooth of "
                         "them explore), log-probability summed over the 20 coefficients -- and every decision pays W x the mean "
                         "over the 9 compared points of huber(gap_k / (--commit-ref x t_k)): the new plan's point k (t_k = 0.1 k s) "
                         "against the previous plan's point k+1 (the same moment), gap = sqrt(dpos^2 + (--commit-v-s x dspeed)^2). "
                         "Not after a restart, a contact, or with the car > --commit-off-m off the promise's 0.1 s point. Turns the "
                         "tail loss off (--tail-consistency 0: the tail is an action). Why: with the tail a forecast every cost on it "
                         "was gamed (qual28d walls, dg35a car) and exploration was 0.1 s deep. 0 = off")
    ap.add_argument("--commit-ref", type=float, default=0.75,
                    help="--commit-plan: [m/s] the reference re-plan rate: a point whose gap is this x its time from now costs W "
                         "(0.75 = a 0.3 m swerve of the promise's 0.5 s point; race33b u975 re-plans at 0.12 m/s median, 0.3 p90)")
    ap.add_argument("--commit-v-s", type=float, default=0.2,
                    help="--commit-plan: [s] a speed gap counts as the position gap it opens in this long")
    ap.add_argument("--commit-smooth", type=int, default=3,
                    help="--commit-plan: the exploring coefficients per channel (polynomial degrees 0 .. K-1: an arc, a lane "
                         "change, an S / brake-or-go, brake-then-go, ..); the higher degrees keep a small noise (full rank)")
    ap.add_argument("--commit-std", default="0.2,0.2,0.1",
                    help="--commit-plan: TURN,SPEED,REST the coefficients' starting std (pre-tanh units; the smooth turn ones, the "
                         "smooth speed ones, the rest) -- also on a fork, whose per-output std means something else")
    ap.add_argument("--commit-floor", default="0.15,0.15,0.05",
                    help="--commit-plan: TURN,SPEED,REST the std floors (the steer / speed floors' intent on the plan's shapes: "
                         "exploration never collapses); --steer-std-floor / --speed-std-floor are not used in this mode")
    ap.add_argument("--commit-v-min", type=float, default=0.3,
                    help="--commit-plan: [m/s] a car slower than this at the decision re-plans freely (no charge): a stopped or "
                         "stuck car backs out / starts off without paying for leaving its standing plan (roll29a-c, from scratch, "
                         "stood still with a plan they could not leave)")
    ap.add_argument("--commit-ramp", default="",
                    help="U0,U1: --commit-plan's W is 0 until update U0 and reaches its value at U1 (as --plan-hit-ramp: a plan price "
                         "from the first update stood qual28d still 29-64 %% of the time at u20-54); '' = W from the start")
    ap.add_argument("--commit-off-m", type=float, default=0.05,
                    help="--commit-plan: [m] the car farther than this from the promise's 0.1 s point (a push; the speed estimate's "
                         "own error is ~4 mm median, 4 cm p99) -> no charge at that decision")
    ap.add_argument("--wrong-way-cost", type=float, default=0.0,
                    help="K [laps per metre] (11-25, the user: '역주행 ... 말도안되는 벌점', '후진은 상관없는데 뒤돌아서 가는경우가 있어서'): "
                         "facing backwards and driving -- the heading more than 90 deg from the walls-only distance field's "
                         "downhill direction (`GoalField.downhill`, the shaping's field; no centreline, no racing line) and the "
                         "body-frame forward speed above 0.2 m/s -- costs K x the metres the distance to go grows (a line crossing "
                         "unwrapped, restarts not counted) and, past 120 deg, K x 0.5 m every decision (`plan_reward.wrong_way_cost`). "
                         "Reversing with the nose along the track is recovery: free. Waived 1 s after a car contact this car is not "
                         "responsible for (pushed). Training only (the checkpoint's args keep it). 0 = off")
    ap.add_argument("--wrong-way-ramp", default="",
                    help="U0,U1: --wrong-way-cost's K is 0 until update U0 and reaches its value at U1 (the state is measured all "
                         "along). cp36b (K 0.2 from the first update) stood 64-81 %% of the time at u10-u21 against cp36a's 46-60 %%: a "
                         "fresh policy turns round often, and standing was the safe answer; early on the distance shaping already "
                         "prices going backwards. '' = K from the start")
    ap.add_argument("--hard-contact-ends", action="store_true",
                    help="(11-26, RQ4 'racing T-maze') a hard contact (impact >= contact_severity.HARD_MPS, the exam tables' "
                         "'세게 닿음'; a car's only when the reward charges it) ends the return: done with terminal value 0 for "
                         "GAE. (11-30) The decision keeps the potential of where the car is (plan_reward.hard_end_shaping): a "
                         "segment's shaping is the progress it really made -- before, the potential was taken as 0 there (the "
                         "crash paid the whole distance left to the line, at every crash). The car drives on from there as the "
                         "start of a new return segment; the env is not restarted and the memory is NOT reset")
    ap.add_argument("--hard-end-phi-zero", action="store_true", help=argparse.SUPPRESS)   # (11-30) the old Phi_T = 0, to reproduce runs before
    ap.add_argument("--car-lagrange", default="",
                    help="(11-27) with --hard-contact-ends: TARGET,LR,LMAX,L0 -- a hard car contact this car is charged for no "
                         "longer ends the return (walls and boxes still do); instead it costs lambda x one hard contact's time "
                         "price ((CONTACT_S + CONTACT_S_PER_MPS x HARD_MPS) / T_REF x contact_scale = 0.164 laps at 0.82), and "
                         "lambda follows the constraint 'hard at-fault car contacts per minute of 1v1 driving <= TARGET': after "
                         "every update lambda += LR x (rate / TARGET - 1), clipped to [0, LMAX], starting at L0. Why: a "
                         "terminated return costs ~2.5 laps against ~0.5 laps for a clean pass of a 0.8x car, so the policy "
                         "stopped trying passes it could make (rc42a: 0.8x passes 1.78 -> 0.22, room beside the car 47 %% of the "
                         "time following); fixed prices were either dirty (race33b, 0.88 hard per 0.8x pass) or timid")
    ap.add_argument("--contact-cond", default="",
                    help="LO,HI (11-26, RQ3/4): every episode draws c ~ LogUniform[LO, HI]; every contact cost (contacts, the "
                         "plan-hit price, the plan-car cost) is multiplied by c and log(c) is the state's last input (actor "
                         "trunk and memory, critic), from scratch. Exam / console: F1SIM_CONTACT_COND=c, default sqrt(LO HI)")
    ap.add_argument("--term-split", default="",
                    help="OUT.txt (11-26, RQ2; measurement only, with --init): one rollout of the normal size after "
                         "--term-split-warm warm-up rollouts, NO update -- the reward split into its lap and contact terms, a "
                         "value function fitted per term, the policy gradient of each over the update's minibatches "
                         "(`term_split.measure`): norms, cosine, agreement, noise scale, the share near box passes")
    ap.add_argument("--term-split-warm", type=int, default=1, help="--term-split: rollouts driven (not measured) first")
    ap.add_argument("--term-split-steps", type=int, default=400, help="--term-split: Adam steps per value function")
    ap.add_argument("--lidar-mount-x", type=float, default=0.0,
                    help="the scanner's place ahead of the simulator's pose (the CoG) in metres; 0 = the config's 0.297, the nose "
                         "tip every policy up to plan25r saw from. The car's own is 0.12555 (`params.LIDAR_MOUNT_X_COG`: rear "
                         "axle + 0.297). Stored in the checkpoint; tools take it from F1SIM_LIDAR_MOUNT_X")
    ap.add_argument("--lidar-tilt", type=float, default=0.0,
                    help="(11-17) the LiDAR's random mount roll/pitch range, +- this many radians per car and reset; 0 = the "
                         "config's +-0.02 (1.15 deg, never measured). The competition bags bound the real downward tilt to "
                         "0.6-0.9 deg (tools/scan_tilt.py: no floor returns before the walls in 8836 stationary beams)")
    ap.add_argument("--align-episodes", action="store_true",
                    help="first (staggered) episode lengths in whole decisions, so every restart lands on a decision's last control step "
                         "(11-14: restarts every ~3 control steps zeroed the opponents' planner clock -> the planners ran ~45 %% more "
                         "often than --opp-every asks, and the restart work came in up to 4 batches a decision)")
    ap.add_argument("--compile-leaves", action="store_true",
                    help="the physics substep's tyre/body dynamics and IMU fused by torch.compile inside the captured graph, as the "
                         "console does (11-14 nsys: the physics graph was ~24k kernels of ~1 us per control step, the GPU busy 49 %%)")
    ap.add_argument("--track-scales", default="",
                    help="size variants added to the world's tracks: per cents, comma-separated, or 'korea25' = "
                         "`state_rl.TRACK_SCALES_25` (0.60-0.92 and 1.08-1.20 of a warp each; 11-12, the user: \"트랙 변형도 스케일 "
                         "자체가 변하는것도\"). '' = the world's `track_scales` (none in plan_world_korea25)")
    ap.add_argument("--noise-corr-known", default="",
                    help="RHO,STD,D0,D1 (11-21, the user's goal: \"미리 알고 미리 라인 다르게 가져가서 ... 가장 빠르고 안박게\"): while a box "
                         "this car has already passed (--mem-aux-seen) lies D0..D1 m ahead along the track, the first step's turn noise "
                         "is held (AR RHO) and the turn's std there is at least STD -- the policy's own distribution in those rows, "
                         "sampled and scored with it. Measured on qual27d/f u300 (exam, no training, RHO 0.95 STD 0.16 4-15 m): passes "
                         "that took a line >= 0.4 m off before a late-visible known box hit it 0 of 62 times at the same speed, the "
                         "others 39 of 155; training's line noise alone moves the line +-0.1 m")
    ap.add_argument("--pace-caps", default="",
                    help="C1,C2,... [m/s] (11-21 redesign, the user \"ㄱㄱ\"): every --pace-hold decisions the policy picks a level -- no "
                         "cap or one of these -- and every plan until the next pick is drawn under it (`Actor2.pace_levels`). "
                         "Output noise is re-planned away within 0.1 s; a held level is not (oracle: 5.5 m/s 10 m before boxes cut "
                         "hard box hits 91 -> 30 for +0.3 s a lap)")
    ap.add_argument("--pace-hold", type=int, default=10, help="decisions a picked pace level holds (10 = 1 s)")
    ap.add_argument("--pace-floor", type=float, default=0.05, help="training picks every pace level at least this often")
    ap.add_argument("--line-shifts", default="",
                    help="S1,S2,... [m] (11-22, the user: \"미리 알고 미리 라인 다르게\"): every --pace-hold decisions the policy picks a "
                         "level -- its own line, or one of these offsets 1 s ahead (+ left) -- held and seen as an input "
                         "(`Actor2.pace_kind` 'line'); training samples each level at least --pace-floor. Output noise is re-planned "
                         "away within 0.1 s (line spread 0.09 m) and held output noise pushed the car into walls; a level the "
                         "policy picks and knows is a different line driven on purpose, scored by PPO over its hold")
    ap.add_argument("--line-follow", type=float, default=1.0,
                    help="--line-shifts: weight of the loss that puts a level's plan end that far across the plan the same state "
                         "and memory draw at level 0 (across that plan's heading at its 1 s end; the level-0 plan is not moved by it)")
    ap.add_argument("--intent", default="",
                    help="K,H,EPS (11-26, RQ6 (c) / RQ3; `plan_intent`): a held intent in the action -- pi_high(z | h), z in 0..K-1, "
                         "drawn at a start, after a restart and every H decisions from (1 - EPS) softmax + EPS / K and held in "
                         "between; z adds its own vector to the plan head's 20 outputs (it starts as a steady steering offset whose arc "
                         "ends linspace(-LAT, LAT, K) m to the side at 1 s, --intent-lat), the critic reads z and the hold left. Its "
                         "log-probability joins the action's at a redraw. Output noise is taken back within ~0.1 s; a held intent "
                         "moves what the plan aims at for H decisions. '' = off (e.g. 4,15,0.1)")
    ap.add_argument("--intent-trunk", action=argparse.BooleanOptionalAction, default=True,
                    help="--intent: the trunk also reads z (one-hot; its first layer's columns for it start at zero, so the plan is "
                         "the vectors' alone until PPO moves them) -- the control law itself z-conditioned (11-26, the "
                         "coordinator: a vector the policy does not know about was 85-93 %% undone by its own closed loop). "
                         "pi_high and the speed estimate stay z-free, the memory reads no z. --no-intent-trunk: the vectors only")
    ap.add_argument("--intent-effect-every", type=int, default=25,
                    help="--intent: every N updates (and the last) rank 0 drives a small env of its own (32 cars, 10 s, ideal "
                         "execution, built once) from one start three times -- the z-free plan, the outer intents 0 and K-1 fixed "
                         "-- and logs how far each outer run's line lies from the z-free path [m] (`plan_intent.realized_effect`; "
                         "11-26, the coordinator). 0 = off")
    ap.add_argument("--intent-ent", type=float, default=0.01,
                    help="--intent: the entropy bonus on pi_high at the redraws (per decision, as the policy loss is)")
    ap.add_argument("--intent-lat", type=float, default=0.3,
                    help="--intent: [m] the outermost intent's start -- its 1 s plan point this far to the side at 5 m/s, a fresh "
                         "net's plan (the others evenly between, -LAT .. +LAT)")
    ap.add_argument("--branches", type=int, default=1, choices=(1, 2),
                    help="2 = two plans and a choice between them (`Actor2.branches`); --format v2 with --tail-consistency")
    ap.add_argument("--branch-floor", type=float, default=0.1,
                    help="training never samples either plan with less than this probability (both keep being tried)")
    ap.add_argument("--branch-keep", type=float, default=0.9,
                    help="per decision, the probability that the random number the choice is sampled with stays the same")
    ap.add_argument("--scene-replay", type=float, default=0.0,
                    help="share of the races that restart from the state before a past hard contact (`scene_replay`); 0 = off")
    ap.add_argument("--scene-lag", type=int, default=20,
                    help="a scene is the state this many decisions before the contact, drawn per scene from 0.5x to 1.5x of it")
    ap.add_argument("--scene-size", type=int, default=1024, help="scenes kept (the oldest make room)")
    ap.add_argument("--live-tap", type=int, default=-1, metavar="ROW",
                    help="write learner ROW's car every decision to <run>/live_tap.json for the live view (11-17, the user: "
                         "\"콘솔에서 막 학습중인거 실시간으로 뭐 차 하나만 볼 수 없나\"); -1 = off")
    ap.add_argument("--live-taps", type=int, default=0,
                    help="(11-22, the user: \"이차밖에 못보나? 다른 차들을 볼 수 없나\") this many more cars besides --live-tap's, spread over "
                         "the session groups, each to <run>/live_tap_<k>.json")
    ap.add_argument("--scene-keep-unsolved", action="store_true",
                    help="a slot is given up by the scene driven clean the most times in a row, not by the oldest: a scene the "
                         "policy keeps failing stays until it is driven clean (11-17: the FIFO store dropped every scene after "
                         "~26 updates, solved or not; 42-46 %% of the replays still ended in a hard contact)")
    ap.add_argument("--scene-kinds", default="wall,box,car",
                    help="which hard contacts give scenes (11-15: 'box' = only box hits -- 44 %% of plan26l u200's hard box hits "
                         "were fast approaches to a box seen < 1 s before, 6 %% of the passes)")
    ap.add_argument("--scene-min-speed", type=float, default=0.0,
                    help="[m/s] a scene is kept only if the car was at least this fast at the scene's moment (the approach)")
    ap.add_argument("--scene-episode-s", type=float, default=5.0, help="[s] an episode that starts from a scene lasts this long")
    ap.add_argument("--scene-replay-auto", default="",
                    help="LO,HI: the share of races in scene episodes follows how often the replayed scenes still end in a hard "
                         "contact (EMA over updates): <= 20 %% -> LO, >= 60 %% -> HI, linear between (11-16, the user: edge-case "
                         "scenes raised hard when a bias has formed and lowered once solved -- kr26c forgot the spots within "
                         "100-200 updates without scenes, kr26e kept losing speed at a fixed 25 %%). --scene-replay must be HI")
    ap.add_argument("--scene-from", type=int, default=0,
                    help="no scene is taken before this update, so none is replayed either (11-16, the user: '이 장면 반복을 어떤 비율로, "
                         "언제 넣을지'): from scratch the first updates' hard contacts are the policy not driving yet, not edge cases")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dist-world", type=int, default=1, help="(11-14) processes training ONE policy together, one per GPU, each "
                    "driving its own cars (--envs per process: give the slower GPU fewer); every optimizer step averages their "
                    "gradients weighted by decisions, the observation statistics and return scale are merged after each rollout. "
                    "Start one process per GPU with the same arguments except --dist-rank / --envs / CUDA_VISIBLE_DEVICES")
    ap.add_argument("--dist-rank", type=int, default=0, help="0 logs and saves; others write only to <run>/rank<N>/")
    ap.add_argument("--dist-init", default="tcp://127.0.0.1:29533")
    ap.add_argument("--dist-backend", default="gloo", choices=("gloo", "nccl"))
    ap.add_argument("--dist-same-seed", action="store_true", help="test only: every process drives the same seed")
    ap.add_argument("--runs", default=os.path.expanduser("~/f1sim_runs"))
    ap.add_argument("--check-args", action="store_true",
                    help="(11-24) the console's training queue: parse, run the checks that need no environment, print the "
                         "parsed arguments as JSON and exit -- nothing is built, no GPU touched")
    args = ap.parse_args(argv)
    # (2026-11-29) the named configuration, (2026-12-01) its venue-relative constants, and what it does not go with
    _why_p1 = apply_recipe(args, ap) or apply_venue(args) or p1_resolve(args)
    if _why_p1:
        raise SystemExit(_why_p1)
    if args.check_args:
        why = _arg_problem(args)
        if why:
            raise SystemExit(why)
        opt = {a.dest: max(a.option_strings, key=len) for a in ap._actions if a.option_strings}
        print(json.dumps({"ok": True, "args": vars(args), "opt": opt}, default=str))
        raise SystemExit(0)
    if args.contact_scale is None:                 # the map's own contact weight (11-15: one world json per map carries it)
        args.contact_scale = float(json.load(open(args.world)).get("contact_scale", 1.0))
    _why_rq = _rq_problem(args)                    # (11-26) --contact-cond / --term-split / the T-maze world
    if _why_rq:
        raise SystemExit(_why_rq)
    if args.term_split:                            # the warm-up rollouts, then the measured one; no update is ever made
        args.updates = args.update_offset + max(0, args.term_split_warm) + 1
    dist = None
    if args.dist_world > 1:
        import datetime
        import torch.distributed as dist
        if (args.dump_rollout or args.track_steps or args.level_replay > 0 or args.branches == 2
                or args.accum > 1):
            # --scene-replay (11-15): each rank keeps its own store from its own races; the statistics are rank 0's ordinary races
            # --self-opp (11-24): every rank holds the same weights after each step, so each takes the same copies into its own
            # pool at the same updates; the races (and which copy drives) are each rank's own
            raise SystemExit("--dist-world: not with --dump-rollout / --track-steps / --level-replay / --branches 2 / "
                             "--accum (use --accum-actor)")
        dist.init_process_group(args.dist_backend, init_method=args.dist_init, rank=args.dist_rank, world_size=args.dist_world,
                                timeout=datetime.timedelta(hours=24))    # gpu_guard3 may pause both while the console runs
        if args.dist_rank > 0 and not args.dist_same_seed:
            args.seed += 7919 * args.dist_rank          # its own cars, boxes, opponents and noise; the weights come from rank 0
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    run = os.path.join(args.runs, args.name)
    if args.dist_rank > 0:
        run = os.path.join(run, f"rank{args.dist_rank}")
    if os.path.exists(os.path.join(run, "progress.jsonl")):
        raise SystemExit(f"{run} already has a run: pick an unused name")
    os.makedirs(run, exist_ok=True)
    if args.plan_lat_margin != 1.0:
        os.environ["F1SIM_PLAN_LAT_MARGIN"] = str(args.plan_lat_margin)   # every Limits built in this process
    if args.lidar_mount_x > 0:
        os.environ["F1SIM_LIDAR_MOUNT_X"] = str(args.lidar_mount_x)
    else:
        os.environ.pop("F1SIM_LIDAR_MOUNT_X", None)                       # the checkpoint says 0: build it that way
    os.environ.pop("F1SIM_WORLD_TRACKS", None)                            # a measurement tool's track choice never trains
    ov = {}
    if args.compile_leaves:
        ov["compile_leaves"] = True
    if args.align_episodes:
        ov["align_episodes"] = True
    if args.lidar_tilt > 0:
        ov["lidar_tilt"] = float(args.lidar_tilt)
    if args.track_scales:
        ov["track_scales"] = (list(SR.TRACK_SCALES_25) if args.track_scales == "korea25"
                              else [int(x_) for x_ in args.track_scales.split(",")])
    if args.opp_box_corridor:
        ov["opp_box_corridor"] = 1
    if args.opp_box_keep > 0:
        ov["opp_box_keep"] = int(args.opp_box_keep)
    if args.opp_scale:
        _slot = json.loads(json.load(open(args.world)).get("opp_slot", "") or "{}")
        _slot["speed_scale"] = [float(x_) for x_ in args.opp_scale.split(",")]
        ov["opp_slot"] = json.dumps(_slot)
    sg = None
    if args.session_groups:
        sg = [float(x_) for x_ in args.session_groups.split(",")]
        if len(sg) != 5 or not (0 <= sg[0] and 0 <= sg[1] and sg[0] + sg[1] <= 1 and sg[3] <= sg[4] < sg[2]):
            raise SystemExit("--session-groups EMPTY,BOX,LONG_S,RM_LO,RM_HI: shares adding to <= 1, RM_LO <= RM_HI < LONG_S")
        short_s = float(json.load(open(args.world)).get("episode_s", 40.0))
        ov["episode_s"] = sg[2]                                     # the env's longest episode; the short races are cut below
    if args.session is not None:
        # (recipe "session", 2026-11-29) an episode is a competition session: this long, boxes in this share of them, the same
        # layout lap after lap, taken away at one time (`PropRemoval`, removal_p 1); the memory clears only at a new episode
        ov["episode_s"] = float(args.session["episode_s"])
        ov["prop_fraction"] = float(args.session["box_share"])
        ov["removal_s"] = [float(args.session["remove_at_s"])] * 2
        print(f"[plan_rl] 판 = 대회 세션 (--recipe): {ov['episode_s']:g} s, 상자 있는 판 {ov['prop_fraction'] * 100:.0f} %, 같은 배치로 "
              f"여러 바퀴, {ov['removal_s'][0]:g} s에 치움, 기억은 판이 바뀔 때만 0", flush=True)
    if args.venue_scale is not None:
        # (2026-12-01, recipe venue / memory) the constants scaled by this venue's lap (`apply_venue`)
        _wj = json.load(open(args.world))
        if args.venue_prop_keep is not None and f"max{args.venue_prop_keep}" != str(_wj.get("prop_count", "")):
            ov["prop_count"] = f"max{args.venue_prop_keep}"
        print(f"[plan_rl] 대회장 기준(--recipe venue): 벽 기준 한 바퀴 {args.venue_lap_m:.2f} m = 기준 바퀴의 {args.venue_scale:.3f}배"
              + (f" -> 세션 {args.session['episode_s']:g} s, 상자 치움 {args.session['remove_at_s']:g} s, 다시 만남 장면 "
                 f"{args.scene_episode_s:g} s(이력 {(args.reenc or {}).get('history_s', '-')} s), 판당 상자 최대 "
                 f"{args.venue_prop_keep if args.venue_prop_keep is not None else '-'}개, critic 상자 이력 시간 척도 "
                 f"{(args.box_hist or {}).get('time_scale_s', '-')} s, GRU 유지 시간 시작 상한 {args.mem_keep_s:g} s"
                 if (args.venue or {}).get("relative") else "")
              + (f"; 기억 BPTT 창 {args.mem_prev}결정" if (args.mem_cfg or {}).get("window") is not None else "")
              + (f"; 자리별 기억 고리 {args.epi_mem['cap']}칸" if args.epi_mem else ""), flush=True)
    if args.vehicle:                               # (11-30, recipe "vehicle") the car's settings for the env's Config
        ov["vehicle_cfg"] = dict(args.vehicle)
        print(f"[plan_rl] 차 설정(--recipe vehicle): {ov['vehicle_cfg']}", flush=True)
    if args.sensors:                               # (2026-11-30, recipe "sensors") the LiDAR / IMU settings for the env's Config
        ov["sensor_cfg"] = {g_: dict(args.sensors.get(g_) or {}) for g_ in ("lidar", "imu")}
        print(f"[plan_rl] 센서(--recipe): LiDAR {ov['sensor_cfg']['lidar']}, IMU {ov['sensor_cfg']['imu']}, 정책 입력 스캔 모형 "
              f"{'있음' if args.sensors.get('scan') else '없음'}", flush=True)
    resp_cfg = None
    if args.exec == "response":                    # (P1) the car's response: its values, kept in every checkpoint
        from ..exec_response import load_config as _resp_load
        resp_cfg = _resp_load(args.exec_config or None)
    env, lim, world = build(args.world, args.envs, args.seed, dev, overrides=ov, fmt=args.format, resp=resp_cfg,
                            resp_nominal=bool(args.exec_nominal))
    grp = None
    if sg is not None:
        # (11-21) races -> 0 long empty, 1 long with boxes taken away, 2 as before; spread over the batch (golden-ratio sequence,
        # so each GPU's slice has all three) and fixed for the run
        G_ = env.B // env.M
        u_ = torch.remainder(torch.arange(G_, device=dev).float() * 0.6180339887 + 0.5 * float(args.dist_rank), 1.0)
        grp = torch.where(u_ < sg[0], 0, torch.where(u_ < sg[0] + sg[1], 1, 2))
        rows_g = grp.repeat_interleave(env.M)
        k_ = max(1, int(getattr(env, "ep_align", 1)))
        short_steps = int(round(short_s * 40.0)) // k_ * k_
        env.ep_limit_base[rows_g == 2] = short_steps
        env.procedural.force_use = torch.where(rows_g == 0, 0, torch.where(rows_g == 1, 1, -1)).to(dev)
        env.reset(seed=args.seed)                                   # the first layouts again, drawn by group
        s_r = torch.nonzero(grp == 2).flatten()                     # the short races' first episodes: staggered within their length
        first = torch.randint(1, short_steps // k_ + 1, (int(s_r.numel()),), device=dev) * k_
        rws = (s_r[:, None] * env.M + torch.arange(env.M, device=dev)[None, :]).reshape(-1)
        env.ep_limit[rws] = first.repeat_interleave(env.M)
        print(f"[plan_rl] session groups: {int((grp == 0).sum())} races {sg[2]:g} s empty, {int((grp == 1).sum())} races {sg[2]:g} s "
              f"with boxes gone at {sg[3]:g}-{sg[4]:g} s, {int((grp == 2).sum())} races {short_s:g} s as before", flush=True)
    if args.opp_every > 0:
        env.opp_every = int(args.opp_every)
    # (11-24) the empty seats' and the copy-driven cars' scripted driver is not asked for a command nobody drives
    # (`F1VecEnv.external_skip_unused`)
    env.external_skip_unused = True
    lid = env.learner_ids; Bl = int(lid.numel())
    pr = PlanReward(env, args.gamma, dev)
    if args.plan_roll:                                             # the shaping reads the point a decision commits
        pr.phi_k = PS.N_STEP - 1
    elif args.roll_grow:
        pr.phi_k = int(args.roll_grow_start)
    pr.plan_hit_share = float(args.plan_hit_share)
    pr.contact_scale = float(args.contact_scale)
    pr.car_fault_only = bool(args.car_fault)                       # --car-fault (11-24): only the contacts this car is responsible for
    if args.wrong_way_cost < 0 or (args.wrong_way_ramp and (not args.wrong_way_cost > 0 or ramp_w(1, args.wrong_way_ramp) is None)):
        raise SystemExit("--wrong-way-cost: K >= 0; --wrong-way-ramp U0,U1 (U0 <= U1) needs it")
    ww_on = args.wrong_way_cost > 0                                # (11-25) facing backwards and driving (`wrong_way_cost`)
    pr.ww_on = ww_on                                               # K per update below (--wrong-way-ramp)
    pr.stall_s, pr.stall_vmin, pr.stall_window_s = float(args.stall_s), float(args.stall_vmin), float(args.stall_window)
    pr.plan_hit_n = None if args.plan_hit_s >= PS.N_STEP * PS.DT else int(round(args.plan_hit_s / PS.DT * PS.SUB))
    if args.plan_hit_wall_s is not None and args.plan_hit_wall_s < min(args.plan_hit_s, PS.N_STEP * PS.DT):
        pr.plan_hit_wall_n = int(round(args.plan_hit_wall_s / PS.DT * PS.SUB))
    # (2026-12-01, recipe p3_a "contact") a box contact costs a lap of this venue (once per box and pass; a hard one a lap more
    # and its impact term), a stop after a contact a lap (`BoxLapPrice`, `StopLap`); walls and cars as before
    cp_on = (args.contact_price or {}).get("box") == "venue_lap"
    blp = stl = None
    if cp_on:
        if env.procedural is None or env.procedural.C == 0:
            raise SystemExit("--recipe contact.box venue_lap: a world with boxes")
        pr.box_mode = "lap"
        blp = BoxLapPrice(Bl, env.procedural.C, dev, near_m=float(args.box_hist.get("near_m", 2.0)))
        if args.contact_price.get("stop_lap"):
            _stc = args.reenc["stuck"]
            stl = StopLap(Bl, dev, v_max=float(_stc["v_max"]), still_s=float(_stc["still_s"]),
                          contact_within_s=float(_stc["contact_within_s"]), dt=PS.DT)
        print("[plan_rl] 접촉 값(--recipe contact): 상자에 닿으면 이 코스 한 바퀴(L/기준, 상자마다 지나갈 때 한 번"
              + (", 세게 닿으면 한 바퀴 더 + 지금 충격 항" if args.contact_price.get("box_hard_lap") else "")
              + "), 벽은 지금 충격 항"
              + (f", 닿은 뒤 {float(_stc['contact_within_s']):g} s 안에 {float(_stc['v_max']):g} m/s 아래로 "
                 f"{float(_stc['still_s']):g} s 서면 한 바퀴(멈출 때마다 한 번)" if stl is not None else "")
              + ("; 세게 닿아도 return 계속" if args.contact_price.get("return_cut") is False else ""), flush=True)
    v3 = args.format == "v3"
    v2 = args.format == "v2" or v3                     # v3 is v2 with the delay-aware plan and the servo angle
    obs = (PlanObs3 if v3 else PlanObs2 if v2 else PlanObs)(env, lim, pr.goal)
    obs.lap_ref = critic_lap_ref(getattr(env, "_track_names", ()), args.lap_reward)
    if obs.lap_ref is not None:                        # (12-01) several venues, laps paid per reference length
        _Lr = pr.goal.lap.float() / obs.lap_ref
        print(f"[plan_rl] critic의 남은 거리(대회장 여러 곳, --recipe reward.lap distance): 기준 바퀴({obs.lap_ref:g} m) 단위로 읽고, "
              f"이 지도 한 바퀴의 값(L/기준 = {float(_Lr.min()):.2f}~{float(_Lr.max()):.2f})을 한 칸 더 읽음", flush=True)
    scan_in = range_scan_in(args)                      # (2026-11-29, `scan3d`) None = the 2D scan, as every run before
    if scan_in is not None:
        rgrid = S3.RangeGrid.from_dict(scan_in["grid"])
        obs.use_scan_input(S3.RangeImageInput(env, rgrid, scan_in["source"]))
        print(f"[plan_rl] 스캔 입력: 3D LiDAR 거리 영상 {rgrid.rows} x {rgrid.cols} 칸 x 2 (거리, 표본 있음) x {scan_in['frames']}장, 고도 "
              f"{rgrid.el_lo:g}~{rgrid.el_hi:g}°, 방위 {rgrid.az_lo:g}~{rgrid.az_hi:g}°, 거리 / {rgrid.r_max:g} m, 출처 "
              + ("대역(STAND-IN: 2D 스캔 + 차 높이로 만든 가짜 영상, 연기 시험 전용 -- 이 정책은 실제 3D 센서에 의미 없음)"
                 if scan_in["source"] == "standin" else "3D 센서 모형"), flush=True)
    if args.sensors and v2 and scan_in is None:        # (2026-11-30, recipe "sensors") the policy input's real-scan properties
        from .plan_policy import attach_scan_model
        if attach_scan_model(obs, args.sensors, seed=args.seed):
            print(f"[plan_rl] 정책 입력 스캔(--recipe sensors.scan): 가린 구간 {len(obs.scan_model.sectors)}개(경계 ±"
                  f"{obs.scan_model.jit} 빔, 빼기 {obs.scan_model.p_drop:g}, 더하기 {obs.scan_model.p_add:g}), 거리·입사각 잡음, 채우기 "
                  f"'{obs.scan_model.fill}'", flush=True)
    pp_on = args.prev_plan_in == "on"                  # (P3) the previous plan as output, a state input
    cmd_start = args.plan_start == "command"           # (P1) a plan starts from the commands in effect
    if v2:
        obs.pp_on = pp_on
        obs.cmd_from_sim = cmd_start
        if cmd_start:                                  # the first plans too: the spawn speed the cars were given
            obs.cmd_v = env.sim.cmd[lid, 1].clone().to(obs.cmd_v.dtype)
    cc_on = bool(args.contact_cond)                    # (11-26) --contact-cond: c per episode, log(c) the state's last input
    if cc_on:
        cc_lo, cc_hi = (math.log(float(x_)) for x_ in args.contact_cond.split(","))
        cc_gen = torch.Generator(device=dev); cc_gen.manual_seed(args.seed + 4241)
        cc_draw = lambda n_: torch.exp(cc_lo + (cc_hi - cc_lo) * torch.rand(n_, device=dev, generator=cc_gen))
        pr.cond = cc_draw(Bl)
        obs.cond = pr.cond.log()
        print(f"[plan_rl] 접촉 비용 조건(--contact-cond): 판마다 c ~ LogUniform[{args.contact_cond}], 모든 접촉 비용 x c, log(c)를 "
              f"상태 마지막 입력으로 " + ("(처음부터)" if not args.init else "(--init: 부모에 없으면 그 입력 가중치 0에서 시작)"), flush=True)
    hce_on = bool(args.hard_contact_ends)              # (11-26) --hard-contact-ends: a hard contact ends the return
    if hce_on:
        print("[plan_rl] 세게 닿으면 return 끝(--hard-contact-ends): GAE는 끝값 0, 진행 보상은 그 자리의 퍼텐셜(실제로 간 만큼)"
              + (" -- 옛 방식(--hard-end-phi-zero): 그 자리 퍼텐셜 0 = 결승선까지 남은 거리 지급" if args.hard_end_phi_zero else "")
              + ", 차는 그 자리에서 계속, 기억 유지, env 다시 시작 안 함", flush=True)
    lg_on = bool(args.car_lagrange)                    # (11-27) --car-lagrange: at-fault hard car contacts priced, not ended
    if lg_on:
        if not hce_on:
            raise SystemExit("--car-lagrange goes with --hard-contact-ends (walls and boxes still end the return)")
        lg_target, lg_lr, lg_max, lg_lam = (float(x) for x in args.car_lagrange.split(","))
        lg_base = pr.contact_scale * (CONTACT_S + CONTACT_S_PER_MPS * 1.0) / T_REF     # one hard contact's time price [laps]
        LG = {"ev": 0.0, "dec": 0.0}
        print(f"[plan_rl] 차 접촉 값 조절(--car-lagrange): 우리 책임 세게 닿음은 return을 끊지 않고 lambda x {lg_base:.3f}바퀴; 1v1 1분당 "
              f"{lg_target:g}번 넘으면 lambda 올림(update마다 x{lg_lr:g}, 0..{lg_max:g}), 시작 {lg_lam:g}", flush=True)
    term_on = bool(args.term_split)                    # (11-26) --term-split: RQ2's measurement, no update
    if term_on and env.procedural is None:
        raise SystemExit("--term-split: the box passes need a world with boxes")
    two = args.branches == 2
    if two:
        if not v2 or v3 or args.tail_consistency <= 0 or args.hold_p > 0 or args.self_opp > 0 or args.init:
            raise SystemExit("--branches 2 needs --format v2 with --tail-consistency, from scratch, without --hold-p / --self-opp")
        if not 0.0 <= args.branch_floor < 0.5:
            raise SystemExit("--branch-floor: in [0, 0.5)")
        obs.prev_branch = torch.zeros(Bl, device=dev)          # the state's last input: the plan chosen last (+1 / -1 / 0)
    intent_on = bool(args.intent)                              # (11-26) --intent: a held intent (`plan_intent`)
    if intent_on:
        if _intent_problem(args):
            raise SystemExit(_intent_problem(args))
        iK, iH, iEPS = IN.parse(args.intent)
        obs.intent_on(iK, iH)                                  # the critic's last inputs (before its size is read below)
    act3, turn3 = plan3_models(env, lim, dev) if v3 else (None, None)
    drv = Driver(env, lim, pr, obs)
    if args.self_opp > 0:
        if not v2 or v3 or env.M < 2:
            raise SystemExit("--self-opp needs --format v2 and a world with another car")
        pace_ = None
        if args.self_opp_pace:
            pace_ = tuple(float(x_) for x_ in args.self_opp_pace.split(","))
            if len(pace_) != 3 or not (0.0 < pace_[0] <= pace_[1] <= 1.0 and 0.0 <= pace_[2] <= 1.0):
                raise SystemExit("--self-opp-pace LO,HI,P: 0 < LO <= HI <= 1, 0 <= P <= 1")
        drv.opp = SelfOpponents(env, lim, args.self_opp, seed=args.seed, max_pool=args.self_opp_pool, p_newest=args.self_opp_newest,
                                vcap=args.self_opp_vcap, pace=pace_)
        opp_index = torch.full((env.B,), -1, dtype=torch.long, device=dev)      # env row -> its place in drv.opp's rows
        opp_index[drv.opp.rows] = torch.arange(drv.opp.rows.numel(), device=dev)
    if args.self_opp_pace and drv.opp is None:
        raise SystemExit("--self-opp-pace needs --self-opp")
    if args.self_opp_init and not (drv.opp is not None and args.init):
        raise SystemExit("--self-opp-init needs --self-opp and --init")
    scene_copies = bool(args.scene_copies)
    if scene_copies and not (args.scene_replay > 0 and drv.opp is not None):
        raise SystemExit("--scene-copies needs --scene-replay and --self-opp")
    near_on = bool(args.scene_near_miss)
    if near_on and not (args.scene_replay > 0 and env.M > 1):
        raise SystemExit("--scene-near-miss needs --scene-replay and a world with another car")
    drv.near_on = near_on
    NK = 4 if near_on else 3                                       # scene kinds: wall, box, car (, near miss)
    reenc = args.reenc                                             # (recipe) re-encounter scenes (lap back, memory from 0)
    stuck_kind = None
    if reenc is not None and reenc.get("stuck"):
        stuck_kind = NK                                            # (recipe) wedged-state scenes: one more kind
        NK += 1
    pred_on = bool(args.pred_opp)
    if pred_on and not (args.memory and args.mem_front and v2 and not v3 and env.M > 1):
        raise SystemExit("--pred-opp needs --memory --mem-front (v2) and a world with another car")
    pred_smooth = bool(args.pred_smooth)
    if pred_smooth and not pred_on:
        raise SystemExit("--pred-smooth needs --pred-opp")
    pred_kin = None
    if pred_smooth:
        # the other car's curvature limit: the nominal car's steering lock and tyres at full grip, no plan margin
        _lk = PS.Limits.from_nominal(env.tracker.nominal, env.tracker.map.lut, M.GRIP_LEVELS.index(1.0), dev, margin=1.0)
        pred_kin = (_lk.v_grid, _lk.k_tyre)
    pc_on = bool(args.pred_clear)                                  # (11-25) --pred-clear
    if pc_on and not pred_on:
        raise SystemExit("--pred-clear needs --pred-opp")
    pc_orc = bool(args.pred_clear_oracle)                          # (11-25) --pred-clear-oracle: the ORACLE gate
    if pc_orc and not (pc_on and drv.opp is not None):
        raise SystemExit("--pred-clear-oracle needs --pred-clear and --self-opp")
    orc_n = torch.zeros(3, device=dev)                             # decisions: the copy's plan read, no other car, the head's
    car_on = args.plan_car_cost > 0                                # (11-24) --plan-car-cost
    if car_on and (not v2 or v3 or env.M < 2 or args.hold_p > 0 or args.plan_roll or args.roll_grow or two):
        raise SystemExit("--plan-car-cost needs --format v2, a world with another car, without --hold-p / --plan-roll / "
                         "--roll-grow / --branches 2")
    car_dims = (float(env.cfg.vehicle.length), float(env.cfg.vehicle.width))
    car_w = PCC.weights(PS.N_STEP, args.plan_car_w_end)
    car_kofs = None                                                # the plan points' decisions after t, from the plan's stamps
    if car_on:
        print(f"[plan_rl] 앞차 plan 겹침 비용: 접촉의 {args.plan_car_cost:g}배 (접촉 무게 {args.contact_scale:g}), 차 {car_dims[0]:.2f} x "
              f"{car_dims[1]:.2f} m를 원 3개(반지름 {PCC.disc_radius(*car_dims):.3f} m)로, 겹침 여유 {args.plan_car_margin:g} m, 점 무게 1.0 -> "
              f"{args.plan_car_w_end:g}", flush=True)
    pg_on = args.plan_grad_cost > 0                                # (11-25) --plan-grad-cost: a direct gradient on the whole plan
    pg_lam = float(args.plan_grad_cost)                            # LAMBDA now (auto: re-set at the first measurement)
    pg_cal = pg_on and args.plan_grad_ratio > 0                    # the first measurement sets LAMBDA at once
    pg_ema = None                                                  # auto-LAMBDA: the smoothed measured sums (PPO, direct)
    pg_box = False
    if pg_on:
        if not (car_on and args.tail_consistency > 0 and v2 and not v3 and not two and args.hold_p <= 0
                and not args.plan_roll and not args.roll_grow):
            raise SystemExit("--plan-grad-cost needs --plan-car-cost and --tail-consistency (v2, one plan, no holding / rolling)")
        pg_w = [float(x_) for x_ in args.plan_grad_w.split(",")]
        pg_s = [float(x_) for x_ in args.plan_grad_soft.split(",")]
        pg_m = [float(x_) for x_ in args.plan_grad_clear.split(",")]
        pg_field = PG.WallField(env.sim.track)
        pg_P8 = PG.outline8(car_dims[0], car_dims[1], dev)
        pg_wk = torch.tensor(car_w, dtype=torch.float32, device=dev)
        pg_box = env.procedural is not None and pg_w[2] > 0
        if pg_box:
            # the boxes this car has seen this episode (in view now or before, passed), as --plan-hit-seen keeps them -- own
            # variables, the reward's are not touched
            C_pg = env.procedural.C
            pg_seen = torch.zeros(Bl, C_pg, dtype=torch.bool, device=dev)
            pg_ds = torch.full((Bl, C_pg), float("nan"), device=dev)
            pg_pos = torch.zeros(Bl, C_pg, 2, device=dev)
            pg_mx = float(args.lidar_mount_x) if args.lidar_mount_x else 0.297
            pg_rmax = float(env.cfg.lidar.range_max)
        print(f"[plan_rl] plan 직접 gradient(--plan-grad-cost): 평균 출력 20개로 그린 plan을 롤아웃 기록에 대 봄 -- 상대 차 실제 자리(원 3개, "
              f"앞차 plan 겹침 비용과 같은 알 수 있음·내 책임·끊김 규칙), 벽(트랙 EDT를 부호 있게, 격자 {pg_field.n_grids}개), 본 상자"
              f"(가까운 {args.plan_grad_boxes}개, 12 m 안){'' if pg_box else ' 없음'}; 무게 차 {pg_w[0]:g} 벽 {pg_w[1]:g} 상자 {pg_w[2]:g}, "
              f"부드러운 폭 {pg_s[0]:g}/{pg_s[1]:g}/{pg_s[2]:g} m, 벽·상자 여유 {pg_m[0]:g}/{pg_m[1]:g} m, 벽·상자는 "
              f"{'차 항이 켜진 결정에서만' if args.plan_grad_guard == 'car' else '모든 결정에서'}; 람다 {pg_lam:g}"
              + (f" -> 첫 측정에서 PPO gradient의 {args.plan_grad_ratio:g}배로 맞추고 update마다 따라감" if pg_cal else " 고정"),
              flush=True)
    if pc_on:
        print(f"[plan_rl] plan-예측 간격 입력: 결정마다 직전 plan이 0.1-1.0 s에 우리 차를 둘 자리와 예측한 상대 차(P(있음) >= 0.5) 사이 "
              f"가장 좁은 간격 10개 (원 3개, 겹침 여유 {args.plan_car_margin:g} m, 없으면 3 m, -1-3 m로 자르고 /3), trunk 끝 10칸 0에서 시작",
              flush=True)
    if pc_orc:
        print("[plan_rl] 오라클 관문(--pred-clear-oracle): 간격 입력의 상대 차 자리를 예측 head 대신 상대 복사본이 이번 결정에 그린 "
              "자기 plan에서 읽음 (페이스 f인 복사본은 t초 뒤 = plan의 f·t초 자리, 원 3개·'있음' 규칙·없으면 3 m는 같음); "
              "복사본 plan을 우리 결정보다 먼저 그림. 대본 운전자가 모는 상대는 head 그대로", flush=True)
    hold = args.hold_p > 0
    if hold and not v2:
        raise SystemExit("--hold-p needs --format v2 or v3")
    h_lo, h_hi = (int(x_) for x_ in args.hold_len.split(","))
    hold_left = torch.zeros(Bl, dtype=torch.long, device=dev)      # decisions a held plan still drives after this one
    hold_k = torch.zeros(Bl, dtype=torch.long, device=dev)         # whole steps of the held plan already driven
    p_held = None
    if args.hold_new_block and not (hold and args.plan_hit_seen):
        raise SystemExit("--hold-new-block needs --hold-p and --plan-hit-seen (the boxes in view / passed)")
    st_plan = env.sim.state[lid].clone()                            # --hold-new-block: the pose each held plan was drawn at
    known_plan = None                                              # and the boxes in view or passed then
    others = env.sim.other_idx[lid] if env.M > 1 else None

    def near_threat() -> torch.Tensor:
        """(Bl,) another car of the race or a live box within `--hold-clear` metres of the car"""
        st_ = env.sim.state[lid, :2]
        near = torch.zeros(Bl, dtype=torch.bool, device=dev)
        if others is not None:
            d = (env.sim.state[others, :2] - st_[:, None, :]).norm(dim=-1)
            if getattr(env.sim, "absent_any", False):
                d = torch.where(env.sim.absent[others], torch.full_like(d, float("inf")), d)
            near |= d.min(1).values < args.hold_clear
        if env.procedural is not None:
            near |= env.procedural.clearance(st_, env.sim.eid[lid]) < args.hold_clear
        return near
    # the critic is told how many decisions the plan in hand still drives (the policy is not: it cannot know which plan
    # will be held, so every plan's later steps have to be ones the car can drive)
    priv_h = (lambda: torch.cat([obs.priv(), hold_left[:, None].float() / max(1, h_hi - 1)], 1)) if hold else obs.priv
    if args.box_range > 0:
        # the critic's box block, along the track: find its columns (they must equal the straight-line block now), then refill them
        _pv0, _pb0 = obs.priv(), env._prop_block(env.sim.state)[lid].float()
        _w = _pb0.shape[1]
        _hit = [j for j in range(_pv0.shape[1] - _w + 1) if torch.allclose(_pv0[:, j:j + _w].float(), _pb0, atol=1e-5)]
        if len(_hit) != 1 or float(_pb0.abs().sum()) == 0.0:
            raise SystemExit(f"--box-range: the critic's box block not found unambiguously ({_hit})")
        _P0, _priv_base = _hit[0], priv_h
        def priv_h():
            pv = _priv_base()
            pv[:, _P0:_P0 + _w] = track_boxes(env, pr.goal, lid, PRIV_V2_PROP_SLOTS, args.box_range)
            return pv
        print(f"[plan_rl] the boxes ahead along the track within {args.box_range:g} m (critic columns {_P0}-{_P0 + _w - 1}, "
              f"--mem-aux target)", flush=True)
    bh = None                                                      # (recipe "box_history") each box's last encounter, per car
    if args.box_hist is not None:
        if env.procedural is None or env.procedural.C == 0:
            raise SystemExit("--recipe box_history: a world with boxes")
        from .box_history import BoxHistory
        bh = BoxHistory(Bl, env.procedural.C, dev, near_m=float(args.box_hist.get("near_m", 2.0)),
                        approach_m=float(args.box_hist.get("approach_m", 8.0)),
                        time_scale_s=float(args.box_hist.get("time_scale_s", 10.0)), dt=PS.DT)
        if args.box_hist.get("critic_input"):
            if not args.box_range > 0:
                raise SystemExit("--recipe box_history critic_input: with --box-range (the critic's boxes along the track)")
            _priv_bh = priv_h

            def priv_h():
                # the critic only: for its K boxes ahead (the order of its box columns), how the car's last encounter with
                # each went and how long ago -- never an actor input
                _ds, _lv, _ = box_along(env, pr.goal, lid)
                return torch.cat([_priv_bh(), bh.critic_cols(_ds, _lv, args.box_range, PRIV_V2_PROP_SLOTS)], 1)
            print(f"[plan_rl] critic 전용 입력(--recipe): 앞 상자 {PRIV_V2_PROP_SLOTS}개의 지난 만남 결과(안 닿음/스침/세게)와 지난 뒤 시간",
                  flush=True)
    cp_r = 0.5 * car_dims[1]                                       # (recipe net.critic_plus) the car's half width [m]
    if args.critic_plus:
        # (2026-11-29, architecture review) the critic only: true clearances of the plan in force and of the car, and per box
        # ahead (the order of its box columns) its last encounter's smallest clearance and the encounters this episode
        _priv_cp = priv_h

        def priv_h():
            _ds, _lv, _ = box_along(env, pr.goal, lid)
            return torch.cat([_priv_cp(), critic_plus_cols(env, lid, obs.plan_xy, cp_r),
                              bh.critic_cols_plus(_ds, _lv, args.box_range, PRIV_V2_PROP_SLOTS)], 1)
        print(f"[plan_rl] critic 전용 입력 추가(--recipe net): 지금 따르는 계획(직전 결정의 것) 10점과 차의 벽·상자까지 참 여유 "
              f"{CP_DIM}칸(차 반폭 {cp_r:.3f} m 뺌, {CP_LO:g}..{CP_HI:g} m로 자름), 앞 상자 {PRIV_V2_PROP_SLOTS}개의 지난 만남 최소 여유·만난 "
              f"횟수 {2 * PRIV_V2_PROP_SLOTS}칸", flush=True)
    if args.lap_reward is not None:                                # (recipe) the lap bonus per reference length
        drv.lap_ref = float(args.lap_reward["ref_m"])
        _Ls = pr.goal.lap.float()
        print(f"[plan_rl] 바퀴 보상 거리 비례(--recipe): {drv.lap_ref:g} m당 +1 -> 지도별 한 바퀴 "
              + ", ".join(f"{float(x_):.1f} m = {float(x_) / drv.lap_ref:.3f}" for x_ in _Ls[:6])
              + (" ..." if _Ls.numel() > 6 else "") + "; 접촉 비용·끊기는 같은 기준 바퀴 단위", flush=True)
        _lv, _ln = str(args.lap_reward.get("lap_value", "count")), str(args.lap_reward.get("line", "fixed"))
        if _lv != "count" or _ln != "fixed":
            # (11-30) the lap's worth by its time, clean laps only, and / or each car's own line
            pr.set_lap_reward(_lv, own_line=(_ln == "car"), t_ref_s=float(args.lap_reward.get("t_ref_s", T_REF)),
                              ref_m=drv.lap_ref, p=float(args.lap_reward.get("p", 4.0)), cap=float(args.lap_reward.get("cap", 2.0)))
            if _ln == "car":
                obs.line_d0 = pr.line_d0                         # the critic's 'distance left to the line': this car's line
            print(f"[plan_rl] 바퀴 보상(--recipe): {_lv}"
                  + (f" = (기준 랩 / 랩타임)^{pr.lap_p:g}, 상한 {pr.lap_cap:g}, 상자에 닿은 바퀴 0; 기준 랩 "
                     + ", ".join(f"{float(t_):.2f} s" for t_ in pr.lap_tref[:6]) + (" ..." if pr.lap_tref.numel() > 6 else "")
                     if _lv == "laptime" else "")
                  + ("; 바퀴는 차마다 판을 시작한 자리(그 차의 선)에서 셈" if _ln == "car" else "; 바퀴는 지도의 결승선에서 셈"), flush=True)
            if _lv == "laptime":
                # the critic only: this lap's time so far (in reference laps) and whether it touched a box -- the lap's worth
                # depends on both; never an actor input
                _priv_lt = priv_h

                def priv_h():
                    tr_ = pr.lap_tref[env.sim.tid[lid]]
                    return torch.cat([_priv_lt(), (pr.lap_t / tr_)[:, None], pr.lap_dirty.float()[:, None]], 1)
                print("[plan_rl] critic 전용 입력 추가: 이번 바퀴 경과 시간(기준 랩 단위), 이번 바퀴 상자 접촉 여부", flush=True)
    clg = None                                                     # (recipe) wall / box contact rates as constraints
    if args.contact_lg is not None:
        if not hce_on:
            raise SystemExit("--recipe contact_lagrange: with --hard-contact-ends (the contacts it prices instead of ending)")
        from .box_history import ContactLagrange
        clg = ContactLagrange(args.contact_lg, pr.contact_scale * (CONTACT_S + CONTACT_S_PER_MPS * 1.0) / T_REF,
                              float(args.lap_reward["ref_m"]), dev)
        print(f"[plan_rl] 벽·상자 접촉 승수(--recipe): 세게 닿음을 끊지 않고 승수 x {clg.base:.3f}기준 바퀴로; 목표 벽·상자 "
              + (f"처음 {clg.calib_k} update의 측정값 x {clg.calib_f:g}(그동안 승수 고정)" if clg.calib_k > 0 else
                 f"{clg.t_w:g}/기준 바퀴, 상자 {clg.t_b:g}/통과") + f", 시작 승수 {clg.lam}, 갱신 속도 {clg.lr}, 상한 {clg.mx}", flush=True)
    mon = None                                                     # (recipe "monitor") the slowing-down watch
    if args.monitor is not None:
        from .box_history import SlowWatch
        mon = SlowWatch(Bl, int(pr.goal.lap.numel()), dev, after_hit_s=float(args.monitor.get("after_hit_s", 9.0)),
                        approach_m=float(args.box_hist.get("approach_m", 8.0)), dt=PS.DT, lap_m=pr.goal.lap.float(),
                        empty_m=float(args.monitor.get("empty_m", 10.0)))
    priv_dim = int(priv_h().shape[1])
    # the competition's sessions: the obstacles stay where they are for a while, then go (`state_rl.PropRemoval`, per race,
    # at a time drawn in removal_s after the episode's start)
    rm_p = float(getattr(world, "removal_p", 0.0)) if args.removal_p < 0 else float(args.removal_p)
    rm_s = tuple(getattr(world, "removal_s", (10.0, 30.0)))
    remover = SR.PropRemoval(env, rm_p, float(rm_s[0]), float(rm_s[1]), seed=args.seed) if rm_p > 0 else None
    if grp is not None:                                             # --session-groups: the long box races' own times
        remover = SR.PropRemoval(env, torch.where(grp == 1, 1.0, torch.where(grp == 2, rm_p, 0.0)),
                                 torch.where(grp == 1, sg[3], float(rm_s[0])), torch.where(grp == 1, sg[4], float(rm_s[1])),
                                 seed=args.seed)
    if args.opp_restart_s >= 0:
        world.opp_restart_s = float(args.opp_restart_s)
    restarter = SR.opp_restart(env, world, PS.DT)
    levels = (HitLevels(env, lid, p_replay=args.level_replay, size=args.level_replay_size, seed=args.seed)
              if args.level_replay > 0 else None)
    scene = None
    if args.scene_replay > 0:
        if not v2 or v3 or levels is not None:
            raise SystemExit("--scene-replay needs --format v2, without --level-replay")
        if not torch.equal(lid, torch.arange(Bl, device=dev) * env.M):
            raise SystemExit("--scene-replay: the learner is expected in the first seat of every race")
        if args.scene_replay_auto:
            _lo, _hi = (float(x) for x in args.scene_replay_auto.split(","))
            if abs(_hi - args.scene_replay) > 1e-9 or not 0.0 <= _lo <= _hi:
                raise SystemExit("--scene-replay-auto LO,HI needs --scene-replay HI and 0 <= LO <= HI")
        scene = SceneReplay(env, args.scene_replay, args.scene_size, int(round(args.scene_episode_s / PS.DT)) * PS.SUB,
                            seed=args.seed)
        env.scene_replay = scene
        drv.scene = scene
        scene.keep_unsolved = bool(args.scene_keep_unsolved)
        if scene_copies:                                            # a stored scene keeps its copy alive (`SelfOpponents.prune`)
            drv.opp.keep_tags = lambda: (set(scene.data["so_tag"][:scene.n].tolist()) if scene.data is not None else set())
        if grp is not None:                                         # --session-groups: scenes start only short races (the same
            s_r = torch.nonzero(grp == 2).flatten()                 # share of them as before); a long session runs unbroken
            every_ = max(int(round(1.0 / args.scene_replay)), 1)
            scene.races.zero_(); scene.races[s_r[::every_]] = True
    lag_lo, lag_hi = max(args.scene_lag // 2, 1), args.scene_lag + args.scene_lag // 2
    scene_rehit = None                                    # --scene-replay-auto: EMA of the scene episodes' hard-contact share
    _KIND = {"wall": 0, "box": 1, "car": 2}
    scene_kinds = torch.tensor([_KIND[k.strip()] for k in args.scene_kinds.split(",") if k.strip()], dtype=torch.long, device=dev)
    hist = collections.deque(maxlen=lag_hi + 1)                    # the last decisions' states, the newest last
    since = torch.zeros(Bl, dtype=torch.long, device=dev)          # decisions driven since the row's last restart
    if reenc is not None:
        # (recipe "reencounter") a scene begins about a lap before the contact -- from where the car last had the contact's
        # place `lap_back_m` ahead of it -- with the memory at zero, and runs `episode_s` (to the next approach): states every
        # `stride` decisions over `history_s`, each with the row's metres along the track and its episode number
        if scene is None:
            raise SystemExit("--recipe reencounter: needs the scene store (its share)")
        re_every = max(int(reenc.get("stride", 10)), 1)
        lap_hist = collections.deque(maxlen=int(math.ceil(float(reenc["history_s"]) / PS.DT / re_every)) + 1)
        cum_prog = torch.zeros(Bl, device=dev)                     # [m] along the track since the row's last restart
        ep_n = torch.zeros(Bl, dtype=torch.long, device=dev)       # the row's episode number
        sc_prog = torch.zeros(Bl, device=dev)                      # [m] since the row's current episode began
        st_cfg = reenc.get("stuck") or None
        still_r = torch.zeros(Bl, dtype=torch.long, device=dev)    # decisions standing
        since_con = torch.full((Bl,), 10 ** 6, dtype=torch.long, device=dev)   # decisions since a contact began
        RE = collections.Counter()
        print(f"[plan_rl] 다시 만남 장면(--recipe): 판의 {args.scene_replay * 100:.0f} %가 세게 닿기 약 한 바퀴 전(그 자리를 "
              f"{float(reenc['lap_back_m']):g} m 앞에 둔 때)에서 "
              + ("그때의 기억(GRU 상태·자리별 기억)으로" if reenc.get("memory_start") == "kept" else "기억 0으로")
              + f" 시작해 {args.scene_episode_s:g} s(다음 접근까지)"
              + (f"; 끼임 장면: {float(st_cfg['still_s']):g} s 넘게 {float(st_cfg['v_max']):g} m/s 아래로 서 있고 "
                 f"{float(st_cfg['contact_within_s']):g} s 안에 접촉이 있던 때부터" if st_cfg else ""), flush=True)
    eps_n = torch.randn(Bl, PS.ACT_DIM, device=dev)                # the exploration noise that stays (--noise-corr)
    noise_rho = torch.full((PS.ACT_DIM,), float(args.noise_corr), device=dev)
    nc_lo, nc_hi = ((float(x) for x in args.noise_corr_box.split(",")) if args.noise_corr_box else (0.0, 0.0))
    if args.noise_corr_box and not args.box_range > 0:
        raise SystemExit("--noise-corr-box reads the critic's box column: needs --box-range")
    ncc_lo, ncc_hi = ((float(x) for x in args.noise_corr_car.split(",")) if args.noise_corr_car else (0.0, 0.0))
    from ..gym_env import PRIV_V2_KEYS as _PK
    from .plan_policy import _PRIV_DROP as _PD
    _O0 = [k for i, k in enumerate(_PK) if i not in _PD].index("opp0_present")   # the nearest car's columns in the critic's input
    if args.noise_corr_steer:
        noise_rho[PS.N_STEP:] = 0.0                                 # the speed outputs: a fresh draw every decision
    noise_rho_free = torch.zeros(PS.ACT_DIM, device=dev)           # --noise-corr-free: away from boxes / cars, steering only
    noise_rho_free[:PS.N_STEP] = float(args.noise_corr_free)
    if args.noise_corr_free > 0 and not (args.noise_corr_box or args.noise_corr_car):
        raise SystemExit("--noise-corr-free is for the rows away from --noise-corr-box/-car (without them --noise-corr holds everywhere)")
    stall_on = bool(args.noise_corr_stall)
    st_k, st_rho = 0, 0.0
    if stall_on:
        _s, _r = (float(x) for x in args.noise_corr_stall.split(","))
        st_k, st_rho = max(int(round(_s / PS.DT)), 1), _r
    still_n = torch.zeros(Bl, dtype=torch.long, device=dev)        # --noise-corr-stall: decisions stood in a row
    # (11-18, the user: "0.3보다 빠르게 와리가리치는장면들이 종종 보이네") --stuck-noise: stuck by progress, not by speed. A car
    # rocking at |v| > 0.3 m/s in front of a box drew fresh speed noise every 0.1 s (+-0.2 m/s) and never tried a sustained
    # back-out; qual26c u125 had box sessions stuck 18-84 s. Stuck = less than STUCK_M along the track over STUCK_K decisions
    STUCK_K, STUCK_M = int(round(2.0 / PS.DT)), 1.0
    prog_hist = torch.zeros(STUCK_K, Bl, device=dev)                # the last decisions' progress [m], a ring
    prog_n = torch.zeros(Bl, dtype=torch.long, device=dev); prog_i = 0
    stuck_now = torch.zeros(Bl, dtype=torch.bool, device=dev)
    if args.stuck_noise > 0:
        if stall_on:
            raise SystemExit("--stuck-noise or --noise-corr-stall, not both")
        stall_on, st_rho = True, float(args.stuck_noise)
    # (11-18) --online-boxes: the policy's own line per track, sums of where the box-free learner cars are per lap bin
    online_on = args.online_boxes > 0 or args.line3_boxes
    online_share = None
    if online_on:
        if env.procedural is None or env.procedural.place != "bank":
            raise SystemExit("--online-boxes / --line3-boxes need a box bank (the world's prop_bank)")
        env.procedural.line3 = bool(args.line3_boxes)
        ONL_BIN, ONL_FADE, ONL_MIN = 0.25, 0.8, 20.0
        T_tr = int(pr.goal.lap.numel())
        ONL_NB = int(math.ceil(float(pr.goal.lap.max()) / ONL_BIN)) + 1
        onl_w = torch.zeros(T_tr * ONL_NB, device=dev)
        onl_xy = torch.zeros(T_tr * ONL_NB, 2, device=dev)
        env.procedural.online_p = float(args.online_boxes)
        env.procedural.late_m = float(args.online_late)
    cool = torch.full((Bl,), 10 ** 6, dtype=torch.long, device=dev)   # ... since a scene was last taken from the row
    rep_hit = torch.zeros(Bl, dtype=torch.bool, device=dev)        # the scene episode in progress has had a hard contact
    # the rows the regular statistics are taken from: every race that never restarts from a scene
    ordm = ~scene.races if scene is not None else torch.ones(Bl, dtype=torch.bool, device=dev)
    n_ord = int(ordm.sum())
    ar_l = torch.arange(Bl, device=dev)
    br_u = torch.rand(Bl, device=dev)                              # the number each row's choice of plan is sampled with
    br_prev = torch.zeros(Bl, dtype=torch.long, device=dev); arg_prev = torch.zeros(Bl, dtype=torch.long, device=dev)
    branch_p = lambda lg: args.branch_floor + (1.0 - 2.0 * args.branch_floor) * torch.softmax(lg, 1)
    if args.memory and (not v2 or v3):
        raise SystemExit("--memory needs --format v2")
    if args.mem_front and not args.memory:
        raise SystemExit("--mem-front needs --memory")
    aux_on = args.mem_aux > 0
    if aux_on and not args.memory:
        raise SystemExit("--mem-aux needs --memory")
    if args.mem_aux_seen and not (aux_on and args.box_range > 0):
        raise SystemExit("--mem-aux-seen needs --mem-aux and --box-range (the along-track box list)")
    aux_seen = aux_prev_ds = aux_prev_pos = None                    # --mem-aux-seen: per learner row and box slot, passed yet
    if args.mem_aux_seen:
        if env.procedural is None:
            raise SystemExit("--mem-aux-seen: this world has no boxes")
        C_ = env.procedural.C
        aux_seen = torch.zeros(Bl, C_, dtype=torch.bool, device=dev)
        aux_prev_ds = torch.full((Bl, C_), float("nan"), device=dev)
        aux_prev_pos = torch.zeros(Bl, C_, 2, device=dev)
    if args.plan_hit_known:
        if aux_seen is None or not args.plan_hit_share > 0:
            raise SystemExit("--plan-hit-known needs --mem-aux-seen and --plan-hit-share > 0")
        pr.plan_known = aux_seen                                     # updated every decision with the passing bookkeeping
    seen_on = bool(args.plan_hit_seen)
    if seen_on:
        if args.plan_hit_known or env.procedural is None or not args.plan_hit_share > 0:
            raise SystemExit("--plan-hit-seen: a world with boxes, --plan-hit-share > 0, not with --plan-hit-known")
        if args.plan_hit_wall_s is None:
            raise SystemExit("--plan-hit-seen: give --plan-hit-wall-s (how far into the plan walls are priced)")
        C_s = env.procedural.C
        sb_seen = torch.zeros(Bl, C_s, dtype=torch.bool, device=dev)
        sb_ds = torch.full((Bl, C_s), float("nan"), device=dev)
        sb_pos = torch.zeros(Bl, C_s, 2, device=dev)
        sb_mx = float(args.lidar_mount_x) if args.lidar_mount_x else 0.297
        sb_rmax = float(env.cfg.lidar.range_max)
        pr.plan_known, pr.plan_known_walls = sb_seen, True
        if args.plan_hit_wall_seen:
            drv.wall_seen = (sb_mx, sb_rmax)
    lap_on = bool(args.plan_hit_lap)                                 # (12-01) --plan-hit-lap: boxes known by a lap of driving
    lapk = None
    if lap_on:
        if args.plan_hit_known or seen_on or env.procedural is None or not args.plan_hit_share > 0:
            raise SystemExit("--plan-hit-lap: a world with boxes, --plan-hit-share > 0, not with --plan-hit-known / --plan-hit-seen")
        lapk = LapKnown(Bl, env.procedural.C, dev)
        lk_mx = float(args.lidar_mount_x) if args.lidar_mount_x else 0.297     # the log's view test (`boxes_in_view`)
        lk_rmax = float(env.cfg.lidar.range_max)
        pr.plan_known, pr.plan_known_walls = lapk.known, False          # set again before every decision (`known_now`)
        drv.hit_slots = True
        print(f"[plan_rl] 한 바퀴 뒤 아는 상자 계획 벌점(--plan-hit-lap): 상자가 놓인 뒤(판 시작부터 있었으면 판 시작부터) 이 차가 앞으로 "
              f"한 바퀴(벽 기준 거리장 한 바퀴, 뒤로 간 만큼 뺌; 다시 시작·장면 시작이면 0부터) 간 뒤의 상자를 지나는 계획에 그 결정에서 "
              f"접촉의 {args.plan_hit_share:g}배" + (f"(--plan-hit-ramp {args.plan_hit_ramp})" if args.plan_hit_ramp else "")
              + "; 지금 보이든 안 보이든, 벽·차·치운 상자는 대상 아님", flush=True)
    known_on = bool(args.noise_corr_known)
    if known_on:
        kn_rho, kn_std, kn_d0, kn_d1 = (float(x) for x in args.noise_corr_known.split(","))
        kn_logstd = math.log(kn_std)
        if aux_seen is None:
            raise SystemExit("--noise-corr-known needs --mem-aux-seen (which boxes this car has passed)")
    memv_on = args.mem_value > 0
    if (memv_on or args.mem_keep_s > 0) and not args.memory:
        raise SystemExit("--mem-value / --mem-keep-s need --memory")
    if args.mem_keep_s > 0 and args.init:
        raise SystemExit("--mem-keep-s is a starting value: it has no meaning with --init (the checkpoint's GRU is loaded)")
    if args.mem_prev > 0 and not (args.memory and args.mem_chunk_rollout):
        raise SystemExit("--mem-prev needs --memory and --mem-chunk-rollout (it extends the one sequence per car)")
    prev_mem = None                                                 # --mem-prev: (features, start states, restarts) of the
                                                                    # previous rollout's last decisions
    AUXK = PRIV_V2_PROP_SLOTS
    AUXB = AUXK * len(PRIV_V2_PROP_KEYS)                            # the boxes' part of the read-out; the car's 5 follow
    aux_opp = aux_on and args.aux_opp > 0
    actor = (Actor2(obs.beams, std0=args.std0, state_dim=STATE_DIM3) if v3 else
             Actor2(obs.beams, std0=args.std0, memory=args.memory, aux_dim=(AUXB + (5 if aux_opp else 0)) if aux_on else 0,
                    **({"state_dim": int(obs.state().shape[1])} if (cc_on or pp_on) else {}),  # (11-26) --contact-cond: log(c) last
                    prev_plan_in=pp_on, std_param=args.std_param, mean_bound=args.mean_bound, plan_start=args.plan_start,
                    mem_front=args.mem_front, mem_value=memv_on, mem_keep_s=args.mem_keep_s,
                    mem_keep_log=args.mem_keep_log, branches=args.branches, box_memory=args.box_memory,
                    aux_in=args.mem_aux_in, pace_caps=args.pace_caps, pace_hold=args.pace_hold,
                    pace_floor=args.pace_floor, line_shifts=args.line_shifts, pred_opp=args.pred_opp,
                    pred_smooth=pred_smooth, pred_kin=pred_kin, pred_clear=pc_on,
                    pc_geom=(car_dims[0], car_dims[1], args.plan_car_margin) if pc_on else None,
                    intent=args.intent, intent_trunk=bool(args.intent) and args.intent_trunk,
                    **({"scan_enc": args.actor_enc} if args.actor_enc != "conv" else {}),
                    **({"scan_in": scan_in} if scan_in is not None else {}),
                    **({"epi_mem": args.epi_mem} if args.epi_mem else {}),
                    **({"gsde": "unit" if args.explore.get("features") == "unit" else True}
                       if args.explore and args.explore.get("kind") == "gsde" else {})) if v2
             else Actor(obs.beams, std0=args.std0)).to(dev)
    gsde_on = bool(getattr(actor, "gsde", False))                  # (2026-12-01, recipe explore) gSDE on the two RL outputs
    gsde_Z = gsde_gen = None
    # (12-01 night, recipe explore.stopped "independent") a car standing still (|v| under the wedged rule's v_max, 0.3 m/s) sees an
    # almost constant state, so W phi^(s) with W held all episode repeats the same push every decision: p3i2 / p3x2 stood still
    # more and more (stopped share 0.65 -> 0.88 by u20) and PPO ran away on the near-duplicate samples (KL 0.05 -> 0.45, clip
    # 0.29 -> 0.58), where p1m2's white noise kept trying again. There the decision's noise is drawn afresh, N(0, 1) per output
    # x the same std (the log-prob is the same Gaussian; only the draw differs); a moving car keeps W phi^ (lap-to-lap)
    gsde_still_v = (float(((args.reenc or {}).get("stuck") or {}).get("v_max", 0.3))
                    if gsde_on and (args.explore or {}).get("stopped") == "independent" else None)
    if gsde_on:
        gsde_gen = torch.Generator(device=dev); gsde_gen.manual_seed(args.seed + 5023)
        gsde_Z = torch.randn(Bl, len(actor.GSDE_IDX), actor.gsde_log_sigma.shape[1], device=dev, generator=gsde_gen)
        GS = {"n": 0.0, "raw": torch.zeros(2, device=dev), "eff": torch.zeros(2, device=dev), "floor": torch.zeros(2, device=dev),
              "rows": [], "iid": 0.0}
        print(f"[plan_rl] 탐색(--recipe explore gsde): 첫 0.1 s 조향·속도에 상태 따라 정해지는 잡음 W·phi(s) (phi = 몸통 마지막 특징 "
              f"{actor.gsde_log_sigma.shape[1]}개, 기울기 끊음), W는 판마다(장면 시작 포함) 새로 뽑아 판 내내 고정; 표준편차 "
              f"sqrt(sum sigma^2 phi^2), 바닥 조향 {args.steer_std_floor:g} 속도 {args.speed_std_floor:g}; "
              + (f"phi는 단위 길이로 정규화(phi / |phi|) -- 표준편차는 sigma의 가중 평균이라 몸통 크기와 무관, sigma는 모두 "
                 f"{args.std0:g}에서 시작(맞추기 없음)" if actor.gsde_unit else
                 f"시작 표준편차 {args.std0:g}에 맞춰(제곱평균) sigma를 첫 결정의 상태로 정하고 첫 update 뒤 첫 롤아웃의 모든 상태로 한 번 더 맞춤")
              + "; update는 롤아웃 때의 phi로 표준편차를 계산; 이어지는 잡음(noise_corr)·상자 근처 잇는 잡음 없음"
              + (f"; 서 있는 차(|v| < {gsde_still_v:g} m/s)는 결정마다 새로 뽑은 잡음(같은 표준편차)" if gsde_still_v is not None
                 else ""), flush=True)
    if intent_on:
        # the intents' start in metres (a checkpoint with intents, --init, keeps its own: `init_actor` loads them over this)
        actor.intent_init(lim, args.intent_lat)
        _l1 = IN.lat_1s(torch.zeros(1, PS.ACT_DIM, device=dev), actor.intent_bias.detach(), torch.full((1,), IN.V_REF, device=dev),
                        torch.zeros(1, device=dev), lim)[:, 0]
        print(f"[plan_rl] 의도 z {iK}개 (--intent {args.intent}): {iH}결정({iH * PS.DT:g} s)마다 다시 뽑고 그 사이 유지, 학습은 "
              f"(1-{iEPS:g}) softmax + {iEPS:g}/{iK}에서 뽑음 (그 섞인 분포가 PPO가 매기는 policy), 다시 뽑는 결정의 log-prob = "
              f"log pi_high(z) + log pi_low(a|z); z는 plan 출력 20개에 더하는 의도별 벡터로 들어감 (처음엔 일정한 조향 차이 = 호, "
              f"{IN.V_REF:g} m/s 새 망에서 1 s 점 옆 " + " / ".join(f"{float(x_) * 100:+.0f}" for x_ in _l1) + " cm), critic은 z와 "
              f"남은 유지를 읽음, 엔트로피 보너스 {args.intent_ent:g}"
              + (", trunk도 z를 읽음(첫 층 z 열 0에서 시작; pi_high·속도 짐작은 z 없이)" if actor.intent_trunk else ", trunk는 z를 안 읽음"),
              flush=True)
    cm_on = args.commit_plan > 0                                   # (11-25) --commit-plan: the plan as a commitment
    cm_parent = None                                               # --init: the parent actor, for the first decision's check
    if cm_on:
        why_ = _commit_problem(args)
        if why_:
            raise SystemExit(why_)
        if args.tail_consistency > 0:
            # the tail is an action now: the supervised tail loss (and its trunk share) goes; recorded as 0 in args / checkpoints
            print(f"[plan_rl] plan 약속 모드: 뒷부분 지도 손실(--tail-consistency {args.tail_consistency:g}, --tail-target "
                  f"{args.tail_target})은 끔 -- plan 뒷부분이 이제 행동", flush=True)
            args.tail_consistency = 0.0; args.tail_trunk = False; args.tail_trunk_ratio = 0.0
        cm_Q = PC.coef_basis().float().to(dev)                     # (10, 10) orthonormal rows: polynomial degree 0..9
        cm_K = int(args.commit_smooth)
        cm_std = [float(x_) for x_ in args.commit_std.split(",")]
        cm_flo = [float(x_) for x_ in args.commit_floor.split(",")]
        cm_gate = PC.PromiseGate(Bl, dev)                          # which rows' next plan is charged against a promise
        pr.phi_car = True                                          # the shaping pays the car's progress, not a plan's promise
        print(f"[plan_rl] plan 약속 모드(--commit-plan {args.commit_plan:g}): 행동 = plan 전체 20개. 잡음은 조향·속도 각각 10칸 "
              f"모양의 다항식 기저 계수에 (낮은 차수 {cm_K}개가 탐색: 처음 표준편차 조향 {cm_std[0]:g} 속도 {cm_std[1]:g}, 바닥 "
              f"{cm_flo[0]:g}/{cm_flo[1]:g}; 나머지 {cm_std[2]:g}, 바닥 {cm_flo[2]:g}), log-prob = 계수 20개의 합. 실행은 첫 0.1 s 그대로. "
              f"약속 비용: 새 plan 0.1-0.9 s 점 k와 직전 plan의 같은 시각 점(k+1)의 차이 sqrt(위치^2 + ({args.commit_v_s:g} s x "
              f"속도)^2)를 {args.commit_ref:g} m/s x 0.1k s로 나눈 값의 Huber, 9점 평균 x {args.commit_plan:g} 바퀴"
              + (f" (update {args.commit_ramp.replace(',', '-')}에 걸쳐 0에서 올림)" if args.commit_ramp else "")
              + f"; 다시 출발·접촉 뒤, 차가 약속 0.1 s 점에서 {args.commit_off_m:g} m 넘게 벗어나거나 {args.commit_v_min:g} m/s보다 "
              f"느리면 안 매김(선 차·막힌 차는 마음대로 다시 그림). 전진 shaping은 plan 점이 아니라 차가 실제로 간 만큼", flush=True)
    tailc = args.tail_consistency > 0
    if tailc and (not v2 or v3 or args.hold_p > 0):
        raise SystemExit("--tail-consistency needs --format v2 and no holding")
    rl_mask = torch.zeros(PS.ACT_DIM, dtype=torch.bool, device=dev)
    rl_mask[0] = True; rl_mask[PS.N_STEP] = True                   # the first step's steering and speed
    rl_idx = torch.nonzero(rl_mask)[:, 0]
    # (12-01 night, recipe p3_b explore "corr") p1's exploration -- the state-independent learned std, its floors, its noise
    # flags, its Gaussian log-prob, all unchanged -- with the two RL outputs' standard-normal draw made consistent within an
    # episode: z = sqrt(1 - beta) z_white + sqrt(beta) z^, z^_i = w_i . phi^ (phi^ the trunk's last features / |.|, the input
    # of the mean head, detached; w_i ~ N(0, I) drawn per episode and scene start) -- N(0, 1) per output, so each decision's
    # marginal is p1's Gaussian. beta 0 until explore.beta_ramp[0], linear to 1 at [1] (p3_b: u100-150, the shaping fade's
    # window): before it the exploration is p1's own (its box-window AR noise included); where beta > 0 that AR noise is off
    # (z^ replaces it), a stopped car (|v| < the wedged rule's v_max) keeps z_white, and the automatic horizon / accumulation
    # rules keep the values they had (their noise-scale probe assumes independent samples; consistent ones read low:
    # p3i2 / p3x2). Why not the sigma-matrix gSDE (p3_a): its consistent push at std 0.6 / 0.4 moved cars 0.68 / 0.29 m
    # sideways before they could drive (wall hits x2.6 at u3, stopped +5..26 points, KL x5-20 at a fixed update size)
    corr_on = bool(args.explore) and args.explore.get("kind") == "corr"
    corr_W = corr_gen = corr_still_v = None
    corr_phi = {}
    if corr_on:
        corr_gen = torch.Generator(device=dev); corr_gen.manual_seed(args.seed + 5029)   # not the policy noise's stream
        corr_W = torch.randn(Bl, len(rl_idx), actor.pi.in_features, device=dev, generator=corr_gen)
        actor.pi.register_forward_hook(lambda m_, in_, out_: corr_phi.__setitem__("f", in_[0].detach()))
        corr_ramp = tuple(float(x_) for x_ in args.explore["beta_ramp"])
        if args.explore.get("stopped") == "independent":
            corr_still_v = float(((args.reenc or {}).get("stuck") or {}).get("v_max", 0.3))
        print(f"[plan_rl] 탐색(--recipe explore corr): p1의 표준편차·바닥·잡음 그대로, 첫 0.1 s 조향·속도의 표준정규 뽑기만 "
              f"z = sqrt(1-beta) 흰 잡음 + sqrt(beta) w·phi^(판·장면마다 w 새로) -- beta는 u{corr_ramp[0]:g}까지 0, "
              f"u{corr_ramp[1]:g}에 1; beta > 0이면 p1의 상자 근처 이어지는 잡음 끔, 자동 배치·horizon 규칙은 그때 값으로 고정"
              + (f", 서 있는 차(|v| < {corr_still_v:g} m/s)는 흰 잡음" if corr_still_v is not None else ""), flush=True)

    def corr_beta(u_):
        """(12-01 night) the share of the consistent part in the RL outputs' draw at update u_"""
        return corr_beta_at(u_, corr_ramp) if corr_on else 0.0
    grow_on = bool(args.roll_grow)
    grow_c = int(args.roll_grow_start) if grow_on else PS.N_STEP - 1   # the steps a rolling decision keeps of the committed plan

    def set_floors(k_):                                        # the step decided: the first (--plan-roll: the last; grow: c+1)
        actor.log_std_floor.fill_(-math.inf)
        if cm_on:                                              # --commit-plan: floors on the coefficients (`plan_commit`)
            actor.log_std_floor.copy_(PC.floor_vec(cm_K, cm_flo[0], cm_flo[1], cm_flo[2], device=dev))
            return
        if args.speed_std_floor > 0:
            actor.log_std_floor[PS.N_STEP + k_] = math.log(args.speed_std_floor)
        if args.steer_std_floor > 0:
            actor.log_std_floor[k_] = math.log(args.steer_std_floor)
    set_floors(grow_c if (grow_on or args.plan_roll) else 0)
    roll_on = bool(args.plan_roll or grow_on)
    if args.plan_roll and grow_on:
        raise SystemExit("--plan-roll or --roll-grow, not both")
    if args.plan_hit_wall_seen and not (roll_on and args.plan_hit_seen):
        raise SystemExit("--plan-hit-wall-seen: with --plan-roll / --roll-grow and --plan-hit-seen")
    if args.plan_roll and (not v2 or v3 or tailc or args.hold_p > 0 or two or args.pace_caps or args.line_shifts or not args.plan_hit_seen):
        raise SystemExit("--plan-roll: --format v2, --tail-consistency 0, --plan-hit-seen, without --hold-p / --branches 2 / pace / line")
    if grow_on and (not v2 or v3 or not tailc or args.hold_p > 0 or two or args.pace_caps or args.line_shifts or not args.plan_hit_seen
                    or not 0 <= grow_c <= PS.N_STEP - 1):
        raise SystemExit("--roll-grow: --format v2, --tail-consistency > 0, --plan-hit-seen, without --hold-p / --branches 2 / pace / line")
    gm_all, gm_new = commit_masks(grow_c, dev)                    # --roll-grow: the outputs a decision commits
    grow_hist, grow_ref, grow_done = [], None, args.roll_grow_done   # laps/min at this step / before the last step / u it passed 9

    def lp_scored(u_, mean_, log_std_, full_):
        """the log-probability PPO scores: --roll-grow the steps committed (a whole plan 1..c+1, a rolling decision c+1);
        --plan-roll the last step (a whole plan: all); --tail-consistency the first step; --commit-plan the whole plan, summed
        over its 20 basis coefficients; else all"""
        ls_ = log_std_.expand_as(mean_)
        if cm_on:
            return PC.commit_logp(u_, mean_, ls_, cm_Q)
        if grow_on:
            return tanh_logp_m(u_, mean_, ls_, torch.where(full_[:, None], gm_all, gm_new))
        if tailc:
            return tanh_logp(u_[:, rl_idx], mean_[:, rl_idx], ls_[:, rl_idx])
        lp_ = tanh_logp(u_, mean_, ls_)
        if roll_on:
            ri_ = list(ROLL_IDX)
            lp_ = torch.where(full_, lp_, tanh_logp(u_[:, ri_], mean_[:, ri_], ls_[:, ri_]))
        return lp_
    roll_u = torch.zeros(Bl, PS.ACT_DIM, device=dev)               # the committed plan's action (pre-tanh)
    roll_p = None                                                  # the committed plan
    roll_full = torch.ones(Bl, dtype=torch.bool, device=dev)      # rows drawing a whole new plan at this decision
    roll_w = torch.zeros(Bl, PS.N_STEP, 3, device=dev)            # its 10 points in the world (x, y, psi)
    roll_t = torch.zeros(Bl, PS.N_STEP, dtype=torch.long, device=dev)   # the decision each point's step was added at
    SEENB = None; SCANB = torch.zeros(11, Bl, 3, device=dev)       # the known boxes / the scanner at the last 11 decisions
    t_dec = 0
    if args.box_memory and not (args.memory and args.mem_front and v2):
        raise SystemExit("--box-memory needs --memory --mem-front (v2)")
    if args.mem_aux_in and not (args.box_memory and aux_on and args.mem_aux_seen):
        raise SystemExit("--mem-aux-in needs --box-memory --mem-aux --mem-aux-seen (the answer is the memory's own, of passed boxes)")
    if args.memory:
        obs.mem_h = torch.zeros(Bl, actor.memory, device=dev)          # both GRUs' states with --box-memory
    epi_on = getattr(actor, "epi", None) is not None
    if epi_on:
        # (11-30, docs/pm/memory-design-2026-11-30) each car's store of its episode's decisions: an episode's decisions + the
        # longest rollout must fit, so every slot a rollout decision read is still there when the update reads it again
        _ep_dec = int(math.ceil(float(env.ecfg.max_steps) / PS.SUB))
        _T_max = args.horizon * max(1, args.horizon_auto)
        if actor.epi["cap"] < _ep_dec + _T_max:
            raise SystemExit(f"epi_mem.cap {actor.epi['cap']} < an episode's {_ep_dec} decisions + the longest rollout {_T_max}")
        obs.epi = EpiBank(Bl, actor.epi["cap"], actor.epi_dim, dev)
        print(f"[plan_rl] 자리별 기억(--recipe net.epi_mem): 차마다 {actor.epi['cap']}칸 x {actor.epi_dim} (fp16, "
              f"{Bl * actor.epi['cap'] * actor.epi_dim * 2 / 1e9:.2f} GB), 머리 {actor.epi['heads']} x {actor.epi['d']}, 읽기 "
              f"{actor.epi['out']}, 읽는 칸 {actor.epi['read']}, 최근 {actor.epi['exclude']}결정 가림, 나이 "
              f"{'읽음' if actor.epi['age'] else '안 읽음'}; 몸통의 읽기 열 0에서 시작", flush=True)
    # (2026-12-01, recipe p3_a "memory") the stored decisions' write path learns inside the replayed window (`actor_on`), and a
    # scene starts with the memory the car had then: its GRU state and its store of the episode's decisions (`EpiBank.snapshot`)
    epi_wg = epi_on and bool((args.mem_cfg or {}).get("write_grad"))
    mem_kept = bool(args.memory) and reenc is not None and reenc.get("memory_start") == "kept"
    epi_kept = epi_on and mem_kept
    epi_snap_n = 0
    if epi_kept:
        _ep_dec1 = int(math.ceil(float(env.ecfg.max_steps) / PS.SUB))
        epi_snap_n = min(_ep_dec1, int((args.mem_cfg or {}).get("scene_slots") or _ep_dec1))
        _snap_b = epi_snap_n * actor.epi_dim * 2 + 16
        print(f"[plan_rl] 장면 시작 기억(--recipe reencounter.memory_start kept): GRU 상태와 그 판의 자리별 기억(장면 순간 전 결정 "
              f"{epi_snap_n}개까지)을 장면마다 저장 -> 장면 하나 {_snap_b / 1e6:.2f} MB, 보관 {args.scene_size}개면 "
              f"{args.scene_size * _snap_b / 1e9:.2f} GB; 자리별 기억 고리 {actor.epi['cap']}칸 "
              f"({Bl * actor.epi['cap'] * (actor.epi_dim * 2 + 16) / 1e9:.2f} GB)", flush=True)
    if epi_wg:
        print(f"[plan_rl] 자리별 기억 쓰기 경로 학습(--recipe memory.write_grad): 다시 돌리는 창(앞 롤아웃 끝 {args.mem_prev}결정 + 이번 "
              f"롤아웃) 안에서 쓴 칸은 지금 가중치로 다시 만든 값(기울기 흐름)으로 읽음", flush=True)

    def epi_snap_into(d_, rows_):
        """(12-01) a scene's entries `d_` (its rows `rows_`) get the store of their episode as it stood at the scene's moment"""
        e_, t0_, f_ = obs.epi.snapshot(rows_, d_["pol_epi_ep"], d_["pol_epi_t"], epi_snap_n)
        d_["pol_epi_e"], d_["pol_epi_t0"] = e_, t0_
        RE["epi_snap_slots"] += int(f_.sum())
        RE["epi_snap_missing"] += int(((d_["pol_epi_t"].long() - t0_) - f_).sum())
    pace_on = bool(getattr(actor, "pace_levels", 0))
    if pace_on:
        if v3 or not v2 or two or args.hold_p > 0 or args.init:
            raise SystemExit("--pace-caps: --format v2, one plan, no holding, from scratch")
        obs.pace_on(actor.pace_levels, args.pace_hold)                 # the state's last inputs: the level in force, its hold left
    line_on = pace_on and getattr(actor, "pace_kind", "cap") == "line"
    if line_on and not tailc:
        raise SystemExit("--line-shifts needs --tail-consistency (the loss rolls the plan from the decision's speed and steering)")
    critic = Critic(obs.beams, priv_dim, state_dim=int(obs.state().shape[1]),
                    **({"enc": args.critic_enc} if args.critic_enc != "conv" else {}),
                    **({"head": args.critic_head, "head_width": args.critic_head_width, "head_blocks": args.critic_head_blocks}
                       if args.critic_head != "mlp" else {}),
                    **({"scan_in": scan_in} if scan_in is not None else {})).to(dev)
    if args.actor_enc != "conv" or args.critic_enc != "conv" or args.critic_head != "mlp":
        # (2026-11-29, recipe "net") the residual scan encoders run their batches in chunks (the gradient pass checkpointed)
        n_gc = set_enc_chunk(actor, args.enc_chunk) + set_enc_chunk(critic, args.enc_chunk)
        _np = lambda m_: sum(p_.numel() for p_ in m_.parameters()) / 1e6
        print(f"[plan_rl] 망 구조(--recipe net): actor 스캔 인코더 {args.actor_enc}, critic 스캔 인코더 {args.critic_enc}, critic 머리 "
              + (f"잔차 {args.critic_head_width}x{args.critic_head_blocks} + LayerNorm" if args.critic_head == "res" else "256x2 tanh")
              + f"; 매개변수 actor {_np(actor):.2f} M (인코더 {_np(actor.enc):.2f} M), critic {_np(critic):.2f} M"
              + (f"; 인코더는 {args.enc_chunk}개씩 나눠 계산(기울기 계산 때는 활성값 다시 계산, {n_gc}개 인코더)" if n_gc and args.enc_chunk
                 else ""), flush=True)
    if args.init:
        # 11-09: every v3 run from scratch learned to stand still (the lagging car crashed while learning to drive); v3's
        # commands take v2's step sizes, so a v2 policy's outputs mean the same commands -- start from one, RL on from there
        ck0 = torch.load(args.init, map_location=dev, weights_only=False)
        if bool((ck0.get("args") or {}).get("mem_front", False)) != bool(args.mem_front):
            raise SystemExit("--init: the checkpoint's memory sits elsewhere (--mem-front differs); train from scratch")
        if "pc_geom" in ck0["actor"] and not pc_on:
            raise SystemExit("--init: the checkpoint's trunk reads the plan clearances: add --pred-clear")
        if (ck0.get("args") or {}).get("contact_cond") and not cc_on:
            raise SystemExit("--init: the checkpoint reads log(c) as its last state input: give --contact-cond")
        s0_ck = int(ck0["actor"]["norm.mean"].numel())               # the parent's state size (its actor reads the state only)
        cc_fork = cc_on and not (ck0.get("args") or {}).get("contact_cond")
        _added = init_actor(actor, ck0["actor"])
        if cc_fork:
            print(f"[plan_rl] log(c) 상태 입력 {int(actor.norm.mean.numel()) - s0_ck}칸 새로 붙임 (--contact-cond 포크): trunk·GRU 입력이 "
                  "읽는 가중치 0에서 시작, 통계 평균 0 분산 1 (부모와 같게 몲)", flush=True)
        if pc_on and "pc_geom" not in ck0["actor"]:
            print("[plan_rl] plan-예측 간격 입력 10칸 새로 붙임: trunk가 읽는 가중치 0에서 시작 (부모와 같게 몲)", flush=True)
        if _added == "new":
            print("[plan_rl] 상대 차 예측 머리 새로 붙임: 스캔 encoder는 policy 것을 복사, plan이 읽는 가중치는 0에서 시작", flush=True)
        elif _added == "smooth":
            print("[plan_rl] 상대 차 예측 머리를 매끈한 길(지금 자세 + 속도·곡률)로 바꿈: encoder와 '있음' 갈래는 그대로, 위치 출력은 새로, "
                  "plan이 읽는 예측 점 20칸은 0에서 시작", flush=True)
        enc = {k_[4:]: v_ for k_, v_ in ck0["critic"].items() if k_.startswith("enc.")}
        if scan_encoder_of(ck0["critic"]) == args.critic_enc:
            critic.enc.load_state_dict(enc)
        else:                                               # (recipe net) another kind of encoder: the critic's starts fresh
            print(f"[plan_rl] critic 스캔 인코더는 새로 시작 (checkpoint {scan_encoder_of(ck0['critic'])}, 이번 {args.critic_enc})",
                  flush=True)
        if args.init_critic:
            c_sd = ck0["critic"]
            if cc_fork:
                # (11-26) log(c) is the state's last input, before the privileged ones: zero weights on it (`widen_critic_state`)
                c_sd = widen_critic_state(c_sd, s0_ck, int(actor.norm.mean.numel()) - s0_ck)
                print("[plan_rl] critic: log(c) 입력을 상태 끝에 끼움 (가중치 0에서 시작)", flush=True)
            if intent_on and not (ck0.get("args") or {}).get("intent"):
                # (11-26) the intent's inputs are the critic's last: from a checkpoint without them, zero weights on them
                _w_sd = IN.widen_critic(c_sd, critic)
                if _w_sd is not None:
                    c_sd = _w_sd
                    print(f"[plan_rl] critic: 의도 입력 {iK + 1}칸을 끝에 붙임 (가중치 0에서 시작)", flush=True)
            _lt = lambda a_: str(((a_ or {}).get("lap_reward") or {}).get("lap_value", "count"))
            if _lt(vars(args)) == "laptime" and _lt(ck0.get("args")) != "laptime":
                # (11-30, recipe reward.lap_value "laptime") from a checkpoint without it: the critic's two new inputs (this lap's
                # time, a box contact this lap) are its last -- zero weights, statistics mean 0 / variance 1, so the value starts
                # as the parent's; the distance to the line keeps its column (with reward.line "car": to the car's own line)
                _w_sd = IN.widen_critic(c_sd, critic)
                if _w_sd is not None:
                    c_sd = _w_sd
                    print("[plan_rl] critic: 바퀴 경과 시간·상자 접촉 입력 2칸을 끝에 붙임 (가중치 0에서 시작)", flush=True)
            if all(k_ in c_sd and c_sd[k_].shape == v_.shape for k_, v_ in critic.state_dict().items()):
                critic.load_state_dict(c_sd)
                print("[plan_rl] critic too (its inputs match)", flush=True)
            else:
                print("[plan_rl] critic NOT taken: its inputs differ", flush=True)
        print(f"[plan_rl] actor from {args.init} (update {ck0.get('update')}), critic's scan encoder too", flush=True)
    if cm_on:
        # the same 20 numbers `log_std` now mean the coefficients' std (`plan_commit`); a fork from a policy without the mode has
        # per-output stds there (race33b: first-step turn 0.11 / speed 0.40, the tail 0.6 untouched) -- started afresh. The
        # mean (every weight but log_std) is the checkpoint's: the fork drives as its parent
        if args.init and float((ck0.get("args") or {}).get("commit_plan", 0) or 0) > 0:
            print("[plan_rl] plan 약속 모드 checkpoint에서 이어 받음: 계수 표준편차도 그대로", flush=True)
        else:
            with torch.no_grad():
                actor.log_std.copy_(PC.init_log_std(cm_K, cm_std[0], cm_std[1], cm_std[2], device=dev))
        _sd = PC.step_std(actor.eff_log_std(), cm_Q)
        print(f"[plan_rl] plan 약속 잡음: 첫 0.1 s 출력의 표준편차 조향 {float(_sd[0]):.3f} 속도 {float(_sd[PS.N_STEP]):.3f}, 10칸 평균 "
              f"{float(_sd[:PS.N_STEP].mean()):.3f} / {float(_sd[PS.N_STEP:].mean()):.3f} (부모 checkpoint의 첫 칸 바닥 조향 "
              f"{args.steer_std_floor:g} 속도 {args.speed_std_floor:g}는 이 모드에서 안 씀)", flush=True)
        if args.init and args.memory:
            from .plan_policy import load_actor2
            cm_parent = load_actor2(ck0, dev, check_mount=False)    # the first decision checks the mean against it
    if args.accum_actor > 1 and args.accum > 1:
        raise SystemExit("--accum and --accum-actor: one or the other")
    # (11-24) --pred-opp: the prediction head is not the policy's -- its own optimizer below, no policy gradient reaches it
    pol_params = actor.policy_parameters() if hasattr(actor, "policy_parameters") else list(actor.parameters())
    if args.accum_actor > 1 or args.accum_actor_auto:
        opt = torch.optim.Adam(pol_params, lr=args.lr, eps=1e-5)
        opt_c = torch.optim.Adam(list(critic.parameters()), lr=args.lr, eps=1e-5)
    else:
        opt = torch.optim.Adam([{"params": pol_params}, {"params": list(critic.parameters())}], lr=args.lr, eps=1e-5)
        opt_c = None
    opt_pred = pred_params = None
    if pred_on:
        pred_params = list(actor.pred.parameters())
        opt_pred = torch.optim.Adam(pred_params, lr=args.pred_lr, eps=1e-5)
    dist_w = 1.0                                    # this process's share of the update's decisions (--dist-world)
    opt_aux = aux_params = None                     # --mem-aux-lr: the side task's own optimizer on (memory, read-out)
    if args.mem_aux_lr > 0:
        if not aux_on:
            raise SystemExit("--mem-aux-lr needs --mem-aux")
        aux_params = list((actor.gru_box if actor.box_memory else actor.gru).parameters()) + list(actor.aux.parameters())
        opt_aux = torch.optim.Adam(aux_params, lr=args.mem_aux_lr, eps=1e-5)

    def dist_grads(params):
        """--dist-world: every process's gradient on `params`, weighted by its share of the decisions, summed into all"""
        if dist is None:
            return
        ps_ = list(params)
        flat = torch.cat([(p_.grad if p_.grad is not None else torch.zeros_like(p_)).reshape(-1) for p_ in ps_]) * dist_w
        dist.all_reduce(flat)
        o_ = 0
        for p_ in ps_:
            n_ = p_.numel()
            p_.grad = flat[o_:o_ + n_].view_as(p_).clone(); o_ += n_

    def aux_step(gs):
        """--mem-aux-lr: one step of the side task's own optimizer with its gradient `gs` on (memory, read-out); the policy's
        gradient adding up on the same weights is put back as it was"""
        kept = [p_.grad for p_ in aux_params]
        for p_, g_ in zip(aux_params, gs):
            p_.grad = g_ if g_ is not None else torch.zeros_like(p_)
        dist_grads(aux_params)
        nn.utils.clip_grad_norm_(aux_params, args.max_grad)
        opt_aux.step()
        for p_, k_ in zip(aux_params, kept):
            p_.grad = k_

    def dist_sum(*xs):
        """--dist-world: float sums over the processes (a tensor of them)"""
        t_ = torch.tensor([float(x_) for x_ in xs], dtype=torch.float64, device=dev)
        if dist is not None:
            dist.all_reduce(t_)
        return t_

    Bl_all = Bl                                                         # the learner cars of every process
    if dist is not None:
        # (11-24) every process runs exactly --minibatches x K minibatches an epoch (`batches`), so each needs at least that
        # many sequences: refused on every process at once (one leaving alone would leave the others waiting on it)
        _mb_max = args.minibatches * max(1, args.horizon_auto)
        _t = dist_sum(Bl, float(Bl < _mb_max))
        Bl_all = int(_t[0])
        if float(_t[1]) > 0:
            raise SystemExit(f"--dist-world: a process has fewer learner cars than the {_mb_max} minibatches an epoch can have")

    def norm_snap():
        return [(m_.mean.double().clone(), m_.var.double().clone(), m_.count.double().clone()) for m_ in (actor.norm, critic.norm)]

    def norm_merge(snap):
        """--dist-world: the observation statistics as if one process had seen every process's rollout (each started from the
        same `snap`; parallel mean/variance from the counts, sums and sums of squares each added)"""
        if dist is None:
            return
        for m_, (m0, v0, c0) in zip((actor.norm, critic.norm), snap):
            m1, v1, c1 = m_.mean.double(), m_.var.double(), m_.count.double()
            add = torch.cat([(c1 - c0).reshape(1), m1 * c1 - m0 * c0, (v1 + m1 * m1) * c1 - (v0 + m0 * m0) * c0])
            dist.all_reduce(add)
            n_ = m0.numel(); c_ = c0 + add[0]
            mean_ = (m0 * c0 + add[1:1 + n_]) / c_
            var_ = ((v0 + m0 * m0) * c0 + add[1 + n_:]) / c_ - mean_ * mean_
            m_.mean.copy_(mean_.float()); m_.var.copy_(var_.clamp_min(0.0).float()); m_.count.copy_(c_.float())

    if dist is not None:
        # one policy: every process starts from rank 0's weights and statistics
        for t_ in list(actor.parameters()) + list(actor.buffers()) + list(critic.parameters()) + list(critic.buffers()):
            dist.broadcast(t_.data, 0)
    if args.self_opp_init:
        drv.opp.add(actor, int(args.update_offset))                # (11-24) copies drive from the first rollout on
        print(f"[plan_rl] 상대 차 복사본: 시작 policy(update {args.update_offset})를 처음부터 씀", flush=True)
    json.dump({"args": vars(args), "world": vars(world), "priv_dim": priv_dim, "beams": obs.beams,
               **({"scan_input": scan_in, "requires": {"lidar": S3.requires_lidar({"scan_input": scan_in})}}
                  if scan_in is not None else {})},
              open(os.path.join(run, "args.json"), "w"), indent=1, default=str)
    _lid_txt = (f"LiDAR {obs.beams}빔 x {3}장" if scan_in is None else
                f"거리 영상 {tuple(obs.scans.shape[1:])} ({'대역' if scan_in['source'] == 'standin' else '3D 센서'})")
    print(f"[plan_rl] {args.name}: 환경 {env.B} (학습 차 {Bl}), 결정 0.1 s, 롤아웃 {args.horizon}결정, {_lid_txt}, "
          f"critic 추가 입력 {priv_dim}", flush=True)
    K_h = max(1, args.horizon_auto_min) if args.horizon_auto > 1 else 1   # --horizon-auto: K x --horizon decisions per update
    k_low = 0                                      # --horizon-auto-down: updates running whose noise scale asked for a smaller K
    T = args.horizon * K_h
    MB = args.minibatches * K_h                    # minibatches per epoch (scales with K_h: a minibatch keeps its size)
    if args.horizon_auto > 1 and not args.accum_actor_auto:
        raise SystemExit("--horizon-auto needs --accum-actor-auto (it reads the noise scale that measures)")
    log = open(os.path.join(run, "progress.jsonl"), "a")
    tap = None
    taps = []
    if args.live_tap >= 0:
        from .live_tap import LiveTap
        _gl = {0: "긴 빈 트랙", 1: "긴 상자 판 (도중에 치움)", 2: "짧은 판"}
        _rg = rows_g[lid] if grp is not None else None
        lab_ = lambda r_: _gl.get(int(_rg[r_]), "") if _rg is not None else ""
        tap = LiveTap(env, run, row=args.live_tap, label=lab_(args.live_tap))
        taps = [tap]
        if args.live_taps > 0:
            # more cars, spread over the groups (with session groups) or over the batch
            if _rg is not None:
                cand = [torch.nonzero(_rg == g_)[:, 0].tolist() for g_ in (0, 1, 2)]
                pick, i_ = [], 0
                while len(pick) < args.live_taps and any(cand):
                    c_ = cand[i_ % 3]
                    if c_:
                        r_ = c_.pop(len(c_) // 2 if len(pick) < 3 else 0)
                        if r_ != args.live_tap:
                            pick.append(r_)
                    i_ += 1
            else:
                pick = [int(r_) for r_ in torch.linspace(0, Bl - 1, args.live_taps + 2)[1:-1].round().long().tolist()]
            for k_, r_ in enumerate(pick[:args.live_taps], start=1):
                taps.append(LiveTap(env, run, row=r_, name=f"live_tap_{k_}.json", label=lab_(r_)))
    # (M5-D, 2026-11-29) 시뮬 앱의 훈련 화면: 학습 차 전부를 결정마다 내보냄 -- 보는 사람이 있을 때만(<run>/live_fleet.want),
    # 읽기·복사만(학습 결과는 그대로)
    from .live_fleet import LiveFleet
    fleet = LiveFleet(env, run, lid)
    tap_pm = torch.zeros(10, 2, device=dev)
    ie_env = None                                                  # --intent-effect-every: the eval's own small env (rank 0)
    # (11-24) the live view's reward parts, named: every term that enters the reward this run, in `tap_parts`' order (a
    # contact kind that cannot happen here is 0 and left out); the plan-car cost is priced after each rollout (`settle`)
    _stop_part = args.stall_s > 0 or stl is not None                # (12-01) the stop after a contact sits in the stall column
    tap_kinds = [0, 1] + ([2] if env.M > 1 else []) + ([3] if _stop_part else [])
    tap_ph = args.plan_hit_share > 0
    tap_names = (["바퀴 완주", "전진 shaping", "벽 접촉", "상자 접촉"] + (["차 접촉(내 잘못)" if args.car_fault else "차 접촉"] if env.M > 1 else [])
                 + (["멈춤"] if _stop_part else [])
                 + ([("박는 plan(아는 상자)" if args.plan_hit_lap else "박는 plan(벽·상자)")] if tap_ph else [])
                 + (["plan 약속 바꿈"] if cm_on else []) + (["역주행"] if ww_on else []))
    for tp_ in taps:
        tp_.set_parts(tap_names, late="차 겹침 plan" if car_on else None)
    tap_kinds_t = torch.tensor(tap_kinds, dtype=torch.long, device=dev)

    def tap_parts(out_, q_):
        """(11-24) row q_'s reward terms this decision, in `tap_names`' order"""
        xs_ = [out_["lap_value"][q_:q_ + 1], out_["shaping"][q_:q_ + 1], out_["contact_kind"][q_, tap_kinds_t]]
        if tap_ph:
            xs_.append(out_["plan_hit_price"][q_:q_ + 1])
        if cm_on:                                                   # (11-25) --commit-plan's cost
            xs_.append(out_["commit"][q_:q_ + 1])
        if ww_on:                                                   # (11-25) --wrong-way-cost
            xs_.append(out_["wrong_way"][q_:q_ + 1])
        return torch.cat([x_.float() for x_ in xs_])

    def tap_opp_plan(q_):
        """(11-24) the plan of the copy driving the car that races row q_, its 10 points in the world (from where it drew it),
        and whether a copy drives it -- tensors, read with the tap's one copy to the host"""
        if drv.opp is None or getattr(drv.opp, "p", None) is None or getattr(drv.opp, "st_plan", None) is None:
            return {}
        oi_ = opp_index[others[q_, 0]]
        ii_ = PT_IDX.to(dev)
        sp_ = drv.opp.st_plan[oi_]
        x_, y_ = drv.opp.p["x"][oi_, ii_], drv.opp.p["y"][oi_, ii_]
        c_, s_ = torch.cos(sp_[2]), torch.sin(sp_[2])
        return {"opp_plan": torch.stack([sp_[0] + x_ * c_ - y_ * s_, sp_[1] + x_ * s_ + y_ * c_], -1),
                "opp_live": drv.opp.live[oi_]}
    tap_rows = torch.tensor([tp_.row for tp_ in taps], dtype=torch.long, device=dev)
    gsde_ready = gsde_on and float(actor.gsde_calib) > 0           # (12-01) a gSDE checkpoint (--init) keeps its sigma; unit
    #                                                               features (recipe explore.features) start at std0: no fitting
    gsde_refit = False                                             # (12-01 evening) sigma fitted again after the first update
    prev_epi = None                                                # (12-01) memory.write_grad: the prefix decisions' slots
    t0 = time.time()
    trk = None
    ns_ema, b_noise = None, float("nan")       # --accum-actor-auto: smoothed |G|^2 and tr(Sigma) of the policy gradient
    tail_alpha = 1.0                            # --tail-trunk-ratio: the share of the tail's gradient let into the shared weights
    if args.track_steps:
        # --track-steps: how far each optimizer step moves the actor along directions measured elsewhere
        import numpy as np
        zt = np.load(args.track_steps)
        trk_p = [p_ for p_ in actor.parameters() if p_.requires_grad]
        assert [str(n_) for n_ in zt["names"]] == [n_ for n_, p_ in actor.named_parameters() if p_.requires_grad]
        trk = {k_[4:]: torch.as_tensor(zt[k_], dtype=torch.float32, device=dev) for k_ in zt.files if k_.startswith("dir_")}
        trk_flat = lambda: torch.cat([p_.detach().reshape(-1) for p_ in trk_p])
        os.makedirs(os.path.join(run, "track"), exist_ok=True)
    for upd in range(1 + args.update_offset, args.updates + 1):
        beta_u = corr_beta(upd)                                     # (12-01 night) recipe explore corr: this update's beta
        corr_frozen = corr_on and beta_u > 0                        # ... the automatic batch rules keep their values from here
        CR = {"n": 0.0, "still": 0.0}
        if args.plan_hit_ramp:                                      # --plan-hit-ramp: the plan cost's share this update
            _h0, _h1 = (float(x_) for x_ in args.plan_hit_ramp.split(","))
            pr.plan_hit_share = float(args.plan_hit_share) * min(1.0, max(0.0, (upd - _h0) / max(1.0, _h1 - _h0)))
        if args.shaping_fade:                                       # --shaping-fade: the distance shaping's weight this update
            _f0, _f1 = (float(x_) for x_ in args.shaping_fade.split(","))
            pr.shaping_w = 1.0 - min(1.0, max(0.0, (upd - _f0) / max(1.0, _f1 - _f0)))
        if ww_on:                                                   # --wrong-way-cost: K this update (--wrong-way-ramp)
            pr.ww_k = float(args.wrong_way_cost) * ramp_w(upd, args.wrong_way_ramp)
        if cm_on:                                                   # --commit-plan: W this update (--commit-ramp)
            cm_w = float(args.commit_plan)
            if args.commit_ramp:
                _c0, _c1 = (float(x_) for x_ in args.commit_ramp.split(","))
                cm_w *= min(1.0, max(0.0, (upd - _c0) / max(1.0, _c1 - _c0)))
        if grow_on:                                                 # --roll-grow: the shaping until c = 9 is passed, then a fade
            pr.shaping_w = 1.0 if grow_done is None else max(0.0, 1.0 - (upd - grow_done) / max(1, args.roll_grow_fade))
        if online_on and upd > 1 + args.update_offset:
            # (11-18) the line the boxes are kept on this rollout: the bins measured often enough, older laps fading
            if dist is not None:
                dist.all_reduce(onl_w); dist.all_reduce(onl_xy)
                onl_w /= args.dist_world; onl_xy /= args.dist_world   # every process the same line (its mean, as the sums)
            onl_ok = (onl_w >= ONL_MIN).view(T_tr, ONL_NB)
            onl_line = (onl_xy / onl_w.clamp_min(1e-6)[:, None]).view(T_tr, ONL_NB, 2)
            online_share = env.procedural.set_driven_line(onl_line, onl_ok, bin_m=ONL_BIN)
            onl_w *= ONL_FADE; onl_xy *= ONL_FADE
        if args.horizon_auto > 1 and math.isfinite(b_noise) and upd >= args.auto_hold and not corr_frozen:      # --auto-hold: not before U
            # the smallest K whose rollout (all processes) covers the noise scale; never down (the noise scale reads lower as
            # a policy gets worse -- the accumulation rule's feedback loop, --accum-ratchet). The same on every process: the
            # noise scale is computed from all-reduced sums
            # (11-18) every process's cars, summed: Bl x dist_world was each process's own count twice over, and with 608 + 416
            # cars the two disagreed on K the first time it moved (qual26e u52: rank 1 went to 256, rank 0 stayed at 128 ->
            # gloo "Received data size doesn't match expected size")
            per_k = args.horizon * Bl_all
            K_h, k_low = horizon_k(K_h, k_low, b_noise, per_k, args.horizon_auto, args.horizon_auto_min, args.horizon_auto_mult,
                                   args.horizon_auto_down, 2 * max(1, args.noise_probe_every))
            T = args.horizon * K_h
            MB = args.minibatches * K_h
        frac = (upd - 1) / max(1, args.updates - 1)
        if resp_cfg is not None:                                   # (P1) the response's curriculum scale for this update
            from ..exec_response import curriculum_scale as _resp_scale
            env.sim.ideal_resp.set_scale(_resp_scale(resp_cfg, upd))
        nc_near = 0.0                                              # --noise-corr-box: share of decisions with the noise held
        nc_stall = 0.0                                             # --noise-corr-stall: share of decisions with the speed noise held
        if args.noise_corr_ramp:                                   # --noise-corr-ramp: in place, read by the rollout below
            _r0, _r1 = (float(x) for x in args.noise_corr_ramp.split(","))
            _rho = float(args.noise_corr) * min(1.0, max(0.0, (upd - _r0) / max(1.0, _r1 - _r0)))
            noise_rho.fill_(_rho)
            if args.noise_corr_steer:
                noise_rho[PS.N_STEP:] = 0.0
        _wu = min(1.0, (upd - args.update_offset) / args.lr_warmup) if args.lr_warmup > 0 else 1.0
        for gp in opt.param_groups + (opt_c.param_groups if opt_c is not None else []):
            gp["lr"] = (args.lr + (args.lr_end - args.lr) * frac) * _wu
        if upd <= args.actor_freeze:
            opt.param_groups[0]["lr"] = 0.0                    # the critic catches up with a started actor first
        elif args.actor_warmup > 0:                            # (11-30) then the actor's rate rises from 0
            opt.param_groups[0]["lr"] *= min(1.0, (upd - args.actor_freeze) / args.actor_warmup)
        S, X, PV, U, LP, V, R, D, VT, FM, HM = [], [], [], [], [], [], [], [], [], [], []
        EPE, EPT = [], []                                      # (11-30) epi_mem: each decision's episode number / index
        EPW = []                                               # (12-01) memory.write_grad: each decision's slot in the store
        PHI = []                                               # (12-01 review) gSDE: each decision's features (its std's)
        epw_n = [0.0, 0.0]                                     # ... the update's reads: slots made again / slots of the window
        EPI_LOG = {"n": 0.0, "any": 0.0, "ent": 0.0, "age": 0.0, "top_w": 0.0, "same": 0.0, "same_n": 0.0, "r": 0.0,
                   "old": 0.0, "old_u": 0.0}
        if gsde_on:                                            # (12-01) gSDE's std this rollout: raw, as sampled, at the floor
            GS = {"n": 0.0, "raw": torch.zeros(2, device=dev), "eff": torch.zeros(2, device=dev), "floor": torch.zeros(2, device=dev),
                  "rows": [], "iid": 0.0}                      # (12-01 review) ... and every decision's (B_l, 2) as sampled
        if cp_on:                                              # (12-01) the reward's terms this rollout (Bl,) each [ref laps]
            P3 = {k_: torch.zeros(Bl, device=dev) for k_ in ("lap", "shaping", "wall", "box_imp", "box_lap", "box_hard_lap",
                                                               "stop_lap", "car", "n_box_on", "n_box_lap", "n_hard_lap",
                                                               "n_stop", "n_wall_on")}
        if epi_on:
            obs.epi.cur_u = upd
        V0, D0, ST0, PTS, PVS = [], [], [], [], []
        BR = []                                                # --branches 2: the plan each decision drove
        PD, PI, CAPL = [], [], []                              # --pace-caps: picked now?, the level in force, its cap [m/s]
        ZD, ZI = [], []                                        # --intent: drawn now?, the intent in force
        iz_st = IN.IntentStats(iK, dev) if intent_on else None
        FULL = []                                              # --plan-roll: a whole new plan drawn at this decision
        KZ, kz_n = [], 0.0                                     # --noise-corr-known: the rows in the known zone, their share
        pace_n = torch.zeros(max(getattr(actor, "pace_levels", 0), 1), device=dev)
        br_n = {k: 0.0 for k in ("b0", "gap", "switch", "arg_switch", "pmax", "pairs")}
        sc_new = torch.zeros(NK, device=dev)                   # --scene-replay: scenes taken this update, by what was hit
        sc_dec = sc_end = sc_end_hit = 0
        sc_end_kind = torch.zeros(NK, dtype=torch.long, device=dev); sc_hit_kind = torch.zeros(NK, dtype=torch.long, device=dev)
        AX = []                                                # --mem-aux: the boxes ahead at each decision
        PRP, PRO, PROK, PRV, PRH = [], [], [], [], []           # --pred-opp: our pose, the other car's xy, there, 'visible', its yaw
        PCL = []                                               # --pred-clear: the trunk's clearance inputs, as the rollout read them
        PIN = []                                               # --pred-opp: the trunk's prediction inputs (pred_feed), as read
        CQ = {k_: [] for k_ in ("st0", "tid", "op", "op_rem", "op_ok", "know", "pace", "me")}   # --plan-car-cost, per decision
        CM = {k_: [] for k_ in ("ok", "cost", "costm", "dp", "dv", "dpm", "pts", "ptm", "xy", "off")}   # --commit-plan, per decision
        MN, PGB, PGD = [], [], None                            # --plan-grad-cost: the means, the seen boxes, the record (after)
        car_fault_b = torch.zeros(3, device=dev); car_dec_b = torch.zeros(3, device=dev)    # at-fault contacts / decisions by pace
        opp_v_bins = torch.zeros(6, device=dev); opp_n_bins = torch.zeros(6, device=dev)   # copies' speed by pace (0.5..1.0)
        n_near = 0; n_near_gap = 0; n_fault = 0.0; opp_pres = 0.0   # near misses (of them: bodies < 10 cm), contacts charged to us,
                                                                    # races with the other car
        DMP = {k: [] for k in ("mean", "d_samp", "d_mean", "hard", "contact", "lap", "shaping", "pose", "std", "v_start", "v_samp",
                                 "v_mean", "cmd_v", "resp_vf", "wall_d", "touch", "restarted", "plan_v", "mean_full", "d_start")}   # --dump-rollout
        n_removed = 0
        n_restarted = 0
        HE, CCV = [], []                                       # (11-26) the decisions a hard contact ended / each decision's c
        TSR = {k_: [] for k_ in ("lap", "con", "ds", "live", "pos")} if term_on else None     # --term-split's record
        near_sum = torch.zeros(Bl, device=dev)
        hb_wall = torch.zeros(Bl, device=dev); hb_box = torch.zeros(Bl, device=dev)   # --hold-new-block: plans ended early
        vest_err = []
        stats = {k: torch.zeros(Bl, device=dev) for k in ("lap", "shaping", "contact", "plan_hit_cost", "plan_hit")}
        lk_acc = torch.zeros(3, Bl, device=dev) if lap_on else None   # --plan-hit-lap: charged (box in view / hidden), known box
        ww_acc = torch.zeros(3, Bl, device=dev)                        # --wrong-way-cost: cost [laps], decisions charged, metres
        speed_sum, stop_sum = torch.zeros(Bl, device=dev), torch.zeros(Bl, device=dev)
        c0 = pr.n_contacts.clone()
        st0 = pr.stall_time.clone()
        if levels is not None and upd == max(1, args.level_replay_from):
            env.level_replay = levels                          # races reset from here on are named and scored
            print(f"[plan_rl] level replay on: {args.level_replay:g} of the resets, {args.level_replay_size} races per seat",
                  flush=True)
        lv0 = (levels.n_new, levels.n_replay, levels.ended, levels.ended_hit) if levels is not None else None
        tr0 = time.time()
        nsnap = norm_snap() if dist is not None else None
        actor.eval(); critic.eval()
        for t in range(T):
            with torch.no_grad():
                sc, s = obs.scans.clone(), obs.state()
                pv_ = priv_h()
                if scene is not None:
                    # the state this decision is taken from, env and policy inputs alike: what a scene is made of
                    snap = scene.capture()
                    snap.update(pol_scans=sc, pol_rel=obs.rel.clone(), pol_rel_v=obs.rel_v.clone(), pol_cmd_d=obs.cmd_d.clone(),
                                pol_cmd_v=obs.cmd_v.clone(), pol_plan_xy=obs.plan_xy.clone(), pol_plan_v=obs.plan_v.clone(),
                                pol_imu=env.last_result.imu[lid].float().mean(1))
                    if pc_on:                                  # (11-25) the last plan's headings, whether there is one
                        snap.update(pol_rel_psi=obs.rel_psi.clone(), pol_prev_ok=obs.prev_ok.clone())
                    if pp_on:                                  # (P3) the last plan as output
                        snap["pol_pp"] = obs.pp.clone()
                    if reenc is not None:                      # (recipe) where along the track, which episode
                        snap.update(p1_cum=cum_prog.clone(), p1_ep=ep_n.clone())
                        if RE["k"] % re_every == 0:
                            lap_hist.append(snap)
                        RE["k"] += 1
                        con0 = env.sim.contact_counts[lid, 0:3].clone()
                    if args.memory:
                        snap["pol_mem"] = obs.mem_h.clone()
                    if epi_kept:                               # (2026-12-01) where the store stood: a scene starts from it
                        snap.update(pol_epi_ep=obs.epi.ep_id.clone(), pol_epi_t=obs.epi.ep_t.clone())
                    if aux_seen is not None:
                        snap.update(aux_seen=aux_seen.clone(), aux_prev_ds=aux_prev_ds.clone(), aux_prev_pos=aux_prev_pos.clone())
                    if two:
                        snap["pol_branch"] = obs.prev_branch.clone()
                    if intent_on:                              # (11-26) the intent in force and its hold left
                        snap.update(pol_intent_z=obs.intent_z.clone(), pol_intent_left=obs.intent_left.clone())
                    if scene_copies:                           # (11-24) the copy at the wheel of the other car, as it stands
                        for k_, v_ in drv.opp.snapshot(opp_index[others[:, 0]]).items():
                            snap["so_" + k_] = v_
                    hist.append(snap)
                    hard0 = env.sim.contact_counts[lid, 3:6].clone()
                    in_rep0 = scene.in_replay.clone()
                if hold and args.hold_clear > 0:
                    # another car or a box within reach: no hold, and one in progress ends now (the car re-plans as it will
                    # on the road)
                    near = near_threat()
                    hold_left = torch.where(near, torch.zeros_like(hold_left), hold_left)
                    near_sum += near.float()
                if seen_on:                                        # --plan-hit-seen: boxes seen or passed this episode
                    _ds, _live, _pos = box_along(env, pr.goal, lid)
                    _moved = ((_pos - sb_pos).abs().sum(-1) > 0.05) | ~_live
                    _passed = _live & ~_moved & (sb_ds > 0.0) & (sb_ds <= 3.0) & (_ds <= 0.0) & (_ds > -3.0)
                    sb_view = boxes_in_view(env, lid, _pos, _live, sb_mx, sb_rmax)
                    sb_seen = (sb_seen & ~_moved) | _passed | sb_view
                    sb_ds = torch.where(_live, _ds, torch.full_like(_ds, float("nan"))); sb_pos = _pos
                    pr.plan_known = sb_seen
                if lap_on:                                         # (12-01) --plan-hit-lap: the boxes known by a lap of driving
                    lk_known = lapk.known_now(env.procedural.p_sid[lid], pr.goal.lap[env.sim.tid[lid]].float())
                    pr.plan_known = lk_known                       # prices this decision's plan
                    # (a log only) which of them the LiDAR sees now -- `boxes_in_view`'s test, at the pose the plan is drawn from
                    lk_view = boxes_in_view(env, lid, env.procedural.p_poses[lid, :, :2].float(), lk_known, lk_mx, lk_rmax)
                if pg_box:                                         # --plan-grad-cost: boxes seen or passed this episode
                    _ds2, _live2, _pos2 = box_along(env, pr.goal, lid)
                    _mv2 = ((_pos2 - pg_pos).abs().sum(-1) > 0.05) | ~_live2
                    _ps2 = _live2 & ~_mv2 & (pg_ds > 0.0) & (pg_ds <= 3.0) & (_ds2 <= 0.0) & (_ds2 > -3.0)
                    pg_seen = (pg_seen & ~_mv2) | _ps2 | boxes_in_view(env, lid, _pos2, _live2, pg_mx, pg_rmax)
                    pg_ds = torch.where(_live2, _ds2, torch.full_like(_ds2, float("nan"))); pg_pos = _pos2
                    PGB.append(PG.box_record(env.procedural, lid, pg_seen, env.sim.state[lid, :2].float(), args.plan_grad_boxes, 12.0))
                if args.hold_new_block and p_held is not None:
                    # a held plan runs into something it could not know when drawn: draw a new one now
                    inh = hold_left > 0
                    if bool(inh.any()):
                        xw_h, yw_h, pw_h = plan_world(p_held, st_plan)
                        bw_, bb_ = held_blocked(env, lid, pr, xw_h, yw_h, pw_h, hold_k, st_plan, known_plan & ~_moved, sb_view,
                                                sb_mx, sb_rmax)
                        bw_ &= inh; bb_ &= inh
                        hold_left = torch.where(bw_ | bb_, torch.zeros_like(hold_left), hold_left)
                        hb_wall += bw_.float(); hb_box += bb_.float()
                if roll_on:
                    # the scanner and the known boxes now (for the step added now); then: something unseen when its part was
                    # added blocks the committed path -> a whole new plan
                    _sn = env.sim.state[lid, :3].float()
                    SCANB[t_dec % 11] = torch.stack([_sn[:, 0] + sb_mx * torch.cos(_sn[:, 2]),
                                                     _sn[:, 1] + sb_mx * torch.sin(_sn[:, 2]), _sn[:, 2]], 1)
                    if SEENB is None:
                        SEENB = torch.zeros(11, *sb_seen.shape, dtype=torch.bool, device=dev)
                    SEENB[t_dec % 11] = sb_seen
                    if roll_p is not None and bool((~roll_full).any()):
                        # the committed points only (--roll-grow: the next c; the rest of the plan is a forecast)
                        ix_ = roll_t[:, :grow_c + 1] % 11; ar_ = torch.arange(Bl, device=dev)[:, None]
                        kn_ = ((sb_seen & ~_moved)[:, None, :].expand(-1, grow_c + 1, -1) if args.roll_replan_seen
                               else SEENB[ix_, ar_] & ~_moved[:, None, :])
                        bw_, bb_ = roll_blocked(env, lid, pr, roll_w[:, :grow_c + 1], kn_, SCANB[ix_, ar_], sb_view, sb_mx,
                                                sb_rmax, any_seen=bool(args.roll_replan_seen))
                        bw_ &= ~roll_full; bb_ &= ~roll_full
                        roll_full = roll_full | bw_ | bb_
                        hb_wall += bw_.float(); hb_box += bb_.float()
                newp = hold_left == 0                              # rows that draw a plan now (the others drive a held one)
                actor.norm.update(s); critic.norm.update(torch.cat([s, pv_], 1))
                if gsde_on and not gsde_ready:
                    # (2026-12-01; 12-01 review) gSDE's sigma, every entry the same, so the std is --std0 in root mean square
                    # over the FIRST decision's states (a forward first), held through the first rollout and its update (the
                    # update scores the actions with the sigma that drew them). Until the review it was fitted again before
                    # every decision of the first rollout (the mean |phi|^2 so far): the first decisions' std was up to 3.8x
                    # the rollout's last, and the update scored them with the last sigma. The first decision's states
                    # (standing at the start line, memory and last plan empty) have |phi|^2 ~1/3 of the driving ones, so
                    # this sigma drives at 1.0-1.5 (IFAC, 128 cars, --std0 0.6; p90 up to 2.8): after the first update it is
                    # fitted once more on every state of the first rollout (`gsde_refit`, below) -- --std0 from the second
                    # rollout on. --dist-world: the sums over every process (one sigma for all). A gSDE checkpoint (--init)
                    # keeps its own
                    with torch.no_grad():
                        if args.memory:
                            actor(sc, s, obs.mem_h)
                        else:
                            actor(sc, s)
                    _gs, _gn, _gm = gsde_fit_sigma(actor, actor.phi_out, args.std0, dist)
                    gsde_ready = gsde_refit = True
                    print(f"[plan_rl] gSDE sigma = {_gs:.4g} (모든 칸 같게, 첫 롤아웃과 그 update 동안): 첫 결정 상태 {_gn:.0f}개"
                          f"{'(모든 프로세스)' if dist is not None else ''}의 |phi|^2 평균 {_gm:.3g}에서 표준편차 {args.std0:g}(제곱평균); "
                          "첫 update 뒤 첫 롤아웃의 모든 상태로 한 번 더 맞춤", flush=True)
                if args.memory:
                    HM.append(obs.mem_h.clone())                  # the state this decision starts from
                    if epi_on:
                        _ee, _et = obs.epi.now()
                        EPE.append(_ee); EPT.append(_et)
                    if aux_on:
                        if aux_seen is not None:
                            aux_seen, aux_prev_ds, aux_prev_pos = boxes_passed(aux_seen, aux_prev_ds, aux_prev_pos,
                                                                               *box_along(env, pr.goal, lid))
                            if args.plan_hit_known:
                                pr.plan_known = aux_seen               # the boxes known now price this decision's plan
                        ax_ = (track_boxes(env, pr.goal, lid, AUXK, args.box_range, known=aux_seen) if args.box_range > 0
                               else env._prop_block(env.sim.state)[lid].float().clone())
                        if aux_opp:
                            ax_ = torch.cat([ax_, track_opp(env, pr.goal, lid, args.aux_opp)], 1)
                        AX.append(ax_)
                    pc_x = None
                    if pc_orc:
                        # (11-25) --pred-clear-oracle: the copies draw this decision's plans now (they read only their own
                        # inputs: the same plans `drv.decision` would draw), and the clearances are read off them
                        drv.opp.plan()
                        _sm = env.sim.state[lid].float()
                        _ox = env.sim.state[others[:, 0], :2].float()
                        _ab = (env.sim.absent[others[:, 0]] if getattr(env.sim, "absent_any", False)
                               else torch.zeros(Bl, dtype=torch.bool, device=dev))
                        _th = (~_ab) & ((_ox - _sm[:, :2]).norm(dim=1) <= args.pred_range) & (pr.seen_t <= SEEN_S)
                        _pv, _use = copy_oracle(drv.opp, opp_index[others[:, 0]], _sm[:, :3], _th, _ab, obs.prev_poses(),
                                                actor.pc_dims)
                        pc_x = (_pv, _use)
                        orc_n += torch.stack([(_use & ~_ab).sum(), _ab.sum(), (~_use).sum()]).float()
                    if cm_parent is not None:
                        # (11-25) --commit-plan from a checkpoint: the parent on the same inputs (its input statistics given the
                        # same update as the fork's above) -- the fork's mean plan must be its parent's, bit for bit
                        cm_parent.norm.update(s)
                        _par = (cm_parent(sc, s, obs.mem_h, prev=obs.prev_poses(), pc_over=pc_x) if pc_on
                                else cm_parent(sc, s, obs.mem_h))
                    if epi_on:
                        # (11-30) the store's read; its place along the lap for the log only (the field's distance to go)
                        _tid = env.sim.tid[lid]
                        _rem = pr.goal.remaining(env.sim.state[lid, :2].float(), _tid)
                        _lapL = pr.goal.lap[_tid].float()
                        _spos = torch.where(torch.isfinite(_rem), torch.remainder(_lapL - _rem, _lapL), torch.full_like(_rem, float("nan")))
                        mean, log_std, v_hat = actor(sc, s, obs.mem_h, bank=obs.epi, epi_diag=True, s_now=_spos, lap=_lapL)
                        if epi_wg:                             # (2026-12-01) the slot this decision writes: its write's gradient
                            EPW.append(obs.epi.w.clone())
                        obs.epi.push(actor.epi_e_out, s=_spos)
                        _dg = actor.epi_diag
                        with torch.no_grad():
                            _an = _dg["any"].float()
                            EPI_LOG["n"] += float(Bl); EPI_LOG["any"] += float(_an.sum())
                            EPI_LOG["ent"] += float((_dg["ent"] * _an).sum()); EPI_LOG["age"] += float((_dg["age"] * _an).sum())
                            EPI_LOG["top_w"] += float((_dg["top_w"] * _an).sum())
                            EPI_LOG["r"] += float(actor.epi_r_out.norm(dim=1).sum())
                            if "old" in _dg:
                                EPI_LOG["old"] += float((_dg["old"] * _an).sum()); EPI_LOG["old_u"] += float((_dg["old_u"] * _an).sum())
                            if "same" in _dg:
                                _okp = _an * torch.isfinite(_spos).float()
                                EPI_LOG["same"] += float((torch.nan_to_num(_dg["same"]) * _okp).sum()); EPI_LOG["same_n"] += float(_okp.sum())
                    else:
                        mean, log_std, v_hat = (actor(sc, s, obs.mem_h, prev=obs.prev_poses(), pc_over=pc_x) if pc_on
                                                else actor(sc, s, obs.mem_h))
                    if cm_parent is not None:
                        _dm = float((mean - _par[0]).abs().max()); _dv = float((v_hat - _par[2]).abs().max())
                        _dh = float((actor.h_out - cm_parent.h_out).abs().max())
                        print(f"[plan_rl] 부모와 같은 평균 plan인지: 첫 결정 {Bl}대, 평균 출력 20개 최대 차이 {_dm:.3g}, 속도 짐작 {_dv:.3g}, "
                              f"기억 {_dh:.3g}" + (" -> 비트까지 같음" if _dm == 0.0 and _dv == 0.0 and _dh == 0.0 else " -> 다름!"),
                              flush=True)
                        cm_parent = None; del _par
                    obs.mem_h = actor.h_out.detach()               # a restart below clears its rows (`obs.reset_rows`)
                    if taps:
                        # (11-26) the live view's state decoder (tools/live_dec.py runs it on the site's CPU): what the memory
                        # read this decision (Actor2.features' inputs: the scan encoder's output and the normalised state, as
                        # exam_reward.py's F1SIM_EXAM_SAVE_MEM keeps them), the memory after it, and the car as the decision
                        # found it (x, y, yaw, vx, yaw rate) -- the tapped rows only (index copies: a restart's
                        # `reset_rows` cannot clear them), read with the tap's one copy to the host; nothing trains on them
                        _tq = tap_rows
                        _tf = torch.cat([actor.enc(sc[_tq]), actor.norm(s[_tq])], 1)
                        _tm, _ts = obs.mem_h[_tq], env.sim.state[lid[_tq]][:, [0, 1, 2, dyn.IVX, dyn.IR]]
                        for k_, tp_ in enumerate(taps):
                            tp_.dec_in = (_tf[k_], _tm[k_], _ts[k_])
                    if pc_on:
                        PCL.append(actor.pc_out.detach().clone())  # the update reads exactly these
                    if pred_on:
                        PIN.append(actor.pred_feed(actor.pred_out).clone())   # (11-25) and these
                elif v2:
                    mean, log_std, v_hat = actor(sc, s)
                else:
                    mean, log_std = actor(sc, s)
                if pace_on:
                    # the pace: rows whose level ran out pick again (never below --pace-floor each); its probability joins the
                    # decision's when picked, a held level is the state's
                    due_p = obs.pace_left <= 0
                    pp_ = actor.pace_p(actor.pace_logits_out)
                    obs.pace_idx = torch.where(due_p, torch.multinomial(pp_, 1)[:, 0], obs.pace_idx)
                    obs.pace_left = torch.where(due_p, torch.full_like(obs.pace_left, args.pace_hold), obs.pace_left) - 1
                    cap_ = actor.pace_v[obs.pace_idx]
                    PD.append(due_p); PI.append(obs.pace_idx.clone()); CAPL.append(cap_)
                    pace_n += torch.bincount(obs.pace_idx, minlength=actor.pace_levels).float()
                if two:
                    # the choice: sampled with a number that mostly stays (see the module's note), both plans kept alive
                    pb = branch_p(actor.logits_out)
                    br_u = torch.where(torch.rand(Bl, device=dev) < args.branch_keep, br_u, torch.rand(Bl, device=dev))
                    br = (br_u >= pb[:, 0]).long()
                    mean = actor.means_out[ar_l, br]
                    BR.append(br)
                    arg_ = actor.logits_out.argmax(1); same_ep = (since > 0).float()
                    br_n["b0"] += float((br == 0).float().mean()); br_n["pmax"] += float(pb.max(1).values.mean())
                    br_n["gap"] += float((actor.means_out[:, 0, 0] - actor.means_out[:, 1, 0]).mean())
                    br_n["switch"] += float(((br != br_prev).float() * same_ep).sum())
                    br_n["arg_switch"] += float(((arg_ != arg_prev).float() * same_ep).sum())
                    br_n["pairs"] += float(same_ep.sum())
                    br_prev, arg_prev = br, arg_
                if intent_on:
                    # (11-26) the intent: rows whose hold ran out (a start, a restart, H decisions) draw from the mixture
                    # and hold it; everything below (noise, the plan, the log-probability) is under it. Its probability joins
                    # the decision's at a draw (below), a held intent is the state's (the critic reads it)
                    lg_z = actor.intent_logits_out
                    obs.intent_z, obs.intent_left, due_z = IN.step(lg_z, obs.intent_z, obs.intent_left, iH, iEPS, "sample")
                    mean_nom, a1_z = mean, actor.trunk_a1                 # (the trunk's z-free run, for the stats)
                    mean = actor.intent_mean(mean, obs.intent_z)
                    ZD.append(due_z); ZI.append(obs.intent_z.clone())
                    _mo = (lambda i_, k_: mean_nom[i_] if k_ is None else
                           actor.intent_mean(mean_nom[i_], torch.full_like(i_, k_), a1=None if a1_z is None else a1_z[i_]))
                    iz_st.decision(t, obs.intent_z, due_z, lg_z, ordm, _mo, v_hat.clamp(-PS.V_REV, PS.V_FWD), obs.cmd_d, lim)
                if gsde_on:
                    # (2026-12-01) gSDE: the two RL outputs' noise from this episode's draw and this state's features (the
                    # same state, the same push, lap after lap); the tail is the mean (rl_mask below)
                    eps = torch.zeros_like(mean)
                    eps[:, rl_idx] = actor.gsde_noise(gsde_Z).to(mean.dtype)
                    if gsde_still_v is not None:
                        # (12-01 night) a car standing still: this decision's own draw (see gsde_still_v)
                        _still = env.sim.state[lid, dyn.IVX].abs() < gsde_still_v
                        _wn = torch.randn((Bl, len(actor.GSDE_IDX)), device=dev, generator=gsde_gen).to(mean.dtype)
                        eps[:, rl_idx] = torch.where(_still[:, None], _wn, eps[:, rl_idx])
                        GS["iid"] += float(_still.sum())
                    phi_keep = actor.phi_out                       # (12-01 review) the update scores the std with these
                    with torch.no_grad():
                        _raw = actor.gsde_ls_raw.exp()
                        GS["n"] += float(Bl); GS["raw"] += _raw.sum(0); GS["eff"] += log_std[:, rl_idx].exp().sum(0)
                        GS["rows"].append(log_std[:, rl_idx].exp().float())
                        GS["floor"] += (_raw < actor.log_std_floor[rl_idx].exp()[None, :]).float().sum(0)
                elif corr_on and beta_u > 0:
                    # (12-01 night, recipe explore corr) the RL outputs' N(0, 1) draw: sqrt(1 - beta) white + sqrt(beta) w . phi^
                    # (this decision's mean head input, the forward just made); a stopped car: white; the tail: no noise
                    eps = torch.randn_like(mean)
                    _still = (env.sim.state[lid, dyn.IVX].abs() < corr_still_v) if corr_still_v is not None else None
                    eps[:, rl_idx] = corr_draw(eps[:, rl_idx], corr_W, corr_phi["f"], beta_u, _still)
                    CR["n"] += float(Bl)
                    if _still is not None:
                        CR["still"] += float(_still.sum())
                elif args.noise_corr > 0 or stall_on:
                    # exploration noise that stays for several decisions (AR(1), each decision still N(0, 1) by itself; a
                    # restarted row draws afresh below). PPO's ratio uses that per-decision Gaussian, as gSDE (Raffin et al.
                    # 2021) and coloured noise in PPO (Hollenstein et al. 2024) do
                    rho_t = noise_rho
                    if args.noise_corr_box or args.noise_corr_car:  # held only near a box / a car ahead (critic's columns; not policy inputs)
                        _near = torch.zeros(pv_.shape[0], dtype=torch.bool, device=dev)
                        if args.noise_corr_box:
                            _b = pv_[:, _P0:_P0 + 4].float()
                            _d = _b[:, 3] * 5.0
                            _near |= (_b[:, 0] > 0.5) & (_d >= nc_lo) & (_d <= nc_hi) & ((_b[:, 2] * 5.0).abs() < 1.0)
                        if args.noise_corr_car:
                            _o = pv_[:, _O0:_O0 + 3].float()               # nearest car: present, dx/5, dy/5 (car frame)
                            _near |= (_o[:, 0] > 0.5) & (_o[:, 1] * 5.0 >= ncc_lo) & (_o[:, 1] * 5.0 <= ncc_hi) & ((_o[:, 2] * 5.0).abs() < 1.5)
                        rho_t = torch.where(_near[:, None], noise_rho[None, :], noise_rho_free[None, :])
                        nc_near += float(_near.float().mean())
                    if stall_on:                                   # a car that has stood: its speed noise held (11-16)
                        _st = stuck_now if args.stuck_noise > 0 else (still_n >= st_k)
                        rho_t = (rho_t if rho_t.ndim == 2 else rho_t[None, :]).expand(Bl, -1).clone()
                        rho_t[:, PS.N_STEP:] = torch.where(_st[:, None], torch.full_like(rho_t[:, PS.N_STEP:], st_rho),
                                                           rho_t[:, PS.N_STEP:])
                        nc_stall += float(_st.float().mean())
                    if known_on:                                   # a passed box D0..D1 m ahead: the turn's noise held
                        kz = (aux_seen & torch.isfinite(aux_prev_ds) & (aux_prev_ds >= kn_d0) & (aux_prev_ds <= kn_d1)).any(1)
                        rho_t = (rho_t if rho_t.ndim == 2 else rho_t[None, :]).expand(Bl, -1).clone()
                        rho_t[:, 0] = torch.where(kz, torch.full_like(rho_t[:, 0], kn_rho), rho_t[:, 0])
                    eps_n = rho_t * eps_n + (1.0 - rho_t ** 2) ** 0.5 * torch.randn_like(mean)
                    eps = eps_n
                else:
                    eps = torch.randn_like(mean)
                if args.dump_rollout and _DUMP_NOISE:
                    # (11-29, measurement only: F1SIM_DUMP_NOISE) the same rollout with the speed noise off ("speed0") or no
                    # exploration noise at all ("none"); the AR(1) state itself is left as drawn
                    eps = eps.clone()
                    if _DUMP_NOISE == "none":
                        eps.zero_()
                    elif _DUMP_NOISE == "speed0":
                        eps[:, PS.N_STEP:] = 0.0
                if known_on:                                       # ... and at least kn_std wide there (the policy's distribution)
                    log_std = torch.cat([torch.where(kz, log_std[:, 0].clamp_min(kn_logstd), log_std[:, 0])[:, None],
                                         log_std[:, 1:]], 1)
                    KZ.append(kz); kz_n += float(kz.float().mean())
                if cm_on:                                          # --commit-plan: the whole plan, noise on the basis coefficients
                    u = PC.sample(mean, log_std, cm_Q, eps)
                    lp = PC.commit_logp(u, mean, log_std, cm_Q)
                elif tailc and grow_on:                            # the steps committed now drawn, the forecast its mean
                    u = mean + log_std.exp() * eps * gm_all
                    lp = tanh_logp_m(u, mean, log_std.expand_as(mean), torch.where(roll_full[:, None], gm_all, gm_new))
                    FULL.append(roll_full.clone())
                elif tailc:
                    u = mean + log_std.exp() * eps * rl_mask                         # the tail: its mean, no noise
                    lp = tanh_logp(u[:, rl_idx], mean[:, rl_idx], log_std[:, rl_idx])
                else:
                    u = mean + log_std.exp() * eps
                    lp = tanh_logp(u, mean, log_std)
                    if roll_on:                                    # a rolling decision picks its last step; a new plan all of it
                        ri_ = list(ROLL_IDX)
                        lp = torch.where(roll_full, lp, tanh_logp(u[:, ri_], mean[:, ri_], log_std.expand_as(mean)[:, ri_]))
                        FULL.append(roll_full.clone())
                u_keep = u                                         # the action kept for the update (--roll-grow: as driven)
                if pg_on:
                    MN.append(mean.detach().clone())               # --plan-grad-cost: the rollout's own mean plans, for its log
                if two:
                    lp = lp + pb[ar_l, br].log()
                    obs.prev_branch = (1.0 - 2.0 * br).to(s.dtype)                   # a restart below clears its rows
                if pace_on:
                    lp = lp + torch.where(due_p, pp_.gather(1, obs.pace_idx[:, None])[:, 0].log(), torch.zeros_like(lp))
                if intent_on:                                      # log pi_high(z | h) at a draw, 0 while held
                    lp = lp + IN.logp(lg_z, obs.intent_z, due_z, iEPS)
                v = critic(sc, s, pv_)
                v_true = env.sim.state[lid, dyn.IVX].float().clone()
                if args.dump_rollout:
                    # the first 0.1 s steering the sample commands and the one the mean would have [rad]
                    vh_ = obs.cmd_v.clamp(-PS.V_REV, PS.V_FWD) if cmd_start else v_hat.clamp(-PS.V_REV, PS.V_FWD)
                    DMP["mean"].append(mean[:, rl_idx].clone()); DMP["std"].append(log_std.exp().expand_as(mean)[:, rl_idx].clone())
                    DMP["d_samp"].append(PS.step_targets(torch.tanh(u), vh_, obs.cmd_d, lim)[0][:, 0].clone())
                    DMP["d_mean"].append(PS.step_targets(torch.tanh(mean), vh_, obs.cmd_d, lim)[0][:, 0].clone())
                    st_ = env.sim.state[lid].float()
                    DMP["pose"].append(torch.stack([st_[:, 0], st_[:, 1], st_[:, 2], st_[:, dyn.IVX], env.sim.tid[lid].float()], 1))
                    hard_d0 = env.sim.contact_counts[lid, 3:6].clone()
                    # (2026-11-29, P1 stall diagnosis) the speed side: the start the plan was built from, the first step's
                    # speed of the sample and of the mean, the speed command in effect, the speed loop's state (response
                    # execution), the wall distance at the car, every contact (soft too) during the decision
                    DMP["v_start"].append(vh_.clone())
                    DMP["v_samp"].append(PS.step_targets(torch.tanh(u), vh_, obs.cmd_d, lim)[1][:, 0].clone())
                    DMP["v_mean"].append(PS.step_targets(torch.tanh(mean), vh_, obs.cmd_d, lim)[1][:, 0].clone())
                    # (11-30) the whole mean action and the steering start: the plan can be rebuilt offline (`PS.roll`) to see how
                    # the first step's speed noise reaches the speed command the follower reads (speed lookahead)
                    DMP["mean_full"].append(mean.clone()); DMP["d_start"].append(obs.cmd_d.float().clone())
                    DMP["cmd_v"].append(env.sim.cmd[lid, 1].float().clone())
                    _rs = getattr(env.sim, "ideal_resp", None)
                    DMP["resp_vf"].append(_rs.v_f[lid].clone() if _rs is not None else torch.full_like(vh_, float("nan")))
                    DMP["wall_d"].append(env.sim.track.sample_edt(st_[:, :2], env.sim.tid[lid]).float().clone())
                    DMP["plan_v"].append(obs.rel_v.float().clone())          # the LAST decision's plan: its 10 points' speeds
                    touch_d0 = env.sim.contact_counts[lid, 0:3].clone()
                    if _DUMP_BOXES and env.procedural is not None:
                        _dsx, _lvx, _psx = box_along(env, pr.goal, lid)
                        DMP.setdefault("box_ds", []).append(_dsx.half()); DMP.setdefault("box_live", []).append(_lvx)
                        DMP.setdefault("box_xy", []).append(_psx.half())
                p = None
                if v3:
                    # the plan knows the control delay: from the speed estimate, the servo angle the last plan left and the
                    # command still in effect
                    p = P3.roll(torch.tanh(u), v_hat.clamp(-PS.V_REV, PS.V_FWD), obs.servo,
                                torch.stack([obs.cmd_d, obs.cmd_v], 1), lim, act3, turn3)
                    vest_err.append((v_hat - v_true).abs())
                elif v2 and roll_on:
                    # the committed 0.9 s (--roll-grow: its next c steps) rolled on from its own state after its first step,
                    # the policy's steps after them appended (a new plan: from the speed estimate and the last command)
                    u_x = u if roll_p is None else torch.where(roll_full[:, None], u, roll_shift_c(roll_u, u, grow_c))
                    v_s = v_hat.clamp(-PS.V_REV, PS.V_FWD); d_s = obs.cmd_d
                    if roll_p is not None:
                        v_s = torch.where(roll_full, v_s, roll_p["v"][:, PS.SUB]); d_s = torch.where(roll_full, d_s, roll_p["delta"][:, PS.SUB])
                    p = PS.roll(torch.tanh(u_x), v_s, d_s, lim)
                    # the plan-hit price: a hit in the part committed now (step c+1; a new plan: steps 1..c+1)
                    roll_cf = torch.where(roll_full, torch.zeros_like(roll_t[:, 0]),
                                          torch.full_like(roll_t[:, 0], grow_c * PS.SUB + 1))
                    roll_ct = torch.full_like(roll_t[:, 0], (grow_c + 1) * PS.SUB)
                    roll_t = torch.where(roll_full[:, None], torch.full_like(roll_t, t_dec),
                                         torch.cat([roll_t[:, 1:grow_c + 1], torch.full_like(roll_t[:, grow_c:], t_dec)], 1))
                    roll_u, roll_p = u_x, p
                    if grow_on:                                    # the tail loss rolls the plan from where this one starts
                        u_keep = u_x
                        V0.append(v_s.clone()); D0.append(d_s.clone()); ST0.append(env.sim.state[lid].clone())
                    _xr, _yr, _pr = plan_world(p, env.sim.state[lid]); _ir = PT_IDX.to(dev)
                    roll_w = torch.stack([_xr[:, _ir], _yr[:, _ir], _pr[:, _ir]], -1)
                    vest_err.append((v_hat - v_true).abs())
                elif v2:
                    # the plan starts from what the policy thinks its speed is and what it last commanded (P1 --plan-start
                    # command: from the speed command in effect instead)
                    v_st = obs.cmd_v.clamp(-PS.V_REV, PS.V_FWD) if cmd_start else v_hat.clamp(-PS.V_REV, PS.V_FWD)
                    p = PS.roll(torch.tanh(u), v_st, obs.cmd_d, lim, cap_ if pace_on else None)
                    if cm_on:
                        # (11-25) --commit-plan: the promise (the last plan, world points and speeds, `PlanObs.set_plan`), the pose
                        # the new plan starts from, the contacts so far, and the MEAN plan in the world too -- what the policy
                        # means against its promise, and the noise in metres
                        cm_st = env.sim.state[lid].clone()
                        cm_prom_xy, cm_prom_v = obs.plan_xy.clone(), obs.plan_v.clone()
                        cm_n0 = pr.n_contacts.clone()
                        _pmc = PS.roll(torch.tanh(mean), v_hat.clamp(-PS.V_REV, PS.V_FWD), obs.cmd_d, lim)
                        _xc, _yc, _ = plan_world(_pmc, cm_st)
                        _ic = PT_IDX.to(dev)
                        cm_mean_xy, cm_mean_v = torch.stack([_xc[:, _ic], _yc[:, _ic]], -1), _pmc["pv"]
                        del _pmc, _xc, _yc
                    if taps:                                       # the plan the mean action makes, for the live view
                        # (11-24) one roll for every tap (a plan's rows are independent): eight one-row rolls were ~0.08 s a
                        # decision of race32a's 0.62
                        _qs = tap_rows
                        _pm = PS.roll(torch.tanh(mean[_qs]), v_st[_qs], obs.cmd_d[_qs], lim,
                                      cap_[_qs] if pace_on else None)
                        _xm, _ym, _ = plan_world(_pm, env.sim.state[lid[_qs]])
                        _ii = PT_IDX.to(dev)
                        for k_, tp_ in enumerate(taps):
                            tp_.pm = torch.stack([_xm[k_, _ii], _ym[k_, _ii]], -1)
                            tp_.pose0 = env.sim.state[lid[tp_.row], :3].clone()   # where the memory's read-out is measured from
                    vest_err.append((v_hat - v_true).abs())
                    if tailc:
                        V0.append(v_st.clone()); D0.append(obs.cmd_d.clone())
                        ST0.append(env.sim.state[lid].clone())
                if hold:
                    # a new plan is kept; rows inside a held plan drive its next 0.1 s, re-expressed from where they are
                    sel = lambda A, B_: torch.where(newp.view(-1, *([1] * (A.dim() - 1))), A, B_)
                    p_held = p if p_held is None else {k_: sel(p[k_], p_held[k_]) if p[k_].dim() and p[k_].shape[0] == Bl
                                                       else p[k_] for k_ in p}
                    hold_k = torch.where(newp, torch.zeros_like(hold_k), hold_k + 1)
                    p = PS.shift_plan(p_held, hold_k)
                    if args.hold_new_block:
                        st_plan = torch.where(newp[:, None], env.sim.state[lid], st_plan)
                        known_plan = sb_seen.clone() if known_plan is None else torch.where(newp[:, None], sb_seen, known_plan)
                    more = torch.randint(h_lo - 1, h_hi, (Bl,), device=dev)
                    start = newp & (torch.rand(Bl, device=dev) < args.hold_p)
                    if args.hold_clear > 0:
                        start &= ~near
                    hold_left = torch.where(start, more, torch.where(newp, torch.zeros_like(hold_left), hold_left - 1))
                if levels is not None:
                    hard0 = env.sim.contact_counts[lid, 3:6].clone()
                if pred_on or near_on or others is not None:
                    st_me = env.sim.state[lid].float()
                    o_xy = env.sim.state[others[:, 0], :2].float()
                    o_ok = (~env.sim.absent[others[:, 0]]) if getattr(env.sim, "absent_any", False) else torch.ones(Bl, dtype=torch.bool, device=dev)
                    opp_pres += float(o_ok[ordm].float().mean())
                    if pred_on:
                        PRP.append(st_me[:, :3].clone()); PRO.append(o_xy.clone()); PROK.append(o_ok.clone())
                        if pred_smooth:
                            PRH.append(env.sim.state[others[:, 0], dyn.IYAW].float().clone())
                        PRV.append(o_ok & ((o_xy - st_me[:, :2]).norm(dim=1) <= args.pred_range) & (pr.seen_t <= SEEN_S))
                    if near_on:
                        c_car0 = env.sim.contact_counts[lid, 2].clone()
                        _d = o_xy - st_me[:, :2]
                        _c, _s = torch.cos(st_me[:, 2]), torch.sin(st_me[:, 2])
                        near_ahead = o_ok & ((_d[:, 0] * _c + _d[:, 1] * _s) > 0.0) & ((_d[:, 0] * _c + _d[:, 1] * _s) <= 3.0) \
                            & ((-_d[:, 0] * _s + _d[:, 1] * _c).abs() <= 1.0)
                    if car_on or drv.opp is not None:
                        # the copy's pace in this race (NaN: no copy drives the other car)
                        if drv.opp is not None:
                            _oi = opp_index[others[:, 0]]
                            pace_t = torch.where(drv.opp.on[_oi], drv.opp.pace[_oi], torch.full_like(drv.opp.pace[_oi], float("nan")))
                        else:
                            pace_t = torch.full((Bl,), float("nan"), device=dev)
                        pb_t = torch.stack([pace_t < 0.7, (pace_t >= 0.7) & (pace_t < 0.9), pace_t >= 0.9], 0) & (o_ok & ordm)[None]
                    if car_on:
                        # (11-24) --plan-car-cost: our car and the other car (world velocity) at the decision; the plan's points
                        # are added after it is driven, the other car's future is read after the rollout
                        _tid = env.sim.tid[lid]
                        _os = env.sim.state[others[:, 0]].float()
                        _co, _so = torch.cos(_os[:, 2]), torch.sin(_os[:, 2])
                        CQ["st0"].append(st_me[:, :3].clone()); CQ["tid"].append(_tid.clone())
                        CQ["op"].append(torch.stack([_os[:, 0], _os[:, 1], _os[:, 2], _os[:, dyn.IVX] * _co - _os[:, dyn.IVY] * _so,
                                                     _os[:, dyn.IVX] * _so + _os[:, dyn.IVY] * _co], 1))
                        CQ["op_rem"].append(pr.goal.remaining(o_xy, _tid)); CQ["op_ok"].append(o_ok.clone())
                        CQ["know"].append(o_ok & ((o_xy - st_me[:, :2]).norm(dim=1) <= args.pred_range) & (pr.seen_t <= SEEN_S))
                        CQ["pace"].append(pace_t)
                if hce_on:                                         # (11-26) --hard-contact-ends: the hard counts before
                    hce0 = env.sim.contact_counts[lid, 3:6].clone()
                if cc_on:
                    CCV.append(pr.cond.clone())
                if term_on:                                        # (11-26) --term-split: every box slot along the track now
                    _ds_t, _lv_t, _ps_t = box_along(env, pr.goal, lid)
                    TSR["ds"].append(_ds_t.half()); TSR["live"].append(_lv_t); TSR["pos"].append(_ps_t.half())
                if bh is not None:                                 # (recipe) the contact counts before the decision
                    bh_c0 = env.sim.contact_counts[lid].clone()
                if cp_on:                                          # (12-01) ... for the stop after a contact
                    p3_c0 = env.sim.contact_counts[lid].clone()
                out, p, (xw_, yw_, pw_) = drv.decision(torch.tanh(u), p, charge=newp if hold else None,
                                                       charge_from=roll_cf if roll_on else None, charge_to=roll_ct if roll_on else None,
                                                       opp_planned=pc_orc)
                if lap_on:
                    # (12-01, a log only) the plans charged (their price may be 0 under --plan-hit-ramp), by whether a known box
                    # their first hit is in was in view when they were drawn; the decisions with a known box
                    _lh = out["plan_hit"] > 0
                    _lv = _lh & (drv.last_hit_slots & lk_known & lk_view).any(1)
                    lk_acc += torch.stack([_lv, _lh & ~_lv, lk_known.any(1)]).float()
                    lapk.driven(out["progress"], out["restarted"])     # the counts on; a restart (a scene's too) starts them at 0
                if bh is not None:
                    # each box's encounters: their results (the critic's history input) and the re-encounter counts
                    _dc = (env.sim.contact_counts[lid] - bh_c0).clamp_min(0)
                    _ds, _lv, _pos = box_along(env, pr.goal, lid)
                    # (recipe net.critic_plus) the car's true clearance to each box, for each encounter's smallest
                    _bcl = ((env.procedural.slot_clearance(env.sim.state[lid, :2].float(), env.sim.eid[lid]) - cp_r)
                            if args.critic_plus else None)
                    # (11-30, a log only) the plan drawn this decision crosses which boxes: its dense poses (every other one) within
                    # the car's half width of a box -- per encounter order, `box_hist.cross_first` / `cross_2to5`
                    _ii = torch.arange(0, xw_.shape[1], 2, device=dev)
                    _pp = torch.stack([xw_[:, _ii], yw_[:, _ii]], -1).float()
                    _scl = env.procedural.slot_clearance(_pp.reshape(-1, 2), env.sim.eid[lid].repeat_interleave(_pp.shape[1]))
                    bh.mark_cross(_scl.view(Bl, _pp.shape[1], -1).amin(1) <= cp_r, _ds, _lv)
                    bh.step(_ds, _lv, _pos, env.sim.state[lid, :2].float(), _dc[:, 1] > 0, _dc[:, 4] > 0, out["restarted"],
                            torch.ones(Bl, dtype=torch.bool, device=dev), clr=_bcl, count_ord=ordm if clg is not None else None)
                    if mon is not None:                            # (recipe) is the car slowing down for the boxes
                        _st = env.sim.state[lid].float()
                        _c, _s = torch.cos(_st[:, 2])[:, None], torch.sin(_st[:, 2])[:, None]
                        _cr = env.sim.corners.float()
                        _px = _st[:, None, 0] + _cr[None, :, 0] * _c - _cr[None, :, 1] * _s
                        _py = _st[:, None, 1] + _cr[None, :, 0] * _s + _cr[None, :, 1] * _c
                        _clr = env.procedural.clearance(torch.stack([_px, _py], -1).reshape(-1, 2),
                                                        env.sim.eid[lid].repeat_interleave(_cr.shape[0])).view(Bl, -1).amin(1)
                        _tid = env.sim.tid[lid]
                        _spos = pr.goal.lap[_tid].float() - pr.d_prev.float()      # [m] along the lap from the line
                        _cn = None
                        if others is not None:                     # another car within the empty section's reach
                            _do = (env.sim.state[others, :2].float() - _st[:, None, :2]).norm(dim=-1)
                            _do = torch.where(env.sim.absent[others], torch.full_like(_do, float("inf")), _do)
                            _cn = _do.min(1).values < mon.empty
                        mon.step(_ds, _lv, _pos, _st[:, :2], _st[:, dyn.IVX], out["lap"], _tid, out["restarted"],
                                 _dc[:, 1] > 0, _clr, s_pos=_spos, car_near=_cn)
                if cp_on:
                    # (2026-12-01, recipe contact) a box contact: a lap of this course, once per box and pass (a hard one: a
                    # lap more; its impact term is in the reward already); a stop after a contact: a lap
                    _lapv = drv.lap_scale                          # (B_l,) L / ref_m: this course's lap in reference laps
                    _dsp, _lvp, _psp = box_along(env, pr.goal, lid)
                    _hard = out["box_hard"] if args.contact_price.get("box_hard_lap") else torch.zeros_like(out["box_hard"])
                    _lon, _lhd = blp.step(env.sim.state[lid, :2].float(), _psp, _lvp, out["box_on"], _hard, out["restarted"],
                                          present=env.procedural.p_sid[lid] >= 0)
                    _dcp = (env.sim.contact_counts[lid] - p3_c0).clamp_min(0)
                    _lst = (stl.step(env.sim.state[lid, dyn.IVX].abs().float(), _dcp[:, 0:3].sum(1) > 0, out["restarted"])
                            if stl is not None else torch.zeros_like(_lon))
                    _cb, _ch, _cs = _lapv * _lon, _lapv * _lhd, _lapv * _lst
                    with torch.no_grad():
                        for k_, v_ in (("lap", out["lap_value"]), ("shaping", out["shaping"]), ("wall", -out["contact_kind"][:, 0]),
                                       ("box_imp", -out["contact_kind"][:, 1]), ("car", -out["contact_kind"][:, 2]),
                                       ("box_lap", _cb), ("box_hard_lap", _ch), ("stop_lap", _cs), ("n_box_on", out["box_on"]),
                                       ("n_box_lap", _lon), ("n_hard_lap", _lhd), ("n_stop", _lst), ("n_wall_on", _dcp[:, 0].float())):
                            P3[k_] += v_.float()
                    _tot = _cb + _ch + _cs
                    out["reward"] = out["reward"] - _tot
                    out["contact"] = out["contact"] - _tot
                    out["contact_kind"] = out["contact_kind"].clone()
                    out["contact_kind"][:, 1] -= _cb + _ch
                    out["contact_kind"][:, 3] -= _cs
                if clg is not None:                                # (recipe) reference laps driven, for the wall rate
                    # (11-30) on the rows whose hard contacts it counts (the ordinary races, `ordm`): before, the distance
                    # (and the passes) took every row, the re-encounter / stuck scenes too, against contacts of `ordm` only
                    clg.drive(out["progress"], ordm)
                if hce_on:
                    # a hard contact in this decision (a car's only if the reward charges it, as the scenes count them) ends the
                    # return (its next value 0); the shaping keeps the potential of where the car is (11-30; before, Phi = 0
                    # there paid the distance left at every crash); the next decision starts a new segment from Phi there
                    _hd = (env.sim.contact_counts[lid, 3:6] - hce0).clamp_min(0).float()
                    _hd[:, 2] = _hd[:, 2] * ((out["car_charged"] > 0) if args.car_fault else (pr.seen_t <= SEEN_S + PS.DT)).float()
                    if lg_on:                                      # (11-27) --car-lagrange: the car's priced, not ended
                        _pen = lg_lam * lg_base * _hd[:, 2] * (~out["restarted"]).float()
                        out["reward"] = out["reward"] - _pen
                        out["contact"] = out["contact"] + _pen
                        _pres = ((~env.sim.absent[env.sim.other_idx[lid, 0]]) if getattr(env.sim, "absent_any", False)
                                 else torch.ones(Bl, dtype=torch.bool, device=dev))
                        LG["ev"] += float((_hd[:, 2] * (~out["restarted"]).float())[ordm & _pres].sum())
                        LG["dec"] += float((ordm & _pres).sum())
                        _hd[:, 2] = 0.0
                    if clg is not None:                            # (recipe contact_lagrange) walls / boxes priced, not ended
                        _ok = (~out["restarted"]).float()
                        _pen = clg.price(_hd[:, 0] * _ok, _hd[:, 1] * _ok)
                        out["reward"] = out["reward"] - _pen
                        out["contact"] = out["contact"] + _pen
                        clg.count(_hd[:, 0] * _ok, _hd[:, 1] * _ok, ordm)
                        _hd[:, 0] = 0.0; _hd[:, 1] = 0.0
                    _end = (_hd.sum(1) > 0) & ~out["restarted"]
                    # (11-30) the potential of where the car is, not 0 (the hidden --hard-end-phi-zero: as before)
                    _phs = hard_end_shaping(pr.phi, _end, args.gamma, pr.shaping_w, args.hard_end_phi_zero)
                    if drv.lap_scale is not None:                  # (recipe) the shaping in reference laps
                        _phs = _phs * drv.lap_scale
                    out["reward"] = out["reward"] - _phs
                    out["shaping"] = out["shaping"] - _phs
                    HE.append(_end.float())
                if cc_on and bool(out["restarted"].any()):         # a new episode: a new c
                    pr.cond = torch.where(out["restarted"], cc_draw(Bl), pr.cond)
                    obs.cond = pr.cond.log()
                if term_on:
                    TSR["lap"].append(out["lap_value"] + out["shaping"]); TSR["con"].append(out["contact"] + out["plan_hit_price"])
                if car_on:
                    # the plan just driven, its 10 points (pose, world velocity) after our car at the decision; distance to go
                    if car_kofs is None:
                        _tk = p["t"][PT_IDX.to(dev)] if "t" in p else torch.arange(1, PS.N_STEP + 1, device=dev) * PS.DT
                        car_kofs = [int(round(float(x_) / PS.DT)) for x_ in _tk]
                        if car_kofs != list(range(1, PS.N_STEP + 1)):
                            print(f"[plan_rl] 앞차 plan 겹침: plan 점의 시각이 0.1 s 간격이 아님 -> 결정 {car_kofs}과 비교", flush=True)
                    _ii = PT_IDX.to(dev); _s0 = CQ["st0"][-1]
                    _pp = pw_[:, _ii].float(); _pv = p["pv"].float()
                    _mxy = torch.cat([_s0[:, None, :2], torch.stack([xw_[:, _ii], yw_[:, _ii]], -1).float()], 1)    # (Bl, 11, 2)
                    _mps = torch.cat([_s0[:, 2:3], _pp], 1)
                    _mv = torch.cat([torch.zeros(Bl, 1, 2, device=dev), torch.stack([_pv * torch.cos(_pp), _pv * torch.sin(_pp)], -1)], 1)
                    _mr = pr.goal.remaining(_mxy.reshape(-1, 2), CQ["tid"][-1].repeat_interleave(PS.N_STEP + 1)).view(Bl, -1)
                    CQ["me"].append(torch.cat([_mxy, _mps[..., None], _mv, _mr[..., None]], -1))                 # (Bl, 11, 6)
                if cm_on:
                    # (11-25) --commit-plan: this decision's plan (as drawn, noise and all) against the promise -- the last
                    # plan's points 2..10 / speeds at the same moments; charged unless there is no promise (a start), the last
                    # decision had a contact, or the car is not on the promise's 0.1 s point (pushed)
                    _ic = PT_IDX.to(dev)
                    _nxy = torch.stack([xw_[:, _ic], yw_[:, _ic]], -1)
                    _off = (cm_st[:, :2] - cm_prom_xy[:, 0]).norm(dim=-1)
                    _okc = cm_gate.charge(_off, args.commit_off_m, cm_st[:, dyn.IVX].float(), args.commit_v_min)
                    _cc = PC.promise_cost(_nxy, p["pv"], cm_prom_xy, cm_prom_v, _okc, cm_w, args.commit_ref, args.commit_v_s)
                    _ccm = PC.promise_cost(cm_mean_xy, cm_mean_v, cm_prom_xy, cm_prom_v, _okc, cm_w, args.commit_ref,
                                           args.commit_v_s)                 # the mean plan's (not charged: the noise's share)
                    out["reward"] = out["reward"] - _cc["cost"]
                    out["commit"] = -_cc["cost"]
                    CM["ok"].append(_okc); CM["cost"].append(_cc["cost"]); CM["costm"].append(_ccm["cost"])
                    CM["dp"].append(_cc["dp"]); CM["dv"].append(_cc["dv"]); CM["dpm"].append(_ccm["dp"])
                    CM["pts"].append(_nxy); CM["ptm"].append(cm_mean_xy); CM["xy"].append(cm_st[:, :2].clone())
                    CM["off"].append(_off)
                    cm_gate.after(out["restarted"], (pr.n_contacts - cm_n0).sum(1) > 0)   # a restart: no promise (`reset_rows`)
                    del _cc, _ccm, _nxy
                if car_on or drv.opp is not None:
                    car_fault_b += (pb_t.float() * out["car_charged"][None]).sum(1); car_dec_b += pb_t.float().sum(1)
                    if drv.opp is not None:                        # the copies' speed by pace (--self-opp-pace's slow end)
                        _vb = torch.where(pace_t >= 0.999, torch.full_like(pace_t, 5),
                                          ((pace_t - 0.5) / 0.1).floor().clamp(0, 4)).nan_to_num(-1).long()
                        _okb = (_vb >= 0) & torch.isfinite(pace_t) & (pace_t >= 0.5) & o_ok
                        opp_v_bins.index_add_(0, _vb.clamp_min(0), (env.sim.state[others[:, 0], dyn.IVX].float() * _okb).float())
                        opp_n_bins.index_add_(0, _vb.clamp_min(0), _okb.float())
                if roll_on:
                    # a whole plan next when the car is not where the plan put it: driven exactly, only something that stopped
                    # or pushed it does that (a wall it is held against, a box) -- 1 cm is far above the rounding; a restart too.
                    # (11-22: re-planning only at a new contact let a car held against a wall keep extending its plan from the
                    # plan's own 9.4 m/s through the wall)
                    off_ = (env.sim.state[lid, :2].float() - roll_w[:, 0, :2]).norm(dim=-1) > 0.01
                    roll_full = out["restarted"] | off_ | (out["contact"] < 0)
                    if grow_c == 0:                                # nothing kept: every decision a whole new plan
                        roll_full = torch.ones_like(roll_full)
                    t_dec += 1
                for tp_ in taps:
                    _ii, _q = PT_IDX.to(dev), tp_.row
                    _ls = log_std.expand_as(mean)
                    _mh = getattr(obs, "mem_h", None)
                    _mr = (actor.aux_read(_mh[_q:_q + 1])[0] if (_mh is not None and getattr(actor, "aux", None) is not None
                                                                 and getattr(actor, "box_memory", 0)) else None)
                    tp_.record(upd, t, torch.stack([xw_[_q, _ii], yw_[_q, _ii]], -1), getattr(tp_, "pm", tap_pm), p["pv"][_q], v[_q],
                               out["reward"][_q], out["lap"][_q], out["contact"][_q], out["shaping"][_q], v_hat[_q],
                               ((PC.to_coef((u - mean)[_q:_q + 1], cm_Q)[0] if cm_on else (u - mean)[_q])   # (11-25) in
                                / _ls[_q].exp()).pow(2).mean().sqrt(), _ls[_q].exp().mean(),               # its own units
                               mem=_mh[_q] if _mh is not None else None,
                               replay=bool(scene.in_replay[_q]) if scene is not None else False,
                               copy_opp=bool(drv.opp.on[opp_index[others[_q, 0]]]) if drv.opp is not None else False,
                               mem_read=_mr, mem_pose=getattr(tp_, "pose0", None),
                               known=int(aux_seen[_q].sum()) if aux_seen is not None else None,
                               parts=tap_parts(out, _q),
                               pred=actor.pred_out[_q] if (pred_on and getattr(actor, "pred_out", None) is not None) else None,
                               pred_pose=getattr(tp_, "pose0", None),
                               pred_clear=(actor.pc_out[_q] * PC_SCALE) if (pc_on and actor.pc_out is not None) else None,
                               dec_in=getattr(tp_, "dec_in", None), **tap_opp_plan(_q))
                fleet.record(upd, xw_[:, PT_IDX.to(dev)], yw_[:, PT_IDX.to(dev)])
                if args.dump_rollout:
                    DMP["hard"].append((env.sim.contact_counts[lid, 3:6] - hard_d0).clamp_min(0).float())
                    DMP["touch"].append((env.sim.contact_counts[lid, 0:3] - touch_d0).clamp_min(0).float())
                    DMP["restarted"].append(out["restarted"].float().clone())
                    for k in ("contact", "lap", "shaping"):
                        DMP[k].append(out[k].clone())
                if levels is not None and env.level_replay is not None:
                    hd = (env.sim.contact_counts[lid, 3:6] - hard0).clamp_min(0).float()
                    hd[:, 2] = hd[:, 2] * ((out["car_charged"] > 0) if args.car_fault else (pr.seen_t <= SEEN_S + PS.DT)).float()   # a car the reward charges for
                    levels.add(hd.sum(1) + HitLevels.STAND * (env.sim.state[lid, dyn.IVX].abs() < 0.3).float(),
                               ~out["restarted"])
                if two:
                    br_u = torch.where(out["restarted"], torch.rand(Bl, device=dev), br_u)
                if pg_box:                                       # --plan-grad-cost: a new race has seen nothing yet
                    pg_seen &= ~out["restarted"][:, None]
                if aux_seen is not None:                         # a new race: nothing passed yet (a scene sets its own below)
                    aux_seen &= ~out["restarted"][:, None]
                    aux_prev_ds = torch.where(out["restarted"][:, None], torch.full_like(aux_prev_ds, float("nan")), aux_prev_ds)
                if scene is not None:
                    # 1. races that began from a scene in this decision: the policy's inputs as they were at the scene (the
                    #    env's part is in place); before any scene is added below -- the store's places are reused
                    g_l, i_l = scene.take_loaded()
                    if g_l.numel() and drv.opp is not None:
                        oi_ = opp_index[others[g_l, 0]]
                        if scene_copies:
                            # (11-24) --scene-copies: the copy as it was at the scene -- which one, its pace, inputs, memory
                            drv.opp.restore(oi_, {k_: scene.data["so_" + k_][i_l] for k_ in SelfOpponents.PACE_KEYS})
                        else:
                            # (11-16) --self-opp: a scene is replayed with the scripted driver it was taken with (scenes come
                            # from races without a copy, below); `SelfOpponents.after` has drawn this race already
                            drv.opp.on[oi_] = False
                            drv.opp.obs.reset_rows(oi_)
                    if g_l.numel():
                        Dd = scene.data
                        obs.scans[g_l] = Dd["pol_scans"][i_l]
                        obs.rel[g_l] = Dd["pol_rel"][i_l]; obs.rel_v[g_l] = Dd["pol_rel_v"][i_l]
                        obs.cmd_d[g_l] = Dd["pol_cmd_d"][i_l]; obs.cmd_v[g_l] = Dd["pol_cmd_v"][i_l]
                        obs.plan_xy[g_l] = Dd["pol_plan_xy"][i_l]; obs.plan_v[g_l] = Dd["pol_plan_v"][i_l]
                        if pc_on:
                            obs.rel_psi[g_l] = Dd["pol_rel_psi"][i_l]; obs.prev_ok[g_l] = Dd["pol_prev_ok"][i_l]
                        if pp_on:
                            obs.pp[g_l] = Dd["pol_pp"][i_l]
                        r_ = env.last_result
                        r_.imu[lid[g_l]] = Dd["pol_imu"][i_l][:, None, :].to(r_.imu.dtype)
                        if args.memory and reenc is not None and reenc.get("memory_start") == "zero":
                            # (recipe) never an old policy's memory: the scene starts a lap early so this policy makes its own
                            obs.mem_h[g_l] = 0.0
                        elif args.memory:
                            obs.mem_h[g_l] = Dd["pol_mem"][i_l]      # what the car knew then is part of the moment
                        if epi_kept:
                            # (12-01, recipe reencounter.memory_start "kept") ... and its store of the episode's decisions
                            obs.epi.restore(g_l, Dd["pol_epi_e"][i_l], Dd["pol_epi_t0"][i_l], Dd["pol_epi_t"][i_l])
                        if aux_seen is not None:                 # and which boxes it had passed by then
                            aux_seen[g_l] = Dd["aux_seen"][i_l]; aux_prev_ds[g_l] = Dd["aux_prev_ds"][i_l]
                            aux_prev_pos[g_l] = Dd["aux_prev_pos"][i_l]
                        if two:
                            obs.prev_branch[g_l] = Dd["pol_branch"][i_l]
                        if intent_on:                            # the intent it held then, with what was left of the hold
                            obs.intent_z[g_l] = Dd["pol_intent_z"][i_l]; obs.intent_left[g_l] = Dd["pol_intent_left"][i_l]
                        if hold:                                 # a scene starts with a plan of its own
                            hold_left[g_l] = 0
                        if roll_on:
                            roll_full[g_l] = True
                        if cm_on:                                # (11-25) the scene's last plan is a promise (restored above)
                            cm_gate.scene(g_l)
                    # 2. hard contacts of this decision (a car's only if the reward charges for it)
                    hd = (env.sim.contact_counts[lid, 3:6] - hard0).clamp_min(0).float()
                    hd[:, 2] = hd[:, 2] * ((out["car_charged"] > 0) if args.car_fault else (pr.seen_t <= SEEN_S + PS.DT)).float()
                    hit = (hd.sum(1) > 0) & ~out["restarted"]
                    hit_take = (hd[:, scene_kinds] > 0).any(1) & ~out["restarted"]
                    near_ev = torch.zeros_like(hit)
                    if near_on:
                        # (11-24) a near miss with the other car: the bodies within 10 cm, or a hard brake of ours with it
                        # close ahead -- no car contact in the decision
                        v_drop = st_me[:, dyn.IVX] - env.sim.state[lid, dyn.IVX].float()
                        near_ev = (((drv.near_gap < 0.10) | ((v_drop >= 0.35) & near_ahead))
                                   & ((env.sim.contact_counts[lid, 2] - c_car0) <= 0) & ~out["restarted"] & ~hit)
                        n_near += int(near_ev[ordm].sum())
                        n_near_gap += int((near_ev & (drv.near_gap < 0.10))[ordm].sum())
                        hit_take = hit_take | near_ev
                    # 3. a scene from every one outside a scene episode: the state `lag` decisions earlier in the same episode
                    take = hit_take & ~in_rep0 & (since >= lag_lo) & (cool >= lag_hi) & (upd >= args.scene_from)
                    if drv.opp is not None and not scene_copies:
                        # (11-16) no scene from a race a copy drives in: the copy's own inputs and memory are not in a scene
                        take = take & ~drv.opp.on[opp_index[others[:, 0]]]
                    if reenc is not None:
                        cum_prog += out["progress"]; sc_prog += out["progress"]
                    if reenc is not None and bool(take.any()):
                        # (recipe) a re-encounter scene: from about a lap before the contact -- the newest state of this episode
                        # with the contact's place at least a lap + lap_back_m ahead (a contact in the first lap: the episode's
                        # oldest state kept) -- run with the memory at zero through the contact's place to the next approach
                        rows_ = torch.nonzero(take)[:, 0]
                        kind_ = hd[rows_].argmax(1)
                        if near_on:
                            kind_ = torch.where(near_ev[rows_] & ~(hd[rows_][:, scene_kinds] > 0).any(1), torch.full_like(kind_, 3), kind_)
                        L_ = pr.goal.lap[env.sim.tid[lid[rows_]]].float()
                        need_ = L_ + float(reenc["lap_back_m"])
                        E_ = list(lap_hist)
                        far_pick = torch.full_like(rows_, -1); old_pick = torch.full_like(rows_, -1)
                        for e_i in range(len(E_)):                   # oldest first
                            same_ = E_[e_i]["p1_ep"][rows_] == ep_n[rows_]
                            far_ = same_ & ((cum_prog[rows_] - E_[e_i]["p1_cum"][rows_]) >= need_)
                            far_pick = torch.where(far_, torch.full_like(far_pick, e_i), far_pick)       # ends at the newest
                            old_pick = torch.where(same_ & (old_pick < 0), torch.full_like(old_pick, e_i), old_pick)
                        pick_ = torch.where(far_pick >= 0, far_pick, old_pick)
                        RE["taken_lap"] += int((far_pick >= 0).sum()); RE["taken_first_lap"] += int(((far_pick < 0) & (old_pick >= 0)).sum())
                        RE["taken_none"] += int((pick_ < 0).sum())
                        for e_i in pick_[pick_ >= 0].unique().tolist():
                            m_ = pick_ == e_i
                            r_ = rows_[m_]
                            new_ = {key: val[r_] for key, val in E_[e_i].items()}
                            new_["hit_kind"] = kind_[m_]
                            # [m] from the scene's start to the next approach: to the contact, a lap on, 4 m before the place
                            new_["d_next"] = (cum_prog[r_] - E_[e_i]["p1_cum"][r_]) + L_[m_] - 4.0
                            if epi_kept:                       # (12-01) the store as it stood then: the scene starts with it
                                epi_snap_into(new_, r_)
                            scene.add(new_)
                        cool[rows_] = 0
                        sc_new += torch.bincount(kind_[pick_ >= 0], minlength=NK).float()
                    elif bool(take.any()):
                        rows_ = torch.nonzero(take)[:, 0]
                        k_ = torch.randint(lag_lo, lag_hi + 1, (rows_.numel(),), device=dev, generator=scene.gen)
                        k_ = torch.minimum(k_, since[rows_]).clamp(max=len(hist) - 1)
                        if args.scene_min_speed > 0:                 # the approach: the car's speed at the scene's moment
                            v_ = torch.stack([hist[-1 - int(kk)]["sim_state"][r_, 0, dyn.IVX] for r_, kk in zip(rows_.tolist(), k_.tolist())])
                            keep_ = v_.abs() >= args.scene_min_speed
                            rows_, k_ = rows_[keep_], k_[keep_]
                        kind_ = hd[rows_].argmax(1)
                        if near_on:                                  # a near miss without a hard contact: kind 3
                            kind_ = torch.where(near_ev[rows_] & ~(hd[rows_][:, scene_kinds] > 0).any(1), torch.full_like(kind_, 3), kind_)
                        for kk in k_.unique().tolist():
                            mk_ = k_ == kk
                            new_ = {key: val[rows_[mk_]] for key, val in hist[-1 - kk].items()}
                            new_["hit_kind"] = kind_[mk_]
                            scene.add(new_)
                        cool[rows_] = 0
                        sc_new += torch.bincount(kind_, minlength=NK).float()
                    if reenc is not None:
                        # (recipe) wedged: standing (< v_max) for still_s with a contact in the last contact_within_s -> a scene
                        # from the state this decision began from (the car already wedged), memory at zero like the others
                        _con = (env.sim.contact_counts[lid, 0:3] - con0).clamp_min(0).sum(1) > 0
                        since_con = torch.where(_con, torch.zeros_like(since_con), since_con + 1)
                        _ve = env.sim.state[lid, dyn.IVX].abs()
                        still_r = torch.where(_ve < (float(st_cfg["v_max"]) if st_cfg else 0.3), still_r + 1, torch.zeros_like(still_r))
                        if st_cfg:
                            _st_n = int(round(float(st_cfg["still_s"]) / PS.DT))
                            _cn_n = int(round(float(st_cfg["contact_within_s"]) / PS.DT))
                            st_take = ((still_r == _st_n) & (since_con <= _cn_n + _st_n) & ~in_rep0 & ~out["restarted"]
                                       & (cool >= lag_hi) & (upd >= args.scene_from) & ~take)
                            if drv.opp is not None and not scene_copies:
                                st_take = st_take & ~drv.opp.on[opp_index[others[:, 0]]]
                            if bool(st_take.any()) and len(hist) > 0:
                                r_ = torch.nonzero(st_take)[:, 0]
                                new_ = {key: val[r_] for key, val in hist[-1].items()}
                                new_["hit_kind"] = torch.full((r_.numel(),), stuck_kind, dtype=torch.long, device=dev)
                                new_["d_next"] = torch.full((r_.numel(),), float("nan"), device=dev)
                                if epi_kept:
                                    epi_snap_into(new_, r_)
                                scene.add(new_)
                                cool[r_] = 0
                                sc_new[stuck_kind] += float(r_.numel())
                                RE["taken_stuck"] += int(r_.numel())
                    # 4. how the scene episodes go
                    rep_hit |= hit & in_rep0
                    ended_ = out["restarted"] & in_rep0
                    if bool(ended_.any()):
                        g_e = torch.nonzero(ended_).flatten()           # learner i drives race i (checked at the start)
                        s_e = scene.cur[g_e]; ok_e = s_e >= 0
                        k_e = scene.data["hit_kind"][s_e[ok_e]].long()  # what the scene was taken for: wall, box, car
                        if reenc is not None:
                            # (recipe) did a re-encounter scene reach the next approach; did a wedged one get going (moved_m)
                            dn_ = scene.data["d_next"][s_e[ok_e]]
                            pg_ = sc_prog[g_e[ok_e]]
                            fin_ = torch.isfinite(dn_)
                            RE["ended_reenc"] += int(fin_.sum()); RE["reached_next"] += int((fin_ & (pg_ >= dn_)).sum())
                            if stuck_kind is not None:
                                sk_ = k_e == stuck_kind
                                RE["ended_stuck"] += int(sk_.sum())
                                RE["moved_stuck"] += int((sk_ & (pg_ >= float(st_cfg["moved_m"]))).sum())
                        sc_end_kind += torch.bincount(k_e, minlength=NK)
                        sc_hit_kind += torch.bincount(k_e[rep_hit[g_e][ok_e]], minlength=NK)
                        scene.report(g_e, rep_hit[g_e])
                    sc_dec += int(in_rep0.sum()); sc_end += int(ended_.sum()); sc_end_hit += int((ended_ & rep_hit).sum())
                    rep_hit &= ~out["restarted"]
                since = torch.where(out["restarted"], torch.zeros_like(since), since + 1)
                if reenc is not None:                             # (recipe) a new episode: its own track count and number
                    _rs = out["restarted"]
                    cum_prog = torch.where(_rs, torch.zeros_like(cum_prog), cum_prog)
                    sc_prog = torch.where(_rs, torch.zeros_like(sc_prog), sc_prog)
                    ep_n = ep_n + _rs.long()
                    still_r = torch.where(_rs, torch.zeros_like(still_r), still_r)
                    since_con = torch.where(_rs, torch.full_like(since_con, 10 ** 6), since_con)
                if stall_on:
                    _ve = env.sim.state[lid, dyn.IVX].abs()
                    still_n = torch.where(out["restarted"] | (_ve >= 0.3), torch.zeros_like(still_n), still_n + 1)
                if args.stuck_noise > 0:                          # the progress ring; a restart begins it again
                    _rs = out["restarted"]
                    prog_hist[:, _rs] = 0.0
                    prog_hist[prog_i % STUCK_K] = out["progress"]
                    prog_i += 1
                    prog_n = torch.where(_rs, torch.zeros_like(prog_n), (prog_n + 1).clamp(max=STUCK_K))
                    stuck_now = (prog_n >= STUCK_K) & (prog_hist.sum(0) < STUCK_M)
                if online_on:                                     # where the box-free cars drive, per 0.25 m of lap
                    # (own names: `_w` and friends are read by the closures above, e.g. priv_h's box columns)
                    onl_free = ~(env.procedural.p_sid[lid] >= 0).any(1)
                    if scene is not None:
                        onl_free = onl_free & ~scene.in_replay[lid // env.M]
                    onl_t = env.sim.tid[lid]
                    onl_L = pr.goal.lap[onl_t]
                    onl_i = onl_t * ONL_NB + (torch.remainder(onl_L - pr.d_prev, onl_L) / ONL_BIN).long().clamp(0, ONL_NB - 1)
                    onl_f = onl_free.float()
                    onl_w.index_add_(0, onl_i, onl_f)
                    onl_xy.index_add_(0, onl_i, env.sim.state[lid, :2].float() * onl_f[:, None])
                if args.noise_corr > 0 or stall_on:
                    eps_n = torch.where(out["restarted"][:, None], torch.randn_like(eps_n), eps_n)
                if gsde_on:                                       # (12-01) a new episode (a scene's start too): a new draw of W
                    gsde_Z = torch.where(out["restarted"][:, None, None],
                                         torch.randn(gsde_Z.shape, device=dev, generator=gsde_gen), gsde_Z)
                if corr_on:                                       # (12-01 night) explore corr: a new w per episode / scene
                    corr_W = torch.where(out["restarted"][:, None, None],
                                         torch.randn(corr_W.shape, device=dev, generator=corr_gen), corr_W)
                cool += 1
                if tailc:
                    ii_ = PT_IDX.to(dev)
                    PTS.append(torch.stack([xw_[:, ii_], yw_[:, ii_]], -1)); PVS.append(p["pv"].clone())
                if remover is not None:
                    was = remover.removed.clone()
                    remover.step()
                    n_removed += int((remover.removed & ~was).sum())
                if restarter is not None:
                    n_restarted += restarter.step()
                if hold:
                    hold_left = torch.where(out["restarted"], torch.zeros_like(hold_left), hold_left)
            S.append(s); X.append(sc); PV.append(pv_); U.append(u_keep); LP.append(lp); V.append(v); VT.append(v_true)
            FM.append(newp.float())
            if gsde_on:
                PHI.append(phi_keep)
            R.append(out["reward"]); D.append(out["restarted"].float())
            if args.car_fault:
                n_fault += float(out["car_charged"][ordm].sum())
            for k in ("lap", "shaping", "contact"):
                stats[k] += out[k]
            if ww_on:
                ww_acc += torch.stack([-out["wrong_way"], out["ww_hit"], out["ww_m"]], 0)
            stats["plan_hit_cost"] += out["plan_hit_price"]
            stats["plan_hit"] += out["plan_hit"]
            sp = env.sim.state[lid, dyn.IVX].abs()
            speed_sum += sp; stop_sum += (sp < 0.3).float()
        with torch.no_grad():
            v_last = critic(obs.scans, obs.state(), priv_h())
        t_roll = time.time() - tr0
        if dist is not None:
            norm_merge(nsnap)
        car_cost = None
        t_car = time.time()
        if car_on:
            # (11-24) --plan-car-cost: every decision's plan against the other car's true next second, now that it is known --
            # the last decisions compare only the points inside this rollout (the pose after its last decision included), so
            # each reward is final before GAE reads it; every process alone, no collective
            with torch.no_grad():
                _os = env.sim.state[others[:, 0]].float()
                _co, _so = torch.cos(_os[:, 2]), torch.sin(_os[:, 2])
                _ok = (~env.sim.absent[others[:, 0]]) if getattr(env.sim, "absent_any", False) else torch.ones(Bl, dtype=torch.bool, device=dev)
                OP_ = torch.stack(CQ["op"] + [torch.stack([_os[:, 0], _os[:, 1], _os[:, 2], _os[:, dyn.IVX] * _co - _os[:, dyn.IVY] * _so,
                                                           _os[:, dyn.IVX] * _so + _os[:, dyn.IVY] * _co], 1)])     # (T+1, Bl, 5)
                OR_ = torch.stack(CQ["op_rem"] + [pr.goal.remaining(_os[:, :2], env.sim.tid[lid])])
                OK_ = torch.stack(CQ["op_ok"] + [_ok])
                ME_ = torch.stack(CQ["me"])                                                                         # (T, Bl, 11, 6)
                brk_ = (torch.stack(D) > 0) | ((OP_[1:, :, :2] - OP_[:-1, :, :2]).norm(dim=-1) > 2.0)   # a restart / put elsewhere
                KN_ = torch.stack(CQ["know"]); LP_ = pr.goal.lap[torch.stack(CQ["tid"])].float()
                cc_ = {k_: [] for k_ in ("price", "charged", "first", "n_ok", "gap0")}
                mr_ = {k_: [] for k_ in ("ahead", "now", "want")}                 # (11-25) the moving-car read, same geometry
                for c0_ in range(0, Bl, 256):                                     # bounded memory: 256 cars at a time
                    c_ = slice(c0_, min(Bl, c0_ + 256))
                    o_ = PCC.plan_car_cost(torch, ME_[:, c_, :, 0:2], ME_[:, c_, :, 2], ME_[:, c_, :, 3:5], ME_[:, c_, :, 5],
                                           OP_[:, c_, :2], OP_[:, c_, 2], OP_[:, c_, 3:5], OR_[:, c_], OK_[:, c_], brk_[:, c_],
                                           KN_[:, c_], LP_[:, c_], car_kofs, car_w, car_dims[0], car_dims[1],
                                           margin=args.plan_car_margin)
                    for k_ in cc_:
                        cc_[k_].append(o_[k_])
                    m_ = PCC.moving_read(torch, ME_[:, c_, :, 0:2], ME_[:, c_, :, 2], OP_[:, c_, :2], OP_[:, c_, 2], OK_[:, c_],
                                         brk_[:, c_], car_kofs, car_dims[0], car_dims[1], margin=args.plan_car_margin)
                    for k_ in mr_:
                        mr_[k_].append(m_[k_])
                    del m_
                cc_ = {k_: torch.cat(v_, 1) for k_, v_ in cc_.items()}
                mr_ = {k_: torch.cat(v_, 1) for k_, v_ in mr_.items()}
                car_cost = pr.contact_scale * args.plan_car_cost * cc_["price"] / T_REF                          # (T, Bl) [laps]
                if cc_on:                                                    # (11-26) --contact-cond: each decision's c
                    car_cost = car_cost * torch.stack(CCV)
                if pg_on:
                    # (11-25) --plan-grad-cost's record, flat like the update's batch (t Bl + b): the other car at every plan
                    # point's time and the one before, which points are compared (prefix, knowable), our car at the decision
                    # (x, y, heading, distance to go), the track, a car 0-4 m ahead (|lateral| < 1 m, our frame), the plan-car
                    # cost charged, and the driven plan's points (the decode check)
                    if car_kofs != list(range(1, PS.N_STEP + 1)):
                        raise SystemExit("--plan-grad-cost: the plan's points are not 0.1 s apart")
                    _lp = PG.later_poses(OP_[..., :2], OP_[..., 2], OR_, OK_, brk_, KN_, car_kofs)
                    _me0 = ME_[:, :, 0]
                    _d0 = OP_[:T, :, :2] - _me0[..., :2]
                    _c0, _s0 = torch.cos(_me0[..., 2]), torch.sin(_me0[..., 2])
                    _lon, _lat = _d0[..., 0] * _c0 + _d0[..., 1] * _s0, -_d0[..., 0] * _s0 + _d0[..., 1] * _c0
                    NT_ = T * Bl
                    PGD = {"op_xy": _lp["xy"].reshape(NT_, -1, 2), "op_psi": _lp["psi"].reshape(NT_, -1),
                           "op_xy_prev": _lp["xy_prev"].reshape(NT_, -1, 2), "op_rem_prev": _lp["rem_prev"].reshape(NT_, -1),
                           "ok": _lp["ok"].reshape(NT_, -1), "me0": _me0[..., [0, 1, 2, 5]].reshape(NT_, 4),
                           "tid": torch.stack(CQ["tid"]).reshape(-1), "lap": LP_.reshape(-1),
                           "rel": (OK_[:T] & (_lon > 0.0) & (_lon <= 4.0) & (_lat.abs() < 1.0)).reshape(-1),
                           "ovl": (cc_["price"] > 0).reshape(-1),
                           "drv": ME_[:, :, 1:, :3].reshape(NT_, PS.N_STEP, 3)}
                    del _lp, _me0, _d0, _c0, _s0, _lon, _lat
                del OP_, OR_, OK_, ME_, o_
                # the log's numbers (the ordinary races): decisions with the other car knowable and ahead along the track, of
                # them the plans charged, by the copy's pace
                P_ = torch.stack(CQ["pace"])
                ah_ = KN_ & (cc_["gap0"] > 0.0) & ordm[None]
                ch_ = cc_["charged"] & ah_
                bk_ = (P_ < 0.7, (P_ >= 0.7) & (P_ < 0.9), P_ >= 0.9)
                # the share of the cost the rollout's last decisions miss (they compare only the points inside it), estimated
                # from the complete decisions: where their first charged point falls
                full_ = cc_["charged"] & (cc_["n_ok"] == PS.N_STEP)
                mk_ = torch.stack([(car_cost * (full_ & (cc_["first"] == k_))).sum() for k_ in range(1, PS.N_STEP + 1)])
                fk_ = (mk_ / mk_.sum().clamp_min(1e-12)).tolist()
                car_st = {"n": float(ah_.sum()), "hit": float(ch_.sum()), "nb": [float((ah_ & b_).sum()) for b_ in bk_],
                          "hb": [float((ch_ & b_).sum()) for b_ in bk_], "cost": float(car_cost[:, ordm].sum()),
                          "fire": float(cc_["charged"][:, ordm].sum()),
                          "tail": sum(sum(fk_[m_:]) for m_ in range(1, PS.N_STEP)) / T}
                # (11-25) a car 0.5-4 m ahead (|lateral| < 1 m): plans through its spot NOW that stay clear of where it really
                # goes (`plan_car_cost.moving_read`) -- what a plan behind a moving car should do; by the copy's pace
                am_ = mr_["ahead"] & ordm[None]
                wm_ = mr_["want"] & am_; nm_ = mr_["now"] & am_
                car_st.update(mv_n=float(am_.sum()), mv_w=float(wm_.sum()), mv_now=float(nm_.sum()),
                              mv_nb=[float((am_ & b_).sum()) for b_ in bk_], mv_wb=[float((wm_ & b_).sum()) for b_ in bk_],
                              mv_nowb=[float((nm_ & b_).sum()) for b_ in bk_])
                if pc_on:
                    # the clearance input there: its smallest of the 10 [m], median / p10 by pace; the share at 'far' (3 m: no
                    # car predicted there, or no previous plan)
                    _cm = torch.stack(PCL).float().amin(-1) * PC_SCALE                 # (T, Bl)
                    _q = lambda x_, f_: float(torch.quantile(x_, f_)) if x_.numel() else None
                    car_st.update(pc_p50=[_q(_cm[am_ & b_], 0.5) for b_ in bk_], pc_p10=[_q(_cm[am_ & b_], 0.1) for b_ in bk_],
                                  pc_all_p50=_q(_cm[am_], 0.5), pc_all_p10=_q(_cm[am_], 0.1),
                                  pc_far=float(((_cm >= 3.0 - 1e-4) & am_).sum()) / max(1.0, float(am_.sum())))
                    del _cm
                del mr_, am_, wm_, nm_
                del KN_, LP_, brk_
                if taps:                                             # the live view: this rollout's plan-car cost, per tapped car
                    _cc = (-car_cost[:, tap_rows]).cpu().numpy()
                    for k_, tp_ in enumerate(taps):
                        tp_.settle(_cc[:, k_])
        t_car = time.time() - t_car                                # (the floats above have synchronised the GPU)
        # GAE; a restart (episode end) cuts the trace and bootstraps from the value before it
        V_ = torch.stack(V); R_ = torch.stack(R); D_ = torch.stack(D); FM_ = torch.stack(FM)
        if car_cost is not None:
            R_ = R_ - car_cost
        adv = torch.zeros_like(R_); gae = torch.zeros(Bl, device=dev)
        E_ = torch.stack(HE) if hce_on else None               # (11-26) --hard-contact-ends: done, terminal value 0
        for t in reversed(range(T)):
            v_next = v_last if t == T - 1 else V_[t + 1]
            v_next = torch.where(D_[t] > 0, V_[t], v_next)
            if E_ is not None:
                v_next = torch.where(E_[t] > 0, torch.zeros_like(v_next), v_next)
            delta = R_[t] + args.gamma * v_next - V_[t]
            # inside a held plan the trace runs on undiscounted by lambda: a plan's advantage is all it drove, then
            # lambda from the next plan on
            lam_t = args.lam if t == T - 1 else torch.where(FM_[t + 1] > 0, torch.full_like(gae, args.lam), torch.ones_like(gae))
            gae = delta + args.gamma * lam_t * (1.0 - (D_[t] if E_ is None else torch.maximum(D_[t], E_[t]))) * gae
            adv[t] = gae
        ret = adv + V_
        cm_log = {}
        if cm_on:
            # (11-25) --commit-plan's numbers, this process's ordinary races: the promise's gap at its 0.5 s point (the new plan's
            # point 4) and its 1.0 s point (point 9) where charged, as drawn and for the mean plan; the cost against the lap
            # reward; honesty -- plan point k against where the car really was k decisions later (no restart between); the
            # noise in metres (drawn - mean plan) at 0.5 / 1.0 s
            with torch.no_grad():
                OKc = torch.stack(CM["ok"]) & ordm[None]
                DPc, DVc, DPMc = torch.stack(CM["dp"]), torch.stack(CM["dv"]), torch.stack(CM["dpm"])
                _q = lambda x_, f_: float(torch.quantile(x_.float(), f_)) if x_.numel() else None
                for nm_, j_ in (("05", 3), ("10", 8)):
                    x_, xm_ = DPc[..., j_][OKc], DPMc[..., j_][OKc]
                    cm_log.update({f"cm_dev{nm_}_p50": _q(x_, 0.5), f"cm_dev{nm_}_p90": _q(x_, 0.9),
                                   f"cm_mdev{nm_}_p50": _q(xm_, 0.5), f"cm_mdev{nm_}_p90": _q(xm_, 0.9)})
                cm_log["cm_dv10_p50"] = _q(DVc[..., 8][OKc], 0.5)
                cm_log["cm_ok_share"] = float(OKc.float().sum()) / max(1.0, float(T * n_ord))
                _cs = float(torch.stack(CM["cost"])[:, ordm].sum()); _csm = float(torch.stack(CM["costm"])[:, ordm].sum())
                _lap = float(stats["lap"][ordm].sum())
                _mins = T * PS.DT * n_ord / 60.0
                cm_log.update(cm_cost_per_min=_cs / _mins, cm_cost_mean_per_min=_csm / _mins,
                              cm_cost_share=(_cs / _lap) if _lap > 0 else None, cm_cost_mean_share=(_csm / _lap) if _lap > 0 else None)
                PTS_, PTM_, XY_ = torch.stack(CM["pts"]), torch.stack(CM["ptm"]), torch.stack(CM["xy"])
                cs_ = torch.cumsum((D_ > 0).long(), 0)
                for k_ in (5, 10):
                    if k_ >= T:
                        continue
                    before_ = torch.cat([torch.zeros(1, Bl, dtype=cs_.dtype, device=dev), cs_[:T - k_ - 1]], 0)
                    clean_ = ((cs_[k_ - 1:T - 1] - before_) == 0) & ordm[None]
                    e_ = (PTS_[:T - k_, :, k_ - 1] - XY_[k_:]).norm(dim=-1)[clean_]
                    em_ = (PTM_[:T - k_, :, k_ - 1] - XY_[k_:]).norm(dim=-1)[clean_]
                    nm_ = f"{k_:02d}"
                    cm_log.update({f"cm_honest{nm_}_p50": _q(e_, 0.5), f"cm_honest{nm_}_p90": _q(e_, 0.9),
                                   f"cm_mhonest{nm_}_p50": _q(em_, 0.5)})
                nz_ = (PTS_ - PTM_)[:, ordm].norm(dim=-1)
                cm_log.update(cm_noise05=float(nz_[..., 4].pow(2).mean().sqrt()), cm_noise10=float(nz_[..., 9].pow(2).mean().sqrt()))
                cm_log["cm_off_p99"] = _q(torch.stack(CM["off"])[:, ordm], 0.99)
                del OKc, DPc, DVc, DPMc, PTS_, PTM_, XY_, cs_, nz_
        pg_adv_share = None
        if pg_on and car_cost is not None:
            # (11-25) how much of the advantages' spread the plan-car cost makes: GAE of that reward part alone with a zero
            # value (an approximation -- the critic's share of it is ignored), its variance against the advantages'
            with torch.no_grad():
                _ac = PG.gae_zero_baseline(-car_cost, D_, args.gamma, args.lam)
                _fm = FM_ > 0
                pg_adv_share = float(_ac[_fm].var() / adv[_fm].var().clamp_min(1e-12))
                del _ac, _fm
        if args.dump_rollout:
            import numpy as np
            os.makedirs(args.dump_rollout, exist_ok=True)
            f16 = lambda a: a.cpu().numpy().astype(np.float16)
            np.savez_compressed(os.path.join(args.dump_rollout, f"u{upd}.npz"),
                                u=torch.stack(U)[:, :, rl_idx].cpu().numpy(), adv=adv.cpu().numpy(), v=V_.cpu().numpy(),
                                v_last=v_last.cpu().numpy(), r=R_.cpu().numpy(), done=D_.cpu().numpy().astype(np.uint8),
                                boxes=f16(torch.stack(PV)[:, :, _P0:_P0 + _w]), gamma=args.gamma, lam=args.lam,
                                lim_scalars=np.array([lim.s_max, lim.sv_max, lim.a_acc, lim.a_brake, lim.wheelbase, lim.lr]),
                                lim_v_grid=lim.v_grid.cpu().numpy(), lim_k_tyre=lim.k_tyre.cpu().numpy(),
                                **{k: torch.stack(v_).cpu().numpy() for k, v_ in DMP.items()})
        if pred_on:
            # (11-24) --pred-opp's targets: where the other car really was k = 1..10 decisions after each decision, in our car's
            # frame at that decision; a step counts if no restart (ours, or the other car put elsewhere) came in between, it
            # is inside the rollout, the car is there and within --pred-range of us
            P_, O_, OK_ = torch.stack(PRP), torch.stack(PRO), torch.stack(PROK)
            jmp_ = torch.zeros(T, Bl, dtype=torch.bool, device=dev)
            jmp_[:-1] = (O_[1:] - O_[:-1]).norm(dim=-1) > 2.0
            brk_ = ((D_ > 0) | jmp_).long(); cb_ = torch.cumsum(brk_, 0)
            PT_ = torch.zeros(T, Bl, PRED_N, 2, device=dev); PM_ = torch.zeros(T, Bl, PRED_N, dtype=torch.bool, device=dev)
            c_, s_ = torch.cos(P_[..., 2]), torch.sin(P_[..., 2])
            for k_ in range(1, PRED_N + 1):
                if k_ >= T:
                    break
                d_ = O_[k_:] - P_[:T - k_, :, :2]
                rel_ = torch.stack([d_[..., 0] * c_[:T - k_] + d_[..., 1] * s_[:T - k_],
                                    -d_[..., 0] * s_[:T - k_] + d_[..., 1] * c_[:T - k_]], -1)
                before_ = torch.cat([torch.zeros(1, Bl, dtype=cb_.dtype, device=dev), cb_[:T - k_ - 1]], 0)
                ok_ = ((cb_[k_ - 1:T - 1] - before_) == 0) & OK_[k_:] & (rel_.norm(dim=-1) <= args.pred_range)
                PT_[:T - k_, :, k_ - 1] = rel_; PM_[:T - k_, :, k_ - 1] = ok_
            bPT, bPM, bPVIS = PT_.reshape(T * Bl, PRED_N, 2), PM_.reshape(T * Bl, PRED_N), torch.stack(PRV).reshape(-1)
            if pred_smooth:
                # (11-25) --pred-smooth: the pose now -- where the other car is at the decision and its heading, in our frame
                d0_ = O_ - P_[..., :2]
                r0_ = torch.stack([d0_[..., 0] * c_ + d0_[..., 1] * s_, -d0_[..., 0] * s_ + d0_[..., 1] * c_], -1)
                bPZ = torch.cat([r0_, (torch.stack(PRH) - P_[..., 2])[..., None]], -1).reshape(T * Bl, 3)
                bPZM = (OK_ & (r0_.norm(dim=-1) <= args.pred_range)).reshape(-1)
                del d0_, r0_
            del P_, O_, OK_, PT_, PM_, jmp_, brk_, cb_
        bS, bX, bPV, bU, bVT = torch.cat(S), torch.cat(X), torch.cat(PV), torch.cat(U), torch.cat(VT)
        bPHI = torch.cat(PHI) if gsde_on else None              # (12-01 review) (T Bl, hidden) gSDE: the features as driven
        PHI.clear()
        bPCL = torch.cat(PCL) if pc_on else None               # (T Bl, PC_N): the trunk's clearance inputs as driven
        # (11-25) (T Bl, PRED_IN): the prediction as the trunk read it at the rollout. Until 11-25 the update fed the trunk the
        # head's prediction made again -- by a head its own optimizer moves every minibatch (`pred_step`), so the policy's
        # input drifted from the one its actions were drawn with
        bPIN = torch.cat(PIN) if pred_on else None
        drift_box = {"on": False}                              # the epochs: how far a recomputed prediction input would be
        bLP, bA, bR, bV = torch.stack(LP).reshape(-1), adv.reshape(-1), ret.reshape(-1), V_.reshape(-1)
        bFM = FM_.reshape(-1)                                  # the policy learns from the decisions it made
        N = bS.shape[0]
        if args.memory:
            # whole sequences of `mem_chunk` decisions per car, replayed from the state each began with; a restart inside
            # one clears the state for the decisions after it
            Lc = T if args.mem_chunk_rollout else args.mem_chunk; nC = T // Lc
            bHM, bD = torch.cat(HM), D_.reshape(-1)
            bAX = torch.cat(AX) if aux_on else None
            bEPE = torch.cat(EPE) if epi_on else None              # (11-30) each decision's episode number / index
            bEPT = torch.cat(EPT) if epi_on else None
            bEPW = torch.cat(EPW) if epi_wg else None              # (12-01) ... and the slot it wrote
            tt = torch.arange(nC * Lc, device=dev).view(nC, Lc)
            seq_idx = (tt[:, :, None] * Bl + torch.arange(Bl, device=dev)[None, None, :]).permute(1, 0, 2).reshape(Lc, nC * Bl)

        # (11-24) --dist-world: exactly MB minibatches on every process, whatever its number of cars -- each minibatch
        # all-reduces its gradients, and `chunk` gives fewer than MB for some sizes (race32a: 304 and 208 sequences gave 31
        # and 30 for MB 32 when the horizon went to K = 4, and rank 1 left the epochs while rank 0 was still all-reducing).
        # One process: `chunk` as before
        split_mb = (lambda t_: t_.tensor_split(MB)) if dist is not None else (lambda t_: t_.chunk(MB))

        def batches():
            if args.memory:
                for sq in split_mb(torch.randperm(seq_idx.shape[1], device=dev)):
                    yield seq_idx[:, sq]
            else:
                for mb_ in split_mb(torch.randperm(N, device=dev)):
                    yield mb_

        def heads_on(fc, mb_):
            if gsde_on:
                # (12-01 review) the gSDE std from the features the rollout drew the decision with (`Actor2.gsde_phi_fixed`);
                # the mean is made again as for every other output
                actor.gsde_phi_fixed = bPHI[mb_]
                try:
                    return (*actor.heads(fc), mb_, fc)
                finally:
                    actor.gsde_phi_fixed = None
            if not two:
                return (*actor.heads(fc), mb_, fc)
            # the plan each decision drove, and the choice's logits for its probability
            means_, aux_box["logits"], ls_, vh_ = actor.all_heads(fc)
            return means_[torch.arange(mb_.numel(), device=dev), bBR[mb_]], ls_, vh_, mb_, fc

        def lvl0(s_):
            """--line-shifts: the same inputs with the level in force set to 0 (the state's last inputs: one-hot, hold left)"""
            s0_ = s_.clone(); K_ = actor.pace_levels
            s0_[:, -(K_ + 1):-1] = 0.0; s0_[:, -(K_ + 1)] = 1.0
            return s0_

        def actor_on(sel):
            if not args.memory:
                if line_on:
                    with torch.no_grad():
                        aux_box["fc0"] = actor.features(bX[sel], lvl0(bS[sel]))
                f_ = actor.features(bX[sel], bS[sel])
                aux_box["a1"] = actor.trunk_a1 if intent_on else None    # (11-26) --intent-trunk: the plan under z runs from it
                return heads_on(f_, sel)
            mb_ = sel.reshape(-1)
            f = actor.features(bX[mb_], bS[mb_]).view(sel.shape[0], sel.shape[1], -1)
            hs_pre = None
            if prev_mem is None:
                h = h0 = bHM[sel[0]]
            elif epi_wg and prev_epi is not None:              # (12-01) the prefix's states too: what its decisions wrote
                h0, hs_pre = mem_prefix_seq(actor.mem_cell, *prev_mem, sel[0] % Bl, bHM[sel[0]])
                h = h0
            else:
                h = h0 = mem_prefix(actor.mem_cell, *prev_mem, sel[0] % Bl, bHM[sel[0]])
            hs_ = []
            for i in range(sel.shape[0]):
                if i > 0:
                    # after a restart: the state the next decision was driven from -- zero, or a scene's memory
                    h = torch.where(bD[sel[i - 1]][:, None] > 0, bHM[sel[i]], h)
                h = actor.mem_cell(f[i], h)
                hs_.append(h)
            # (11-14) what `remember` does after the GRU, once over the whole sequence instead of per step: the same
            # numbers, ~10 fewer kernel launches per step forward and backward in the update's 128-step loop
            hcat_ = torch.cat(hs_, 0); fflat_ = f.reshape(-1, f.shape[-1])
            r_epi = None
            if epi_on:
                # (11-30) the stored decisions' read, again: the store as the rollout left it (it does not move during the
                # update), each decision masked to its own episode and to slots >= `exclude` decisions before it -- the
                # slots it read in the rollout. The gradient reaches the query (the encoder, the GRU), the keys' and
                # values' maps and the age tables; the stored numbers carry none
                cars_ = sel[0] % Bl
                q_in_ = torch.cat([f[..., :ENC_OUT], hcat_.view(sel.shape[0], sel.shape[1], -1)], -1)
                e_rd = obs.epi.e[cars_]
                if epi_wg:
                    # (2026-12-01, recipe memory.write_grad) the slots this sequence wrote -- the rollout's decisions and the
                    # replayed prefix's -- read as the values made again now ([scan encoding, the GRU state after it], with
                    # their gradient), so a later read's loss reaches what was stored; a slot overwritten since keeps its own
                    ep_c, t_c = obs.epi.ep[cars_], obs.epi.t[cars_]
                    w_ = [(q_in_, bEPW[sel], bEPE[sel], bEPT[sel])]
                    if hs_pre is not None:
                        pW_, pE_, pT_ = prev_epi
                        q_pre_ = torch.cat([prev_mem[0][:, cars_, :ENC_OUT].to(hs_pre.dtype), hs_pre], -1)
                        w_.insert(0, (q_pre_, pW_[:, cars_], pE_[:, cars_], pT_[:, cars_]))
                    vals_, ii_, jj_ = [], [], []
                    for q_w, sl_, ee_, tt_ in w_:
                        cc_ = torch.arange(len(cars_), device=dev)[None, :].expand_as(sl_)
                        ok_ = (ep_c[cc_, sl_] == ee_) & (t_c[cc_, sl_] == tt_)
                        vals_.append(q_w[ok_]); ii_.append(cc_[ok_]); jj_.append(sl_[ok_])
                    e_rd = e_rd.index_put((torch.cat(ii_), torch.cat(jj_)), torch.cat(vals_).to(e_rd.dtype))
                    epw_n[0] += float(sum(int(v_.shape[0]) for v_ in vals_)); epw_n[1] += float(sum(int(s_.numel()) for _, s_, _, _ in w_))
                r_epi, _ = actor.epi_read(q_in_, e_rd, obs.epi.ep[cars_], obs.epi.t[cars_], bEPE[sel], bEPT[sel],
                                          chunk=args.epi_chunk)
                r_epi = r_epi.reshape(-1, r_epi.shape[-1])
            pin_ = None
            if pred_on:
                # (11-24) the head's prediction (its own weights carry the gradient, `pred_step`); the trunk reads it detached
                aux_box["pred_q"], aux_box["pred_pose"] = actor.pred_q(bX[mb_], fflat_, hcat_, pose=True)
                pin_ = bPIN[mb_]                                   # (11-25) stored: the rollout's, not the moved head's
            pc_ = bPCL[mb_] if pc_on else None                 # (11-25) stored: the head moves during the update, the input must not
            fc = (actor.mem_trunk(fflat_, hcat_, pin_, pc_, epi=r_epi) if actor.mem_front else fflat_ + actor.mem_out(hcat_))
            aux_box["a1"] = actor.trunk_a1 if intent_on else None        # (11-26) --intent-trunk: the plan under z runs from it
            if pred_on and drift_box["on"] and not two:
                # (11-25) what the update read before 11-25 -- the prediction made again by the head as it is now, on the
                # memory as it is now -- against the stored one: the inputs' gap and the log-probability's (same weights)
                with torch.no_grad():
                    rec_ = actor.pred_feed(aux_box["pred_q"])
                    pfd.append(float((rec_ - pin_).abs().mean())); pfd_p.append(float((rec_[:, 0] - pin_[:, 0]).abs().mean()))
                    ls_ = actor.eff_log_std().expand(mb_.numel(), -1)
                    fu_ = bFULL[mb_] if roll_on else None
                    fr_ = actor.mem_trunk(fflat_, hcat_, rec_, pc_); a1r_ = actor.trunk_a1
                    if intent_on:
                        m_rec_ = actor.intent_mean(actor.pi(fr_), bZI[mb_], a1=a1r_)
                        m_fc_ = actor.intent_mean(actor.pi(fc), bZI[mb_], a1=aux_box["a1"])
                    else:
                        m_rec_, m_fc_ = actor.pi(fr_), actor.pi(fc)
                    dl_ = (lp_scored(bU[mb_], m_rec_, ls_, fu_) - lp_scored(bU[mb_], m_fc_, ls_, fu_)).abs()
                    del fr_, a1r_, m_rec_, m_fc_
                    pdl.append(float(dl_.mean())); pdl90.append(float(torch.quantile(dl_.float(), 0.9)))
                    pdlc.append(float((dl_ > math.log(1.0 + args.clip)).float().mean()))
                    del rec_, ls_, dl_
            if line_on:
                # the plan this state would draw at level 0: the same memory (it went through the levels actually held), the
                # level input set to 0 -- what a level's plan is measured against
                with torch.no_grad():
                    if actor.mem_front:                            # the inputs are the scan's code and the state: swap the state
                        f0_ = torch.cat([fflat_[:, :fflat_.shape[1] - bS.shape[1]], actor.norm(lvl0(bS[mb_]))], 1)
                        aux_box["fc0"] = actor.mem_trunk(f0_, hcat_, pin_, pc_, epi=r_epi)
                    else:
                        aux_box["fc0"] = actor.features(bX[mb_], lvl0(bS[mb_])) + actor.mem_out(hcat_)
            if aux_on or memv_on:
                # the read-outs' own replay: the same memory on features it cannot move (the LiDAR part stays the policy's)
                hs = actor.memory_alone(f, h0, bD[sel], bHM[sel])
                if aux_on:
                    aux_box["pred"] = actor.aux_read(hs)
                if memv_on:
                    aux_box["v"] = actor.vmem_read(hs)[:, 0]
            return heads_on(fc, mb_)

        pe5, pe10, pauc, ploss = [], [], [], []                     # --pred-opp: errors at 0.5 / 1.0 s [m], 'visible' AUC, loss
        pfd, pfd_p, pdl, pdl90, pdlc = [], [], [], [], []           # (11-25) a recomputed prediction input's drift, per minibatch
        pzz = []                                                    # its zig-zag against the realised paths [deg] per decision

        def pred_step(mb_):
            """(11-24) --pred-opp: one step of the prediction head's own optimizer on this minibatch -- Huber on the positions
            (/ PRED_SCALE, the steps that count), BCE on 'visible'; every process steps every minibatch (all-reduced)"""
            q_ = aux_box["pred_q"]
            pts_ = q_[:, :2 * PRED_N].reshape(-1, PRED_N, 2)
            m_p = bPM[mb_].float()
            lpos_ = (nn.functional.smooth_l1_loss(pts_, bPT[mb_] / PRED_SCALE, reduction="none").sum(-1) * m_p).sum() / m_p.sum().clamp_min(1.0)
            lvis_ = nn.functional.binary_cross_entropy_with_logits(q_[:, -1], bPVIS[mb_].float())
            lpose_ = 0.0
            if pred_smooth:
                # (11-25) the pose now: where the integrated path starts (the points fix its shape; this its start, and the
                # heading of a car standing still)
                z_, m0_ = aux_box["pred_pose"], bPZM[mb_].float()
                l0_ = nn.functional.smooth_l1_loss(z_[:, :2] / PRED_SCALE, bPZ[mb_, :2] / PRED_SCALE, reduction="none").sum(-1)
                lh_ = 1.0 - torch.cos(z_[:, 2] - bPZ[mb_, 2])
                lpose_ = ((PRED_W_POSE * l0_ + PRED_W_HEAD * lh_) * m0_).sum() / m0_.sum().clamp_min(1.0)
            gs_ = torch.autograd.grad(lpos_ + lvis_ + lpose_, pred_params, allow_unused=True)
            for p_, g_ in zip(pred_params, gs_):
                p_.grad = g_ if g_ is not None else torch.zeros_like(p_)
            dist_grads(pred_params)
            nn.utils.clip_grad_norm_(pred_params, args.max_grad)
            opt_pred.step()
            for p_ in pred_params:
                p_.grad = None
            with torch.no_grad():
                ploss.append(float(lpos_ + lvis_ + lpose_))
                err_ = (pts_ * PRED_SCALE - bPT[mb_]).norm(dim=-1)
                full_ = bPVIS[mb_] & bPM[mb_].all(1)                 # 'visible' and the whole realised second known
                if bool(full_.any()):
                    pzz.append(pred_zigzag(pts_[full_] * PRED_SCALE, bPT[mb_][full_]))
                for k_, lst_ in ((4, pe5), (9, pe10)):
                    ok_ = bPM[mb_][:, k_]
                    if bool(ok_.any()):
                        lst_.append(float(err_[ok_, k_].median()))
                y_ = bPVIS[mb_]; n1_ = int(y_.sum()); n0_ = y_.numel() - n1_
                if n1_ > 0 and n0_ > 0:
                    rk_ = q_[:, -1].float().argsort().argsort().float()
                    pauc.append(float((rk_[y_].sum() - n1_ * (n1_ - 1) / 2) / (n1_ * n0_)))

        actor.train(); critic.train()
        kls, cfs, vls, els, cls_, ce5 = [], [], [], [], [], []
        lfs, lfd = [], []                                          # --line-shifts: a level's plan end, off its offset / moved
        ce10, tr_ratio = [], []
        als, aac, aac_far, alo, sms, mvs, akn, aauc = [], [], [], [], [], [], [], []
        aux_box = {}
        g_split = {"policy": [], "speed": [], "value": []}
        if dist is not None:
            ss_ = dist_sum(bFM.sum(), bR.numel(), bR.sum(), bR.pow(2).sum())
            dist_w = float(bFM.sum()) / float(ss_[0]); n_all = float(ss_[0])
            r_mu = ss_[2] / ss_[1]; r_sd = (ss_[3] / ss_[1] - r_mu * r_mu).clamp_min(1e-12).sqrt()
        if memv_on:
            bRn = ((bR - bR.mean()) / bR.std().clamp_min(1e-6) if dist is None else
                   (bR - float(r_mu)) / max(float(r_sd), 1e-6))
        if two:
            bBR = torch.cat(BR)
        if pace_on:
            bPD, bPI, bCAP = torch.cat(PD), torch.cat(PI), torch.cat(CAPL)
        if intent_on:
            bZD, bZI = torch.cat(ZD), torch.cat(ZI)
        if roll_on:
            bFULL = torch.cat(FULL)
        if known_on:
            bKZ = torch.cat(KZ)
        if tailc:
            bV0, bD0, bST0 = torch.cat(V0), torch.cat(D0), torch.cat(ST0)
            bPTS, bPVS = torch.cat(PTS), torch.cat(PVS)
            NB = bV0.shape[0]
            # a decision has a next plan to learn from unless it is the rollout's last or its car restarted in it
            c_ok = torch.ones(NB, dtype=torch.bool, device=dev); c_ok[-Bl:] = False
            c_ok &= D_.reshape(-1) <= 0
            if args.tail_target == "driven":
                # where the car was k x 0.1 s after each decision (k = 1..10): the state k decisions later, unless the car
                # restarted in between or the rollout ended first
                S_ = bST0.view(T, Bl, -1); Dn_ = (D_ > 0).long(); cs_ = torch.cumsum(Dn_, 0)
                DRV = torch.zeros(T, Bl, PS.N_STEP, 2, device=dev); DRVV = torch.zeros(T, Bl, PS.N_STEP, device=dev)
                DRVM = torch.zeros(T, Bl, PS.N_STEP, dtype=torch.bool, device=dev)
                for k_ in range(1, PS.N_STEP + 1):
                    if k_ >= T:
                        break
                    DRV[:T - k_, :, k_ - 1] = S_[k_:, :, 0:2]; DRVV[:T - k_, :, k_ - 1] = S_[k_:, :, dyn.IVX]
                    before_ = torch.cat([torch.zeros(1, Bl, dtype=cs_.dtype, device=dev), cs_[:T - k_ - 1]], 0)
                    DRVM[:T - k_, :, k_ - 1] = (cs_[k_ - 1:T - 1] - before_) == 0     # no restart in decisions t .. t+k-1
                bDRV, bDRVV, bDRVM = DRV.reshape(NB, PS.N_STEP, 2), DRVV.reshape(NB, PS.N_STEP), DRVM.reshape(NB, PS.N_STEP)
                c_ok = bDRVM[:, 1]                                  # at least the 0.2 s point is known
                del DRV, DRVV, DRVM, S_
        pg_log = {}
        if pg_on:
            # (11-25) --plan-grad-cost: the stored record of every decision (`PGD`, the seen boxes), and the terms on a set of
            # rows for pre-tanh outputs (all 20; differentiable when they carry a gradient)
            bPGB = [torch.cat([b_[j_] for b_ in PGB]) for j_ in range(5)] if pg_box else None
            KP_ = PS.N_STEP

            def pg_terms(a_raw, rows):
                px, py, ppsi = PG.decode(a_raw, bV0[rows], bD0[rows], bST0[rows], lim, bCAP[rows] if pace_on else None)
                n_r = px.shape[0]
                with torch.no_grad():
                    tid_ = PGD["tid"][rows]
                    rem_ = pr.goal.remaining(torch.stack([px, py], -1).reshape(-1, 2), tid_.repeat_interleave(KP_)).view(n_r, KP_)
                    me0_ = PGD["me0"][rows]
                    gate_ = PG.fault_gate(me0_[:, :2], me0_[:, 2], me0_[:, 3], torch.stack([px, py], -1), ppsi, rem_,
                                          PGD["op_xy_prev"][rows], PGD["op_rem_prev"][rows], PGD["lap"][rows])
                    cmask_ = PGD["ok"][rows] & gate_
                z_ = px.sum(-1) * 0.0
                f_ = torch.zeros(n_r, dtype=torch.bool, device=dev)
                o_ = {"cmask": cmask_}
                if pg_w[0] > 0:
                    o_["cost_car"], o_["near_car"], o_["hard_car"] = PG.car_term(
                        px, py, ppsi, PGD["op_xy"][rows], PGD["op_psi"][rows], cmask_, pg_wk, car_dims[0], car_dims[1],
                        args.plan_car_margin, pg_s[0])
                else:
                    o_["cost_car"], o_["near_car"], o_["hard_car"] = z_, f_, f_
                # --plan-grad-guard car: walls and boxes priced only where the car term is on (the raw share is logged)
                gd_ = o_["near_car"] if args.plan_grad_guard == "car" else torch.ones_like(f_)
                if pg_w[1] > 0:
                    cw_, nw_, kw_ = PG.wall_term(px, py, ppsi, tid_, pg_field, pg_P8, pg_wk, pg_m[0], pg_s[1])
                    o_["cost_wall"], o_["near_wall"], o_["hard_wall"], o_["near_wall_all"] = cw_ * gd_, nw_ & gd_, kw_ & gd_, nw_
                else:
                    o_["cost_wall"], o_["near_wall"], o_["hard_wall"], o_["near_wall_all"] = z_, f_, f_, f_
                o_["cost_box"], o_["near_box"], o_["hard_box"], o_["near_box_all"] = z_, f_, f_, f_
                if pg_box:
                    bm_ = bPGB[4][rows]
                    hb_ = torch.nonzero(bm_.any(1))[:, 0]                 # only the rows with a seen box in reach
                    if hb_.numel():
                        g_ = lambda a_: a_[rows][hb_]
                        cb_, nb_, kb_ = PG.box_term(px[hb_], py[hb_], ppsi[hb_], g_(bPGB[0]), g_(bPGB[1]), g_(bPGB[2]),
                                                    g_(bPGB[3]), g_(bPGB[4]), pg_P8, pg_wk, car_dims[0], car_dims[1], pg_m[1], pg_s[2])
                        gb_ = gd_[hb_]
                        o_["cost_box"] = z_.index_add(0, hb_, cb_ * gb_)
                        o_["near_box"] = f_.index_put((hb_,), nb_ & gb_)
                        o_["hard_box"] = f_.index_put((hb_,), kb_ & gb_)
                        o_["near_box_all"] = f_.index_put((hb_,), nb_)
                o_["cost"] = pg_w[0] * o_["cost_car"] + pg_w[1] * o_["cost_wall"] + pg_w[2] * o_["cost_box"]
                return o_

            # the rollout's own mean plans, every decision (no gradient): how often each term is there, and the decode check
            with torch.no_grad():
                bMN = torch.cat(MN)
                acc_ = collections.defaultdict(float)
                fm_all = bFM > 0
                for c0_ in range(0, N, 8192):
                    r_ = torch.arange(c0_, min(N, c0_ + 8192), device=dev)
                    o_ = pg_terms(bMN[r_], r_)
                    fm_ = fm_all[r_]
                    for k_ in ("car", "wall", "box"):
                        acc_["cost_" + k_] += float((o_["cost_" + k_] * fm_).sum())
                        acc_["near_" + k_] += float((o_["near_" + k_] & fm_).sum())
                        acc_["hard_" + k_] += float((o_["hard_" + k_] & fm_).sum())
                    acc_["know_pts"] += float((o_["cmask"].any(1) & fm_).sum())
                    acc_["near_wall_all"] += float((o_["near_wall_all"] & fm_).sum())
                    acc_["near_box_all"] += float((o_["near_box_all"] & fm_).sum())
                    acc_["ovl"] += float((PGD["ovl"][r_] & fm_).sum())
                    acc_["rel"] += float((PGD["rel"][r_] & fm_).sum())
                    acc_["n"] += float(fm_.sum())
                    del o_
                # the update's decode against the env's: the driven actions (first step with its noise) decoded here vs the
                # points the rollout drove (world x, y, heading)
                r_ = torch.arange(0, min(N, 4096), device=dev)
                dx_, dy_, dp_ = PG.decode(bU[r_], bV0[r_], bD0[r_], bST0[r_], lim, bCAP[r_] if pace_on else None)
                _dr = PGD["drv"][r_]
                pg_dec_err = float(torch.maximum((torch.stack([dx_, dy_], -1) - _dr[..., :2]).norm(dim=-1),
                                                 (dp_ - _dr[..., 2]).abs()).max())
                del bMN, dx_, dy_, dp_, _dr
                nn_pg = max(acc_["n"], 1.0)
                pg_log = {"pg_dec_err": pg_dec_err, "pg_adv_var_share": pg_adv_share,
                          "pg_rel_dec_share": acc_["rel"] / nn_pg, "pg_overlap_cost_share": acc_["ovl"] / nn_pg,
                          "pg_car_gated_share": acc_["know_pts"] / nn_pg,
                          "pg_near_wall_all": acc_["near_wall_all"] / nn_pg, "pg_near_box_all": acc_["near_box_all"] / nn_pg,
                          **{f"pg_{a_}_{k_}": acc_[f"{a_}_{k_}"] / nn_pg for a_ in ("cost", "near", "hard") for k_ in ("car", "wall", "box")}}
            pg_meas = collections.defaultdict(list)                    # this update's measured minibatches
        if term_on:
            # (11-26) --term-split: warm-up rollouts only leave the memory prefix (--mem-prev) for the next; the last is measured
            if upd < args.updates:
                if args.mem_prev > 0:
                    K_ = min(args.mem_prev, T)
                    idx_ = torch.arange((T - K_) * Bl, T * Bl, device=dev)
                    with torch.no_grad():
                        pF_ = torch.cat([actor.features(bX[c_], bS[c_]).half() for c_ in idx_.split(8192)]).view(K_, Bl, -1)
                    prev_mem = (pF_, bHM[idx_].view(K_, Bl, -1).clone(), D_[T - K_:].clone())
                print(f"[plan_rl] --term-split: warm-up rollout {upd - args.update_offset} ({t_roll:.0f} s)", flush=True)
                S.clear(); X.clear()
                bS = bX = bPV = bU = bVT = bLP = bA = bR = bV = bFM = bPHI = None
                torch.cuda.empty_cache()
                continue
            from . import term_split as TS
            with torch.no_grad():
                R_con_ = torch.stack(TSR["con"]) - (car_cost if car_cost is not None else 0.0)
                last_in_ = (obs.scans, obs.state(), priv_h())
            S.clear(); X.clear()
            TS.measure(actor=actor, critic=critic, pol_params=pol_params, batches=batches, actor_on=actor_on, lp_scored=lp_scored,
                       bX=bX, bS=bS, bPV=bPV, bU=bU, bFM=bFM, bA=bA, V_ckpt=V_, v_last_ckpt=v_last, R_all=R_,
                       R_lap=torch.stack(TSR["lap"]), R_con=R_con_, D=D_, FM=FM_, box_ds=torch.stack(TSR["ds"]),
                       box_live=torch.stack(TSR["live"]), box_pos=torch.stack(TSR["pos"]), last_inputs=last_in_,
                       gamma=args.gamma, lam=args.lam, steps=args.term_split_steps, out_path=args.term_split,
                       info={"ckpt": f"{args.init} (update {args.update_offset})", "warm": args.term_split_warm})
            return
        if args.dump_rollout:
            # the direction this rollout alone would push the actor (no step is made): the policy loss of the first pass
            # (ratio 1, advantage normalised over the whole rollout), its gradient through the steering mean, the speed
            # mean and the noise sizes kept apart. Rollouts are independent, so the cosine between two of them is the
            # share of one rollout's push that is signal.
            pr_ = [p_ for p_ in actor.parameters() if p_.requires_grad]
            gsum = {k_: [torch.zeros_like(p_) for p_ in pr_] for k_ in ("steer", "speed", "std")}
            nF = bFM.sum().clamp_min(1.0); muA = (bA * bFM).sum() / nF
            bAn = (bA - muA) / (((bA - muA).pow(2) * bFM).sum() / nF).sqrt().add(1e-8)
            for sel in batches():
                mean, log_std, _, mb, _ = actor_on(sel) if v2 else (*actor(bX[sel], bS[sel]), None, sel, None)
                w_ = bAn[mb] * bFM[mb] / nF
                ii_ = rl_idx if tailc else torch.arange(PS.ACT_DIM, device=dev)
                st_ = ii_ < PS.N_STEP
                um_, mm_, ls_ = bU[mb][:, ii_], mean[:, ii_], log_std[:, ii_]
                ls_parts = (("steer", tanh_logp(um_[:, st_], mm_[:, st_], ls_[:, st_].detach())),
                            ("speed", tanh_logp(um_[:, ~st_], mm_[:, ~st_], ls_[:, ~st_].detach())),
                            ("std", tanh_logp(um_, mm_.detach(), ls_)))
                for j_, (k_, lp_) in enumerate(ls_parts):
                    for a_, g_ in zip(gsum[k_], torch.autograd.grad(-(lp_ * w_).sum(), pr_, retain_graph=j_ < 2, allow_unused=True)):
                        if g_ is not None:
                            a_ += g_
                del mean, log_std, ls_parts, lp_, um_, mm_, ls_      # the graph goes before the next minibatch's is built
                aux_box.clear()
            names_ = [n_ for n_, p_ in actor.named_parameters() if p_.requires_grad]
            np.savez(os.path.join(args.dump_rollout, f"g{upd}.npz"), names=np.array(names_), sizes=np.array([p_.numel() for p_ in pr_]),
                     **{k_: torch.cat([a_.reshape(-1) for a_ in v_]).cpu().numpy() for k_, v_ in gsum.items()})
            print(f"[plan_rl] update {upd}: rollout + its policy gradient saved ({t_roll:.0f} s), no update made", flush=True)
            del gsum, bAn, w_
            bS = bX = bPV = bU = bVT = bLP = bA = bR = bV = bFM = bPHI = None   # the next rollout needs the room (7.5 GB card)
            torch.cuda.empty_cache()
            continue
        tu0 = time.time()
        # (11-16) also whenever there is no measurement yet: a fork (--update-offset) used to start with b_noise = nan, i.e. ONE
        # minibatch per actor step (64 steps in the first update instead of 4) until the next multiple of the probe period --
        # every fork's first update moved the policy KL 0.14-0.16 with 42-45 % clipped (kr26c/d u1001, kr26e3 u1476)
        if args.accum_actor_auto and not corr_frozen and ((upd - 1) % max(1, args.noise_probe_every) == 0 or math.isnan(b_noise)):
            # the policy gradient's noise scale on this rollout, at the policy that drove it (no step): per minibatch the
            # gradient of the policy loss at ratio 1 (advantage normalised per minibatch, as the epochs do), then
            # |G|^2 and tr(Sigma) from the minibatch gradients and their mean (two batch sizes), smoothed over updates
            pr_ = [p_ for p_ in pol_params if p_.requires_grad]
            gsum_, gs2_, nb_, bs_ = None, 0.0, 0, 0.0
            for sel in batches():
                mean, log_std, _, mb, _ = actor_on(sel) if v2 else (*actor(bX[sel], bS[sel]), None, sel, None)
                if intent_on:                                   # (11-26) the plan under the intent driven
                    mean = actor.intent_mean(mean, bZI[mb], a1=aux_box.get("a1"))
                # (11-22) what PPO scores -- under --plan-roll it read all 20 outputs, 18 of them without effect on a rolling
                # decision: the noise scale of roll29c-e was too high and the auto batch grew on it
                lp_ = lp_scored(bU[mb], mean, log_std, bFULL[mb] if roll_on else None)
                if intent_on:
                    lp_ = lp_ + IN.logp(actor.intent_logits_out, bZI[mb], bZD[mb], iEPS)
                m_ = bFM[mb]; n_ = m_.sum().clamp_min(1.0); a_ = bA[mb]; mu_ = (a_ * m_).sum() / n_
                a_ = (a_ - mu_) / (((a_ - mu_).pow(2) * m_).sum() / n_).sqrt().add(1e-8)
                g_ = torch.autograd.grad(-(lp_ * a_ * m_).sum() / n_, pr_, allow_unused=True)
                g_ = torch.cat([(x_ if x_ is not None else torch.zeros_like(p_)).reshape(-1) for x_, p_ in zip(g_, pr_)])
                gsum_ = g_ if gsum_ is None else gsum_ + g_
                gs2_ += float(g_.pow(2).sum()); nb_ += 1; bs_ += float(n_)
                del mean, log_std, lp_, g_
                aux_box.clear()
            if dist is None:
                bs_ /= nb_; bb_ = bs_ * nb_
                gb2_ = float((gsum_ / nb_).pow(2).sum()); gs2_ /= nb_
            else:
                # every process's minibatch gradients: the big batch = all decisions (weighted mean of the processes' means)
                gm_ = gsum_ / nb_ * dist_w
                dist.all_reduce(gm_)
                tt_ = dist_sum(gs2_, nb_, bs_)
                gb2_ = float(gm_.pow(2).sum()); gs2_ = float(tt_[0] / tt_[1]); bs_ = float(tt_[2] / tt_[1]); bb_ = n_all
                del gm_
            G2_ = (bb_ * gb2_ - bs_ * gs2_) / (bb_ - bs_); tr_ = (gs2_ - gb2_) / (1.0 / bs_ - 1.0 / bb_)
            ns_ema = (G2_, tr_) if ns_ema is None else (0.9 * ns_ema[0] + 0.1 * G2_, 0.9 * ns_ema[1] + 0.1 * tr_)
            b_noise = ns_ema[1] / ns_ema[0] if ns_ema[0] > 0 else float("inf")
            k_ = 1
            bstep_ = bb_ / MB                                   # decisions in one minibatch step (all processes)
            if args.accum_auto_frac > 0:
                while k_ * 2 <= MB and k_ * 2 * bstep_ <= args.accum_auto_frac * b_noise:
                    k_ *= 2
            else:
                while k_ * 2 <= MB and k_ * bstep_ < b_noise:
                    k_ *= 2
            if args.accum_ratchet:
                k_ = max(k_, args.accum_actor)
            if upd < args.auto_hold:                            # --auto-hold: measured, not applied yet
                k_ = args.accum_actor
            args.accum_actor = k_
            del gsum_
        acc_i = 0
        if trk is not None:
            th_prev = trk_flat(); th_start = th_prev.clone()
            T_ = {k_: [] for k_ in ("step_norm", "grad_norm", "clip_coef")}
            for k_ in trk:
                T_[f"step_{k_}"] = []; T_[f"grad_{k_}"] = []
            T_terms = {}
        drift_box["on"] = True                                 # (11-25) measured in the epochs only
        for ep in range(args.epochs):
            pg_mi = 0                                          # --plan-grad-cost: the minibatch's number in the epoch
            for sel in batches():
                pg_mi += 1
                aux_g = None
                if v2:
                    mean, log_std, v_hat, mb, f_heads = actor_on(sel)
                    el = (v_hat - bVT[mb]).pow(2).mean()
                    if intent_on:                              # (11-26) the plan under the intent driven; pi_high's logits
                        mean = actor.intent_mean(mean, bZI[mb], a1=aux_box.get("a1"))
                        lg_z = actor.intent_logits_out
                else:
                    mb = sel
                    mean, log_std = actor(bX[mb], bS[mb])
                    el = torch.zeros((), device=dev)
                if known_on:                                       # the rows drawn in the known zone: scored as they were drawn
                    log_std = torch.cat([torch.where(bKZ[mb], log_std[:, 0].clamp_min(kn_logstd), log_std[:, 0])[:, None],
                                         log_std[:, 1:]], 1)      # (not in place: autograd needs the column it read)
                lp = lp_scored(bU[mb], mean, log_std, bFULL[mb] if roll_on else None)
                if two:
                    lp = lp + branch_p(aux_box["logits"])[torch.arange(mb.numel(), device=dev), bBR[mb]].log()
                if pace_on:
                    lp = lp + torch.where(bPD[mb], actor.pace_p(actor.pace_logits_out).gather(1, bPI[mb][:, None])[:, 0].log(),
                                          torch.zeros_like(lp))
                if intent_on:                                  # log pi_high(z | h) at the draws (the mixture scored)
                    lp = lp + IN.logp(lg_z, bZI[mb], bZD[mb], iEPS)
                if line_on:
                    # --line-follow: a level's plan ends its offset across the level-0 plan's heading at the 1 s end
                    # the level the plan was drawn under is the one in the state it read: a level picked at a decision enters
                    # the state at the next one (its logits come from this decision's features), so bPI there is one ahead
                    lv_ = bS[mb][:, -(actor.pace_levels + 1):-1].argmax(1)
                    nz_ = lv_ != 0
                    if bool(nz_.any()):
                        m0_ = actor.pi(aux_box["fc0"][nz_]).detach()
                        pz_ = PS.roll(torch.tanh(mean[nz_]), bV0[mb][nz_], bD0[mb][nz_], lim)
                        p0_ = PS.roll(torch.tanh(m0_), bV0[mb][nz_], bD0[mb][nz_], lim)
                        ps0_ = p0_["psi"][:, -1]
                        dl_ = (-(pz_["x"][:, -1] - p0_["x"][:, -1]) * torch.sin(ps0_)
                               + (pz_["y"][:, -1] - p0_["y"][:, -1]) * torch.cos(ps0_))
                        # a car that barely moves cannot end 0.6 m aside: the offset in full from 2 m of path in the second
                        L1_ = torch.hypot(p0_["x"][:, 1:] - p0_["x"][:, :-1], p0_["y"][:, 1:] - p0_["y"][:, :-1]).sum(1)
                        tg_ = actor.line_dy[lv_[nz_]] * (L1_ / 2.0).clamp(max=1.0)
                        lf_ = nn.functional.smooth_l1_loss(dl_, tg_, beta=0.1)
                        loss_line = args.line_follow * lf_
                        with torch.no_grad():
                            lfs.append(float((dl_ - tg_).abs().median())); lfd.append(float((dl_ * tg_.sign()).median()))
                    else:
                        loss_line = torch.zeros((), device=dev)
                if pred_on:
                    pred_step(mb)
                ratio = (lp - bLP[mb]).exp()
                m_ = bFM[mb]; n_ = m_.sum().clamp_min(1.0)
                a_ = bA[mb]; mu_ = (a_ * m_).sum() / n_
                a_ = (a_ - mu_) / (((a_ - mu_).pow(2) * m_).sum() / n_).sqrt().add(1e-8)
                pl = -(torch.min(ratio * a_, ratio.clamp(1 - args.clip, 1 + args.clip) * a_) * m_).sum() / n_
                vl = 0.5 * (critic(bX[mb], bS[mb], bPV[mb]) - bR[mb]).pow(2).mean()
                loss = pl + args.vf_coef * vl + args.vest_coef * el
                terms_ = {"policy": pl, "vest": args.vest_coef * el}
                if intent_on and args.intent_ent > 0:
                    # (11-26) pi_high's entropy at the draws, normalised as the policy loss is (per decision)
                    ent_z = (IN.entropy(lg_z) * bZD[mb].float() * m_).sum() / n_
                    loss = loss - args.intent_ent * ent_z
                    terms_["intent_ent"] = -args.intent_ent * ent_z
                if line_on:
                    loss = loss + loss_line
                    terms_["line"] = loss_line
                if memv_on:
                    lmv = (aux_box["v"] - bRn[mb]).pow(2).mean()
                    loss = loss + args.mem_value * lmv
                    terms_["memv"] = args.mem_value * lmv
                    mvs.append(float(lmv.detach()))
                if args.grad_split and args.memory and v2 and ep == 0:
                    for k_, l_ in (("policy", pl), ("speed", args.vest_coef * el)) + ((("value", args.mem_value * lmv),) if memv_on else ()):
                        g_split[k_].append(torch.cat([g_.reshape(-1) for g_ in torch.autograd.grad(l_, list(actor.gru.parameters()), retain_graph=True)]))
                if tailc:
                    # (가): this decision's plan, its first step as driven, its tail from the output layer on features it
                    # does not move, laid where the car was -- against the next decision's plan for the same moments
                    ok_ = c_ok[mb]
                    if bool(ok_.any()):
                        mb_c = mb[ok_]
                        fh_ = (f_heads[ok_] * tail_alpha + f_heads[ok_].detach() * (1.0 - tail_alpha) if args.tail_trunk
                               else f_heads[ok_].detach())     # same values; only tail_alpha of the gradient reaches the trunk
                        tail_mean = (actor.all_heads(fh_)[0][torch.arange(mb_c.numel(), device=dev), bBR[mb_c]]
                                     if two else actor.pi(fh_))      # the plan that was driven
                        if intent_on and aux_box.get("a1") is not None:
                            # (11-26) --intent-trunk: the trunk run under its intent, the gradient into the shared weights as
                            # above (tail_alpha / none); its vector learns the forecast
                            fz_ = actor.trunk_z(aux_box["a1"][ok_], bZI[mb_c])
                            tail_mean = actor.plan_out(fz_ * tail_alpha + fz_.detach() * (1.0 - tail_alpha) if args.tail_trunk
                                                       else fz_.detach(), bZI[mb_c])
                        elif intent_on:                           # (11-26) under its intent (its vector learns the forecast)
                            tail_mean = actor.intent_mean(tail_mean, bZI[mb_c])
                        a_c = torch.where((gm_all if grow_on else rl_mask)[None, :], torch.tanh(bU[mb_c]), torch.tanh(tail_mean))
                        pc_ = PS.roll(a_c, bV0[mb_c], bD0[mb_c], lim, bCAP[mb_c] if pace_on else None)
                        xw_c, yw_c, _ = plan_world(pc_, bST0[mb_c])
                        ii_ = PT_IDX.to(dev)
                        pts_c = torch.stack([xw_c[:, ii_], yw_c[:, ii_]], -1)
                        if args.tail_target == "driven":
                            tgt, tgv, vm_ = bDRV[mb_c], bDRVV[mb_c], bDRVM[mb_c][:, 1:].float()
                            lpos = nn.functional.smooth_l1_loss(pts_c[:, 1:], tgt[:, 1:], reduction="none").sum(-1)
                            lv = nn.functional.smooth_l1_loss(pc_["pv"][:, 1:], tgv[:, 1:], reduction="none")
                            lc = ((lpos + lv) * vm_).sum() / vm_.sum().clamp_min(1.0)
                            with torch.no_grad():
                                for k_, lst_ in ((4, ce5), (9, ce10)):     # the 0.5 s / 1.0 s point beside the driven path
                                    ok5_ = bDRVM[mb_c][:, k_]
                                    if bool(ok5_.any()):
                                        lst_.append(float((pts_c[ok5_, k_] - tgt[ok5_, k_]).norm(dim=-1).median()))
                        else:
                            tgt, tgv = bPTS[mb_c + Bl], bPVS[mb_c + Bl]
                            lpos = nn.functional.smooth_l1_loss(pts_c[:, 1:], tgt[:, :-1], reduction="none").sum(-1)
                            lv = nn.functional.smooth_l1_loss(pc_["pv"][:, 1:], tgv[:, :-1], reduction="none")
                            lc = (lpos + lv).mean()
                            ce5.append(float((pts_c[:, 5] - tgt[:, 4]).norm(dim=-1).median()))
                        loss = loss + args.tail_consistency * lc
                        terms_["tail"] = args.tail_consistency * lc
                        cls_.append(float(lc.detach()))
                        if args.tail_trunk and ep == 0 and len(tr_ratio) < 4:
                            # how hard the tail pulls on the shared weights next to the policy (11-14: the speed estimate's
                            # trunk gradient was 18x the policy's and set Adam's step size there)
                            sh_ = [p_ for n_, p_ in actor.named_parameters() if p_.requires_grad and n_.startswith(("enc.", "trunk.", "gru."))]
                            gp_ = torch.autograd.grad(pl, sh_, retain_graph=True, allow_unused=True)
                            gt_ = torch.autograd.grad(args.tail_consistency * lc, sh_, retain_graph=True, allow_unused=True)
                            nrm_ = lambda gs: float(torch.sqrt(sum((g_.pow(2).sum() for g_ in gs if g_ is not None), torch.zeros((), device=dev))))
                            tr_ratio.append(nrm_(gt_) / max(nrm_(gp_), 1e-12))
                if pg_on:
                    # (11-25) --plan-grad-cost: this minibatch's plans from the mean outputs (all 20), priced against the record;
                    # LAMBDA x the mean over the decisions made joins the actor's loss -- its gradient reaches every output
                    pgo_ = pg_terms(mean, mb)
                    mpg_ = bFM[mb]
                    cost_pg = (pgo_["cost"] * mpg_).sum() / n_
                    if ep == 0 and pg_mi <= args.plan_grad_measure:
                        # the separate gradients on the actor (one minibatch, before any all-reduce): PPO, the direct term by
                        # part, the tail loss, PPO of the decisions with a car 0-4 m ahead alone (same normalisation)
                        pp_ = [p_ for p_ in pol_params if p_.requires_grad]
                        gfl_ = lambda l_: PG.flat_norm(torch.autograd.grad(l_, pp_, retain_graph=True, allow_unused=True), pp_)
                        g_pl_ = gfl_(pl)
                        g_pg_ = torch.zeros_like(g_pl_)
                        for k_, w_ in (("car", pg_w[0]), ("wall", pg_w[1]), ("box", pg_w[2])):
                            c_ = w_ * (pgo_["cost_" + k_] * mpg_).sum() / n_
                            if w_ > 0 and float(c_.detach()) > 0:
                                g_k_ = gfl_(c_)
                                pg_meas["g_" + k_].append(float(g_k_.norm()))
                                g_pg_ = g_pg_ + g_k_
                                del g_k_
                            else:
                                pg_meas["g_" + k_].append(0.0)
                        npl_, npg_ = float(g_pl_.norm()), float(g_pg_.norm())
                        pg_meas["pl"].append(npl_); pg_meas["pg"].append(npg_)
                        if "tail" in terms_:
                            g_t_ = gfl_(terms_["tail"])
                            pg_meas["tail"].append(float(g_t_.norm()))
                            if npg_ > 0:
                                pg_meas["cos_tail"].append(float(nn.functional.cosine_similarity(g_pg_, g_t_, dim=0)))
                            del g_t_
                        if npg_ > 0:
                            pg_meas["cos_pl"].append(float(nn.functional.cosine_similarity(g_pg_, g_pl_, dim=0)))
                        rel_ = PGD["rel"][mb].float() * m_
                        pg_meas["rel_n"].append(float(rel_.sum() / n_))
                        if float(rel_.sum()) > 0 and npl_ > 0:
                            plr_ = -(torch.min(ratio * a_, ratio.clamp(1 - args.clip, 1 + args.clip) * a_) * rel_).sum() / n_
                            pg_meas["rel_g"].append(float(gfl_(plr_).norm()) / npl_)
                            del plr_
                        pg_meas["vec_pl"].append(g_pl_); pg_meas["vec_pg"].append(g_pg_)
                        if pg_cal:
                            # the first measurement sets LAMBDA: the direct term --plan-grad-ratio x PPO's (all processes)
                            t_ = dist_sum(npl_ if npg_ > 0 else 0.0, npg_)
                            if float(t_[1]) > 0 and float(t_[0]) > 0:
                                pg_lam = args.plan_grad_ratio * float(t_[0]) / float(t_[1]); pg_cal = False
                                print(f"[plan_rl] plan 직접 gradient: 첫 측정으로 람다 {pg_lam:.4g} (PPO gradient {float(t_[0]):.4g}, "
                                      f"직접 항 {float(t_[1]):.4g} -> {args.plan_grad_ratio:g}배)", flush=True)
                        del g_pl_, g_pg_
                    loss = loss + pg_lam * cost_pg
                    terms_["plangrad"] = pg_lam * cost_pg
                    pg_meas["loss"].append(float(cost_pg.detach()))
                    del pgo_
                if aux_on:
                    pa_all, ta_all = aux_box["pred"], bAX[mb]
                    pa = pa_all[:, :AUXB].reshape(-1, AUXK, len(PRIV_V2_PROP_KEYS)); ta = ta_all[:, :AUXB].reshape(-1, AUXK, len(PRIV_V2_PROP_KEYS))
                    m_p = ta[..., 0]
                    l_pres = nn.functional.binary_cross_entropy_with_logits(pa[..., 0], m_p)
                    l_pos = (nn.functional.smooth_l1_loss(pa[..., 1:], ta[..., 1:], reduction="none").sum(-1) * m_p).sum() / m_p.sum().clamp_min(1.0)
                    la = l_pres + l_pos
                    if aux_opp:
                        po_, to_ = pa_all[:, AUXB:], ta_all[:, AUXB:]
                        m_o = to_[:, 0]
                        lo = nn.functional.binary_cross_entropy_with_logits(po_[:, 0], m_o) + (
                            nn.functional.smooth_l1_loss(po_[:, 1:], to_[:, 1:], reduction="none").sum(-1) * m_o).sum() / m_o.sum().clamp_min(1.0)
                        la = la + lo
                        with torch.no_grad():
                            alo.append(float(lo))
                    if opt_aux is None:
                        loss = loss + args.mem_aux * la
                    else:                                       # stepped right after the policy's backward below
                        aux_g = torch.autograd.grad(args.mem_aux * la, aux_params, retain_graph=True, allow_unused=True)
                    with torch.no_grad():
                        als.append(float(la)); aac.append(float(((pa[..., 0] > 0).float() == m_p).float().mean()))
                        y0_ = m_p[:, 0] > 0.5                   # does the nearest-box 'present' output separate (AUC), not only its rate
                        n1_ = int(y0_.sum()); n0_ = y0_.numel() - n1_
                        if n1_ > 0 and n0_ > 0:
                            rk_ = pa[:, 0, 0].float().argsort().argsort().float()
                            aauc.append(float((rk_[y0_].sum() - n1_ * (n1_ - 1) / 2) / (n1_ * n0_)))
                        akn.append(float(m_p[:, 0].mean()))
                        far = m_p[:, 0] > 0.5
                        far = far & (ta[:, 0, 3] * 5.0 > 4.0)          # the nearest box 4-12 m away: mostly not yet seen up close
                        if bool(far.any()):
                            aac_far.append(float((pa[far, 0, 0] > 0).float().mean()))
                if args.smooth_reg > 0 and args.memory:
                    Ls_, ns_ = sel.shape
                    m0 = torch.tanh(mean[:, 0]).view(Ls_, ns_)
                    vv = bVT[mb].view(Ls_, ns_)
                    ok_s = 1.0 - bD[sel[:-1]]                       # no pair across a restart
                    jerk = vv[1:].pow(2) * (lim.sv_max * PS.DT) / lim.wheelbase * (m0[1:] - m0[:-1]) / 4.0
                    # Huber (11-10 test: squared, the mean was 5.7-7.6 -- reversals of ~0.2 in the action at 5-7 m/s -- and the
                    # first update's KL 0.20): linear past 4 m/s^2 so a few large reversals do not outweigh the policy's own loss
                    ls_ = (nn.functional.smooth_l1_loss(jerk, torch.zeros_like(jerk), reduction="none") * ok_s).sum() / ok_s.sum().clamp_min(1.0)
                    loss = loss + args.smooth_reg * ls_
                    sms.append(float(ls_.detach()))
                if trk is not None and ep == 0:
                    for k_, l_ in terms_.items():
                        if not l_.requires_grad:
                            continue
                        gs_ = torch.autograd.grad(l_, trk_p, retain_graph=True, allow_unused=True)
                        g_ = -torch.cat([(g1 if g1 is not None else torch.zeros_like(p_)).reshape(-1) for g1, p_ in zip(gs_, trk_p)])
                        e_ = T_terms.setdefault(k_, {"norm": [], "sum": torch.zeros_like(g_), **{d_: [] for d_ in trk}})
                        e_["norm"].append(float(g_.norm())); e_["sum"] += g_
                        for d_, v_ in trk.items():
                            e_[d_].append(float(g_ @ v_))
                        del gs_, g_
                if opt_c is not None:
                    # --accum-actor: the critic steps on this minibatch; the actor's gradient keeps adding up
                    if acc_i % args.accum_actor == 0:
                        opt.zero_grad(set_to_none=True)
                    opt_c.zero_grad(set_to_none=True)
                    loss.backward(); acc_i += 1
                    if aux_g is not None:
                        aux_step(aux_g)
                    dist_grads(critic.parameters())
                    nn.utils.clip_grad_norm_(list(critic.parameters()), args.max_grad)
                    opt_c.step()
                    if acc_i % args.accum_actor:
                        with torch.no_grad():
                            kls.append(float(((bLP[mb] - lp) * m_).sum() / n_))
                            cfs.append(float((((ratio - 1).abs() > args.clip).float() * m_).sum() / n_))
                            vls.append(float(vl)); els.append(float(el))
                        continue
                else:
                    if acc_i % args.accum == 0:
                        opt.zero_grad(set_to_none=True)
                    (loss / args.accum if args.accum > 1 else loss).backward(); acc_i += 1
                    if aux_g is not None:
                        aux_step(aux_g)
                    if acc_i % args.accum:
                        with torch.no_grad():
                            kls.append(float(((bLP[mb] - lp) * m_).sum() / n_))
                            cfs.append(float((((ratio - 1).abs() > args.clip).float() * m_).sum() / n_))
                            vls.append(float(vl)); els.append(float(el))
                        continue
                dist_grads(list(pol_params) + ([] if opt_c is not None else list(critic.parameters())))
                gn_all = nn.utils.clip_grad_norm_(list(pol_params) + ([] if opt_c is not None else list(critic.parameters())), args.max_grad)
                if trk is not None:
                    g_ = -torch.cat([(p_.grad if p_.grad is not None else torch.zeros_like(p_)).reshape(-1) for p_ in trk_p])
                    T_["grad_norm"].append(float(g_.norm())); T_["clip_coef"].append(min(1.0, args.max_grad / (float(gn_all) + 1e-6)))
                    for d_, v_ in trk.items():
                        T_[f"grad_{d_}"].append(float(g_ @ v_))
                opt.step()
                if trk is not None:
                    th_ = trk_flat(); dth = th_ - th_prev; th_prev = th_
                    T_["step_norm"].append(float(dth.norm()))
                    for d_, v_ in trk.items():
                        T_[f"step_{d_}"].append(float(dth @ v_))
                with torch.no_grad():
                    kls.append(float(((bLP[mb] - lp) * m_).sum() / n_))
                    cfs.append(float((((ratio - 1).abs() > args.clip).float() * m_).sum() / n_))
                    vls.append(float(vl)); els.append(float(el))
        t_upd = time.time() - tu0
        drift_box["on"] = False
        if gsde_refit:
            # (12-01 evening, the coordinator's choice) sigma once more, every entry the same, so the std is --std0 in root
            # mean square over EVERY state of the first rollout (its stored features) instead of the start line's: after the
            # first update (which scored the first rollout's actions with the sigma that drew them), before the second
            # rollout (drawn and scored with this one). The first update's own step on sigma is replaced. --dist-world: the
            # sums over every process
            _gs, _gn, _gm = gsde_fit_sigma(actor, bPHI, args.std0, dist)
            gsde_refit = False
            print(f"[plan_rl] gSDE sigma = {_gs:.4g} (모든 칸 같게, 다시 맞춤 -- 이제 학습만): 첫 롤아웃 상태 {_gn:.0f}개"
                  f"{'(모든 프로세스)' if dist is not None else ''}의 |phi|^2 평균 {_gm:.3g}에서 표준편차 {args.std0:g}(제곱평균)",
                  flush=True)
        if pg_on:
            # (11-25) --plan-grad-cost: the measured gradient norms -> the log; auto-LAMBDA moves toward the target ratio (all
            # processes the same LAMBDA: every process takes part in the sum, measured or not)
            _mn = lambda x_: (sum(x_) / len(x_)) if x_ else None
            hv_ = [(a_, b_) for a_, b_ in zip(pg_meas["pl"], pg_meas["pg"]) if b_ > 0]
            pg_ratio = None
            if args.plan_grad_ratio > 0 or dist is not None:
                t_ = dist_sum(sum(a_ for a_, _ in hv_), sum(b_ for _, b_ in hv_))
                if float(t_[0]) > 0 and float(t_[1]) > 0:
                    pg_ratio = pg_lam * float(t_[1]) / float(t_[0])
            elif hv_:
                pg_ratio = pg_lam * sum(b_ for _, b_ in hv_) / sum(a_ for a_, _ in hv_)
            # the optimizer step sums --accum-actor minibatches: PPO's minibatch gradients agree little (noise), the direct
            # term's much -- the step's ratio estimated from the agreement of the two measured minibatches (|sum of N| =
            # |g| sqrt(N + N (N - 1) cos))
            pg_step = None
            if len(pg_meas["vec_pl"]) >= 2 and pg_ratio is not None:
                Na_ = float(max(1, args.accum_actor))
                c_pl = max(0.0, float(nn.functional.cosine_similarity(pg_meas["vec_pl"][0], pg_meas["vec_pl"][1], dim=0)))
                c_pg = (max(0.0, float(nn.functional.cosine_similarity(pg_meas["vec_pg"][0], pg_meas["vec_pg"][1], dim=0)))
                        if float(pg_meas["vec_pg"][0].norm()) > 0 and float(pg_meas["vec_pg"][1].norm()) > 0 else 0.0)
                pg_step = pg_ratio * math.sqrt((Na_ + Na_ * (Na_ - 1) * c_pg) / (Na_ + Na_ * (Na_ - 1) * c_pl))
                pg_log.update(pg_agree_ppo=c_pl, pg_agree_direct=c_pg)
            pg_log.update(pg_lambda=pg_lam, pg_ratio=pg_ratio, pg_ratio_step_est=pg_step,
                          pg_g_ppo=_mn(pg_meas["pl"]), pg_g_direct=(pg_lam * _mn(pg_meas["pg"])) if pg_meas["pg"] else None,
                          pg_g_car=(pg_lam * _mn(pg_meas["g_car"])) if pg_meas["g_car"] else None,
                          pg_g_wall=(pg_lam * _mn(pg_meas["g_wall"])) if pg_meas["g_wall"] else None,
                          pg_g_box=(pg_lam * _mn(pg_meas["g_box"])) if pg_meas["g_box"] else None,
                          pg_g_tail=_mn(pg_meas["tail"]), pg_cos_tail=_mn(pg_meas["cos_tail"]), pg_cos_ppo=_mn(pg_meas["cos_pl"]),
                          pg_rel_mb_share=_mn(pg_meas["rel_n"]), pg_rel_grad_share=_mn(pg_meas["rel_g"]),
                          pg_loss=_mn(pg_meas["loss"]), pg_loss_lam=(pg_lam * _mn(pg_meas["loss"])) if pg_meas["loss"] else None)
            if args.plan_grad_ratio > 0 and pg_ratio is not None and not pg_cal:
                # the measured sums (PPO's, the direct term's without LAMBDA) smoothed over updates: a measured minibatch with a
                # handful of car decisions reads a small direct term (smoke: 0.05 of the target) and alone would double LAMBDA
                _n = (float(t_[0]), float(t_[1]))
                pg_ema = _n if pg_ema is None else (0.7 * pg_ema[0] + 0.3 * _n[0], 0.7 * pg_ema[1] + 0.3 * _n[1])
                _tgt = args.plan_grad_ratio * pg_ema[0] / pg_ema[1]          # the LAMBDA that would meet the target
                pg_lam = pg_lam * min(2.0, max(0.5, (_tgt / pg_lam) ** 0.5))
                pg_log["pg_lambda_target"] = _tgt
            del pg_meas
        if args.mem_prev > 0:
            # --mem-prev: this rollout's last decisions for the next update's replay -- features with the weights just learnt
            # (fp16, no gradient), the state each decision began with, the restarts
            K_ = min(args.mem_prev, T)
            idx_ = torch.arange((T - K_) * Bl, T * Bl, device=dev)
            with torch.no_grad():
                pF_ = torch.cat([actor.features(bX[c_], bS[c_]).half() for c_ in idx_.split(8192)]).view(K_, Bl, -1)
            new_mem = (pF_, bHM[idx_].view(K_, Bl, -1).clone(), D_[T - K_:].clone())
            new_epi = None
            if epi_wg:                                     # (12-01) ... and the slots they wrote (episode, index to check)
                new_epi = (bEPW[idx_].view(K_, Bl).clone(), bEPE[idx_].view(K_, Bl).clone(), bEPT[idx_].view(K_, Bl).clone())
            if (args.mem_cfg or {}).get("window") is not None and args.mem_prev > T and prev_mem is not None:
                # (12-01, recipe memory.window) a window longer than this rollout (a lap of a long venue, a short rollout): the
                # decisions before it come from the last prefix (their features as stored then), so the replay still covers
                # mem_prev decisions -- the window a lap of this venue
                k_old = min(args.mem_prev - T, int(prev_mem[0].shape[0]))
                new_mem = tuple(torch.cat([o_[-k_old:], n_], 0) for o_, n_ in zip(prev_mem, new_mem))
                if new_epi is not None and prev_epi is not None:
                    new_epi = tuple(torch.cat([o_[-k_old:], n_], 0) for o_, n_ in zip(prev_epi, new_epi))
            prev_mem = new_mem
            if epi_wg:
                prev_epi = new_epi
        if args.tail_trunk and args.tail_trunk_ratio > 0 and (tr_ratio or dist is not None):
            # measured with the present share: move the share toward the target ratio (damped; the next update uses it)
            r_ = sum(tr_ratio) / len(tr_ratio) if tr_ratio else 0.0
            if dist is not None:
                # one share for every process; every process takes part, measured or not (11-24: a collective only some
                # processes reach puts the rest out of step)
                t_ = dist_sum(r_, float(bool(tr_ratio)))
                r_ = float(t_[0]) / float(t_[1]) if float(t_[1]) > 0 else None
            if r_ is not None:
                tail_alpha = float(min(1.0, max(0.01, tail_alpha * (args.tail_trunk_ratio / max(r_, 1e-6)) ** 0.5)))
        if trk is not None:
            # per optimizer step: the actor's move and the clipped gradient (descent sign) along each direction; per loss term
            # (first epoch, per minibatch): its descent direction along each, and the term summed over the first epoch
            dth = th_prev - th_start
            sv_ = {k_: np.array(v_) for k_, v_ in T_.items()}
            sv_["lr"] = np.array(opt.param_groups[0]["lr"]); sv_["update_norm"] = np.array(float(dth.norm()))
            for d_, v_ in trk.items():
                sv_[f"update_{d_}"] = np.array(float(dth @ v_))
            for k_, e_ in T_terms.items():
                sv_[f"term_{k_}_norm"] = np.array(e_["norm"]); sv_[f"term_{k_}_sum"] = e_["sum"].cpu().numpy().astype(np.float16)
                for d_ in trk:
                    sv_[f"term_{k_}_{d_}"] = np.array(e_[d_])
            sv_["update_move"] = dth.cpu().numpy().astype(np.float16)
            np.savez(os.path.join(run, "track", f"t{upd}.npz"), **sv_)
            del dth, th_start
        secs = T * PS.DT
        mins = secs * n_ord / 60.0
        dc = (pr.n_contacts - c0)[ordm].sum(0)
        tg_ = env.__dict__.get("_teacher_normalized")
        if tg_ is not None and hasattr(tg_, "fell_back") and upd <= 3:
            # (11-14) how the opponents' planners ran: graph replays, eager steps, planners that went back to eager for good
            print(f"[plan_rl] update {upd}: 상대 차 planner graph 재생 {getattr(tg_, 'replays', 0)}번, 한 번씩 eager "
                  f"{getattr(tg_, 'eager_steps', 0)}번, 아예 eager로 돌아간 planner {dict(tg_.fell_back)}", flush=True)
            for k_, n_ in sorted(getattr(tg_, "eager_why", {}).items(), key=lambda kv: -kv[1])[:6]:
                print(f"[plan_rl]     eager {n_}번: {k_}", flush=True)
        if args.accum_actor_auto:
            print(f"[plan_rl] update {upd}: policy gradient 잡음 크기 {b_noise:.0f} 결정 -> actor는 minibatch {args.accum_actor}개를 합쳐 한 걸음", flush=True)
        row = {"update": upd, "min": (time.time() - t0) / 60, "t_roll": t_roll, "t_upd": t_upd,
               "accum_actor": args.accum_actor, "noise_scale": b_noise if math.isfinite(b_noise) else None, "horizon": T,
               "noise_rho_steer": float(noise_rho[0]), "noise_box_share": nc_near / max(T, 1) if (args.noise_corr_box or args.noise_corr_car) else None,
               "noise_stall_share": nc_stall / max(T, 1) if stall_on else None,
               "online_piece_share": online_share,
               "online_late_share": (None if getattr(env.procedural, "b_late", None) is None or env.procedural.b_online is None
                                     else float(env.procedural.b_late.sum()) / max(1, int(env.procedural.b_online.sum()))),
               "line3_ready": (int((env.procedural.l3_nw > 0).sum()) if (online_on and env.procedural.l3_nw is not None) else None),
               "dist_world": args.dist_world, "decisions_all": n_all if dist is not None else None,
               "actor_checksum": float(torch.cat([p_.detach().reshape(-1) for p_ in actor.parameters()]).double().abs().sum()),
               # (2026-11-29) the critic's too: --dist-world keeps every process's weights equal (the residual head / encoders)
               "critic_checksum": float(torch.cat([p_.detach().reshape(-1) for p_ in critic.parameters()]).double().abs().sum()),
               "laps_per_min": float(stats["lap"][ordm].sum()) / mins, "speed": float(speed_sum[ordm].mean()) / T,
               "stopped": float(stop_sum[ordm].mean()) / T, "contacts_wall_per_min": float(dc[0]) / mins,
               "stall_s_per_min": float((pr.stall_time - st0)[ordm].sum()) / mins,
               "contacts_prop_per_min": float(dc[1]) / mins, "contacts_car_per_min": float(dc[2]) / mins,
               "plan_hit_share": float(stats["plan_hit"][ordm].mean()) / T, "reward": float(R_.mean()),
               "shaping": float(stats["shaping"][ordm].mean()) / T, "contact_cost": float(stats["contact"][ordm].mean()) / T,
               "kl": sum(kls) / len(kls), "clipfrac": sum(cfs) / len(cfs), "vloss": sum(vls) / len(vls),
               "vest_mae": float(torch.stack(vest_err).mean()) if vest_err else 0.0, "held_share": 1.0 - float(FM_.mean()), "removed": n_removed, "opp_restarted": n_restarted,
               "tail_loss": (sum(cls_) / len(cls_)) if cls_ else None, "tail_next_05": (sum(ce5) / len(ce5)) if ce5 else None,
               "tail_driven_10": (sum(ce10) / len(ce10)) if ce10 else None, "tail_trunk_ratio": (sum(tr_ratio) / len(tr_ratio)) if tr_ratio else None, "tail_alpha": tail_alpha if args.tail_trunk else None, "near_share": float(near_sum.mean()) / T, "hold_end_wall": float(hb_wall.sum()), "hold_end_box": float(hb_box.sum()),
               "std": [round(float(x), 3) for x in actor.log_std.detach().exp()],
               # (P1) the std the policy actually samples with (the floor applied), and the response's observation delay so far
               "std_eff": ([round(float(x), 3) for x in actor.eff_log_std().detach().exp()] if hasattr(actor, "eff_log_std") else None),
               "resp": ({**env.sim.ideal_resp.obs_stats(), "scale": float(env.sim.ideal_resp.scale)}
                        if getattr(env.sim, "ideal_resp", None) is not None else None),
               # (recipe) box encounters this update (re-encounters of a box touched at the last encounter, the re-hit ratio,
               # the share of decisions closing on such a box) and how the re-encounter / wedged scenes went
               "box_hist": (bh.stats() if bh is not None else None),
               "monitor": (mon.stats() if mon is not None else None),
               # (11-30, recipe net.epi_mem) the store's read this rollout (logs only): the share of decisions with something
               # to read, the attention's entropy, its weighted age [s], its heaviest weight, the weight within 0.5 m of the
               # place now along the lap, the read's size, the trunk's weights on the read against the rest, and the weight on
               # slots an older rollout wrote (and their age in updates)
               "epi": ({"read_share": EPI_LOG["any"] / max(EPI_LOG["n"], 1.0),
                        "entropy": EPI_LOG["ent"] / max(EPI_LOG["any"], 1.0),
                        "age_s": PS.DT * EPI_LOG["age"] / max(EPI_LOG["any"], 1.0),
                        "top_w": EPI_LOG["top_w"] / max(EPI_LOG["any"], 1.0),
                        "same_place": EPI_LOG["same"] / EPI_LOG["same_n"] if EPI_LOG["same_n"] > 0 else None,
                        "r_norm": EPI_LOG["r"] / max(EPI_LOG["n"], 1.0),
                        "trunk_w_ratio": float(actor.trunk[0].weight[:, -actor.epi["out"]:].abs().mean()
                                               / actor.trunk[0].weight[:, :-actor.epi["out"]].abs().mean()),
                        "old_share": EPI_LOG["old"] / max(EPI_LOG["any"], 1.0),
                        "old_updates": EPI_LOG["old_u"] / max(EPI_LOG["any"], 1.0)} if epi_on else None),
               # (11-30, recipe reward.lap_value "laptime") completed laps: the share without a box contact, the clean laps'
               # median time, a completed lap's mean worth
               "lap_reward": (pr.lap_stats_reset() if pr.lap_mode == "laptime" else None),
               "contact_lagrange": (clg.update(float(bh.n_enc_ord)) if clg is not None else None),
               "reenc": ({k_: v_ for k_, v_ in RE.items() if k_ != "k"} if reenc is not None else None),
               "aux_loss": (sum(als) / len(als)) if als else None, "aux_acc": (sum(aac) / len(aac)) if aac else None,
               "aux_far_recall": (sum(aac_far) / len(aac_far)) if aac_far else None,
               "aux_present": (sum(akn) / len(akn)) if akn else None,   # share of decisions with a box in the target
               "aux_auc": (sum(aauc) / len(aauc)) if aauc else None,     # nearest box present: separation, per minibatch
               "aux_opp_loss": (sum(alo) / len(alo)) if alo else None,
               "smooth_loss": (sum(sms) / len(sms)) if sms else None,
               "mem_value_loss": (sum(mvs) / len(mvs)) if mvs else None}
        if cp_on:
            # (2026-12-01, recipe contact) the reward's terms per minute of the ordinary races' driving [reference laps / min] and
            # the events behind them [/ min]: the lap reward, the shaping, the walls' and cars' impact terms, the boxes' impact
            # term (hard ones only), the box laps (once per box and pass), the hard boxes' extra laps, the stops after a contact
            _pm = lambda k_: float(P3[k_][ordm].sum()) / max(mins, 1e-9)
            row["p3_terms"] = {k_: _pm(k_) for k_ in P3}
            row["p3_terms"]["box_on_charged_share"] = (float(P3["n_box_lap"][ordm].sum()) / float(P3["n_box_on"][ordm].sum())
                                                       if float(P3["n_box_on"][ordm].sum()) > 0 else None)
            row["p3_terms"]["box_free_contacts"] = float(blp.n_free); blp.n_free.zero_()
        if gsde_on:
            # (12-01) gSDE's std this rollout (every row): raw sqrt(sum sigma^2 phi^2), as sampled (the floor applied), the share
            # of decisions at the floor; sigma's spread
            _gn = max(GS["n"], 1.0)
            _ls = actor.gsde_log_sigma.detach()
            row["gsde"] = {"std_raw": [float(x_) / _gn for x_ in GS["raw"]], "std_eff": [float(x_) / _gn for x_ in GS["eff"]],
                           "floor_share": [float(x_) / _gn for x_ in GS["floor"]],
                           "iid_share": (GS["iid"] / _gn) if gsde_still_v is not None else None,
                           "sigma_med": [float(x_) for x_ in _ls.exp().median(1).values],
                           "sigma_max": [float(x_) for x_ in _ls.exp().max(1).values]}
            # (12-01 review) the std the two RL outputs were sampled with, over every decision of the rollout: p10 / p90 [steer,
            # speed]; and in "std" / "std_eff" (the site's steer column, the console's 표준편차) those two outputs' entries are
            # this mean, not actor.log_std (which gSDE does not sample with)
            if GS["rows"]:
                _gr = torch.cat(GS["rows"])
                _gq = torch.quantile(_gr[::max(1, _gr.shape[0] // 200000)], torch.tensor([0.1, 0.9], device=_gr.device), dim=0)
                row["gsde"]["std_eff_p10"] = [float(x_) for x_ in _gq[0]]
                row["gsde"]["std_eff_p90"] = [float(x_) for x_ in _gq[1]]
                del _gr
            for k_ in ("std", "std_eff"):
                if isinstance(row.get(k_), list):
                    for j_, i_ in enumerate(actor.GSDE_IDX):
                        row[k_][i_] = round(row["gsde"]["std_eff"][j_], 3)
            GS["rows"] = []
        if epi_wg:
            row["epi_write"] = {"window": args.mem_prev, "remade_share": epw_n[0] / max(epw_n[1], 1.0)}
        if corr_on:
            # (12-01 night) explore corr: beta, the share of decisions drawn with the consistent part, the stopped (white) share
            # of those beta > 0 decisions, whether the automatic batch rules are held
            _nd = float(T * Bl)
            row["corr"] = {"beta": beta_u, "consistent_share": (CR["n"] - CR["still"]) / max(_nd, 1.0),
                           "stopped_white_share": (CR["still"] / CR["n"]) if CR["n"] > 0 else None, "auto_frozen": corr_frozen}
        if args.venue_scale is not None:
            row["venue"] = {"lap_m": args.venue_lap_m, "scale": args.venue_scale}
        if pred_on:
            row.update(pred_err_05=(sum(pe5) / len(pe5)) if pe5 else None, pred_err_10=(sum(pe10) / len(pe10)) if pe10 else None,
                       pred_vis_auc=(sum(pauc) / len(pauc)) if pauc else None, pred_loss=(sum(ploss) / len(ploss)) if ploss else None,
                       pred_vis_share=float(bPVIS.float().mean()))
            _zz = torch.cat(pzz) if pzz else None
            row.update(pred_zigzag=float(_zz.mean()) if _zz is not None and _zz.numel() else None,
                       pred_zigzag_p90=float(torch.quantile(_zz, 0.9)) if _zz is not None and _zz.numel() else None)
            # (11-25) the trunk reads the rollout's stored prediction; had it read the prediction made again (before 11-25): the
            # 21 inputs' mean |gap| (all minibatches / the last epoch's), P(there)'s alone, and the PPO log-ratio's |change|
            # (mean, p90 per minibatch averaged; share of decisions moved past log(1 + clip) by it alone)
            _nl = max(1, len(pfd) // max(1, args.epochs))
            _mn = lambda x_: (sum(x_) / len(x_)) if x_ else None
            row.update(pred_feed_drift=_mn(pfd), pred_feed_drift_last=_mn(pfd[-_nl:]), pred_feed_drift_p=_mn(pfd_p),
                       pred_feed_drift_first=pfd[0] if pfd else None,   # (before any step: ~0, the replay matches the rollout)
                       pred_logratio_drift=_mn(pdl), pred_logratio_drift_last=_mn(pdl[-_nl:]), pred_logratio_drift_p90=_mn(pdl90),
                       pred_logratio_past_clip=_mn(pdlc))
        if others is not None:
            row["opp_present_share"] = opp_pres / max(T, 1)        # decisions of the ordinary races with the other car there
        if near_on:
            row["near_miss_per_min"] = n_near / mins
            row["near_miss_gap_per_min"] = n_near_gap / mins          # of them: the bodies within 10 cm (the rest: hard brakes)
        if args.car_fault:
            row["car_fault_per_min"] = n_fault / mins
        if car_on:
            _sh = lambda h_, n_: (h_ / n_) if n_ > 0 else None
            row.update(plan_car_share=_sh(car_st["hit"], car_st["n"]), plan_car_share_lt07=_sh(car_st["hb"][0], car_st["nb"][0]),
                       plan_car_share_07_09=_sh(car_st["hb"][1], car_st["nb"][1]),
                       plan_car_share_ge09=_sh(car_st["hb"][2], car_st["nb"][2]), plan_car_ahead_n=car_st["nb"],
                       plan_car_cost_per_min=car_st["cost"] / mins, plan_car_fire_per_min=car_st["fire"] / mins,
                       plan_car_tail_missed=car_st["tail"], t_plan_car=t_car)
            # (11-25) the moving-car read: of the decisions with a car 0.5-4 m ahead, the plans through its spot now that stay
            # clear of its real future (`want`), and all plans through its spot now (`now`), overall and by pace
            row.update(plan_now_clear_share=_sh(car_st["mv_w"], car_st["mv_n"]),
                       plan_now_clear_share_lt07=_sh(car_st["mv_wb"][0], car_st["mv_nb"][0]),
                       plan_now_clear_share_07_09=_sh(car_st["mv_wb"][1], car_st["mv_nb"][1]),
                       plan_now_clear_share_ge09=_sh(car_st["mv_wb"][2], car_st["mv_nb"][2]),
                       plan_now_share=_sh(car_st["mv_now"], car_st["mv_n"]),
                       plan_now_share_by_pace=[_sh(w_, n_) for w_, n_ in zip(car_st["mv_nowb"], car_st["mv_nb"])],
                       plan_now_ahead_n=car_st["mv_nb"])
            if pc_on:
                row.update(pred_clear_min_p50=car_st["pc_all_p50"], pred_clear_min_p10=car_st["pc_all_p10"],
                           pred_clear_min_p50_by_pace=car_st["pc_p50"], pred_clear_min_p10_by_pace=car_st["pc_p10"],
                           pred_clear_far_share=car_st["pc_far"])
        if pg_on:
            row.update(pg_log)
        if ww_on:
            # (11-25) --wrong-way-cost over every process's ordinary races (one all_reduce, every process, every update)
            # (own name: `_w` is the critic box block's width that priv_h reads)
            ww_s_ = ww_acc[:, ordm].sum(1)
            row.update(ww_totals(float(ww_s_[0]), float(ww_s_[1]), float(ww_s_[2]), float(T * n_ord), mins, dist, dev),
                       wrong_way_k=pr.ww_k)
        if cm_on:
            # (11-25) --commit-plan: "std" stays the per-output std (each step's marginal under the coefficient noise, what the
            # site and tools read), "std_coef" the coefficients' own [turn deg 0..9, speed deg 0..9]
            _ls_eff = actor.eff_log_std().detach()
            row.update(cm_log, cm_w=cm_w, std=[round(float(x), 3) for x in PC.step_std(_ls_eff, cm_Q)],
                       std_coef=[round(float(x), 3) for x in _ls_eff.exp()])
        if car_on or drv.opp is not None:
            # at-fault car contacts per minute against each pace (<0.7, 0.7-0.9, >=0.9 / own), the ordinary races
            row["car_fault_per_min_by_pace"] = [float(f_) / (float(n_) * PS.DT / 60.0) if float(n_) > 0 else None
                                                for f_, n_ in zip(car_fault_b, car_dec_b)]
        if drv.opp is not None:
            # the copies' mean speed by pace: 0.5-0.6, 0.6-0.7, 0.7-0.8, 0.8-0.9, 0.9-1.0, own [m/s]
            row["opp_speed_pace_bins"] = [float(v_ / n_) if float(n_) > 0 else None for v_, n_ in zip(opp_v_bins, opp_n_bins)]
        if g_split["policy"]:
            # size = a minibatch's gradient on the GRU's weights; agree = the mean cosine between two minibatches' gradients:
            # 1 when every minibatch pushes the same way, 0 when they are unrelated (then the steps cancel)
            gp_, ge_ = torch.stack(g_split["policy"]), torch.stack(g_split["speed"])
            for k_, g_ in (("policy", gp_), ("speed", ge_)) + ((("value", torch.stack(g_split["value"])),) if g_split["value"] else ()):
                gn_ = nn.functional.normalize(g_, dim=1); c_ = gn_ @ gn_.T; n_g = g_.shape[0]
                row[f"g_mem_{k_}"] = float(g_.norm(dim=1).mean())
                row[f"g_mem_{k_}_agree"] = float((c_.sum() - c_.diagonal().sum()) / max(1, n_g * (n_g - 1)))
            row["g_mem_cos"] = float(nn.functional.cosine_similarity(gp_.mean(0), ge_.mean(0), dim=0))
        if known_on:
            row["known_share"] = kz_n / max(T, 1)
        if roll_on:
            row["roll_full_share"] = float(torch.cat(FULL).float().mean()) if FULL else None
        if pace_on:                                                # --pace-caps: the share of decisions under each level
            row["pace_share"] = [round(float(x_), 4) for x_ in (pace_n / pace_n.sum().clamp_min(1.0))]
        if intent_on:                                              # (11-26) --intent: this process's ordinary races
            row.update(iz_st.row(actor.intent_bias))
            if (args.intent_effect_every > 0 and args.dist_rank == 0
                    and (upd % args.intent_effect_every == 0 or upd == args.updates)):
                # what the outer intents make the car drive, against the z-free plan, on a small env of this process's own
                # (built at the first eval: whole first episodes, the training world's tracks / boxes / opponents); the
                # training's random streams are put back after it
                t_ie = time.time()
                rng_ = (torch.get_rng_state(), torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None)
                if ie_env is None:
                    _ns = os.environ.get("F1SIM_NO_STAGGER")
                    os.environ["F1SIM_NO_STAGGER"] = "1"
                    try:
                        ie_env, _, _ = build(args.world, IN.EFFECT_ENVS, args.seed + 4242, dev, overrides=ov, fmt=args.format)
                    finally:
                        if _ns is None:
                            os.environ.pop("F1SIM_NO_STAGGER", None)
                        else:
                            os.environ["F1SIM_NO_STAGGER"] = _ns
                    ie_env.external_skip_unused = True
                    if args.opp_every > 0:
                        ie_env.opp_every = int(args.opp_every)
                actor.eval()
                row.update(IN.realized_effect(ie_env, lim, actor, IN.EFFECT_S, seed=args.seed + 4242))
                torch.set_rng_state(rng_[0])
                if rng_[1] is not None:
                    torch.cuda.set_rng_state(rng_[1], dev)
                row["t_intent_eff"] = time.time() - t_ie
        if line_on:                                                # --line-shifts: how far off its offset a level's plan ends
            row["line_err"] = float(torch.tensor(lfs).median()) if lfs else None
            row["line_moved"] = float(torch.tensor(lfd).median()) if lfd else None
        if two:
            row.update(branch0_share=br_n["b0"] / T, branch_gap=br_n["gap"] / T, branch_pmax=br_n["pmax"] / T,
                       branch_switch=br_n["switch"] / max(br_n["pairs"], 1.0),
                       branch_arg_switch=br_n["arg_switch"] / max(br_n["pairs"], 1.0))
        if scene is not None:
            if args.scene_replay_auto and sc_end > 0:
                # how often the scene episodes that ended this update had a hard contact -> the share for the next update
                _lo, _hi = (float(x) for x in args.scene_replay_auto.split(","))
                # weighted by how many ended (a handful of episodes moves it little); starts at 0.6 = HI (a fork
                # from a trained policy has its biases -- the scenes are what it fails at)
                rh_ = sc_end_hit / sc_end
                a_ = 0.1 * min(1.0, sc_end / 50.0)
                scene_rehit = (0.6 if scene_rehit is None else scene_rehit) * (1.0 - a_) + a_ * rh_
                share_ = _lo + (_hi - _lo) * min(1.0, max(0.0, (scene_rehit - 0.2) / 0.4))
                scene.p_load = share_ / _hi if _hi > 0 else 0.0
            row.update(scene_p_load=scene.p_load, scene_rehit=scene_rehit)
            row.update(scene_store=scene.n, scene_new=[int(x_) for x_ in sc_new], scene_share=sc_dec / (T * Bl),
                       scene_ended=sc_end, scene_ended_hit=sc_end_hit,
                       scene_ended_kind=[int(x_) for x_ in sc_end_kind], scene_hit_kind=[int(x_) for x_ in sc_hit_kind],
                       scene_solved=int((scene.clean[:scene.n] >= 2).sum()), scene_tries_mean=float(scene.tries[:scene.n].float().mean()) if scene.n else 0.0)
        if drv.opp is not None:
            row.update(self_opp_share=drv.opp.share_on(), self_opp_pool=[int(t_) for t_ in drv.opp.tags])
        if pc_orc:                                                  # --pred-clear-oracle: where the clearances came from
            _on = float(orc_n.sum().clamp_min(1.0))
            row.update(pc_oracle_share=float(orc_n[0]) / _on, pc_oracle_nocar_share=float(orc_n[1]) / _on,
                       pc_oracle_head_share=float(orc_n[2]) / _on)
            orc_n.zero_()
        if levels is not None:
            n_new, n_rep = levels.n_new - lv0[0], levels.n_replay - lv0[1]
            n_end, n_hit = levels.ended - lv0[2], levels.ended_hit - lv0[3]
            row.update(replay_share=n_rep / max(1, n_new + n_rep), replay_ended=n_end, replay_ended_scored=n_hit,
                       replay_buffer=levels.stats()["buffer_mean"], replay_score=levels.stats()["score_mean"])
        if grow_on:
            row["roll_c"] = grow_c
        if args.plan_hit_wall_seen:                                 # plan hits not charged: a wall out of view, per decision
            row["plan_wall_hidden_share"] = drv.n_wall_hidden / max(1.0, float(T * Bl)); drv.n_wall_hidden = 0.0
        if lap_on:                                                  # (12-01) --plan-hit-lap, the ordinary races' decisions
            # charged plans whose known box was in view when drawn / hidden then; decisions with a known box (by a lap driven)
            row.update(plan_lap_hit_seen=float(lk_acc[0][ordm].mean()) / T, plan_lap_hit_hidden=float(lk_acc[1][ordm].mean()) / T,
                       plan_lap_known_share=float(lk_acc[2][ordm].mean()) / T, plan_hit_share_now=float(pr.plan_hit_share))
        if hce_on:                                                  # (11-26) --hard-contact-ends: returns ended (ordinary races)
            _ne = float(E_[:, ordm].sum())
            row.update(hard_ends=_ne, hard_ends_per_min=_ne / mins)
            print(f"[plan_rl] update {upd}: 세게 닿아 끊은 return {_ne:.0f}번 ({_ne / mins:.3f}/분)", flush=True)
        if lg_on:                                                   # (11-27) --car-lagrange: the dual step
            _m1 = LG["dec"] * PS.DT / 60.0
            _rate = LG["ev"] / max(_m1, 1e-6)
            if args.dist_world > 1:                                 # the same lambda on every rank: the pooled rate
                _t = torch.tensor([LG["ev"], _m1], device=dev); torch.distributed.all_reduce(_t)
                _rate = float(_t[0]) / max(float(_t[1]), 1e-6)
            lam_used = lg_lam
            lg_lam = min(lg_max, max(0.0, lg_lam + lg_lr * (_rate / lg_target - 1.0)))
            row.update(car_lambda=lam_used, car_lambda_next=lg_lam, car_hard_fault_per_1v1_min=_rate, car_1v1_min=_m1)
            print(f"[plan_rl] update {upd}: 우리 책임 세게 닿음(차) {LG['ev']:.0f}번 / 1v1 {_m1:.0f}분 = {_rate:.3f}/분 (목표 "
                  f"{lg_target:g}) -> lambda {lam_used:.2f} -> {lg_lam:.2f}", flush=True)
            LG["ev"] = LG["dec"] = 0.0
        if cc_on:                                                   # (11-26) --contact-cond: the c the decisions were priced with
            _cv = torch.stack(CCV)[:, ordm]
            row.update(contact_cond_gmean=float(_cv.log().mean().exp()), contact_cond_lo=float(_cv.min()),
                       contact_cond_hi=float(_cv.max()))
        log.write(json.dumps(row) + "\n"); log.flush()
        if bh is not None:                                          # (recipe) per update
            bh.reset_counts()
            print(f"[plan_rl] 상자 만남(--recipe): {json.dumps(row['box_hist'])}", flush=True)
        if epi_on:
            print(f"[plan_rl] 자리별 기억(--recipe net.epi_mem): {json.dumps(row['epi'])}", flush=True)
        if mon is not None:
            mon.reset_counts()
            print(f"[plan_rl] 느려짐 감시(--recipe): {json.dumps(row['monitor'])}", flush=True)
        if clg is not None:
            print(f"[plan_rl] 벽·상자 접촉 승수(--recipe): {json.dumps(row['contact_lagrange'])}", flush=True)
        if reenc is not None:
            print(f"[plan_rl] 다시 만남·끼임 장면(--recipe): {json.dumps(row['reenc'])}", flush=True)
            _k = RE["k"]; RE.clear(); RE["k"] = _k
        if cp_on:
            _t3 = row["p3_terms"]
            print(f"[plan_rl] 보상 항(기준 바퀴/분, --recipe contact): 바퀴 {_t3['lap']:+.3f} shaping {_t3['shaping']:+.3f} | 벽 충격 "
                  f"-{_t3['wall']:.3f} 차 -{_t3['car']:.3f} | 상자 바퀴 -{_t3['box_lap']:.3f} 세게 한 바퀴 더 -{_t3['box_hard_lap']:.3f} "
                  f"충격 -{_t3['box_imp']:.3f} | 닿은 뒤 멈춤 -{_t3['stop_lap']:.3f} || 사건/분: 상자 닿음 {_t3['n_box_on']:.3f} (매긴 것 "
                  f"{_t3['n_box_lap']:.3f}, 세게 {_t3['n_hard_lap']:.3f}), 멈춤 {_t3['n_stop']:.3f}, 벽 닿음 {_t3['n_wall_on']:.3f}",
                  flush=True)
        if corr_on:
            _c3 = row["corr"]
            print(f"[plan_rl] 탐색(corr): beta {_c3['beta']:.2f}, 이어진 잡음을 쓴 결정 {_c3['consistent_share'] * 100:.0f} %"
                  + (f", 그중 서 있어 흰 잡음 {_c3['stopped_white_share'] * 100:.0f} %" if _c3["stopped_white_share"] is not None else "")
                  + (", 자동 배치·horizon 규칙 고정" if _c3["auto_frozen"] else ""), flush=True)
        if gsde_on:
            _g3 = row["gsde"]
            print(f"[plan_rl] gSDE: 표준편차 조향 {_g3['std_raw'][0]:.3f}(뽑은 값 {_g3['std_eff'][0]:.3f}, 바닥 {_g3['floor_share'][0] * 100:.0f} %) "
                  f"속도 {_g3['std_raw'][1]:.3f}({_g3['std_eff'][1]:.3f}, {_g3['floor_share'][1] * 100:.0f} %), sigma 중앙 "
                  f"{_g3['sigma_med'][0]:.4f}/{_g3['sigma_med'][1]:.4f}"
                  + (f", 서 있어 새로 뽑은 잡음 {_g3['iid_share'] * 100:.0f} %" if _g3.get("iid_share") is not None else "")
                  + (f" | 기억 쓰기 경로: 창 {args.mem_prev}결정, 다시 만든 칸 "
                                                                          f"{row['epi_write']['remade_share'] * 100:.0f} %"
                                                                          if epi_wg else ""), flush=True)
        print(f"[{time.strftime('%H:%M')}] 업데이트 {upd} | 바퀴 {row['laps_per_min']:.2f}/분 | 속도 {row['speed']:.2f} m/s | 멈춤 "
              f"{row['stopped'] * 100:.0f} % " + (f"(서 있는 벌점 {row['stall_s_per_min']:.1f} s/분) " if args.stall_s > 0 else "")
              + f"| 접촉 벽 {row['contacts_wall_per_min']:.2f} 상자 {row['contacts_prop_per_min']:.2f} 차 "
              f"{row['contacts_car_per_min']:.2f} /분 | 박는 plan {row['plan_hit_share'] * 100:.0f} % | 보상 {row['reward']:.4f} | "
              f"KL {row['kl']:.4f} 잘림 {row['clipfrac'] * 100:.0f} % | 속도 짐작 오차 {row['vest_mae']:.2f} m/s | "
              + (f"표준편차(gSDE, 뽑은 값 평균 p10-p90) 조향 {row['gsde']['std_eff'][0]:.3f} ({row['gsde'].get('std_eff_p10', [0, 0])[0]:.2f}-"
                 f"{row['gsde'].get('std_eff_p90', [0, 0])[0]:.2f}) 속도 {row['gsde']['std_eff'][1]:.3f} "
                 f"({row['gsde'].get('std_eff_p10', [0, 0])[1]:.2f}-{row['gsde'].get('std_eff_p90', [0, 0])[1]:.2f}) | " if gsde_on
                 else f"표준편차 {sum(row['std']) / len(row['std']):.3f} | ")
              + (f"붙잡은 결정 {row['held_share'] * 100:.0f} % | " if hold else "")
              + (f"가까이 차·상자 {row['near_share'] * 100:.0f} % | " if hold and args.hold_clear > 0 else "")
              + (f"새로 보여 다시 그린 plan: 벽 {row['hold_end_wall']:.0f} 상자 {row['hold_end_box']:.0f} | " if args.hold_new_block or roll_on else "")
              + (f"통째로 새로 그린 결정 {row['roll_full_share'] * 100:.1f} % | " if roll_on and row.get("roll_full_share") is not None else "")
              + (f"상자 치움 {n_removed}판 | " if remover is not None else "")
              + (f"두 plan: 0번 고름 {row['branch0_share'] * 100:.0f} %, 첫 조향 차이 {row['branch_gap']:.2f}, 고른 plan 바뀜 "
                 f"{row['branch_switch'] * 100:.1f} % (확률 큰 쪽 바뀜 {row['branch_arg_switch'] * 100:.1f} %), 큰 쪽 확률 "
                 f"{row['branch_pmax'] * 100:.0f} % | " if two else "")
              + (f"아는 상자 앞 길 탐색 {row['known_share'] * 100:.1f} % | " if known_on else "")
              + (f"한 바퀴 뒤 아는 상자 지나는 plan: 보이는 상자 {row['plan_lap_hit_seen'] * 100:.2f} % · 안 보이는 상자 "
                 f"{row['plan_lap_hit_hidden'] * 100:.2f} % (아는 상자 있는 결정 {row['plan_lap_known_share'] * 100:.0f} %, 몫 "
                 f"{row['plan_hit_share_now']:g}) | " if lap_on else "")
              + ("속도 단계 " + " · ".join(f"{'없음' if k_ == 0 else f'{float(actor.pace_v[k_]):g}'} {v_ * 100:.0f} %"
                                          for k_, v_ in enumerate(row["pace_share"])) + " | " if pace_on and not line_on else "")
              + ("라인 단계 " + " · ".join(f"{float(actor.line_dy[k_]):+g} m {v_ * 100:.0f} %" for k_, v_ in enumerate(row["pace_share"]))
                 + (f" (plan이 옮긴 폭 {row['line_moved']:.2f} m, 어긋남 {row['line_err']:.2f} m)" if row.get("line_err") is not None else "")
                 + " | " if line_on else "")
              + (IN.log_line(row) if intent_on else "")
              + (f"접촉 직전 장면: 보관 {row['scene_store']}개 (새로 벽 {row['scene_new'][0]} 상자 {row['scene_new'][1]} 차 "
                 f"{row['scene_new'][2]}" + (f" 스침 {row['scene_new'][3]}" if near_on else "") + f"), 장면에서 시작한 결정 {row['scene_share'] * 100:.1f} %, 끝난 {sc_end}판 중 다시 세게 닿음 "
                 f"{sc_end_hit / max(sc_end, 1) * 100:.0f} % | " if scene is not None else "")
              + (f"선 상대 차 다시 출발 {n_restarted}번 | " if restarter is not None else "")
              + (f"상대 차 있는 판 {row['opp_present_share'] * 100:.0f} % | " if others is not None else "")
              + (f"우리 책임 차 접촉 {row['car_fault_per_min']:.2f}/분 | " if args.car_fault else "")
              + ("앞차 plan 겹침 " + " · ".join(f"{lab_} " + ("-" if row[k_] is None else f"{row[k_] * 100:.1f} %")
                                           for lab_, k_ in (("전체", "plan_car_share"), ("0.7배 미만", "plan_car_share_lt07"),
                                                            ("0.7-0.9배", "plan_car_share_07_09"), ("0.9배 이상", "plan_car_share_ge09")))
                 + f", 비용 {row['plan_car_cost_per_min']:.3f} 바퀴/분 | " if car_on else "")
              + ("앞차 지금 자리 지나되 실제와 안 겹친 plan " + " · ".join(f"{lab_} " + ("-" if row[k_] is None else f"{row[k_] * 100:.1f} %")
                                           for lab_, k_ in (("전체", "plan_now_clear_share"), ("0.7배 미만", "plan_now_clear_share_lt07"),
                                                            ("0.7-0.9배", "plan_now_clear_share_07_09"), ("0.9배 이상", "plan_now_clear_share_ge09")))
                 + " | " if car_on else "")
              + (f"아슬아슬 스침 {row['near_miss_per_min']:.2f}/분 (10 cm 안 {row['near_miss_gap_per_min']:.2f}, 나머지는 바짝 뒤 급제동) | " if near_on else "")
              + (f"상대 차 예측: 0.5 s 뒤 오차 {(row['pred_err_05'] if row['pred_err_05'] is not None else float('nan')):.2f} m, 1.0 s 뒤 "
                 f"{(row['pred_err_10'] if row['pred_err_10'] is not None else float('nan')):.2f} m, 보이나 맞히기 AUC "
                 f"{(row['pred_vis_auc'] if row['pred_vis_auc'] is not None else float('nan')):.2f} (보이는 결정 "
                 f"{row['pred_vis_share'] * 100:.0f} %), 꺾임 실제보다 "
                 f"{(row['pred_zigzag'] if row['pred_zigzag'] is not None else float('nan')):+.1f}° (p90 "
                 f"{(row['pred_zigzag_p90'] if row['pred_zigzag_p90'] is not None else float('nan')):.1f}°) | " if pred_on else "")
              + (f"복사본이 모는 상대 차 {row['self_opp_share'] * 100:.0f} % (update {row['self_opp_pool']}의 복사본) | " if drv.opp is not None else "")
              + (f"간격 입력(오라클): 복사본 plan {row['pc_oracle_share'] * 100:.1f} %, 상대 없음 {row['pc_oracle_nocar_share'] * 100:.1f} %, "
                 f"head 그대로 {row['pc_oracle_head_share'] * 100:.1f} % | " if pc_orc else "")
              + (f"다시 낸 경주 {row['replay_share'] * 100:.0f} % (끝난 경주 {row['replay_ended']} 중 점수 있는 것 "
                 f"{row['replay_ended_scored']}, 자리당 {row['replay_buffer']:.1f}개) | " if levels is not None else "")
              + (f"기억 보조: 손실 {row['aux_loss']:.3f}, 상자 있음 맞힘 {row['aux_acc'] * 100:.0f} %, 4-12 m 앞 상자 맞힘 "
                 f"{(row['aux_far_recall'] or 0) * 100:.0f} %, 있음/없음 가르기 AUC {(row.get('aux_auc') or float('nan')):.2f} | "
                 if row.get("aux_loss") is not None else "")
              + (f"상대 차 보조 손실 {row['aux_opp_loss']:.3f} | " if row.get("aux_opp_loss") is not None else "")
              + (f"지그재그 비용 {row['smooth_loss']:.3f} | " if row.get("smooth_loss") is not None else "")
              + (f"기억이 읽은 value: return 퍼짐의 {(1 - row['mem_value_loss']) * 100:.0f} % 설명 | " if row.get("mem_value_loss") is not None else "")
              + (pg_line(row) if pg_on else "")
              + (cm_line(row) if cm_on else "")
              + (f"역주행 벌점(K {row['wrong_way_k']:.3g}) {row['wrong_way_cost_per_min']:.3f} 바퀴/분 (걸린 결정 {row['wrong_way_share'] * 100:.2f} %, 뒤돌아 간 거리 "
                 f"{row['wrong_way_m_per_min']:.2f} m/분) | " if ww_on else "")
              + (f"뒷부분 손실 {row['tail_loss']:.3f}, " + (f"실제로 간 길과 0.5 s / 1.0 s 차이 {row['tail_next_05'] * 100:.0f} / {(row['tail_driven_10'] or 0) * 100:.0f} cm"
                 if args.tail_target == "driven" else f"다음 plan과 0.5 s 차이 {row['tail_next_05'] * 100:.0f} cm")
                 + (f", 몸통 gradient policy 대비 {row['tail_trunk_ratio']:.2f}배" if row.get("tail_trunk_ratio") is not None else "") + " | "
                 if row.get("tail_loss") is not None else "")
              + f"{t_roll:.1f}+{t_upd:.1f} s", flush=True)
        if grp is not None:                                         # --session-groups: what each group of races is in right now
            _g = grp.repeat_interleave(env.M)[lid]
            _box = (env.procedural.p_sid[lid] >= 0).any(-1)
            _es = env.ep_step[lid].float() * float(env.sim.control_dt)
            _txt = []
            for _k, _nm in ((0, "긴 빈 트랙"), (1, "긴 상자 판"), (2, "짧은 판")):
                _m = _g == _k
                if bool(_m.any()):
                    _txt.append(f"{_nm}: 상자 있음 {float(_box[_m].float().mean()) * 100:.0f} %, 판 시작 뒤 평균 {float(_es[_m].mean()):.0f} s "
                                f"(최대 {float(_es[_m].max()):.0f} s)")
            print("[판 구성] " + " | ".join(_txt), flush=True)
        if (upd % args.save_every == 0 or upd == args.updates) and args.dist_rank == 0:
            torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "args": vars(args), "world": vars(world),
                        "priv_dim": priv_dim, "beams": obs.beams, "update": upd, "format": FORMAT3 if v3 else FORMAT2 if v2 else "plan_steps",
                        **({"roll_c": grow_c} if grow_on else {}),
                        # (2026-11-29, `scan3d`) a range-image policy: what it reads, and what its driver needs of the LiDAR
                        **({"scan_input": scan_in, "requires": {"lidar": S3.requires_lidar({"scan_input": scan_in})}}
                           if scan_in is not None else {}),
                        **({"exec_response_config": resp_cfg} if resp_cfg is not None else {})},   # (P1) what it trained under
                       os.path.join(run, f"plan_u{upd}.pt"))
        if grow_on:
            # (11-22) --roll-grow: one more step committed once laps/min (the last 3 updates) is back to keep x its level before
            # the last step; rank 0 decides for both
            grow_hist.append(float(row["laps_per_min"]))
            adv_, fin_ = 0, 0
            if args.dist_rank == 0 and len(grow_hist) >= max(3, args.roll_grow_dwell):
                now_ = sum(grow_hist[-3:]) / 3.0
                if grow_ref is None or now_ >= args.roll_grow_keep * grow_ref:
                    if grow_c < (PS.N_STEP - 1 if args.roll_grow_max is None else args.roll_grow_max):
                        adv_ = 1
                    elif grow_done is None:
                        fin_ = 1
            if dist is not None:
                t_ = torch.tensor([adv_, fin_], dtype=torch.float64, device=dev)
                dist.broadcast(t_, 0)
                adv_, fin_ = int(t_[0]), int(t_[1])
            if adv_:
                if len(grow_hist) >= 3:
                    grow_ref = sum(grow_hist[-3:]) / 3.0
                # the step committed now starts as the last one -- its output row and its noise (and their Adam moments): the
                # forecast row is not the action the policy takes then (qual28f u100: its 2nd-step turn is 0.18 (median) off
                # the turn it gives 0.1 s later, two decisions' turns 0.11 apart; committing 0.1 s as forecast made 322 wall
                # contacts in 64 cars x 30 s against 3, the copied row 3)
                with torch.no_grad():
                    for a_, b_ in ((grow_c, grow_c + 1), (PS.N_STEP + grow_c, PS.N_STEP + grow_c + 1)):
                        for p_ in (actor.pi.weight, actor.pi.bias, actor.log_std):
                            p_[b_] = p_[a_]
                            for k_, m_ in opt.state.get(p_, {}).items():
                                if torch.is_tensor(m_) and m_.dim() and m_.shape[0] == p_.shape[0]:
                                    m_[b_] = m_[a_]
                grow_c += 1
                gm_all, gm_new = commit_masks(grow_c, dev)
                set_floors(grow_c)
                pr.phi_k = grow_c
                grow_hist = []
                print(f"[확정 길이] {grow_c * PS.DT:.1f} s로 늘림 (u{upd}, 바퀴 {grow_ref:.2f}/분 기준)" if grow_ref is not None else
                      f"[확정 길이] {grow_c * PS.DT:.1f} s로 늘림 (u{upd})", flush=True)
            if fin_:
                grow_done = upd
                print(f"[확정 길이] {grow_c * PS.DT:.1f} s에서 회복 (u{upd}): 전진 보상을 {args.roll_grow_fade} update에 걸쳐 끔", flush=True)
        if drv.opp is not None and upd >= max(args.self_opp_from, 1) and (upd - args.self_opp_from) % args.self_opp_every == 0:
            drv.opp.add(actor, upd)


if __name__ == "__main__":
    main()
