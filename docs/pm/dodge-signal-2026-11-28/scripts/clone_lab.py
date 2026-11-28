"""복제 실험 도구 (2026-11-28, 학습 없음). box_replay.py(11-12, 이전 개발자)의 복제 방식을 그대로 쓰되,
주기마다가 아니라 '사건'이 났을 때 묶음별로 복제하고, 학습과 같은 보상·critic 값·끊기 표시를 결정마다 남긴다.

세계: exam_record.py의 exam3 ideal과 같음(체크포인트가 학습한 세계, 실제 지도만, 상자 은행 line3 배치를 묶음마다 하나씩, 계획대로 정확히 실행,
policy 평균 행동, 상대 차 자리는 비움). 상자는 치우지 않음.
묶음 = 원본 1 + 복제 K-1. 원본의 사건이 나면(아래 CL_MODE) 그 묶음의 복제 행에 원본 행의 상태를 모두 덮어쓰고(차·센서 상태·상자·policy 입력·
기억·보상 장부), 갈래(CL_ARMS)마다 다르게 개입한 뒤 H 결정 동안 기록. 끝나면 묶음은 다음 사건을 기다림.

CL_MODE=box   : 원본 앞 트랙을 따라 가장 가까운 상자가 [1.5, d*] m (d* ~ U(1.5, 4.0) 사건마다), 옆 1 m 안(학습의 상자 잇는 잡음 구역과 같은 판정),
                원본 속도 > 2 m/s.
CL_MODE=stuck : 원본이 1.5 s 넘게 0.3 m/s 아래이고 가장 가까운 상자와 여유 0.15 m 안.
갈래(쉼표, 첫째는 src):
  A          그대로(센서 잡음만 다름)
  L<n>/R<n>  첫 단계 조향 출력(tanh 전)에 +/- CL_KAPPA x (학습 탐색 표준편차)를 n 결정 동안 더하고, 그 행동으로 계획을 다시 굴려 실행
             (다음 결정은 그 계획을 직전 계획으로 읽음 = 그 잡음을 뽑은 policy와 같음)
  Y<+-cm>    사건 순간 차를 옆으로 cm 밈(차 틀의 왼쪽 +)
  P<+-deg>   사건 순간 방향을 deg 돌림
  V<v>x<n>   n 결정 동안 조향 0으로 v m/s 후진(box_replay 갈래 V와 같은 방식), 그 뒤 policy
기록(사건마다, (K, H) 또는 (K, H+1)): 보상(학습과 같은 PlanReward: 바퀴 +1, 접촉 비용, shaping 0, plan 비용 0), 세게 닿음(벽·상자) 표시,
critic 값(학습과 같은 입력; '남은 시간' 칸은 40 s 판 기준으로 다시 씀), 차 자세·속도, 표적 상자와의 여유(제어 스텝마다 최소, 차체 윤곽),
최소 여유 순간 상자 중심의 차 틀 옆 위치, 행동 평균·표준편차(tanh 전 #0, #10), 첫 단계 끝 조향각.
인자: checkpoint 출력npz 묶음수G 초
환경 변수: CL_MODE, CL_ARMS, CL_KAPPA(2.0), CL_H(50), CL_SEED, CL_SELFTEST=1(센서 잡음 0: 복제가 원본과 같은 길을 가야 함)
"""
import os, sys, json, argparse, time, math
os.environ["F1SIM_NO_STAGGER"] = "1"
os.environ.pop("F1SIM_WORLD_TRACKS", None)
import numpy as np
import torch
ROOT = os.environ.get("F1SIM_ROOT", "/home/shchon11/F1tenth_E2E")      # (ACE: /data1/shchon11_f1sim/F1tenth_E2E)
sys.path.insert(0, os.path.join(ROOT, "f1sim"))
TOOLS = os.path.join(ROOT, "docs/research/plan-output-2026-11-01/tools")
sys.path.insert(0, TOOLS)

MODE = os.environ.get("CL_MODE", "box")
ARMS = [s.strip() for s in os.environ.get("CL_ARMS", "src,A,A,A,L3,R3,L6,R6,L10,R10").split(",")]
assert ARMS[0] == "src", ARMS
K = len(ARMS)
KAPPA = float(os.environ.get("CL_KAPPA", "2.0"))
H = int(os.environ.get("CL_H", "50"))
SEED = int(os.environ.get("CL_SEED", 20261128))
SELFTEST = os.environ.get("CL_SELFTEST", "") == "1"
T_TRAIN = 1600                                  # control steps of a 40 s training episode (the critic's 'time left' scale)

torch.set_grad_enabled(False)
ck_path, out_npz = sys.argv[1], sys.argv[2]
G = int(sys.argv[3]) if len(sys.argv) > 3 else 16
secs = float(sys.argv[4]) if len(sys.argv) > 4 else 90.0
dev = torch.device(os.environ.get("F1SIM_EXAM_DEVICE", "cuda"))
print(f"[clone_lab] device {torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}", flush=True)
ck = torch.load(ck_path, map_location=dev, weights_only=False)
assert ck.get("format") == "plan_steps2", ck.get("format")
from f1sim.learn.plan_policy import lidar_mount_of
_mx = lidar_mount_of(ck)
if _mx > 0:
    os.environ["F1SIM_LIDAR_MOUNT_X"] = str(_mx)
else:
    os.environ.pop("F1SIM_LIDAR_MOUNT_X", None)
_mg = (ck.get("args") or {}).get("plan_lat_margin")
if _mg is not None:
    os.environ["F1SIM_PLAN_LAT_MARGIN"] = str(_mg)
else:
    os.environ.pop("F1SIM_PLAN_LAT_MARGIN", None)
from f1sim.learn import state_rl as SR
from f1sim.learn.graph_runtime import prepare_graph_runtime
from f1sim.learn.plan_reward import PlanReward
from f1sim.learn.plan_policy import PlanObs2, load_actor2, plan_v2, plan_world, PT_IDX, Critic
from f1sim.learn.plan_rl import track_boxes, box_along, PRIV_V2_PROP_SLOTS
from world_of import world_path, exam_bank
from f1sim import plan_steps as PS
from f1sim import map_controller as M
from f1sim import dynamics as dyn
from f1sim.sim import CONTACT_FRAME_COLUMNS as CC

ARGS = ck.get("args") or {}
WORLD = os.environ.get("CL_WORLD") or world_path(ck)      # CL_WORLD: the same world with this machine's bank paths (ACE: *_d1.json)
W = json.load(open(WORLD))
BANK = exam_bank(WORLD)
assert os.path.isdir(BANK), BANK
a = argparse.Namespace(**W)
if getattr(a, "stage", "race") != "race":                  # exam_record.py: the single-seat world as a race with the seat empty
    a.stage, a.opp_present = "race", 0.0
    if getattr(a, "empty_seat", None):
        a.opp_slot = json.dumps({"kind": str(a.empty_seat), "kind_mix": [], "reactive": {}, "events": [], "event_rate": 0.0})
a.envs, a.seed, a.device = 2 * G * K, SEED, dev.type
a.episode_s = secs + 5.0
a.warps, a.track_scales = 0, None
a.prop_bank, a.prop_count = BANK, "fixed"
a.prop_fraction = 1.0
torch.manual_seed(SEED)
env = SR.build_env(a, dev)
lim = PS.Limits.from_nominal(env.tracker.nominal, env.tracker.map.lut, M.GRIP_LEVELS.index(1.0), dev)
env.enable_ideal()
prepare_graph_runtime(env, log=lambda _t: None)
actor = load_actor2(ck, dev)
assert getattr(actor, "memory", 0)
B = int(env.B)
lid = env.learner_ids; Bl = int(lid.numel())
assert Bl == G * K, (Bl, G, K)
others = env.sim.other_idx[lid][:, 0]
eid = env.sim.eid[lid]
po = env.procedural
ii = PT_IDX.to(dev)
pr = PlanReward(env, float(ARGS.get("gamma", 0.995)), dev)
pr.contact_scale = float(ARGS.get("contact_scale") or W.get("contact_scale", 1.0))
pr.shaping_w = 0.0                                          # faded out by u150 in both runs (shaping_fade 100,150)
pr.plan_hit_share = 0.0
HCE = bool(ARGS.get("hard_contact_ends", False))
# the first-step turn's / speed's exploration std in training (pre-tanh): the parameter, floored as plan_rl floors it
SIG0 = max(float(actor.log_std[0].exp()), float(ARGS.get("steer_std_floor") or 0.0))
SIG10 = max(float(actor.log_std[PS.N_STEP].exp()), float(ARGS.get("speed_std_floor") or 0.0))
print(f"[clone_lab] {ck_path} | world {os.path.basename(WORLD)} | bank {BANK} | mode {MODE} | arms {ARMS} | G {G} x K {K} = {Bl} | "
      f"H {H} | kappa {KAPPA} | std #0 {SIG0:.3f} #10 {SIG10:.3f} | contact_scale {pr.contact_scale} | hard_contact_ends {HCE}", flush=True)
I_HK = [CC.index(k) for k in ("hard_wall", "hard_prop", "hard_car")]
I_ON = [CC.index(k) for k in ("onsets_wall", "onsets_prop", "onsets_car")]
act0 = torch.zeros(B, env.act_dim, device=dev)
kL = torch.arange(Bl, device=dev)
grp, mem_j = kL // K, kL % K

# ---- arms ----
def parse_arm(s):
    if s in ("src", "A"):
        return dict(kind=s)
    if s[:2] in ("RA", "RV"):                               # ram the target box for n decisions (or until a box contact), then
        return dict(kind="ram", n=int(s[2:]), rev=(s[1] == "V"))   # as is (RA) / once stuck 1 s, 0.8 m/s straight back 1.5 s (RV)
    if s[0] in "LR":
        return dict(kind="steer", sgn=1.0 if s[0] == "L" else -1.0, n=int(s[1:]))
    if s[0] == "Y":
        return dict(kind="y", cm=float(s[1:]))
    if s[0] == "P":
        return dict(kind="yaw", deg=float(s[1:]))
    if s[0] == "V":
        v_, n_ = s[1:].split("x")
        return dict(kind="rev", v=float(v_), n=int(n_))
    if s == "N":
        return dict(kind="noise")
    if s[:2] in ("RA", "RV"):                               # ram the target box for n decisions (or until a box contact), then
        return dict(kind="ram", n=int(s[2:]), rev=(s[1] == "V"))   # as is (RA) / once stuck 1 s, 0.8 m/s straight back 1.5 s (RV)
    if s[0] == "O":                                         # O<hold>s<cm>[g<gain>]
        h_, rest_ = s[1:].split("s")
        sg_, gn_ = (rest_.split("g") + ["1"])[:2]
        return dict(kind="ofs", hold=int(h_), sig=float(sg_) / 100.0, gain=float(gn_))
    raise ValueError(s)
AR = [parse_arm(s) for s in ARMS]
arm_steer_sgn = torch.tensor([x.get("sgn", 0.0) if x["kind"] == "steer" else 0.0 for x in AR], device=dev)[mem_j]
arm_steer_n = torch.tensor([x.get("n", 0) if x["kind"] == "steer" else 0 for x in AR], device=dev)[mem_j]
arm_y = torch.tensor([x.get("cm", 0.0) / 100.0 if x["kind"] == "y" else 0.0 for x in AR], device=dev)[mem_j]
arm_yaw = torch.tensor([math.radians(x.get("deg", 0.0)) if x["kind"] == "yaw" else 0.0 for x in AR], device=dev)[mem_j]
arm_rev_v = torch.tensor([x.get("v", 0.0) if x["kind"] == "rev" else 0.0 for x in AR], device=dev)[mem_j]
arm_rev_n = torch.tensor([x.get("n", 0) if x["kind"] == "rev" else 0 for x in AR], device=dev)[mem_j]
arm_noise = torch.tensor([x["kind"] == "noise" for x in AR], device=dev)[mem_j]
arm_ram_n = torch.tensor([x.get("n", 0) if x["kind"] == "ram" else 0 for x in AR], device=dev)[mem_j]
arm_ram_rev = torch.tensor([bool(x.get("rev", False)) if x["kind"] == "ram" else False for x in AR], device=dev)[mem_j]
DMAX = float(os.environ.get("CL_DMAX", "4.0")); DYMAX = float(os.environ.get("CL_DYMAX", "1.0"))
arm_ofs_hold = torch.tensor([x.get("hold", 0) if x["kind"] == "ofs" else 0 for x in AR], device=dev)[mem_j]
arm_ofs_sig = torch.tensor([x.get("sig", 0.0) if x["kind"] == "ofs" else 0.0 for x in AR], device=dev)[mem_j]
arm_ofs_gain = torch.tensor([x.get("gain", 1.0) if x["kind"] == "ofs" else 0.0 for x in AR], device=dev)[mem_j]
EMPTY_FRAC = float(os.environ.get("CL_EMPTY_FRAC", "0") or 0)          # explore: this share of groups without boxes
if SELFTEST:
    arm_steer_n.zero_(); arm_y.zero_(); arm_yaw.zero_(); arm_rev_n.zero_()

BR = float(ARGS.get("box_range") or 0.0)
META = torch.zeros(G, 8, device=dev)

# ---- which per-car tensors make up a car's row (box_replay.py) ----
FORCE = set("""sim.collided sim.contact_counts sim.contact_held sim.contact_now sim.contact_pt_sev sim.impact_kind sim.kind_prev
sim.prop_touched sim.wall_engaged sim.wall_impact sim.wall_touched sim.car_collision sim.car_touched sim.car_impact_roll sim.ideal_vcap
sim.track.env_props.p_n sim.track.env_props.p_vel sim.track.env_props.p_zlo sim.track.env_props.last_kind sim.track.env_props.last_live
sim.track.env_props.last_s _was_touching _was_touching_wall _wall_pending _car_prev _car_resp _car_sev_ok _car_sev_prev ep_contacts ep_limit
last_result.collision last_result.contact_impacts last_result.contact_onsets last_result.wall_collision last_result.wall_impact
last_result.car_collision last_result.car_impact s_prev sector_idx sector_t0 sector_valid tracker._inner.backout_t tracker._inner.contact
tracker._inner.wedged_t tracker.map.i_gap lead_paid lead_steps _last_feat""".split())
NEVER_LEAF = set("""eid other_idx ideal_rows tid absent learner learner_ids race slot spawn_order_race teacher_race level_seed ext_mask
external_driven on_policy pool_driven teacher_driven hold_rows map_rows opp_driver slot_cap slot_cap_set slot_scale_hi slot_scale_lo
spawn_abreast _slot_mixed_rows""".split())
NEVER_PART = ("_alt_rows.", "alt_teachers.", "alt_teacher_mask.", "sim.params.P.")


def pname(path):
    return ".".join(str(k) for _, k in path).replace("procedural.", "sim.track.env_props.")


def walk(root):
    out = {}; seen = set()

    def rec(o, path, depth):
        if id(o) in seen:
            return
        seen.add(id(o))
        if torch.is_tensor(o):
            if o.ndim >= 1 and o.shape[0] == B and o.numel() > 0:
                out[path] = 0
            elif o.ndim >= 2 and o.shape[1] == B:
                out[path] = 1
            return
        if depth > 5 or isinstance(o, (torch.nn.Module, str, bytes, int, float, bool, type(None), np.ndarray)):
            return
        if isinstance(o, dict):
            for k, v in o.items():
                rec(v, path + (("k", k),), depth + 1)
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                rec(v, path + (("i", i),), depth + 1)
        elif type(o).__module__.startswith("f1sim"):
            names = list(vars(o).keys()) if hasattr(o, "__dict__") else []
            names += [s for s in getattr(type(o), "__slots__", ()) if hasattr(o, s)]
            for k in names:
                rec(getattr(o, k), path + (("a", k),), depth + 1)
    rec(root, (), 0)
    return out


def resolve(root, path):
    o = root
    try:
        for kind, k in path:
            o = getattr(o, k) if kind == "a" else o[k]
    except (AttributeError, KeyError, IndexError, TypeError):
        return None
    return o if torch.is_tensor(o) else None


def shot():
    return {p: (resolve(env, p).clone(), ax) for p, ax in walk(env).items()}


def differs(x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        return True
    if x.is_floating_point():
        return bool(((x != y) & ~(x.isnan() & y.isnan())).any())
    return bool((x != y).any())


def write_layouts():
    """every group's rows get bank layout g % n (exam_record.py's line3 writing, per group)"""
    n_lay = int(po.b_n[0])
    k_l = grp % n_lay
    t_l = env.sim.tid[lid]
    sid_l, pose_l = po.b_sid[t_l, k_l], po.b_pose[t_l, k_l]
    rows_ = torch.cat([lid[:, None], env.sim.other_idx[lid]], 1)
    src_ = torch.arange(Bl, device=dev)[:, None].expand_as(rows_)
    ok_ = rows_ >= 0
    dst_, src_ = rows_[ok_], src_[ok_]
    po.last_live.index_copy_(0, dst_, torch.zeros(Bl, po.P, dtype=torch.bool, device=dev)[src_])
    po._write(dst_, src_, pose_l[..., :2], pose_l[..., 2], sid_l.clamp_min(0), sid_l >= 0, P=po.C, Q=1)
    return n_lay


def decide_plain():
    _, _, _, _, p = plan_v2(actor, obs, lim)
    st = env.sim.state[lid].clone()
    x, y, psi = plan_world(p, st)
    pts = torch.stack([x[:, ii], y[:, ii]], -1)
    env.sim.ideal_vcap[lid] = 1e3
    rs = torch.zeros(Bl, dtype=torch.bool, device=dev)
    for j in range(PS.SUB):
        env.ideal_cmd[lid, 0] = p["cmd_d"][:, j]; env.ideal_cmd[lid, 1] = p["cmd_v"][:, j]
        _, _, te, trc, _ = env.step(act0)
        rs |= (te | trc)[lid]
    obs.push_scan(); obs.set_plan(pts, p["pv"]); obs.set_plan2(p)
    if bool(rs.any()):
        obs.reset_rows(torch.nonzero(rs)[:, 0])


QUIET = []


def quiet():
    P = env.sim.params.P
    for n in P:
        if n in ("dropout_value", "road_tilt_v"):
            continue
        if (any(s in n for s in ("noise", "jitter", "dropout", "spike", "bias_walk", "shock_rate"))
                or n.startswith(("vib_accel", "vib_gyro")) or n == "road_tilt"):
            env.sim.params.set_all(n, 0.0)
            if n not in QUIET:
                QUIET.append(n)
    for n in ("car_porosity", "car_rear_porosity"):
        t = getattr(env.sim, n, None)
        if torch.is_tensor(t):
            t.zero_()


t_build = time.time()
env.reset(seed=SEED + 100003)
obs = PlanObs2(env, lim, pr.goal)
S0 = shot()
for _ in range(20):
    decide_plain()
S1 = shot()
env.reset(seed=SEED)
n_lay = write_layouts()
if EMPTY_FRAC > 0:                                         # explore: the odd groups (EMPTY_FRAC 0.5) have no boxes
    emp = (grp % int(round(1.0 / EMPTY_FRAC)) == 1)
    rows_e = torch.cat([lid[emp], others[emp]])
    po.last_live[rows_e] = False
    po._write(rows_e, torch.arange(rows_e.numel(), device=dev), po.p_poses[rows_e, :, :2].float(), po.p_poses[rows_e, :, 2].float(),
              po.p_sid[rows_e].clamp_min(0), torch.zeros(rows_e.numel(), po.C, dtype=torch.bool, device=dev), P=po.C, Q=1)
obs = PlanObs2(env, lim, pr.goal)
obs.reset_rows(kL)
pr.begin(kL)
S2 = shot()
DYN = []
for p in sorted(set(S0) | set(S1) | set(S2), key=pname):
    n = pname(p); leaf = n.split(".")[-1]
    ax = (S2.get(p) or S1.get(p) or S0.get(p))[1]
    never = leaf in NEVER_LEAF or any(s in n for s in NEVER_PART)
    late = p not in S0
    ch = ((p in S0 and p in S1 and differs(S0[p][0], S1[p][0])) or (p in S1 and p in S2 and differs(S1[p][0], S2[p][0])))
    t = resolve(env, p)
    if (ch or n in FORCE or (late and t is not None and t.dtype != torch.long)) and not never:
        DYN.append((p, ax))
del S0, S1, S2
print(f"[clone_lab] 덮어쓸 env 텐서 {len(DYN)}개, 배치 {n_lay}개 ({time.time() - t_build:.0f} s)", flush=True)
OBS_T = ("scans", "plan_xy", "plan_v", "rel", "rel_v", "rel_psi", "prev_ok", "cmd_d", "cmd_v", "mem_h")
PR_T = [k for k, v in vars(pr).items() if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == Bl and k != "lid"]
print(f"[clone_lab] 보상 장부 텐서: {PR_T}", flush=True)
critic = Critic(obs.beams, int(ck["priv_dim"]), state_dim=int(obs.state().shape[1])).to(dev)
critic.load_state_dict(ck["critic"]); critic.eval()

# ---- critic input as in training (plan_rl priv_h with --box-range; 'time left' on the 40 s scale) ----
_P0 = _w = 0
if BR > 0:
    _pv0, _pb0 = obs.priv(), env._prop_block(env.sim.state)[lid].float()
    _w = _pb0.shape[1]
    _hit = [j for j in range(_pv0.shape[1] - _w + 1) if torch.allclose(_pv0[:, j:j + _w].float(), _pb0, atol=1e-5)]
    assert len(_hit) == 1 and float(_pb0.abs().sum()) > 0.0, f"the critic's box block not found unambiguously ({_hit})"
    _P0 = _hit[0]
I_TLEFT = -3                                          # PlanObs.priv: [..., d/L, t_left] + PlanObs2: [vx, steer]


def value_now():
    pv = obs.priv()
    if BR > 0:
        pv[:, _P0:_P0 + _w] = track_boxes(env, pr.goal, lid, PRIV_V2_PROP_SLOTS, BR)
    pv[:, I_TLEFT] = 1.0 - torch.remainder(env.ep_step[lid].float(), T_TRAIN) / T_TRAIN
    return critic(obs.scans, obs.state(), pv).float()


def clone_groups(gmask):
    """the replicate rows of the groups in gmask (G,) bool become their group's source"""
    dk = torch.nonzero(gmask[grp] & (mem_j != 0))[:, 0]
    if dk.numel() == 0:
        return dk
    sk = grp[dk] * K
    row_s = torch.cat([lid[sk], others[sk]]); row_d = torch.cat([lid[dk], others[dk]])
    for p, ax in DYN:
        t = resolve(env, p)
        if t is None:
            continue
        if ax == 0:
            t[row_d] = t[row_s]
        else:
            t[:, row_d] = t[:, row_s]
    for n in OBS_T:
        t = getattr(obs, n, None)
        if torch.is_tensor(t) and t.shape[0] == Bl:
            t[dk] = t[sk]
    for n in PR_T:
        getattr(pr, n)[dk] = getattr(pr, n)[sk]
    return dk


# outline of the car (body frame) for the clearance to the target box
OUT = pr.outline                                       # (k, 2)
C_SLOTS = int(po.C)


def target_clear(slot):
    """(B_l,) clearance [m] of the car's outline to its row's target box slot (-1 = none -> inf), and the box centre's
    lateral position in the car frame [m, left +]"""
    st = env.sim.state[lid].float()
    c, s_ = torch.cos(st[:, 2])[:, None], torch.sin(st[:, 2])[:, None]
    ox = st[:, 0:1] + OUT[None, :, 0] * c - OUT[None, :, 1] * s_
    oy = st[:, 1:2] + OUT[None, :, 0] * s_ + OUT[None, :, 1] * c
    pts = torch.stack([ox, oy], -1).reshape(-1, 2)
    km = torch.zeros(Bl, C_SLOTS, dtype=torch.bool, device=dev)
    ok = slot >= 0
    km[ok, slot[ok].clamp_min(0)] = True
    e_ = eid[:, None].expand(-1, OUT.shape[0]).reshape(-1)
    cl = po.clearance(pts, e_, slot_mask=km[:, None, :].expand(-1, OUT.shape[0], -1).reshape(-1, C_SLOTS)).view(Bl, -1).amin(1)
    cl = torch.where(ok, cl, torch.full_like(cl, float("inf")))
    bp = po.p_poses[lid, slot.clamp_min(0), :2].float()
    dx, dy = bp[:, 0] - st[:, 0], bp[:, 1] - st[:, 1]
    yb = -dx * s_[:, 0] + dy * c[:, 0]
    return cl, yb


def any_clear():
    """(B_l,) clearance [m] of the car's outline to the nearest live box, and that box's slot (-1 none)"""
    st = env.sim.state[lid].float()
    c, s_ = torch.cos(st[:, 2])[:, None], torch.sin(st[:, 2])[:, None]
    ox = st[:, 0:1] + OUT[None, :, 0] * c - OUT[None, :, 1] * s_
    oy = st[:, 1:2] + OUT[None, :, 0] * s_ + OUT[None, :, 1] * c
    pts = torch.stack([ox, oy], -1).reshape(-1, 2)
    e_ = eid[:, None].expand(-1, OUT.shape[0]).reshape(-1)
    best = torch.full((Bl,), float("inf"), device=dev); bs = torch.full((Bl,), -1.0, device=dev)
    for j in range(C_SLOTS):
        km = torch.zeros(pts.shape[0], C_SLOTS, dtype=torch.bool, device=dev); km[:, j] = True
        cl = po.clearance(pts, e_, slot_mask=km).view(Bl, -1).amin(1)
        cl = torch.where(po.p_sid[lid, j] >= 0, cl, torch.full_like(cl, float("inf")))
        bs = torch.where(cl < best, torch.full_like(bs, float(j)), bs); best = torch.minimum(best, cl)
    return best, bs


# ---- the session ----
T = int(round(secs / PS.DT))
if MODE == "explore":                                       # one event per group: the whole session from decision 1
    H = T - 3
active = torch.zeros(G, dtype=torch.bool, device=dev)
k_ev = torch.zeros(G, dtype=torch.long, device=dev)            # decisions into the event
slot_g = torch.full((G,), -1, dtype=torch.long, device=dev)
dstar = 1.5 + 2.5 * torch.rand(G, device=dev)
still_n = torch.zeros(G, dtype=torch.long, device=dev)
gen = torch.Generator(device=dev); gen.manual_seed(SEED + 7)
FIELDS = dict(V=(H + 1,), r=(H,), hard=(H,), hardk=(H, 3), onset=(H, 3), x=(H + 1,), y=(H + 1,), yaw=(H + 1,), v=(H + 1,),
              clr=(H,), yb=(H,), m0=(H,), m10=(H,), d1=(H,), prog=(H,), lap=(H,), clra=(H,), slota=(H,), ofs=(H,))
eps_s = torch.zeros(Bl, device=dev)                         # N arm: the held turn noise (AR(1) 0.9 in the box zone)
ofs_a = torch.zeros(Bl, device=dev); ofs_b = torch.zeros(Bl, device=dev)
ofs_t = torch.zeros(Bl, dtype=torch.long, device=dev)
ram_done = torch.zeros(Bl, dtype=torch.bool, device=dev); still_c = torch.zeros(Bl, dtype=torch.long, device=dev)
rev_left = torch.zeros(Bl, dtype=torch.long, device=dev); rev_used = torch.zeros(Bl, dtype=torch.bool, device=dev)
SRC_XY = torch.zeros(G, T + 1, 2, device=dev); SRC_H = torch.zeros(G, T + 1, device=dev)   # explore: the source cars' path
BUF = {k: torch.full((G, K) + s, float("nan"), device=dev) for k, s in FIELDS.items()}
EV = {k: [] for k in list(FIELDS) + ["meta"]}
worst = {"pos": 0.0, "n": 0}
t0 = time.time()
n_events = 0
if SELFTEST:
    quiet()
for kd in range(T):
    if SELFTEST:
        quiet()
    st_l = env.sim.state[lid].float()
    rowk = k_ev[grp]                                           # (B_l,) decision index into the row's group event
    act_row = active[grp]
    V = value_now()
    # close finished events (their V at H), before any new trigger
    done_g = active & (k_ev >= H)
    if bool(done_g.any()):
        rows = torch.nonzero(done_g[grp])[:, 0]
        BUF["V"][grp[rows], mem_j[rows], H] = V[rows]
        for nm, val in (("x", st_l[:, 0]), ("y", st_l[:, 1]), ("yaw", st_l[:, 2]), ("v", st_l[:, dyn.IVX])):
            BUF[nm][grp[rows], mem_j[rows], H] = val[rows]
        gi = torch.nonzero(done_g)[:, 0]
        for k_, b_ in BUF.items():
            EV[k_].append(b_[gi].cpu().numpy().astype(np.float32))
        EV["meta"].append(META[gi].cpu().numpy())
        if SELFTEST:
            dk_ = torch.nonzero(done_g[grp] & (mem_j != 0))[:, 0]
            dp_ = (st_l[dk_, :2] - st_l[grp[dk_] * K, :2]).norm(dim=1)
            worst["pos"] = max(worst["pos"], float(dp_.max())); worst["n"] += int(dk_.numel())
        active &= ~done_g
        for k_ in BUF:
            BUF[k_][gi] = float("nan")
    # triggers on the source rows
    src_rows = torch.arange(G, device=dev) * K
    ds, live, pos = box_along(env, pr.goal, lid[src_rows])
    ss = st_l[src_rows]
    ahead = live & (ds > 0.0)
    dmin, jmin = torch.where(ahead, ds, torch.full_like(ds, float("inf"))).min(1)
    bp = pos[torch.arange(G, device=dev), jmin]
    c_, s_ = torch.cos(ss[:, 2]), torch.sin(ss[:, 2])
    dyb = -(bp[:, 0] - ss[:, 0]) * s_ + (bp[:, 1] - ss[:, 1]) * c_
    if MODE == "explore":
        trig = (~active) & (kd == 1) & (torch.arange(G, device=dev) >= 0)
    elif MODE == "box":
        trig = (~active) & (kd >= 20) & (kd < T - H - 1) & (dmin >= 1.5) & (dmin <= torch.minimum(dstar, torch.full_like(dstar, DMAX))) & (dyb.abs() < DYMAX) & (ss[:, dyn.IVX] > 2.0)
    else:
        cl_any = po.clearance(ss[:, :2], eid[src_rows])
        still_n = torch.where(ss[:, dyn.IVX].abs() < 0.3, still_n + 1, torch.zeros_like(still_n))
        # nearest box by straight distance (any direction) for the stuck case
        dd = torch.where(live, (pos - ss[:, None, :2]).norm(dim=-1), torch.full_like(ds, float("inf")))
        jmin = dd.argmin(1)
        trig = (~active) & (kd >= 50) & (kd < T - H - 1) & (still_n >= 15) & (cl_any < 0.45)
    if bool(trig.any()):
        dk = clone_groups(trig)
        n_events += int(trig.sum())
        gi = torch.nonzero(trig)[:, 0]
        active |= trig
        k_ev[gi] = 0
        slot_g[gi] = jmin[gi]
        META[gi] = torch.stack([torch.full_like(dmin[gi], kd), gi.float(), dmin[gi], dyb[gi], ss[gi, dyn.IVX],
                                jmin[gi].float(), dstar[gi], still_n[gi].float()], 1)
        dstar[gi] = 1.5 + 2.5 * torch.rand(gi.numel(), device=dev, generator=gen)
        newr = trig[grp]
        ram_done[newr] = False; still_c[newr] = 0; rev_left[newr] = 0; rev_used[newr] = False
        # initial perturbations (Y, P arms) on the replicate rows just cloned
        if dk.numel():
            yy, pp = arm_y[dk], arm_yaw[dk]
            m_ = (yy != 0) | (pp != 0)
            if bool(m_.any()):
                rr = dk[m_]
                s_all = env.sim.state
                yaw_r = s_all[lid[rr], 2]
                s_all[lid[rr], 0] = s_all[lid[rr], 0] - torch.sin(yaw_r) * yy[m_]
                s_all[lid[rr], 1] = s_all[lid[rr], 1] + torch.cos(yaw_r) * yy[m_]
                s_all[lid[rr], 2] = yaw_r + pp[m_]
        st_l = env.sim.state[lid].float()
        rowk = k_ev[grp]; act_row = active[grp]
        V = torch.where(trig[grp], value_now(), V)
    SRC_XY[:, kd] = st_l[torch.arange(G, device=dev) * K, :2]; SRC_H[:, kd] = st_l[torch.arange(G, device=dev) * K, 2]
    # the decision
    ev_r = act_row & (rowk < H)
    g_r, j_r, k_r = grp, mem_j, rowk.clamp(max=H)
    def put(nm, val, kk=None):
        rows = torch.nonzero(ev_r)[:, 0]
        if rows.numel():
            BUF[nm][g_r[rows], j_r[rows], (k_r if kk is None else kk)[rows]] = val[rows].float()
    put("V", V)
    put("x", st_l[:, 0]); put("y", st_l[:, 1]); put("yaw", st_l[:, 2]); put("v", st_l[:, dyn.IVX])
    cmd_d0 = obs.cmd_d.clone()
    u, mean, log_std, v_hat, p = plan_v2(actor, obs, lim)
    put("m0", mean[:, 0]); put("m10", mean[:, PS.N_STEP])
    # steering-offset arms
    on_s = ev_r & (arm_steer_n > 0) & (rowk < arm_steer_n)
    if bool(on_s.any()):
        u2 = mean.clone()
        u2[:, 0] = u2[:, 0] + arm_steer_sgn * KAPPA * SIG0
        p2 = PS.roll(torch.tanh(u2), v_hat.detach().clamp(-PS.V_REV, PS.V_FWD), cmd_d0, lim)
        p = {k_: (torch.where(on_s.view(-1, *([1] * (v_.dim() - 1))), p2[k_], v_) if (torch.is_tensor(v_) and v_.dim() >= 1
                                                                                     and v_.shape[0] == Bl) else v_)
             for k_, v_ in p.items()}
    on_n = ev_r & arm_noise
    if bool(on_n.any()):                                   # the training's exploration (plan_rl: --noise-corr 0.9 --noise-corr-steer
        tb = track_boxes(env, pr.goal, lid, 1, 12.0)        # --noise-corr-box 1.5,4.0; speed noise fresh)
        zone = (tb[:, 0] > 0.5) & (tb[:, 3] * 5.0 >= 1.5) & (tb[:, 3] * 5.0 <= 4.0) & ((tb[:, 2] * 5.0).abs() < 1.0)
        z = torch.randn(Bl, 2, device=dev, generator=gen)
        eps_s = torch.where(zone, 0.9 * eps_s + math.sqrt(1.0 - 0.81) * z[:, 0], z[:, 0])
        u2 = mean.clone(); u2[:, 0] = u2[:, 0] + SIG0 * eps_s; u2[:, PS.N_STEP] = u2[:, PS.N_STEP] + SIG10 * z[:, 1]
        p2 = PS.roll(torch.tanh(u2), v_hat.detach().clamp(-PS.V_REV, PS.V_FWD), cmd_d0, lim)
        p = {k_: (torch.where(on_n.view(-1, *([1] * (v_.dim() - 1))), p2[k_], v_) if (torch.is_tensor(v_) and v_.dim() >= 1
                                                                                     and v_.shape[0] == Bl) else v_)
             for k_, v_ in p.items()}
    on_o = ev_r & (arm_ofs_hold > 0)
    if bool(on_o.any()):                                   # a lateral offset set-point, held: knots every `hold` decisions
        due = on_o & (ofs_t <= 0)                           # ~ N(0, sig^2), linear between them
        ofs_a = torch.where(due, ofs_b, ofs_a)
        ofs_b = torch.where(due, torch.randn(Bl, device=dev, generator=gen) * arm_ofs_sig, ofs_b)
        ofs_t = torch.where(due, arm_ofs_hold, ofs_t)
        frac = 1.0 - ofs_t.float() / arm_ofs_hold.clamp_min(1).float()
        o_now = ofs_a + (ofs_b - ofs_a) * frac
        ofs_t = torch.where(on_o, ofs_t - 1, ofs_t)
        # the car's signed lateral offset e from the deterministic source car's path in the same group (its positions so far,
        # every lap), the target o kept >= 0.35 m off the walls at that place, and a pure-pursuit term on (o - e) ADDED to the
        # policy's own first-step steering (o = e: the policy's steering exactly)
        ro = torch.nonzero(on_o)[:, 0]; g_o = grp[ro]
        Pc = st_l[ro, :2]
        hist = SRC_XY[g_o, :kd + 1]
        jn = ((hist - Pc[:, None, :]) ** 2).sum(-1).argmin(1)
        q = hist[torch.arange(ro.numel(), device=dev), jn]; hq = SRC_H[g_o, jn]
        nq = torch.stack([-torch.sin(hq), torch.cos(hq)], 1)
        e_lat = ((Pc - q) * nq).sum(1)
        o_r = o_now[ro]; o_safe = torch.zeros_like(o_r); found = torch.zeros_like(o_r, dtype=torch.bool)
        for f_ in (1.0, 0.75, 0.5, 0.25, 0.0):
            cpt = q + nq * (o_r * f_)[:, None]
            okw = env.sim.track.sample_edt(cpt, env.sim.tid[lid[ro]]) >= 0.35
            take = okw & ~found
            o_safe = torch.where(take, o_r * f_, o_safe); found = found | okw
        err = (o_safe - e_lat).clamp(-0.6, 0.6)
        ld = (0.5 * st_l[ro, dyn.IVX].abs()).clamp_min(1.5)
        dd = torch.zeros(Bl, device=dev); dd[ro] = torch.atan(arm_ofs_gain[ro] * 2.0 * lim.wheelbase * err / ld ** 2)
        d_want = p["delta"][:, PS.SUB] + dd
        vs_ = v_hat.detach().clamp(-PS.V_REV, PS.V_FWD)
        a_ = torch.tanh(mean)
        a_lo, a_hi = a_.clone(), a_.clone(); a_lo[:, 0] = -1.0; a_hi[:, 0] = 1.0
        d_lo = PS.step_targets(a_lo, vs_, cmd_d0, lim)[0][:, 0]; d_hi = PS.step_targets(a_hi, vs_, cmd_d0, lim)[0][:, 0]
        a0 = 2.0 * (torch.minimum(torch.maximum(d_want, d_lo), d_hi) - d_lo) / (d_hi - d_lo).clamp_min(1e-6) - 1.0
        u3 = mean.clone(); u3[:, 0] = torch.atanh(a0.clamp(-0.999999, 0.999999))
        p3 = PS.roll(torch.tanh(u3), vs_, cmd_d0, lim)
        p = {k_: (torch.where(on_o.view(-1, *([1] * (v_.dim() - 1))), p3[k_], v_) if (torch.is_tensor(v_) and v_.dim() >= 1
                                                                                     and v_.shape[0] == Bl) else v_)
             for k_, v_ in p.items()}
        o_rec = torch.zeros(Bl, device=dev); o_rec[ro] = o_safe
        put("ofs", o_rec)
    on_r = ev_r & (arm_ram_n > 0) & ~ram_done & (rowk < arm_ram_n)
    if bool(on_r.any()):                                   # steer at the target box's centre (pure pursuit), the policy's speed
        bpos = po.p_poses[lid, slot_g[grp].clamp_min(0), :2].float()
        dxb, dyb_ = bpos[:, 0] - st_l[:, 0], bpos[:, 1] - st_l[:, 1]
        cy, sy = torch.cos(st_l[:, 2]), torch.sin(st_l[:, 2])
        fx, fy = dxb * cy + dyb_ * sy, -dxb * sy + dyb_ * cy
        ldb = torch.sqrt(fx * fx + fy * fy).clamp_min(0.3)
        d_want = torch.atan(2.0 * lim.wheelbase * torch.sin(torch.atan2(fy, fx)) / ldb)
        vs_ = v_hat.detach().clamp(-PS.V_REV, PS.V_FWD)
        a_ = torch.tanh(mean)
        a_lo, a_hi = a_.clone(), a_.clone(); a_lo[:, 0] = -1.0; a_hi[:, 0] = 1.0
        d_lo = PS.step_targets(a_lo, vs_, cmd_d0, lim)[0][:, 0]; d_hi = PS.step_targets(a_hi, vs_, cmd_d0, lim)[0][:, 0]
        a0 = 2.0 * (torch.minimum(torch.maximum(d_want, d_lo), d_hi) - d_lo) / (d_hi - d_lo).clamp_min(1e-6) - 1.0
        u4 = mean.clone(); u4[:, 0] = torch.atanh(a0.clamp(-0.999999, 0.999999))
        p4 = PS.roll(torch.tanh(u4), vs_, cmd_d0, lim)
        p = {k_: (torch.where(on_r.view(-1, *([1] * (v_.dim() - 1))), p4[k_], v_) if (torch.is_tensor(v_) and v_.dim() >= 1
                                                                                     and v_.shape[0] == Bl) else v_)
             for k_, v_ in p.items()}
    # after the ram: count standing; an RV row stuck 1 s gets 1.5 s of straight reverse at 0.8 m/s, once
    ramrow = ev_r & (arm_ram_n > 0) & (ram_done | (rowk >= arm_ram_n))
    still_c = torch.where(ramrow & (st_l[:, dyn.IVX].abs() < 0.3), still_c + 1, torch.where(ramrow, torch.zeros_like(still_c), still_c))
    go_rev = ramrow & arm_ram_rev & ~rev_used & (still_c >= 10)
    rev_left = torch.where(go_rev, torch.full_like(rev_left, 15), rev_left); rev_used = rev_used | go_rev
    on_rr = ev_r & (rev_left > 0)
    if bool(on_rr.any()):
        r_ = on_rr[:, None]
        p["cmd_v"] = torch.where(r_, torch.full_like(p["cmd_v"], -0.8), p["cmd_v"])
        p["pv"] = torch.where(r_, torch.full_like(p["pv"], -0.8), p["pv"])
        p["cmd_d"] = torch.where(r_, torch.zeros_like(p["cmd_d"]), p["cmd_d"])
        rev_left = torch.where(on_rr, rev_left - 1, rev_left)
    put("ofs", torch.where(ev_r & (arm_ram_n > 0), still_c.float() + 1000.0 * rev_used.float(), torch.zeros(Bl, device=dev))) if bool((arm_ram_n > 0).any()) else None
    on_v = ev_r & (arm_rev_n > 0) & (rowk < arm_rev_n)
    if bool(on_v.any()):
        r_ = on_v[:, None]
        p["cmd_v"] = torch.where(r_, -arm_rev_v[:, None].expand_as(p["cmd_v"]), p["cmd_v"])
        p["pv"] = torch.where(r_, -arm_rev_v[:, None].expand_as(p["pv"]), p["pv"])
        p["cmd_d"] = torch.where(r_, torch.zeros_like(p["cmd_d"]), p["cmd_d"])
    put("d1", p["delta"][:, PS.SUB])
    st = env.sim.state[lid].clone()
    x, y_, psi = plan_world(p, st)
    pts = torch.stack([x[:, ii], y_[:, ii]], -1)
    env.sim.ideal_vcap[lid] = 1e3
    restarted = torch.zeros(Bl, dtype=torch.bool, device=dev)
    hard0 = env.sim.contact_frame()[lid][:, I_HK].float()
    on0 = env.sim.contact_frame()[lid][:, I_ON].float()
    clr_min = torch.full((Bl,), float("inf"), device=dev); yb_at = torch.zeros(Bl, device=dev)
    clra_min = torch.full((Bl,), float("inf"), device=dev); slota = torch.full((Bl,), -1.0, device=dev)
    slot_r = torch.where(ev_r, slot_g[grp], torch.full_like(slot_g[grp], -1))
    for j in range(PS.SUB):
        env.ideal_cmd[lid, 0] = p["cmd_d"][:, j]; env.ideal_cmd[lid, 1] = p["cmd_v"][:, j]
        _, _, te, trc, _ = env.step(act0)
        restarted |= (te | trc)[lid]
        pr.control_step(None)
        if MODE == "explore" and bool(ev_r.any()):
            ca, sa = any_clear()
            bt = ca < clra_min
            slota = torch.where(bt, sa, slota); clra_min = torch.minimum(clra_min, ca)
        if bool(ev_r.any()) and MODE != "explore":
            cl, yb = target_clear(slot_r)
            better = cl < clr_min
            yb_at = torch.where(better, yb, yb_at); clr_min = torch.minimum(clr_min, cl)
    out = pr.decision(pts, None, restarted)
    cf = env.sim.contact_frame()[lid]
    hk = (cf[:, I_HK].float() - hard0).clamp_min(0)
    on = (cf[:, I_ON].float() - on0).clamp_min(0)
    put("r", out["reward"]); put("hard", (hk[:, :2].sum(1) > 0).float()); put("clr", clr_min); put("yb", yb_at)
    put("prog", out["progress"]); put("lap", out["lap"]); put("clra", clra_min); put("slota", slota)
    ram_done = ram_done | (ev_r & (arm_ram_n > 0) & (on[:, 1] > 0))
    rows = torch.nonzero(ev_r)[:, 0]
    if rows.numel():
        BUF["hardk"][grp[rows], mem_j[rows], rowk[rows]] = hk[rows]
        BUF["onset"][grp[rows], mem_j[rows], rowk[rows]] = on[rows]
    obs.push_scan(); obs.set_plan(pts, p["pv"]); obs.set_plan2(p)
    if bool(restarted.any()):
        obs.reset_rows(torch.nonzero(restarted)[:, 0])
    k_ev = torch.where(active, k_ev + 1, k_ev)
    if kd in (9, 99) or (kd + 1) % 150 == 0:
        print(f"  {(kd + 1) * PS.DT:5.1f} s / {secs:g} s, 사건 {n_events}, 끝난 사건 {sum(len(m) for m in EV['meta'])} "
              f"({time.time() - t0:.0f} s, GPU {torch.cuda.max_memory_allocated(dev) / 2**30:.2f} GiB)", flush=True)

D = {k: (np.concatenate(v, 0) if v else np.zeros((0,))) for k, v in EV.items()}
D.update(arms=np.array(ARMS), kappa=np.array(KAPPA), sig0=np.array(SIG0), sig10=np.array(SIG10), H=np.array(H),
         gamma=np.array(float(ARGS.get("gamma", 0.995))), lam=np.array(float(ARGS.get("lam", 0.95))), hce=np.array(HCE),
         contact_scale=np.array(pr.contact_scale), mode=np.array(MODE), seed=np.array(SEED), name=np.array(ck_path),
         lapL=pr.goal.lap.float().cpu().numpy(), car=np.array([float(env.cfg.vehicle.length), float(env.cfg.vehicle.width)]),
         selftest=np.array(SELFTEST), meta_cols=np.array(["t0", "g", "d0", "dy", "v", "slot", "dstar", "still"]))
os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
np.savez_compressed(out_npz, **D)
print(f"[clone_lab] 사건 {D['meta'].shape[0]}개 저장 {out_npz} ({time.time() - t0:.0f} s)", flush=True)
if SELFTEST:
    print(f"[clone_lab] 자기 점검: 사건 끝 복제-원본 자리 차이 최대 {worst['pos']:.2e} m (복제 {worst['n']}대)", flush=True)
