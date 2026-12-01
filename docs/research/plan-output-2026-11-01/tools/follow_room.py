"""(12-01) 계획 추종기 튜닝 방: plan_follow.PlanFollower의 이득(k_lat, k_head, k_v, k_yaw, slow_tau)을 policy 없이, 정해 둔 plan
은행에서 맞춘다. 기준 = 같은 plan을 같은 출발 상태에서 학습의 실행기(exec_response_la6_curr, nominal: 지연·PWM·서보·요 지연 +
속도 0.24 s 앞 읽기, 운동학 자전거)가 그리는 길. 차 = 대회 차 물리 그대로(comp_car_map08x23 프로필, 시험처럼 잰 값 고정, 무작위화
없음; 명령 지연·서보·속도 고리·모터 지연·타이어·바퀴), GPU에서 묶어 돌림. 벽·LiDAR·policy 없음.

은행(결정론적; 사례 번호 짝수 = 맞춤 반, 홀수 = 확인 반):
  straight   일정 속도 1-7 m/s                       accel / brake  1-7 m/s에서 1.5 / 3 / 4.5 m/s^2 가속·감속
  curve      일정 곡률: 속도 1-7 m/s x 계획 한계(plan_steps.Limits, 옆 여유 0.95) 곡률의 20-95 %, 좌우 -- 그 곡선 위에서 출발
  dodge      3-6 m/s에서 옆으로 0.2-0.4 m를 0.3-0.6 s 안에(사이클로이드 계단), 좌우 -- 한계 밖은 계획 한계가 자름
  sbend      3-6 m/s에서 조향 사인 한 주기(0.6-1.0 s), 그 속도 타이어 한계 옆가속의 40 / 70 %, 좌우
  seq        이어지는 계획: 0.1 s마다 새 plan(차의 측정 속도·직전 계획의 조향에서 굴림)이 각본(지그재그, 곡선 들어갔다 나오기,
             차선 바꿨다 돌아오기, 가속 뒤 감속)을 4 s 따라감; 관측 지연(학습 nominal 17.8 ms -> 제어 주기 0 / 1개, 같은 난수)
plan = plan_steps.roll(행동, 출발 속도, 출발 조향, 학습한 차의 한계): 모양(끝 조향·속도 목표)을 행동으로 되돌려(_spread의 역,
[-1, 1]로 자름) 만든다 -> policy가 낼 수 있는 plan만.
한 plan 사례: 그 제어기가 출발 plan(같은 속도·곡률 유지)을 1.5 s 따라가 정상 상태가 된 뒤, 시험 plan을 받아 1.0 s(다시 계획 없음).
기준은 그 plan의 출발(속도 = 차의 측정 속도, 조향 = plan의 출발 조향)에서 학습 실행기가 그린 길. 점수 = 0.1, 0.2, ... 1.0 s에서
기준 길과의 옆 차이(같은 시각, 기준의 진행 방향에 수직) -> 종류마다 RMS와 |옆|의 95 %. 이어지는 계획은 요 각속도 떨림(요 각속도에서
1 s 이동 평균을 뺀 나머지의 표준편차, 1-4 s)도.
MAP = 규칙 시험의 설정 그대로(state_rl TW MAP + 저속 조향 0.5 m/s, 속도 앞섬 0.141 s; 1 s 한 plan에서는 0.1 s마다 다시 받은 것처럼
앞섬을 0.1 s씩 늘림 -- map_room.py와 같음). 진단 줄 '계획 그대로' = 계획 자체의 점(지연 없이 그대로 실행)과 기준의 차.
이득 찾기 = 맞춤 반에서 Nelder-Mead(목표: 종류마다 (RMS + 95 %)의 평균 + 이어지는 계획의 떨림이 기준을 넘는 만큼 x 0.2 cm/(deg/s)).
인자: [cuda | cpu]  ->  ROOM_OUT(기본 ~/f1sim_runs/follow_room)/room.json + 표(표준 출력)"""
import json, math, os, sys, time
import numpy as np
import torch

from f1sim.params import Config
from f1sim.randomization import ParamSet
from f1sim import map_controller as M
from f1sim import plan_steps as PS
from f1sim import dynamics as dyn
from f1sim import plan_tw
from f1sim.actuators import servo_target, vesc_accel
from f1sim.exec_response import CarResponse, load_config
from f1sim import plan_follow as PF
from f1sim.compbench.engine_exam import apply_physics

PROFILE = os.environ.get("ROOM_PROFILE", "comp_car_map08x23")
CDT = PS.DT / PS.SUB
SETTLE_N = 15                    # decisions (1.5 s) on the start plan before the test plan
T_N = PS.N_STEP * PS.SUB          # 40 control steps (1.0 s) of the test plan
SEQ_S = 4.0
OBS_MEAN = 0.0116 / 2 + 0.01 + 0.002     # la6 obs: scan_rx mean + inference nominal + fixed [s]
MAP_LOWV = 0.5                   # the rules scorer's F1SIM_EXAM_MAP_LOWV
CLASSES = ("straight", "accel", "brake", "curve", "dodge", "sbend")


def exam_map_params():
    """MAP as the rules exam's env builds it (state_rl.plan_env_fields, tw) + the scorer's low-speed steering"""
    from f1sim.learn.state_rl import plan_env_fields
    mp = dict(plan_env_fields({"action": "plan", "plan_format": "tw", "repeat": 4})["plan_follower_map"])
    lead = float(mp.pop("tw_speed_lead", 0.0))
    mp["low_speed_kin"] = MAP_LOWV
    return mp, lead


# ------------------------------------------------------------------ cars
class PhysCar:
    """the competition car's full physics (Sim._roll_physics without walls / IMU / contacts), nominal values"""

    def __init__(self, B, dev, profile=PROFILE):
        self.B, self.dev = B, dev
        cfg = Config()
        if profile:
            self.applied = apply_physics(cfg, {"physics_profile": profile, "pin_identified": True})
        self.cfg = cfg
        self.P = ParamSet(cfg, B, dev, torch.Generator()).P
        self.nominal = {k: float(v[0]) for k, v in self.P.items()}
        self.dt = float(cfg.sim.physics_dt); self.sub = int(round(CDT / self.dt)); self.wheel = bool(cfg.vehicle.wheel_model)
        self.lut, _ = M.config_lut(cfg, device=dev)                  # MAP's table for this car (servo gain 1, trim 0)
        self.H = int(math.ceil((float(self.P["cmd_delay"].max()) + float(self.P["motor_delay"].max())) / CDT)) + 2
        self.ar = torch.arange(B, device=dev)
        self.L = self.nominal["lf"] + self.nominal["lr"]
        self.cal = torch.stack([self.P["steer_bias"], self.P["steer_gain"], self.P["speed_gain"]], 1)   # to_car, exact

    def to_car(self, cmd):
        c = self.cal
        return torch.stack([((cmd[:, 0] - c[:, 0]) / c[:, 1]).clamp(-self.nominal["s_max"], self.nominal["s_max"]),
                            cmd[:, 1] / c[:, 2]], 1)

    def init(self, v, d):
        st = torch.zeros(self.B, dyn.STATE_DIM, device=self.dev)
        st[:, dyn.IVX] = v * 0.97; st[:, dyn.ISTEER] = d
        st[:, dyn.IR] = v * torch.tan(d) / self.L
        st[:, dyn.IOMEGA] = v / self.P["r_w"]
        hist = torch.stack([d, v], 1)[:, None, :].repeat(1, self.H, 1)
        odo = torch.stack([self.v_meas(st), st[:, dyn.IR]], 1)
        return st, torch.zeros(self.B, device=self.dev), hist, odo

    def v_meas(self, st):
        return st[:, dyn.IOMEGA] * self.P["r_w"] if self.wheel else st[:, dyn.IVX]

    def step(self, st, ax, hist, odo, cmd):
        """one control step on the car's command (after calibration) -> ..., the car's measurements (B, 2): its wheel speed
        now and the gyro's mean yaw rate over the step (`PlanFollower.observe`)"""
        hist = torch.cat([cmd[:, None, :], hist[:, :-1]], 1)
        P = self.P
        r_sum = torch.zeros(self.B, device=self.dev)
        for k in range(self.sub):
            age = P["cmd_delay"] - (k + 1) * self.dt
            idx = torch.ceil(age / CDT).long().clamp(0, self.H - 1)
            idx_m = torch.ceil((age + P["motor_delay"]) / CDT).long().clamp(0, self.H - 1)
            steer_tgt = servo_target(hist[self.ar, idx, 0], P)
            a_cmd = vesc_accel(hist[self.ar, idx_m, 1], self.v_meas(st), P)
            st, ax, _ = dyn.step_dynamics(st, steer_tgt, a_cmd, ax, P, P["servo_tau"], self.dt, wheel=self.wheel)
            r_sum = r_sum + st[:, dyn.IR]
        # the measurements: the wheel speed now (the VESC) and the gyro's mean yaw rate over the step (no noise)
        odo = torch.stack([self.v_meas(st), r_sum / self.sub], 1)
        return st, ax, hist, odo


class RefCar:
    """training's executor: the plan's commands through exec_response (nominal car) onto the kinematic bicycle (the
    simulator's ideal rows, `Sim._roll_physics`), on the trained car (params.py)"""

    def __init__(self, B, dev):
        self.B, self.dev = B, dev
        cfg = Config()
        self.P = ParamSet(cfg, B, dev, torch.Generator()).P
        rc = load_config(PF.RESPONSE_CONFIG)
        rc.pop("curriculum", None)
        self.dt = float(cfg.sim.physics_dt); self.sub = int(round(CDT / self.dt))
        self.resp = CarResponse(rc, B, dev, self.dt, CDT, seed=0, nominal=True)
        self.H = int(math.ceil(self.resp.max_delay() / CDT)) + 2
        self.ar = torch.arange(B, device=dev)
        self.all = torch.ones(B, dtype=torch.bool, device=dev)

    def init(self, v, d):
        st = torch.zeros(self.B, dyn.STATE_DIM, device=self.dev)
        st[:, dyn.IVX] = v; st[:, dyn.ISTEER] = d
        L = self.P["lf"] + self.P["lr"]
        b = torch.atan(self.P["lr"] / L * torch.tan(d))
        st[:, dyn.IR] = v * torch.cos(b) * torch.tan(d) / L; st[:, dyn.IVY] = v * torch.tan(b)
        st[:, dyn.IOMEGA] = v / self.P["r_w"]
        self.resp.reset(self.ar, st)
        self.hist = torch.stack([d, v], 1)[:, None, :].repeat(1, self.H, 1)
        return st

    def new_plan(self, rows, p, n_obs):
        self.resp.new_plan(rows, p["cmd_d"][rows], p["cmd_v"][rows])
        self.resp.n_obs[rows] = n_obs[rows] if torch.is_tensor(n_obs) else int(n_obs)

    def step(self, st, cmd):
        cmd = self.resp.on_step(cmd, self.all)
        self.hist = torch.cat([cmd[:, None, :], self.hist[:, :-1]], 1)
        P = self.P
        L = P["lf"] + P["lr"]
        for k in range(self.sub):
            st_prev = st
            d_i, v_i, tan_i = self.resp.substep(k, st_prev, self.hist, P, self.H, self.ar)
            b_i = torch.atan(P["lr"] / L * tan_i)
            r_i = v_i * torch.cos(b_i) * tan_i / L
            vy_i = v_i * torch.tan(b_i)
            psi0 = st_prev[:, dyn.IYAW]
            psim = psi0 + 0.5 * r_i * self.dt
            st = st_prev.clone()
            st[:, dyn.IX] = st_prev[:, dyn.IX] + (v_i * torch.cos(psim) - vy_i * torch.sin(psim)) * self.dt
            st[:, dyn.IY] = st_prev[:, dyn.IY] + (v_i * torch.sin(psim) + vy_i * torch.cos(psim)) * self.dt
            st[:, dyn.IYAW] = psi0 + r_i * self.dt
            st[:, dyn.IVX] = v_i; st[:, dyn.IVY] = vy_i; st[:, dyn.IR] = r_i; st[:, dyn.ISTEER] = d_i
            st[:, dyn.IOMEGA] = v_i / P["r_w"]
        return st


# ------------------------------------------------------------------ plans from shapes
def trained_limits(dev):
    lut, nom = M.config_lut(Config(), device=dev)
    return PS.Limits.from_nominal(nom, lut, M.GRIP_LEVELS.index(1.0), dev, margin=0.95)


def act_for(d_t, v_t, v0, d0, lim):
    """the action whose plan comes closest to the step-end targets d_t / v_t (B, N): step_targets' spread inverted step by
    step from the plan's own previous step, clamped to [-1, 1] (a target the car cannot reach is cut, as the policy's is)"""
    ds = lim.sv_max * PS.DT
    v, d = v0.float(), d0.float()
    a_t, a_v = [], []
    inv = lambda x, lo, hi: (2.0 * (x - lo) / (hi - lo).clamp_min(1e-9) - 1.0).clamp(-1.0, 1.0)
    for k in range(PS.N_STEP):
        fwd = v >= 0
        v_lo = torch.where(fwd, v - lim.a_brake * PS.DT, v - lim.a_acc * PS.DT).clamp(min=-PS.V_REV)
        v_hi = torch.where(fwd, v + lim.a_acc * PS.DT, v + lim.a_brake * PS.DT).clamp(max=PS.V_FWD)
        slowest = torch.where((v_lo <= 0) & (v_hi >= 0), torch.zeros_like(v), torch.minimum(v_lo.abs(), v_hi.abs()))
        d_grip = torch.minimum(PS.kappa_to_steer(lim.kappa_at(slowest), lim), torch.full_like(v, lim.s_max))
        lo = torch.maximum(d - ds, -d_grip); hi = torch.minimum(d + ds, d_grip)
        bad = lo > hi
        edge = torch.where(d > 0, d - ds, d + ds)
        lo = torch.where(bad, edge, lo); hi = torch.where(bad, edge, hi)
        a = inv(d_t[:, k], lo, hi); a_t.append(a)
        d = PS._spread(a, lo, hi)
        vcap = torch.maximum(lim.speed_for(PS.steer_to_kappa(d, lim)), slowest)
        hi_v = torch.maximum(torch.minimum(v_hi, vcap), torch.maximum(v_lo, -vcap)); lo_v = torch.maximum(v_lo, -vcap)
        b = inv(v_t[:, k], lo_v, hi_v); a_v.append(b)
        v = PS._spread(b, lo_v, hi_v)
    return torch.cat([torch.stack(a_t, 1), torch.stack(a_v, 1)], 1)


def bank(dev, lim):
    """single-plan cases: start speed / steering (the start plan held), step-end targets of the test plan, class"""
    t = torch.arange(1, PS.N_STEP + 1, device=dev, dtype=torch.float32) * PS.DT       # step ends
    rows = []                                                         # (cls, v0, d0, d_t (N,), v_t (N,), group)
    L = lim.wheelbase
    ks = lambda v: float(lim.kappa_at(torch.tensor([v], device=dev))[0])
    for v in np.linspace(1.0, 7.0, 13):
        rows.append(("straight", v, 0.0, torch.zeros(PS.N_STEP, device=dev), torch.full((PS.N_STEP,), v, device=dev)))
    for v in np.linspace(1.0, 6.5, 12):
        for a in (1.5, 3.0, 4.5):
            rows.append(("accel", v, 0.0, torch.zeros(PS.N_STEP, device=dev), (v + a * t).clamp(max=PS.V_FWD)))
    for v in np.linspace(2.0, 7.0, 11):
        for a in (1.5, 3.0, 4.5):
            rows.append(("brake", v, 0.0, torch.zeros(PS.N_STEP, device=dev), (v - a * t).clamp(min=0.3)))
    for v in np.linspace(1.0, 7.0, 13):
        for f in (0.2, 0.35, 0.5, 0.65, 0.8, 0.95):
            for sg in (1.0, -1.0):
                d = sg * math.atan(f * ks(v) * L)
                rows.append(("curve", v, d, torch.full((PS.N_STEP,), d, device=dev), torch.full((PS.N_STEP,), v, device=dev)))
    for v in (3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0):
        for A in (0.2, 0.3, 0.4):
            for T in (0.3, 0.4, 0.5, 0.6):
                for sg in (1.0, -1.0):
                    tau = (t / T).clamp(max=1.0)
                    ydd = torch.where(t < T, 2 * math.pi * A / T ** 2 * torch.sin(2 * math.pi * tau), torch.zeros_like(t))
                    d = sg * torch.atan(ydd / v ** 2 * L)
                    rows.append(("dodge", v, 0.0, d, torch.full((PS.N_STEP,), v, device=dev)))
    for v in (3.0, 4.0, 5.0, 6.0):
        for f in (0.4, 0.7):
            for T in (0.6, 0.8, 1.0):
                for sg in (1.0, -1.0):
                    dmax = math.atan(f * ks(v) * L)
                    d = sg * dmax * torch.where(t < T, torch.sin(2 * math.pi * t / T), torch.zeros_like(t))
                    rows.append(("sbend", v, 0.0, d, torch.full((PS.N_STEP,), v, device=dev)))
    # the halves: a case and its mirror image (the other side) are one group, groups alternate within each class -- so the
    # held-out half has other shapes (the next speed / curvature / dodge time ...), not the tuned cases mirrored
    grp, prev = [], None
    for r in rows:
        key = (r[0], round(float(r[1]), 6), round(abs(float(r[2])), 6), tuple(np.round(np.abs(r[3].cpu().numpy()), 6)),
               tuple(np.round(r[4].cpu().numpy(), 6)))
        grp.append(grp[-1] if (grp and key == prev) else (grp[-1] + 1 if grp else 0))
        prev = key
    c = {"cls": np.array([r[0] for r in rows]), "v0": torch.tensor([r[1] for r in rows], device=dev, dtype=torch.float32),
         "d0": torch.tensor([r[2] for r in rows], device=dev, dtype=torch.float32),
         "d_t": torch.stack([r[3] for r in rows]), "v_t": torch.stack([r[4] for r in rows])}
    # the tuning half: every other group (a case and its mirror) of each class in the class's grid order, the rest held out
    half = np.zeros(len(rows), bool)
    grp = np.array(grp)
    for k in CLASSES:
        ii = np.nonzero(c["cls"] == k)[0]
        g_ = np.unique(grp[ii])
        half[ii] = np.isin(grp[ii], g_[::2])
    c["tune"] = half
    return c


def seq_scripts(dev, lim):
    """replanned sequences: each a function of time -> (steering target, speed target), 4 s"""
    L = lim.wheelbase
    ks = lambda v: float(lim.kappa_at(torch.tensor([v], device=dev))[0])
    out = []
    for v in (3.0, 5.0, 7.0):
        for P_ in (1.0, 1.5, 2.0):
            for f in (0.3, 0.6):
                dm = math.atan(f * ks(v) * L)
                out.append(("zigzag", v, lambda tt, dm=dm, P_=P_: dm * np.sin(2 * math.pi * tt / P_) * (tt >= 0.5), lambda tt, v=v: v + 0 * tt))
        for f in (0.6, 0.9):
            for sg in (1.0, -1.0):
                dm = sg * math.atan(f * ks(v) * L)
                out.append(("curve_in_out", v, lambda tt, dm=dm: dm * np.clip(np.minimum(tt - 1.0, 3.0 - tt) / 0.3, 0, 1),
                            lambda tt, v=v: v + 0 * tt))
    for v in (3.0, 4.5, 6.0):
        for A in (0.2, 0.3):
            for sg in (1.0, -1.0):
                T = 0.5
                def dfun(tt, v=v, A=A, sg=sg, T=T):
                    out_ = np.zeros_like(tt)
                    for t0, s in ((1.0, sg), (2.5, -sg)):
                        u = (tt - t0) / T
                        m = (u >= 0) & (u <= 1)
                        out_ = out_ + np.where(m, s * np.arctan(2 * math.pi * A / T ** 2 * np.sin(2 * math.pi * u) / v ** 2 * L), 0.0)
                    return out_
                out.append(("lane_back", v, dfun, lambda tt, v=v: v + 0 * tt))
    for v in (2.0, 3.0):
        out.append(("speed_up_down", v, lambda tt: 0 * tt, lambda tt, v=v: np.clip(v + 3.0 * (tt - 0.5), v, 7.0) - np.clip(4.0 * (tt - 2.3), 0, 7.0 - v)))
    return out


# ------------------------------------------------------------------ the follower and MAP on the physics car
def make_follower(B, dev, car, g, **kw):
    return PF.PlanFollower(B, dev, s_max=car.nominal["s_max"], lut=car.lut, grip=M.GRIP_LEVELS.index(1.0), wheelbase=car.L,
                           lr=car.nominal["lr"], k_lat=g["k_lat"], k_head=g["k_head"], k_v=g["k_v"], k_yaw=g["k_yaw"],
                           slow_tau=g["slow_tau"], **kw)


def reanchor(fol, st, pose0, lr):
    """a single 1 s plan stands for one re-issued every 0.1 s: the follower's odometry origin moved so that its pose in the
    plan's frame is the car's true one now (a fresh plan is anchored at the true pose; the odometry then runs <= 0.1 s, as on
    the car) -- the plan itself unchanged"""
    T = to_frame(st[:, None, :3], pose0)[:, 0]
    q = torch.stack([T[:, 0] - lr * torch.cos(T[:, 2]) + lr, T[:, 1] - lr * torch.sin(T[:, 2])], 1)
    dr = fol.dr
    oy = dr[:, 2] - T[:, 2]
    c, s = torch.cos(oy), torch.sin(oy)
    fol.O = torch.stack([dr[:, 0] - (c * q[:, 0] - s * q[:, 1]), dr[:, 1] - (s * q[:, 0] + c * q[:, 1]), oy], 1)


class _Inner:
    def __init__(self, B, dev, s_max):
        self.B, self.device, self.s_max, self.spec, self.last_ref = B, dev, s_max, None, None

    def __call__(self, action, v_meas, cap, yaw_rate=None, delay=None):
        return torch.zeros(self.B, 2, device=self.device)


def make_map(B, dev, car):
    mp, lead = exam_map_params()
    trk = M.MAPPlanTracker(_Inner(B, dev, car.nominal["s_max"]), car.lut, M.MAPParams.from_dict(dict(M.POLICY_MAP, **mp)), car.nominal)
    trk.map_rows = torch.ones(B, dtype=torch.bool, device=dev)
    trk.P = car.P; trk.tw = True; trk.tw_fmt = "tw"; trk.tw_speed_lead = lead; trk.auto_backout = False
    trk.hold_rows = torch.zeros(B, dtype=torch.bool, device=dev)
    trk.pose_now = torch.zeros(B, 3, device=dev)
    return trk, lead


def tw_kv(p, lim):
    idx = torch.arange(0, PS.N_STEP + 1, device=p["v"].device) * PS.SUB
    dk, vk = p["delta"][:, idx], p["v"][:, idx]
    return (torch.tan(0.5 * (dk[:, 1:] + dk[:, :-1])) / lim.wheelbase).contiguous(), (0.5 * (vk[:, 1:] + vk[:, :-1])).contiguous()


def map_release(trk, rows, kv, pose):
    """obs_delay.PlanDelay.before_tracker: a plan that arrives late is held from the pose it was made at"""
    path, pv, pk, d_tw, tot_tw = plan_tw.run_path(kv[0], kv[1], M.PLAN_WP_SPACING,
                                                  int(math.ceil((kv[0].shape[1] * plan_tw.TW_DT * plan_tw.V_FWD + M.PLAN_WP_EXTRA_M) / M.PLAN_WP_SPACING)) + 1)
    v1 = torch.where(kv[1][:, 0].abs() < plan_tw.V_STOP, torch.zeros_like(kv[1][:, 0]), kv[1][:, 0])
    hp, hv, hk, h0 = trk._held
    m = rows
    trk._held = (torch.where(m[:, None, None], path, hp), torch.where(m[:, None], pv, hv), torch.where(m[:, None], pk, hk),
                 torch.where(m[:, None], pose, h0))
    a, b, c = trk._held_tw
    trk._held_tw = (torch.where(m, d_tw, a), torch.where(m, tot_tw, b), torch.where(m, v1, c))
    trk._held_ref = None


def start_plan(c, v_meas, lim):
    """the start plan (speed and steering held) from the car's measured speed"""
    N = PS.N_STEP
    act = act_for(c["d0"][:, None].expand(-1, N), c["v0"][:, None].expand(-1, N), v_meas, c["d0"], lim)
    return PS.roll(act, v_meas, c["d0"], lim)


def run_single(kind, c, dev, lim, g=None, car=None, fol_kw=None, anchor=True):
    """one controller ("follow" | "map") on every single-plan case: settle on the start plan, then the test plan for 1 s.
    -> the plan, the car's CoG path in the plan's frame (B, T_N + 1, 3), its start speed, settled slip [deg]. `anchor`: the
    follower's odometry re-anchored every 0.1 s (`reanchor`)"""
    B = c["v0"].shape[0]
    car = car or PhysCar(B, dev)
    st, ax, hist, odo = car.init(c["v0"], c["d0"])
    if kind == "follow":
        fol = make_follower(B, dev, car, g, **(fol_kw or {}))
    else:
        trk, lead = make_map(B, dev, car)
        cap = torch.full((B,), 10.0, device=dev); a0 = torch.zeros(B, 2, device=dev)
    allr = torch.ones(B, dtype=torch.bool, device=dev)
    for i in range(SETTLE_N):
        p = start_plan(c, car.v_meas(st), lim)
        if kind == "follow":
            fol.observe(odo[:, 0], odo[:, 1])
            fol.set_plan(allr, p["x"], p["y"], p["psi"], p["v"], p["delta"], k0=0, origin=fol.pose())
        else:
            trk.tw_kv = tw_kv(p, lim); trk.tw_speed_lead = lead
        for j in range(PS.SUB):
            if kind == "follow":
                if j > 0:
                    fol.observe(odo[:, 0], odo[:, 1])
                cmd = fol.command_dr()
            else:
                trk.hold_rows = torch.full((B,), j > 0, dtype=torch.bool, device=dev)
                trk.pose_now = st[:, :3]
                cmd = trk(a0, car.v_meas(st), cap, st[:, dyn.IR], delay=car.P["cmd_delay"] + 0.5 * car.P["servo_tau"])
            st, ax, hist, odo = car.step(st, ax, hist, odo, car.to_car(cmd))
    b_kin = torch.atan(car.nominal["lr"] / car.L * torch.tan(st[:, dyn.ISTEER]))
    slip0 = torch.rad2deg((torch.atan2(st[:, dyn.IVY], st[:, dyn.IVX].abs().clamp_min(0.3)) - b_kin).abs())
    v0 = car.v_meas(st)
    act = act_for(c["d_t"], c["v_t"], v0, c["d0"], lim)
    p = PS.roll(act, v0, c["d0"], lim)
    pose0 = st[:, :3].clone()
    if kind == "follow":
        fol.observe(odo[:, 0], odo[:, 1])
        fol.set_plan(allr, p["x"], p["y"], p["psi"], p["v"], p["delta"], k0=0, origin=fol.pose())
    else:
        trk.tw_kv = tw_kv(p, lim)
    S = [st[:, :3].clone()]
    for j in range(T_N):
        if kind == "follow":
            if j > 0:
                fol.observe(odo[:, 0], odo[:, 1])
            if anchor and j > 0 and j % PS.SUB == 0:
                reanchor(fol, st, pose0, car.nominal["lr"])
            cmd = fol.command_dr()
        else:
            w = j // PS.SUB
            trk.tw_speed_lead = lead + PS.DT * w             # as if re-issued every 0.1 s (map_room.py)
            trk.hold_rows = torch.full((B,), j > 0, dtype=torch.bool, device=dev)
            trk.pose_now = st[:, :3]
            cmd = trk(a0, car.v_meas(st), cap, st[:, dyn.IR], delay=car.P["cmd_delay"] + 0.5 * car.P["servo_tau"])
        st, ax, hist, odo = car.step(st, ax, hist, odo, car.to_car(cmd))
        S.append(st[:, :3].clone())
    return p, to_frame(torch.stack(S, 1), pose0), v0, slip0


def to_frame(S, pose0):
    c, s = torch.cos(pose0[:, 2])[:, None], torch.sin(pose0[:, 2])[:, None]
    dx, dy = S[..., 0] - pose0[:, 0:1], S[..., 1] - pose0[:, 1:2]
    return torch.stack([c * dx + s * dy, -s * dx + c * dy, S[..., 2] - pose0[:, 2:3]], -1)


def run_ref(p, v0, d0, dev):
    """training's executor on the plan from the same start: (B, T_N + 1, 3) CoG path"""
    B = v0.shape[0]
    ref = RefCar(B, dev)
    st = ref.init(v0, d0)
    ref.new_plan(torch.arange(B, device=dev), p, 0)
    S = [st[:, :3].clone()]
    for j in range(T_N):
        st = ref.step(st, torch.stack([p["cmd_d"][:, j], p["cmd_v"][:, j]], 1))
        S.append(st[:, :3].clone())
    return torch.stack(S, 1)


def lat_dev(S, R):
    """(B, 10, 2) lateral and longitudinal offset of path S from reference R at 0.1 .. 1.0 s (same instant, R's heading)"""
    j = torch.arange(1, 11, device=S.device) * PS.SUB
    dx, dy = S[:, j, 0] - R[:, j, 0], S[:, j, 1] - R[:, j, 1]
    psi = R[:, j, 2]
    return torch.stack([-torch.sin(psi) * dx + torch.cos(psi) * dy, torch.cos(psi) * dx + torch.sin(psi) * dy], -1).cpu().numpy()


# ------------------------------------------------------------------ sequences
def run_seq(kind, scripts, dev, lim, g=None, seed=1201):
    """closed loop, a new plan every 0.1 s from the car's own state, the observation delay n in {0, 1} control steps
    (same draws for every kind): -> yaw rate (B, steps) [rad/s], lateral of the path to the script's own executor, n"""
    B = len(scripts)
    n_dec = int(round(SEQ_S / PS.DT))
    rng = np.random.default_rng(seed)
    x = OBS_MEAN / CDT
    n_obs = torch.tensor((rng.random((n_dec, B)) < (x - math.floor(x))).astype(np.int64) + int(math.floor(x)), device=dev)
    n_obs[0] = 0
    v_set = torch.tensor([s[1] for s in scripts], device=dev, dtype=torch.float32)
    tt = lambda t0: np.arange(1, PS.N_STEP + 1) * PS.DT + t0
    tgt = lambda i: (torch.tensor(np.stack([s[2](tt(i * PS.DT)) for s in scripts]), device=dev, dtype=torch.float32),
                     torch.tensor(np.stack([s[3](tt(i * PS.DT)) for s in scripts]), device=dev, dtype=torch.float32))
    allr = torch.ones(B, dtype=torch.bool, device=dev)
    d_last = torch.zeros(B, device=dev)
    R = []
    if kind == "ref":
        car = RefCar(B, dev)
        st = car.init(v_set, d_last)
        cur = None
        for i in range(n_dec):
            d_t, v_t = tgt(i)
            v0 = st[:, dyn.IVX]
            p = PS.roll(act_for(d_t, v_t, v0, d_last, lim), v0, d_last, lim)
            car.new_plan(torch.arange(B, device=dev), p, n_obs[i])
            for j in range(PS.SUB):
                # the env's command = this decision's plan at j (on_step swaps in the last plan's inside the delay)
                st = car.step(st, torch.stack([p["cmd_d"][:, j], p["cmd_v"][:, j]], 1))
                R.append(st[:, dyn.IR].clone())
            d_last = p["delta"][:, PS.SUB]
        return torch.stack(R, 1).cpu().numpy(), n_obs
    car = PhysCar(B, dev)
    st, ax, hist, odo = car.init(v_set, d_last)
    if kind == "follow":
        fol = make_follower(B, dev, car, g)
        pend = None
    else:
        trk, lead = make_map(B, dev, car)
        cap = torch.full((B,), 10.0, device=dev); a0 = torch.zeros(B, 2, device=dev)
        kk = vv = None
        pend = None
    k_now = torch.zeros(B, dtype=torch.long, device=dev)
    D_act = None
    for i in range(n_dec):
        d_t, v_t = tgt(i)
        v0 = car.v_meas(st)
        if D_act is not None:                                     # the kinematic steering of the plan in effect, now
            d_last = D_act.gather(1, k_now.clamp(max=D_act.shape[1] - 1)[:, None])[:, 0]
        p = PS.roll(act_for(d_t, v_t, v0, d_last, lim), v0, d_last, lim)
        n = n_obs[i]
        pose_dec = st[:, :3].clone()
        if kind == "follow":
            fol.observe(odo[:, 0], odo[:, 1])
            odo_dec = fol.pose()                                  # the plan's origin: the dead reckoning at its observation
        for j in range(PS.SUB):
            rel = (n == j) if i > 0 else allr & (j == 0)          # rows whose new plan arrives this step
            if kind == "follow":
                if j > 0:
                    fol.observe(odo[:, 0], odo[:, 1])
                if bool(rel.any()):
                    fol.set_plan(rel, p["x"][rel], p["y"][rel], p["psi"][rel], p["v"][rel], p["delta"][rel],
                                 k0=n[rel] if i > 0 else 0, origin=odo_dec[rel])
                    D_act = p["delta"].clone() if D_act is None else torch.where(rel[:, None], p["delta"], D_act)
                    k_now = torch.where(rel, n if i > 0 else torch.zeros_like(n), k_now)
                cmd = fol.command_dr()
            else:
                kv = tw_kv(p, lim)
                if i == 0 and j == 0:
                    trk.tw_kv = (kv[0].clone(), kv[1].clone())
                    trk.hold_rows = torch.zeros(B, dtype=torch.bool, device=dev)
                else:
                    if bool(rel.any()):
                        trk.tw_kv[0].copy_(torch.where(rel[:, None], kv[0], trk.tw_kv[0]))
                        trk.tw_kv[1].copy_(torch.where(rel[:, None], kv[1], trk.tw_kv[1]))
                        trk.tw_kv = (trk.tw_kv[0].clone(), trk.tw_kv[1].clone())
                        map_release(trk, rel, kv, pose_dec)
                    trk.hold_rows = torch.ones(B, dtype=torch.bool, device=dev)
                if bool(rel.any()):
                    D_act = p["delta"].clone() if D_act is None else torch.where(rel[:, None], p["delta"], D_act)
                    k_now = torch.where(rel, n if i > 0 else torch.zeros_like(n), k_now)
                trk.pose_now = st[:, :3]
                cmd = trk(a0, car.v_meas(st), cap, st[:, dyn.IR], delay=car.P["cmd_delay"] + 0.5 * car.P["servo_tau"])
            st, ax, hist, odo = car.step(st, ax, hist, odo, car.to_car(cmd))
            k_now = k_now + 1
            R.append(st[:, dyn.IR].clone())
    return torch.stack(R, 1).cpu().numpy(), n_obs


def wobble(r):
    """(B,) [deg/s] std of the yaw rate minus its 1 s moving average, 1-4 s"""
    w = int(round(1.0 / CDT))
    k = np.ones(w) / w
    out = []
    for row in r:
        ma = np.convolve(row, k, mode="same")
        seg = slice(int(1.0 / CDT), len(row) - w // 2)
        out.append(np.degrees(np.std(row[seg] - ma[seg])))
    return np.array(out)


# ------------------------------------------------------------------ scoring
SPEED_CLASSES = ("straight", "accel", "brake")


def per_class(dev, c, sel):
    """{class: (lateral RMS, lateral p95, longitudinal RMS, longitudinal p95 [cm], n)}"""
    out = {}
    for k in CLASSES:
        m = sel & (c["cls"] == k)
        if not m.any():
            out[k] = (np.nan,) * 4 + (0,)
            continue
        a, b = np.abs(dev[m, :, 0]).reshape(-1), np.abs(dev[m, :, 1]).reshape(-1)
        out[k] = (100 * float(np.sqrt(np.mean(a ** 2))), 100 * float(np.percentile(a, 95)),
                  100 * float(np.sqrt(np.mean(b ** 2))), 100 * float(np.percentile(b, 95)), int(m.sum()))
    return out


def objective(pc, wob_excess):
    """mean over classes of RMS + p95 [cm] -- lateral, or longitudinal for the speed-only classes (their lateral is 0) --
    + 0.2 cm per deg/s of yaw wobble above training's executor on the sequences"""
    return float(np.mean([(v[2] + v[3]) if k in SPEED_CLASSES else (v[0] + v[1]) for k, v in pc.items()])) + 0.2 * max(0.0, wob_excess)


def main():
    torch.set_grad_enabled(False)
    dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda")
    if dev.type == "cuda":
        print(f"[room] GPU {torch.cuda.get_device_name(dev)}", flush=True)
    O = os.path.expanduser(os.environ.get("ROOM_OUT", "~/f1sim_runs/follow_room"))
    os.makedirs(O, exist_ok=True)
    lim = trained_limits(dev)
    c = bank(dev, lim)
    scripts = seq_scripts(dev, lim)
    B = len(c["cls"])
    print(f"[room] 한 plan 사례 {B}개 (맞춤 반 {int(c['tune'].sum())}, 확인 반 {int((~c['tune']).sum())}), 이어지는 계획 {len(scripts)}개, "
          f"차 {PROFILE}", flush=True)
    car = PhysCar(B, dev)
    print(f"[room] 차: cmd_delay {car.nominal['cmd_delay']:.3f} servo_tau {car.nominal['servo_tau']:.4f} motor_delay "
          f"{car.nominal['motor_delay']:.3f} motor_tau {car.nominal['motor_tau']:.4f} steer_gain {car.nominal['steer_gain']:.4f} "
          f"steer_bias {car.nominal['steer_bias']:.4f} mu {car.nominal['mu']:.2f}", flush=True)
    r_ref, n_obs = run_seq("ref", scripts, dev, lim)
    wob_ref = wobble(r_ref)
    # sequence halves: mirrored pairs (curve_in_out, lane_back: the side innermost) together, groups alternating
    sg, prev = [], None
    for k_, s_ in enumerate(scripts):
        key = (s_[0], s_[1], round(abs(float(np.abs(s_[2](np.linspace(0, SEQ_S, 41))).max())), 6))
        sg.append(sg[-1] if (sg and key == prev) else (sg[-1] + 1 if sg else 0))
        prev = key
    seq_tune = np.array(sg) % 2 == 0
    cache = {}

    def evaluate(g):
        key = json.dumps(g, sort_keys=True)
        if key not in cache:
            p, S, v0, slip0 = run_single("follow", c, dev, lim, g, car=PhysCar(B, dev))
            Rf = run_ref(p, v0, c["d0"], dev)
            r, _ = run_seq("follow", scripts, dev, lim, g)
            cache[key] = (lat_dev(S, Rf), wobble(r), slip0.cpu().numpy(), p, S, Rf)
        return cache[key]

    g0 = dict(k_lat=PF.K_LAT, k_head=PF.K_HEAD, k_v=PF.K_V, k_yaw=PF.K_YAW, slow_tau=PF.SLOW_TAU)
    t0 = time.time()
    d0_, w0_, slip_f, _, _, _ = evaluate(g0)
    print(f"[room] 한 번 평가 {time.time() - t0:.1f} s", flush=True)
    ok = slip_f <= 6.0
    print(f"[room] 정착 뒤 자전거보다 6도 넘게 미끄러지는 출발 {int((~ok).sum())}개는 뺌", flush=True)
    tune = c["tune"] & ok
    names = ("k_lat", "k_head", "k_v", "k_yaw", "slow_tau")
    lo = np.array([0.0, 0.0, 0.0, 0.0, 0.02]); hi = np.array([3.0, 3.0, 4.0, 2.0, 0.5])
    log = []

    def J(x):
        x = np.clip(x, lo, hi)
        g = dict(zip(names, (float(v) for v in x)))
        dl, wb, _, _, _, _ = evaluate(g)
        pc = per_class(dl, c, tune)
        exc = float(np.mean(wb[seq_tune] - wob_ref[seq_tune]))
        j = objective(pc, exc)
        log.append((g, j))
        return j
    from scipy.optimize import minimize
    x0 = np.array([g0[k] for k in names])
    init = np.stack([x0] + [np.clip(x0 + np.eye(5)[i] * 0.2 * (hi - lo)[i], lo, hi) for i in range(5)])
    res = minimize(J, x0, method="Nelder-Mead", options=dict(maxfev=int(os.environ.get("ROOM_MAXFEV", 150)), initial_simplex=init,
                                                             xatol=1e-3, fatol=0.02))
    best = dict(zip(names, (round(float(v), 3) for v in np.clip(res.x, lo, hi))))
    print(f"[room] Nelder-Mead {len(log)}번 ({time.time() - t0:.0f} s): {json.dumps(best)}  목표 {res.fun:.2f}", flush=True)
    # the held-out half: the follower (tuned), MAP, the plan itself
    held = (~c["tune"]) & ok
    dl_b, wb_b, _, p_b, S_b, Rf_b = evaluate(best)
    pM, SM, v0M, slipM = run_single("map", c, dev, lim, car=PhysCar(B, dev))
    RM = run_ref(pM, v0M, c["d0"], dev)
    dl_m = lat_dev(SM, RM)
    rM, _ = run_seq("map", scripts, dev, lim)
    wb_m = wobble(rM)
    # the plan's own poses (driven with no lag) against the same reference (the follower's plans)
    Pp = torch.stack([p_b["x"], p_b["y"], p_b["psi"]], -1)
    dl_p = lat_dev(Pp, Rf_b)
    # diagnostics (tuned gains): no steering lead / servo inversion (the plan's command schedule sent as training's executor
    # gets it: read at now + h/2); the odometry
    # left to run the whole second (no re-anchoring every 0.1 s)
    pN, SN, v0N, _ = run_single("follow", c, dev, lim, best, car=PhysCar(B, dev), fol_kw=dict(delay=0.0, servo_tau=0.0))
    dl_n = lat_dev(SN, run_ref(pN, v0N, c["d0"], dev))
    pA, SA, v0A, _ = run_single("follow", c, dev, lim, best, car=PhysCar(B, dev), anchor=False)
    dl_a = lat_dev(SA, run_ref(pA, v0A, c["d0"], dev))
    rows = {"follow": per_class(dl_b, c, held), "map": per_class(dl_m, c, held), "plan": per_class(dl_p, c, held),
            "follow_tune_half": per_class(dl_b, c, tune), "follow_g0": per_class(d0_, c, held),
            "follow_no_lead": per_class(dl_n, c, held), "follow_odom_1s": per_class(dl_a, c, held)}
    hs = ~seq_tune
    wob = {"ref": float(np.mean(wob_ref[hs])), "follow": float(np.mean(wb_b[hs])), "map": float(np.mean(wb_m[hs])),
           "follow_g0": float(np.mean(w0_[hs])), "ref_all": float(np.mean(wob_ref)), "follow_all": float(np.mean(wb_b)),
           "map_all": float(np.mean(wb_m))}
    by_seq = {}
    for k in sorted({s[0] for s in scripts}):
        m = np.array([s[0] == k for s in scripts]) & hs
        by_seq[k] = {"ref": float(np.mean(wob_ref[m])), "follow": float(np.mean(wb_b[m])), "map": float(np.mean(wb_m[m])), "n": int(m.sum())}
    print("\n== 확인 반: 학습 실행기 길과의 차이 [cm] (0.1-1.0 s) — 옆 RMS / 95 %, (속도만 바뀌는 종류) 앞뒤 RMS / 95 % ==")
    cols = (("follow", "계획 추종"), ("map", "MAP"), ("plan", "계획 그대로"), ("follow_no_lead", "앞섬 없음"),
            ("follow_odom_1s", "오도 1 s"), ("follow_g0", "시작 이득"))
    print(f"{'종류':<10}{'n':>4}" + "".join(f"{nm:>16}" for _, nm in cols))
    for k in CLASSES:
        print(f"{k:<10}{rows['follow'][k][4]:>4}" + "".join(f"{rows[r][k][0]:>9.1f} /{rows[r][k][1]:>5.1f}" for r, _ in cols))
        if k in SPEED_CLASSES:
            print(f"{'  앞뒤':<10}{'':>4}" + "".join(f"{rows[r][k][2]:>9.1f} /{rows[r][k][3]:>5.1f}" for r, _ in cols))
    print(f"\n== 이어지는 계획(확인 반 {int(hs.sum())}개): 요 각속도 떨림 [deg/s] 평균 ==")
    print(f"학습 실행기 {wob['ref']:.2f} | 계획 추종 {wob['follow']:.2f} | MAP {wob['map']:.2f}   (전체 {len(scripts)}개: "
          f"{wob['ref_all']:.2f} / {wob['follow_all']:.2f} / {wob['map_all']:.2f})")
    for k, v in by_seq.items():
        print(f"  {k:<14} n {v['n']}: 학습 실행기 {v['ref']:.2f} | 계획 추종 {v['follow']:.2f} | MAP {v['map']:.2f}")
    json.dump({"best": best, "g0": g0, "rows": rows, "wobble": wob, "by_seq": by_seq, "n_cases": B,
               "excluded_slip": int((~ok).sum()), "profile": PROFILE, "log": [(g, j) for g, j in log]},
              open(os.path.join(O, "room.json"), "w"), ensure_ascii=False, indent=1)
    print(f"[room] 저장 {os.path.join(O, 'room.json')}", flush=True)


if __name__ == "__main__":
    main()
