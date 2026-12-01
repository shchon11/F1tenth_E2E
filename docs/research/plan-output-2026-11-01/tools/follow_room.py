"""(12-01) 계획 추종기 튜닝 방: plan_follow.PlanFollower(모형 기준 추종, 12-01 밤)의 이득(k_lat, k_head, k_v, k_yaw, slow_tau)을 policy
없이 맞춘다. 차 = 대회 차 물리 그대로(comp_car_map08x23 프로필, 시험처럼 잰 값 고정, 무작위화 없음; 명령 지연·서보·속도 고리·모터
지연·타이어·바퀴), GPU에서 묶어 돌림. 벽·LiDAR·policy 없음.

맞춤 = 닫힌 고리의 이어지는 계획(4 s, 0.1 s마다 새 plan을 차의 측정 속도와 지금 계획의 조향에서 각본의 목표 쪽으로 굴림, 관측 지연
학습 nominal 17.8 ms -> 제어 주기 0 / 1개, 같은 난수):
  curve  0.5 s 곧게, 그다음 plan 한계 곡률의 60 / 75 / 90 %로 계속 돌기, 3-6 m/s, 좌우
  dodge  1.0 s에 0.2 / 0.3 / 0.4 m를 0.4 / 0.6 s 안에 옆으로, 2.5 s에 되돌아옴, 3-6 m/s, 좌우 (한계 밖은 계획 한계가 자름)
  sbend  0.5 s부터 조향 사인(주기 0.8 / 1.2 / 1.6 s, 한계 곡률의 50 / 80 %), 3-6 m/s, 좌우
  speed  곧게, 속도를 2 / 3.5 m/s^2로 올렸다 내림
  모양 묶음(좌우 거울은 같은 묶음)을 번갈아 맞춤 반 / 확인 반 -> 확인 반은 다른 속도·곡률·모양.
지표 = 제어 주기마다 차의 참 무게중심과 '지금 따르는 계획의 기준'(그 계획을 학습 실행기 -- exec_response_la6_curr nominal -- 가
관측 시각부터 달렸을 길, plan_follow.PlanFollower.ref_now; MAP은 같은 기준을 그림자 추종기로 셈)의 옆(+ = 그 기준이 도는 쪽의 바깥)·
앞뒤 차이, 0.5 s부터 -> 종류마다 RMS·95 %·평균. 요 각속도 떨림(1 s 이동 평균을 뺀 나머지의 표준편차, 1-4 s).
목표 = 종류마다 (옆 RMS + 95 %) + 0.5 (앞뒤 RMS + 95 %)의 평균 + 학습 실행기보다 큰 떨림 x 0.2 cm/(deg/s). Nelder-Mead.
정책 기록(ROOM_REC = exam_record F1SIM_EXAM_SAVE_PLAN의 _plan.npz들, 40결정 창): 같은 지표로 따로 적기만(범위 확인, 이득 고르기에 안 씀).
덧붙여 한 plan 1 s(열린 고리) 은행: 그 제어기가 출발 plan을 1.5 s 따라 정상 상태가 된 뒤 시험 plan 하나를 1.0 s, 기준 = 같은 출발에서
학습 실행기(exec_response, 1 ms)가 그린 길, 0.1-1.0 s의 옆(속도 종류는 앞뒤) 차이.
MAP = 규칙 시험의 설정 그대로(state_rl TW MAP + 저속 조향 0.5 m/s, 속도 앞섬 0.141 s; 참 자세).
인자: [cuda | cpu]  ->  ROOM_OUT(기본 ~/f1sim_runs/follow_room)/room_mref.json + 표(표준 출력)"""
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


SEQ_CLASSES = ("curve", "dodge", "sbend", "speed")


def seq_scripts(dev, lim):
    """closed-loop replanned sequences, 4 s each: (class, start speed, steering target f(t), speed target f(t), group). The
    group is every parameter but the side: a sequence and its mirror image share it, and the halves alternate groups --
    so the held-out half has other speeds / curvatures / shapes
      curve  0.5 s straight, then a sustained curve at 60 / 75 / 90 % of the plan limit's curvature, 3-6 m/s
      dodge  a lane change of 0.2 / 0.3 / 0.4 m in 0.4 / 0.6 s at 1.0 s and back at 2.5 s, 3-6 m/s (beyond the limits: cut)
      sbend  steering sine from 0.5 s, period 0.8 / 1.2 / 1.6 s, 50 / 80 % of the limit's curvature, 3-6 m/s
      speed  straight, speed ramps up and down at 2 / 3.5 m/s^2"""
    L = lim.wheelbase
    ks = lambda v: float(lim.kappa_at(torch.tensor([v], device=dev))[0])
    out, g = [], 0
    for v in (3.0, 4.0, 5.0, 6.0):
        for f in (0.6, 0.75, 0.9):
            for sg in (1.0, -1.0):
                dm = sg * math.atan(f * ks(v) * L)
                out.append(("curve", v, lambda tt, dm=dm: dm * np.clip((tt - 0.5) / 0.3, 0, 1), lambda tt, v=v: v + 0 * tt, g))
            g += 1
    for v in (3.0, 4.0, 5.0, 6.0):
        for A in (0.2, 0.3, 0.4):
            for T in (0.4, 0.6):
                for sg in (1.0, -1.0):
                    def dfun(tt, v=v, A=A, sg=sg, T=T):
                        o = np.zeros_like(tt)
                        for t0, s_ in ((1.0, sg), (2.5, -sg)):
                            u = (tt - t0) / T
                            m = (u >= 0) & (u <= 1)
                            o = o + np.where(m, s_ * np.arctan(2 * math.pi * A / T ** 2 * np.sin(2 * math.pi * u) / v ** 2 * L), 0.0)
                        return o
                    out.append(("dodge", v, dfun, lambda tt, v=v: v + 0 * tt, g))
                g += 1
    for v in (3.0, 4.0, 5.0, 6.0):
        for P_ in (0.8, 1.2, 1.6):
            for f in (0.5, 0.8):
                for sg in (1.0, -1.0):
                    dm = sg * math.atan(f * ks(v) * L)
                    out.append(("sbend", v, lambda tt, dm=dm, P_=P_: dm * np.sin(2 * math.pi * (tt - 0.5) / P_) * (tt >= 0.5),
                                lambda tt, v=v: v + 0 * tt, g))
                g += 1
    for v in (2.0, 3.0):
        for a in (2.0, 3.5):
            out.append(("speed", v, lambda tt: 0 * tt, lambda tt, v=v, a=a: np.clip(v + a * (tt - 0.5), v, 6.5)
                        - np.clip(a * (tt - 2.2), 0, 6.5 - v), g))
            g += 1
    return out


def recorded_sequences(paths, n_seq=12, n_dec=40, seed=1201):
    """(coverage only, never for gains) consecutive decisions of a real policy rollout (exam_record F1SIM_EXAM_SAVE_PLAN:
    each decision's action, start speed and steering), windows of n_dec decisions where the car moves"""
    out = []
    rng = np.random.default_rng(seed)
    for p_ in paths:
        z = np.load(p_)
        act, v0, d0 = z["act"], z["v0"], z["d0"]                     # (T, B, 20), (T, B), (T, B)
        T, B = v0.shape
        cand = [(t, b) for b in range(B) for t in range(5, T - n_dec, n_dec // 2) if np.median(v0[t:t + n_dec, b]) > 1.5]
        for k in rng.choice(len(cand), min(n_seq, len(cand)), replace=False):
            t, b = cand[k]
            out.append((os.path.basename(p_).split("_plan")[0], act[t:t + n_dec, b], v0[t:t + n_dec, b], d0[t:t + n_dec, b]))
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
def _obs_draws(n_dec, B, dev, seed):
    """each decision's observation delay [control steps] for every row: la6's nominal 17.8 ms rounded stochastically (0 / 1),
    the same draws for every kind; the first decision none"""
    rng = np.random.default_rng(seed)
    x = OBS_MEAN / CDT
    n = torch.tensor((rng.random((n_dec, B)) < (x - math.floor(x))).astype(np.int64) + int(math.floor(x)), device=dev)
    n[0] = 0
    return n


def run_seq(kind, scripts, dev, lim, g=None, seed=1201, recorded=None):
    """closed loop, a new plan every 0.1 s (scripts: rolled toward the script's targets from the car's measured speed and the
    steering of the plan in effect; recorded: the policy's own actions, start speeds and steerings), the observation delay
    0 / 1 control steps. kind "ref" = training's executor itself (yaw rate only). For "follow" / "map": every control step,
    the car's true CoG pose against the reference of the plan in effect (the path training's executor drives for it from
    its observation, `PlanFollower.ref_now`; for MAP a shadow follower keeps the same references) -> (lat [+ = outside of the
    reference's turn], lon, clock, time) per step, and the yaw rate"""
    B = len(scripts) if recorded is None else len(recorded)
    n_dec = int(round(SEQ_S / PS.DT)) if recorded is None else recorded[0][1].shape[0]
    n_obs = _obs_draws(n_dec, B, dev, seed)
    allr = torch.ones(B, dtype=torch.bool, device=dev)
    if recorded is None:
        tt = lambda t0: np.arange(1, PS.N_STEP + 1) * PS.DT + t0
        tgt = lambda i: (torch.tensor(np.stack([s_[2](tt(i * PS.DT)) for s_ in scripts]), device=dev, dtype=torch.float32),
                         torch.tensor(np.stack([s_[3](tt(i * PS.DT)) for s_ in scripts]), device=dev, dtype=torch.float32))
        v_set = torch.tensor([s_[1] for s_ in scripts], device=dev, dtype=torch.float32)
        d_set = torch.zeros(B, device=dev)
    else:
        R_act = torch.tensor(np.stack([r_[1] for r_ in recorded], 1), device=dev, dtype=torch.float32)   # (T, B, 20)
        R_v0 = torch.tensor(np.stack([r_[2] for r_ in recorded], 1), device=dev, dtype=torch.float32)
        R_d0 = torch.tensor(np.stack([r_[3] for r_ in recorded], 1), device=dev, dtype=torch.float32)
        v_set, d_set = R_v0[0].clone(), R_d0[0].clone()
    Y = []
    if kind == "ref":
        car = RefCar(B, dev)
        st = car.init(v_set, d_set)
        d_last = d_set.clone()
        for i in range(n_dec):
            v0 = st[:, dyn.IVX]
            if recorded is None:
                d_t, v_t = tgt(i)
                p = PS.roll(act_for(d_t, v_t, v0, d_last, lim), v0, d_last, lim)
            else:
                p = PS.roll(R_act[i], R_v0[i], R_d0[i], lim)
            car.new_plan(torch.arange(B, device=dev), p, n_obs[i])
            for j in range(PS.SUB):
                st = car.step(st, torch.stack([p["cmd_d"][:, j], p["cmd_v"][:, j]], 1))
                Y.append(st[:, dyn.IR].clone())
            d_last = p["delta"][:, PS.SUB]
        return {"r": torch.stack(Y, 1).cpu().numpy()}
    car = PhysCar(B, dev)
    st, ax, hist, odo = car.init(v_set, d_set)
    if kind == "follow":
        fol = make_follower(B, dev, car, g)
        keep = fol
    else:
        trk, lead = make_map(B, dev, car)
        cap = torch.full((B,), 10.0, device=dev); a0 = torch.zeros(B, 2, device=dev)
        keep = PF.PlanFollower(B, dev, s_max=car.nominal["s_max"], lut=None, wheelbase=car.L, lr=car.nominal["lr"],
                               k_lat=0.0, k_head=0.0, k_v=0.0, k_yaw=0.0)     # MAP's shadow: the same references
    obs_pose = st[:, :3].clone()
    LAT, LON, KK = [], [], []
    for i in range(n_dec):
        v0 = car.v_meas(st)
        if recorded is None:
            d_t, v_t = tgt(i)
            d_last = keep.D.gather(1, keep.k.clamp(0, keep.D.shape[1] - 1)[:, None])[:, 0] if i > 0 else d_set
            p = PS.roll(act_for(d_t, v_t, v0, d_last, lim), v0, d_last, lim)
        else:
            p = PS.roll(R_act[i], R_v0[i], R_d0[i], lim)
        n = n_obs[i]
        pose_dec = st[:, :3].clone()
        keep.observe(odo[:, 0], odo[:, 1])
        origin = keep.pose()
        kv = tw_kv(p, lim) if kind == "map" else None
        for j in range(PS.SUB):
            if j > 0:
                keep.observe(odo[:, 0], odo[:, 1])
            rel = (n == j) if i > 0 else allr & (j == 0)
            if bool(rel.any()):
                keep.set_plan(rel, p["x"][rel], p["y"][rel], p["psi"][rel], p["v"][rel], p["delta"][rel],
                              k0=n[rel] if i > 0 else 0, origin=origin[rel])
                obs_pose = torch.where(rel[:, None], pose_dec, obs_pose)
                if kind == "map":
                    if i == 0:
                        trk.tw_kv = (kv[0].clone(), kv[1].clone())
                    else:
                        trk.tw_kv = (torch.where(rel[:, None], kv[0], trk.tw_kv[0]), torch.where(rel[:, None], kv[1], trk.tw_kv[1]))
                        map_release(trk, rel, kv, pose_dec)
            # the deviation now: the true CoG in the plan's frame against its reference at this clock
            ref = keep.ref_now()
            T_ = to_frame(st[:, None, :3], obs_pose)[:, 0]
            dx, dy = T_[:, 0] - ref[:, 0], T_[:, 1] - ref[:, 1]
            lat = -torch.sin(ref[:, 2]) * dx + torch.cos(ref[:, 2]) * dy
            lon = torch.cos(ref[:, 2]) * dx + torch.sin(ref[:, 2]) * dy
            turn = torch.sign(ref[:, 4]) * (ref[:, 4].abs() > 0.1)
            LAT.append(torch.where(turn != 0, -turn * lat, lat.abs())); LON.append(lon); KK.append(keep.k.clone())
            if kind == "follow":
                cmd = fol.command_dr()
            else:
                trk.hold_rows = torch.full((B,), not (i == 0 and j == 0), dtype=torch.bool, device=dev)
                trk.pose_now = st[:, :3]
                cmd = trk(a0, car.v_meas(st), cap, st[:, dyn.IR], delay=car.P["cmd_delay"] + 0.5 * car.P["servo_tau"])
                keep.command_dr()                                      # the shadow's clock
            st, ax, hist, odo = car.step(st, ax, hist, odo, car.to_car(cmd))
            Y.append(st[:, dyn.IR].clone())
    f_ = lambda A: torch.stack(A, 1).cpu().numpy()
    return {"r": f_(Y), "lat": f_(LAT), "lon": f_(LON), "k": f_(KK)}


def seq_dev(res, sel, t0=0.5):
    """per class rows `sel`: lateral (|.|) RMS / p95, mean signed (+ = outside), longitudinal RMS / p95 [cm] over the steps
    after t0 s"""
    j0 = int(round(t0 / CDT))
    la, lo = res["lat"][sel, j0:], res["lon"][sel, j0:]
    a = np.abs(la).reshape(-1); b = np.abs(lo).reshape(-1)
    return (100 * float(np.sqrt(np.mean(a ** 2))), 100 * float(np.percentile(a, 95)), 100 * float(np.mean(la)),
            100 * float(np.sqrt(np.mean(b ** 2))), 100 * float(np.percentile(b, 95)), int(sel.sum()))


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


def seq_objective(res, cls, sel, wob, wob_ref):
    """mean over the sequence classes of (lateral RMS + p95) + 0.5 (longitudinal RMS + p95) [cm], + 0.2 cm per deg/s of yaw
    wobble above training's executor"""
    parts = []
    for k in SEQ_CLASSES:
        m = sel & (cls == k)
        if m.any():
            d = seq_dev(res, m)
            parts.append(d[0] + d[1] + 0.5 * (d[3] + d[4]))
    return float(np.mean(parts)) + 0.2 * max(0.0, float(np.mean(wob[sel] - wob_ref[sel])))


def main():
    torch.set_grad_enabled(False)
    dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda")
    if dev.type == "cuda":
        print(f"[room] GPU {torch.cuda.get_device_name(dev)}", flush=True)
    O = os.path.expanduser(os.environ.get("ROOM_OUT", "~/f1sim_runs/follow_room"))
    os.makedirs(O, exist_ok=True)
    lim = trained_limits(dev)
    scripts = seq_scripts(dev, lim)
    cls = np.array([s_[0] for s_ in scripts]); grp = np.array([s_[4] for s_ in scripts])
    tune = grp % 2 == 0                                           # groups alternate: the held-out half has other shapes
    held = ~tune
    recs = recorded_sequences([p_ for p_ in os.environ.get("ROOM_REC", "").split(",") if p_])
    print(f"[room] 이어지는 계획 {len(scripts)}개 (맞춤 반 {int(tune.sum())}, 확인 반 {int(held.sum())}; "
          + ", ".join(f"{k} {int((cls == k).sum())}" for k in SEQ_CLASSES) + f"), 정책 기록 {len(recs)}개(범위 확인만), 차 {PROFILE}", flush=True)
    car = PhysCar(1, dev)
    print(f"[room] 차: cmd_delay {car.nominal['cmd_delay']:.3f} servo_tau {car.nominal['servo_tau']:.4f} sv_max {car.nominal['sv_max']:.2f} "
          f"motor_delay {car.nominal['motor_delay']:.3f} motor_tau {car.nominal['motor_tau']:.4f} steer_gain {car.nominal['steer_gain']:.4f} "
          f"steer_bias {car.nominal['steer_bias']:.4f} mu {car.nominal['mu']:.2f}", flush=True)
    wob_ref = wobble(run_seq("ref", scripts, dev, lim)["r"])
    cache = {}

    def evaluate(g):
        key = json.dumps(g, sort_keys=True)
        if key not in cache:
            res = run_seq("follow", scripts, dev, lim, g)
            cache[key] = (res, wobble(res["r"]))
        return cache[key]
    names = ("k_lat", "k_head", "k_v", "k_yaw", "slow_tau")
    g0 = dict(k_lat=PF.K_LAT, k_head=PF.K_HEAD, k_v=PF.K_V, k_yaw=PF.K_YAW, slow_tau=PF.SLOW_TAU)
    t0 = time.time()
    evaluate(g0)
    print(f"[room] 한 번 평가 {time.time() - t0:.1f} s", flush=True)
    lo = np.array([0.0, 0.0, 0.0, 0.0, 0.02]); hi = np.array([4.0, 3.0, 3.0, 2.0, 0.5])
    log = []

    def J(x):
        x = np.clip(x, lo, hi)
        g = dict(zip(names, (float(v) for v in x)))
        res, wb = evaluate(g)
        j = seq_objective(res, cls, tune, wb, wob_ref)
        log.append((g, j))
        return j
    from scipy.optimize import minimize
    x0 = np.array([g0[k] for k in names])
    init = np.stack([x0] + [np.clip(x0 + np.eye(5)[i] * 0.2 * (hi - lo)[i], lo, hi) for i in range(5)])
    res_ = minimize(J, x0, method="Nelder-Mead", options=dict(maxfev=int(os.environ.get("ROOM_MAXFEV", 120)), initial_simplex=init,
                                                              xatol=1e-3, fatol=0.02))
    best = dict(zip(names, (round(float(v), 3) for v in np.clip(res_.x, lo, hi))))
    print(f"[room] Nelder-Mead {len(log)}번 ({time.time() - t0:.0f} s): {json.dumps(best)}  목표 {res_.fun:.2f}", flush=True)
    rb, wb = evaluate(best)
    rm = run_seq("map", scripts, dev, lim)
    wm = wobble(rm["r"])
    r0, w0 = evaluate(g0)
    rows = {}
    print("\n== 확인 반: 이어지는 계획(닫힌 고리), 지금 계획의 기준(학습 실행기 길)과의 차이 [cm] ==")
    print("   옆 RMS / 95 % / 평균(+ 바깥), 앞뒤 RMS / 95 %")
    for k in SEQ_CLASSES:
        m = held & (cls == k)
        rows[k] = {"follow": seq_dev(rb, m), "map": seq_dev(rm, m), "start": seq_dev(r0, m),
                   "wob": (float(np.mean(wob_ref[m])), float(np.mean(wb[m])), float(np.mean(wm[m])))}
        f_, m_ = rows[k]["follow"], rows[k]["map"]
        print(f"{k:<7} n {f_[5]:>3} | 계획 추종 {f_[0]:5.2f} / {f_[1]:5.2f} / {f_[2]:+5.2f}, {f_[3]:5.2f} / {f_[4]:5.2f} | MAP {m_[0]:5.2f} / "
              f"{m_[1]:5.2f} / {m_[2]:+5.2f}, {m_[3]:5.2f} / {m_[4]:5.2f} | 떨림 학습 {rows[k]['wob'][0]:5.1f} 추종 {rows[k]['wob'][1]:5.1f} "
              f"MAP {rows[k]['wob'][2]:5.1f} deg/s")
    allh = {"follow": seq_dev(rb, held), "map": seq_dev(rm, held), "wob": (float(np.mean(wob_ref[held])), float(np.mean(wb[held])),
                                                                          float(np.mean(wm[held])))}
    print(f"전체    | 계획 추종 {allh['follow'][0]:5.2f} / {allh['follow'][1]:5.2f} / {allh['follow'][2]:+5.2f} | MAP {allh['map'][0]:5.2f} / "
          f"{allh['map'][1]:5.2f} / {allh['map'][2]:+5.2f} | 떨림 {allh['wob'][0]:.1f} / {allh['wob'][1]:.1f} / {allh['wob'][2]:.1f}")
    rec_rows = None
    if recs:
        rf = run_seq("follow", None, dev, lim, best, recorded=recs)
        rmp = run_seq("map", None, dev, lim, recorded=recs)
        rr = run_seq("ref", None, dev, lim, recorded=recs)
        allr = np.ones(len(recs), bool)
        rec_rows = {"follow": seq_dev(rf, allr), "map": seq_dev(rmp, allr),
                    "wob": (float(np.mean(wobble(rr["r"]))), float(np.mean(wobble(rf["r"]))), float(np.mean(wobble(rmp["r"]))))}
        print(f"정책 기록 {len(recs)}개(범위 확인만) | 계획 추종 {rec_rows['follow'][0]:5.2f} / {rec_rows['follow'][1]:5.2f} / "
              f"{rec_rows['follow'][2]:+5.2f} | MAP {rec_rows['map'][0]:5.2f} / {rec_rows['map'][1]:5.2f} / {rec_rows['map'][2]:+5.2f} | "
              f"떨림 {rec_rows['wob'][0]:.1f} / {rec_rows['wob'][1]:.1f} / {rec_rows['wob'][2]:.1f}")
    # the single-plan bank (open loop, 1 s): the tuned follower and MAP against training's executor's path, held-out groups
    c = bank(dev, lim)
    Bc = len(c["cls"])
    p, S, v0, slip0 = run_single("follow", c, dev, lim, best, car=PhysCar(Bc, dev))
    dl = lat_dev(S, run_ref(p, v0, c["d0"], dev))
    pM, SM, v0M, _ = run_single("map", c, dev, lim, car=PhysCar(Bc, dev))
    dlm = lat_dev(SM, run_ref(pM, v0M, c["d0"], dev))
    ok = slip0.cpu().numpy() <= 6.0
    single = {"follow": per_class(dl, c, (~c["tune"]) & ok), "map": per_class(dlm, c, (~c["tune"]) & ok)}
    print("\n== 한 plan 1 s(열린 고리) 확인 반: 학습 실행기 길과의 차이 [cm] 옆 RMS / 95 %, (속도 종류) 앞뒤 ==")
    for k in CLASSES:
        f_, m_ = single["follow"][k], single["map"][k]
        lat_or_lon = (2, 3) if k in SPEED_CLASSES else (0, 1)
        print(f"{k:<9} n {f_[4]:>3} | 계획 추종 {f_[lat_or_lon[0]]:5.1f} / {f_[lat_or_lon[1]]:5.1f} | MAP {m_[lat_or_lon[0]]:5.1f} / {m_[lat_or_lon[1]]:5.1f}")
    json.dump({"best": best, "g0": g0, "seq": rows, "seq_all": allh, "recorded": rec_rows, "single": single, "profile": PROFILE,
               "n_seq": len(scripts), "log": [(g, j) for g, j in log]},
              open(os.path.join(O, "room_mref.json"), "w"), ensure_ascii=False, indent=1)
    print(f"[room] 저장 {os.path.join(O, 'room_mref.json')}", flush=True)


if __name__ == "__main__":
    main()
