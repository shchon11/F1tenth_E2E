"""P1 검증 1: 새 실행 조건('이상 실행 + 차의 응답')의 조향·속도 계단응답을 실제 시뮬레이터 코드 경로(`Sim._roll_physics` ->
`exec_response.CarResponse.substep` -> 운동학 자전거)로 잰다. 정의는 지연 예산 보고서의 simstep.py와 같음: 명령 시각(제어 주기 시작)
기준 요레이트가 최종값(1.0~1.5 s 평균)의 10 / 50 / 90 %에 닿는 시각. 1 ms 부분걸음마다 substep의 출력(서보 각, 속도, 유효 조향)을
가로채 요레이트 r = v cos(beta) tan / L 을 그대로 계산한다(시뮬레이터가 상태에 쓰는 값과 같은 식).
PWM 위상은 20개(0~19 ms)로 고르게 깔아 평균(실차 사건 평균과 같은 뜻). 차 1대 = 위상 하나.
조건: nominal / 무작위 범위의 모서리(조향 순수지연 x 서보 시간상수의 lo/hi 네 조합) / PM 제안값(지연 0.033 + PWM + 서보 0.04, 요 지연 없음).
속도: 대회 차 bag 사건 묶음(정지 출발 0->0.9, 0->1.6; 제동 2.5->1.8, 2.4->0.5, 2.9->0.1, 5.2->0.7)과 2/4/6 m/s에서 +-1 m/s.
출력: json (인자 1), 표는 stdout. CPU만."""
import copy
import json
import math
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
from f1sim import dynamics as dyn
from f1sim.exec_response import CarResponse, load_config
from f1sim.params import Config
from f1sim.sim import Simulator
from f1sim.track import Track

torch.set_grad_enabled(False)
NPH = 20


def make_sim(n):
    cfg = Config()
    cfg.rand.enabled = False
    cfg.sim.device = "cpu"
    cfg.sim.compile = False
    cfg.lidar.n_beams = 16
    cfg.imu.enabled = False
    r = 60.0
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    tr = Track.from_waypoints(np.stack([r * np.cos(th), r * np.sin(th)], 1), width=8.0, resolution=0.1, n_clutter=0)
    sim = Simulator(tr, cfg, num_envs=n, device="cpu")
    sim.ideal_rows = torch.ones(n, dtype=torch.bool)
    return sim


def run(sim, rcfg, v0, steer_step=None, speed_step=None, warm=0.5, hor=1.6, phases=True):
    """n 차 모두 같은 계단. 돌려줌: 부분걸음 기록 (T, n) 서보 각, 속도, tan"""
    n = sim.B
    resp = CarResponse(rcfg, n, "cpu", sim.dt, sim.control_dt, seed=0, nominal=True)
    sim.set_ideal_response(resp)
    # 큰 원 위에 세움: 트랙 중심선 근처, 진행 방향
    poses = torch.zeros(n, 3)
    poses[:, 0] = 60.0; poses[:, 1] = 0.0; poses[:, 2] = math.pi / 2
    sim.reset(torch.arange(n), poses=poses, speed=torch.full((n,), float(v0)))
    if phases:
        resp.pwm_t.copy_(torch.arange(n).float() % NPH * (resp.pwm_period / NPH))
    rec = []
    orig = resp.substep

    def spy(*a, **k):
        out = orig(*a, **k)
        rec.append(torch.stack([o.clone() for o in out], 0))
        return out
    resp.substep = spy
    cmd = torch.zeros(n, 2); cmd[:, 1] = v0
    nw = int(round(warm / sim.control_dt)); nh = int(round(hor / sim.control_dt))
    for _ in range(nw):
        sim.step(cmd)
    rec.clear()
    c2 = cmd.clone()
    if steer_step is not None:
        c2[:, 0] = steer_step
    if speed_step is not None:
        c2[:, 1] = speed_step
    for _ in range(nh):
        sim.step(c2)
    R = torch.stack(rec, 0)                     # (T, 3, n)
    return R[:, 0].numpy(), R[:, 1].numpy(), R[:, 2].numpy()


def times(y, frac=(0.1, 0.5, 0.9), base=0.0, final=None, dt=0.001):
    t = np.arange(1, len(y) + 1) * dt
    fin = np.mean(y[(t >= 1.0) & (t <= 1.5)]) if final is None else final
    s = (y - base) / (fin - base)
    out = []
    for p in frac:
        k = np.where(s >= p)[0]
        if len(k) == 0 or k[0] == 0:
            out.append(float("nan")); continue
        k = k[0]
        out.append(1e3 * float(t[k - 1] + (p - s[k - 1]) / (s[k] - s[k - 1]) * dt))
    return out


def steer_resp(sim, rcfg, v0, dd):
    d, v, te = run(sim, rcfg, v0, steer_step=dd)
    P = sim.P
    L = float(P["lf"][0] + P["lr"][0]); lr = float(P["lr"][0])
    b = np.arctan(lr / L * te)
    r = v * np.cos(b) * te / L
    return times(r.mean(1))


def speed_resp(sim, rcfg, v0, c1):
    d, v, te = run(sim, rcfg, v0, speed_step=c1, hor=2.0)
    y = v.mean(1)
    dc = c1 - v0
    t = np.arange(1, len(y) + 1) * 0.001
    out = []
    for p in (0.1, 0.5, 0.9):
        k = np.where(np.sign(dc) * (y - v0) >= p * abs(dc))[0]
        out.append(1e3 * float(t[k[0]]) if len(k) else float("nan"))
    return out


def corners(base):
    out = {}
    for dn, dv in (("lo", 0), ("hi", 1)):
        for sn, sv in (("lo", 0), ("hi", 1)):
            c = copy.deepcopy(base)
            c["steer"]["cmd_delay"]["nominal"] = c["steer"]["cmd_delay"]["range"][dv]
            c["steer"]["servo_tau"]["nominal"] = c["steer"]["servo_tau"]["range"][sv]
            out[f"지연 {dn} x 서보 {sn}"] = c
    return out


def main():
    outj = sys.argv[1] if len(sys.argv) > 1 else "/tmp/p1_step.json"
    base = load_config(None)
    sim = make_sim(NPH)
    res = {"steer": {}, "speed": {}}
    confs = {"nominal": base}
    confs.update(corners(base))
    pm = copy.deepcopy(base)
    pm["steer"]["cmd_delay"]["nominal"] = 0.033; pm["steer"]["servo_tau"]["nominal"] = 0.040; pm["steer"]["yaw_tau"]["nominal"] = 0.0
    confs["제안값 그대로(0.033+PWM+0.04, 요 지연 없음)"] = pm
    kin = copy.deepcopy(base); kin["steer"]["yaw_tau"]["nominal"] = 0.0
    confs["nominal에서 요 지연만 뺌"] = kin
    print("조향 계단응답 [ms] (명령 뒤 요레이트 10 / 50 / 90 %), 실차 대회 차 3~7 m/s: 45~50 / 75~85 / 120~130")
    for name, c in confs.items():
        res["steer"][name] = {}
        for v0 in (2.0, 4.0, 6.0):
            for dd in (0.05, 0.15):
                tt = steer_resp(sim, c, v0, dd)
                res["steer"][name][f"{v0:g}_{dd:g}"] = tt
                print(f"  {name:38s} v {v0:3.0f} m/s 계단 {dd:.2f} rad: " + " / ".join(f"{x:5.1f}" for x in tt), flush=True)
    print("속도 계단응답 [ms] (명령 뒤 속도 변화가 계단의 10 / 50 / 90 %)")
    ev = [("정지 출발 0->0.9", 0.0, 0.9, (161, 366, 506)), ("정지 출발 0->1.6", 0.0, 1.6, (220, 458, 694)),
          ("제동 2.52->1.81", 2.52, 1.81, (103, 360, 471)), ("제동 2.39->0.50", 2.39, 0.50, (186, 406, 555)),
          ("제동 2.94->0.18", 2.94, 0.18, (177, 477, 648)), ("제동 5.20->0.72", 5.20, 0.72, (396, 804, 1147))]
    for v0 in (2.0, 4.0, 6.0):
        ev.append((f"가속 {v0:g}->{v0 + 1:g}", v0, v0 + 1.0, None))
        ev.append((f"감속 {v0:g}->{v0 - 1:g}", v0, v0 - 1.0, None))
    sc = {"nominal": base}
    for e in ("lo", "hi"):
        c = copy.deepcopy(base)
        for k in ("cmd_delay", "ramp_up", "ramp_down", "loop_tau"):
            rng = c["speed"][k]["range"]
            # 느린 쪽 모서리 = 지연·시간상수 hi, 기울기 lo
            slow = (e == "hi")
            pick = (1 if slow else 0) if k in ("cmd_delay", "loop_tau") else (0 if slow else 1)
            c["speed"][k]["nominal"] = rng[pick]
        sc["빠른 모서리" if e == "lo" else "느린 모서리"] = c
    for name, c in sc.items():
        res["speed"][name] = {}
        for lab, v0, c1, real in ev:
            tt = speed_resp(sim, c, v0, c1)
            res["speed"][name][lab] = {"model": tt, "real": real}
            print(f"  {name:8s} {lab:18s}: model " + " / ".join(f"{x:6.0f}" for x in tt)
                  + ("" if real is None else "   real " + " / ".join(f"{x:4d}" for x in real)), flush=True)
    json.dump(res, open(outj, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
