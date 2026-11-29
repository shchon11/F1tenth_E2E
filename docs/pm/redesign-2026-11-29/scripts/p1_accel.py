"""(11-29) 계획을 따라 가속·제동할 때 차가 실제로 얻는 가속 — 실행 조건별(CPU, 학습 아님).
계획은 매 결정(0.1 s)마다 그때의 실제 속도(완벽한 속도 짐작, plan_start estimate)에서 다시 시작하고, 계획기의 한계(가속·제동
5 m/s^2)로 목표 속도까지 최대 가속(또는 0까지 최대 제동) 뒤 유지. 직선(반지름 60 m 원 위, 조향 0). 차 20대(PWM 위상만 다름) 평균.
  ideal       이상 실행(명령 그대로, 운동학)
  resp T      차의 응답(exec_response.json nominal 값, 관측 지연 포함), 속도 명령을 계획에서 T s 앞에서 읽음(T = 0: 지금)
  map+dyn     실차 방식의 속도 쪽 근사: 동역학 차(시뮬레이터의 모터 모형) + MAP처럼 계획의 속도를 0.141 s 앞에서 읽음
출력: 목표 3 m/s 가속(0 -> 1 / 2 / 3 m/s 시각, 첫 1 s 평균 가속, 넘침), 목표 2 m/s 넘침, 3 m/s -> 0 제동(0.5 m/s까지 시각, 정지거리)
인자: 출력 json"""
import copy
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_step as ST  # noqa: E402
from f1sim.exec_response import CarResponse, load_config  # noqa: E402

torch.set_grad_enabled(False)
N = 20
H = 0.025
A_PLAN, B_PLAN = 5.0, 5.0            # the planner's limits (nominal a_max / a_brake)


def plan_cmds(v0, target, brake=False):
    """(N, 40) the plan's speed command per 25 ms from v0: max accel to `target` (or max brake to 0), then held"""
    t = (torch.arange(40, dtype=torch.float32) + 0.5) * H
    if brake:
        return torch.clamp(v0[:, None] - B_PLAN * t[None], min=0.0)
    return torch.minimum(v0[:, None] + A_PLAN * t[None], torch.full((1, 40), float(target)))


def run(kind, target=3.0, brake=False, T=0.0, secs=2.5):
    sim = ST.make_sim(N)
    resp = None
    poses = torch.zeros(N, 3); poses[:, 0] = 60.0; poses[:, 2] = np.pi / 2
    v_start = 3.0 if brake else 0.0
    if kind == "map+dyn":
        sim.ideal_rows = None
    if kind == "resp":
        cfg = copy.deepcopy(load_config(""))
        cfg["speed"]["lookahead"] = float(T)
        resp = CarResponse(cfg, N, "cpu", sim.dt, sim.control_dt, seed=0, nominal=True)
        sim.set_ideal_response(resp)
        resp.pwm_t.copy_(torch.arange(N).float() % 20 * (resp.pwm_period / 20))
    sim.reset(torch.arange(N), poses=poses, speed=torch.full((N,), v_start))
    if kind == "ideal":
        sim.ideal_vcap.fill_(1e3)
    cmd = torch.zeros(N, 2); cmd[:, 1] = v_start
    for _ in range(int(1.0 / H)):                              # settle at the start speed
        if resp is not None:
            resp.has_cur.zero_(); resp.has_prev.zero_()
        sim.step(cmd)
    vs, xs = [], []
    x0 = sim.state[:, :2].clone()
    mask = torch.ones(N, dtype=torch.bool)
    lead = 0.141 / H
    for k in range(int(secs / H)):
        j = k % 4
        if j == 0:
            v_now = sim.state[:, ST.dyn.IVX].clone()
            P = plan_cmds(v_now, target, brake)
            if resp is not None:
                resp.new_plan(torch.arange(N), torch.zeros(N, 40), P)
            if kind == "ideal":
                sim.ideal_vcap.fill_(1e3)
        c = torch.zeros(N, 2)
        if kind == "map+dyn":
            kk = min(j + lead, 39.0); i0 = int(np.floor(kk)); i1 = min(i0 + 1, 39); w = kk - i0
            c[:, 1] = P[:, i0] * (1 - w) + P[:, i1] * w
        else:
            c[:, 1] = P[:, j]
        if resp is not None:
            c = resp.on_step(c, mask)
        sim.step(c)
        vs.append(sim.state[:, ST.dyn.IVX].mean().item())
        xs.append((sim.state[:, :2] - x0).norm(dim=1).mean().item())
    v = np.array(vs); t = (np.arange(len(v)) + 1) * H
    out = {}
    if brake:
        k = np.where(v <= 0.5)[0]
        out["t_to_0.5_ms"] = 1e3 * float(t[k[0]]) if len(k) else None
        k = np.where(v <= 0.05)[0]
        out["t_to_stop_ms"] = 1e3 * float(t[k[0]]) if len(k) else None
        out["stop_dist_m"] = float(xs[k[0]]) if len(k) else None
        out["min_v"] = float(v.min())
    else:
        for vv in (1.0, 2.0, 3.0):
            if vv > target + 1e-6:
                continue
            k = np.where(v >= vv * (0.98 if vv == target else 1.0))[0]
            out[f"t_to_{vv:g}_ms"] = 1e3 * float(t[k[0]]) if len(k) else None
        out["accel_first_1s"] = float(v[int(1.0 / H) - 1] / 1.0)
        out["overshoot_mps"] = float(max(0.0, v.max() - target))
    return out


def main():
    res = {}
    kinds = [("ideal", "ideal", 0.0), ("resp T=0", "resp", 0.0)] + \
        [(f"resp T={T:g}", "resp", T) for T in (0.10, 0.141, 0.18, 0.22, 0.26)] + [("map+dyn (lead 0.141)", "map+dyn", 0.0)]
    for name, kind, T in kinds:
        res[name] = {"acc3": run(kind, 3.0, False, T), "acc2": run(kind, 2.0, False, T), "brake": run(kind, 0.0, True, T)}
        print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
