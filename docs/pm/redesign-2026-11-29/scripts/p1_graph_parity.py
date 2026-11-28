"""P1 연기 시험 보조: 새 조건의 물리(차의 응답이 든 `_roll_physics`)를 CUDA 그래프로 캡처해 돌린 것과 그래프 없이(eager) 돌린 것이
같은지. 응답의 상태(PWM 유지값, 유효 조향, 속도 설정값 등)는 롤 안에서 제자리로 갱신되는 속성 텐서라, 그래프가 그 저장소를 그대로
읽고 쓰는지가 관건. 같은 세계·같은 시드로 env 두 개(그래프 / eager)를 만들고 같은 무작위 명령(관측 지연 시간표 포함)을 200 제어
주기 넣어 차 상태와 응답 상태를 비교한다. GPU의 원자 연산 순서 때문에 비트까지 같지는 않을 수 있어 최대 차이를 보고한다.
인자: world.json envs"""
import os
import sys

import torch

sys.path.insert(0, os.environ.get("F1SIM_SRC", "/home/shchon11/F1tenth_E2E/f1sim"))
from f1sim.exec_response import load_config, PLAN_CMDS
from f1sim.learn import plan_rl as PR
import f1sim.learn.graph_runtime as GR

torch.set_grad_enabled(False)
world, envs = sys.argv[1], int(sys.argv[2])
dev = torch.device("cuda")
os.environ["F1SIM_LIDAR_MOUNT_X"] = "0.12555"
cfg = load_config(None)
_prep = GR.prepare_graph_runtime
out = {}
for mode in ("graph", "eager"):
    if mode == "eager":
        PR.prepare_graph_runtime = None
        import f1sim.learn.graph_runtime as _g
        _g.prepare_graph_runtime = lambda env, **k: None
    env, lim, a = PR.build(world, envs, 7, dev, overrides={"align_episodes": True}, resp=cfg)
    _g = GR
    r = env.sim.ideal_resp
    lid = env.learner_ids
    g = torch.Generator(device=dev).manual_seed(3)
    S, RS = [], []
    for k in range(200):
        if k % 4 == 0:
            cd = (torch.rand(lid.numel(), PLAN_CMDS, device=dev, generator=g) * 2 - 1) * 0.3
            cv = torch.rand(lid.numel(), PLAN_CMDS, device=dev, generator=g) * 6.0
            r.new_plan(lid, cd, cv)
        env.ideal_cmd[lid, 0] = cd[:, k % 4]; env.ideal_cmd[lid, 1] = cv[:, k % 4]
        env.step(torch.zeros(env.B, env.act_dim, device=dev))
        S.append(env.sim.state[lid].clone())
        RS.append(torch.stack([r.pwm_hold[lid], r.teff[lid], r.v_ref[lid], r.v_f[lid]], 1).clone())
    out[mode] = (torch.stack(S), torch.stack(RS), type(env.sim._roll).__name__ if hasattr(env.sim, "_roll") else "?")
    print(mode, "roll:", getattr(env.sim._roll, "__qualname__", str(env.sim._roll))[:80], flush=True)
    del env
    torch.cuda.empty_cache()
dS = (out["graph"][0] - out["eager"][0]).abs()
dR = (out["graph"][1] - out["eager"][1]).abs()
print(f"차 상태 최대 차이: 첫 10주기 {float(dS[:10].max()):.3g}, 첫 50주기 {float(dS[:50].max()):.3g}, 200주기 {float(dS.max()):.3g}")
print(f"응답 상태 최대 차이: 첫 10주기 {float(dR[:10].max()):.3g}, 첫 50주기 {float(dR[:50].max()):.3g}, 200주기 {float(dR.max()):.3g}")
print("응답 상태가 실제로 변함:", float(out["graph"][1].std(0).mean()) > 1e-4)
