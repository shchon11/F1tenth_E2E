"""P1 검증 3: 처리량. 학습 설정(학습 세계, 같은 env 구성, CUDA 그래프)에서 롤아웃만(정책 추론 + 결정당 제어 4주기)을 재서 초당 결정
수와 GPU 메모리를 이상 실행 대 새 조건으로 비교. PPO 갱신은 두 조건에서 같은 계산이라(상태 입력 +30칸만 다름) 재지 않음.
정책은 hs43b u900 구조의 새 망(가중치는 무작위, 처리량에는 무관) -- prev-plan 입력 켠 것/끈 것.
인자: world.json envs decisions [ideal|response]  (출력: stdout 한 줄 json)"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.environ.get("F1SIM_SRC", "/home/shchon11/F1tenth_E2E/f1sim"))
from f1sim import plan_steps as PS
from f1sim.learn import plan_rl as PR
from f1sim.learn.plan_policy import Actor2, PlanObs2, plan_v2
from f1sim.learn.plan_reward import PlanReward

torch.set_grad_enabled(False)
world, envs, n_dec, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
dev = torch.device("cuda")
os.environ["F1SIM_LIDAR_MOUNT_X"] = "0.12555"
resp = None
if mode == "response":
    from f1sim.exec_response import load_config
    resp = load_config(None)
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
env, lim, a = PR.build(world, envs, 1, dev, overrides={"compile_leaves": True, "align_episodes": True}, resp=resp)
t_build = time.time() - t0
pr = PlanReward(env, 0.995, dev)
obs = PlanObs2(env, lim, pr.goal)
pp = mode == "response"
actor = Actor2(obs.beams, memory=128, mem_front=True, mem_value=True, prev_plan_in=pp,
               **({"state_dim": int((lambda: (setattr(obs, "pp_on", True), obs.state().shape[1])[1])())} if pp else {}),
               std_param="softplus" if pp else "max", mean_bound=1.5 if pp else 0.0,
               plan_start="command" if pp else "estimate").to(dev).eval()
drv = PR.Driver(env, lim, pr, obs)
obs.mem_h = torch.zeros(int(env.learner_ids.numel()), actor.memory, device=dev)


def decide():
    u, mean, ls, vh, p = plan_v2(actor, obs, lim, sample=True)
    drv.decision(torch.tanh(u), p)


for _ in range(10):                      # warm-up (graphs, allocator)
    decide()
torch.cuda.synchronize()
t1 = time.time()
for _ in range(n_dec):
    decide()
torch.cuda.synchronize()
dt = time.time() - t1
Bl = int(env.learner_ids.numel())
print(json.dumps({"mode": mode, "envs": envs, "learners": Bl, "decisions": n_dec, "s": round(dt, 2),
                  "decisions_per_s": round(Bl * n_dec / dt, 1), "build_s": round(t_build, 1),
                  "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                  "gpu": torch.cuda.get_device_name(0)}), flush=True)
