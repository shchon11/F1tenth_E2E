"""반복 충돌 대책 3번 검증 준비: `--recipe p1_base`가 처음부터 만드는 actor의 기억(GRU)을 plan_rl과 같은 생성자 호출로 만들어
체크포인트 꼴로 저장 -> 기억 사용 분석의 `mem_jacobian.py`가 그 GRU로 한 바퀴(73결정) 기울기를 잰다.
분석 도구가 기록된 입력(스캔 부호 256 + 상태 36 = 292)을 다시 넣으므로, 직전 계획 입력(+30)만 끈 actor로 만든다(기억 초기화와는
무관한 입력 폭; GRU의 순환 가중치·게이트 편향 초기화는 같은 코드). 인자: 출력.pt [seed]"""
import sys

import torch

sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
from f1sim.learn.plan_policy import Actor2  # noqa: E402

out = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
torch.manual_seed(seed)
# plan_rl: Actor2(obs.beams, std0, memory=args.memory, ..., mem_front=args.mem_front, mem_value=memv_on,
#                 mem_keep_s=args.mem_keep_s, mem_keep_log=args.mem_keep_log, ...) with the recipe's mem_keep_s 30, log
a = Actor2(1081, std0=0.6, memory=128, mem_front=True, mem_value=True, mem_keep_s=30.0, mem_keep_log=True)
args = {"memory": 128, "mem_front": True, "std0": 0.6, "mem_keep_s": 30.0, "mem_keep_log": True, "lidar_mount_x": 0.12555}
torch.save({"actor": a.state_dict(), "args": args, "beams": 1081, "format": "plan_steps2", "update": 0}, out)
n = a.memory_main
z = a.gru.bias_ih.detach()[n:2 * n]
keep_dec = 1.0 + torch.exp(z)                     # 1 / (1 - sigmoid(z)) = decisions a value keeps 1 - 1/e of itself
print(f"saved {out}: update-gate keep times {float(keep_dec.min()) * 0.1:.2f} .. {float(keep_dec.max()) * 0.1:.1f} s "
      f"(median {float(keep_dec.median()) * 0.1:.2f} s)")
