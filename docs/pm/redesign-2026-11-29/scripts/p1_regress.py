"""P1 회귀 시험: 기존 설정으로 돌리면 결과가 수정 전과 같은가. 수정 전 코드 사본(BEFORE)과 지금 코드(AFTER)로 같은 일을 따로 돌려
(각자 다른 프로세스, PYTHONPATH만 다름) 결과를 비트 단위로 비교한다. CPU, 작은 규모.

  1. env: 이상 실행 env(학습 세계의 작은 판)에서 무작위 명령 200 제어 주기 -> 모든 차 상태·스캔·접촉
  2. plan_rl: hs43b와 같은 학습 설정(작은 규모, 2 update) -> 체크포인트의 actor·critic 가중치 전부 + progress.jsonl 수치
     (시간 항목과 새로 더한 기록 항목 std_eff / resp 는 빼고)
사용: p1_regress.py run TREE OUT   (한 쪽 실행)  /  p1_regress.py compare OUT_BEFORE OUT_AFTER"""
import json
import os
import subprocess
import sys

S = os.path.dirname(os.path.abspath(__file__))
SCR = "/tmp/claude-1000/-home-shchon11-F1tenth-E2E/363f6b70-010e-4309-a11c-ec7f99fed255/scratchpad/p1"
PY = "/home/shchon11/F1tenth_E2E/.venv/bin/python"


def run(tree, out):
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=os.path.join(tree, "f1sim") if os.path.isdir(os.path.join(tree, "f1sim", "f1sim")) else tree,
               WANDB_MODE="disabled", F1SIM_RACELINE_CACHE_ONLY="1")
    code = r'''
import sys, json, argparse, torch, numpy as np
torch.set_grad_enabled(False)
from f1sim.learn import plan_rl as PR
import f1sim
print("f1sim from", f1sim.__file__, flush=True)
env, lim, a = PR.build(sys.argv[1], 6, 11, torch.device("cpu"))
g = torch.Generator().manual_seed(5)
out = {"state": [], "scan": [], "col": []}
for k in range(200):
    c = torch.stack([(torch.rand(env.B, generator=g) * 2 - 1) * 0.4, torch.rand(env.B, generator=g) * 6.0], 1)
    env.ideal_cmd[:] = c
    _, _, te, trc, _ = env.step(torch.zeros(env.B, env.act_dim))
    r = env.last_result
    out["state"].append(env.sim.state.clone()); out["scan"].append(r.scan.clone()); out["col"].append(r.collision.clone())
torch.save({k: torch.stack(v) for k, v in out.items()}, sys.argv[2])
'''
    world = os.path.join(SCR, "world_small.json")
    r1 = subprocess.run([PY, "-W", "ignore", "-c", code, world, os.path.join(out, "env.pt")], env=env, capture_output=True, text=True)
    print(r1.stdout[-2000:], r1.stderr[-3000:], flush=True)
    args = open(os.path.join(SCR, "smoke_args.txt")).read().split()
    runs = os.path.join(out, "runs")
    r2 = subprocess.run([PY, "-u", "-W", "ignore", "-m", "f1sim.learn.plan_rl", "--name", "reg", "--runs", runs] + args,
                        env=env, capture_output=True, text=True)
    open(os.path.join(out, "plan_rl.log"), "w").write(r2.stdout + r2.stderr)
    print("plan_rl rc", r2.returncode, r2.stdout[-1500:], r2.stderr[-3000:], flush=True)


def compare(a, b):
    import torch
    ok = True
    ea, eb = torch.load(os.path.join(a, "env.pt")), torch.load(os.path.join(b, "env.pt"))
    for k in ea:
        same = torch.equal(ea[k], eb[k])
        ok &= same
        print(f"env {k}: {'같음' if same else '다름'} {tuple(ea[k].shape)}")
    for u in (1, 2):
        ca = torch.load(os.path.join(a, "runs", "reg", f"plan_u{u}.pt"), weights_only=False)
        cb = torch.load(os.path.join(b, "runs", "reg", f"plan_u{u}.pt"), weights_only=False)
        for part in ("actor", "critic"):
            ka, kb = list(ca[part]), list(cb[part])
            same_keys = ka == kb
            diff = [k for k in ka if k in cb[part] and not torch.equal(ca[part][k], cb[part][k])]
            ok &= same_keys and not diff
            print(f"u{u} {part}: 키 {'같음' if same_keys else '다름'} ({len(ka)}), 값이 다른 텐서 {len(diff)} {diff[:5]}")
        extra = sorted(set(cb["args"]) - set(ca["args"]))
        print(f"u{u} args에 새로 생긴 항목(기본값으로 기록): " + ", ".join(f"{k}={cb['args'][k]}" for k in extra))
    ra = [json.loads(l) for l in open(os.path.join(a, "runs", "reg", "progress.jsonl"))]
    rb = [json.loads(l) for l in open(os.path.join(b, "runs", "reg", "progress.jsonl"))]
    skip = {"min", "t_roll", "t_upd", "std_eff", "resp"}
    for x, y in zip(ra, rb):
        bad = [k for k in x if k not in skip and x.get(k) != y.get(k)]
        ok &= not bad
        print(f"progress update {x['update']}: 다른 항목 {bad}; 새 항목 {sorted(set(y) - set(x))}")
    print("회귀 시험:", "통과 (수정 전과 비트 단위로 같음)" if ok else "실패")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
