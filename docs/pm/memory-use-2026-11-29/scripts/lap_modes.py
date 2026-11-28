"""이전 메모 "기억 값 9개가 한 바퀴 넘게 남는다"의 독립 재현: 접근 순간 t*에서 한 바퀴(73결정) 전 기억에 대한 야코비안
P = ∂h_t*/∂h_(t*-73)의 특잇값 가운데 0.5 / 0.1을 넘는 개수(= 한 바퀴 동안 절반 / 10 % 넘게 살아남는 방향 수). 표본 32개, CPU.
인자: ckpt rec.npz enc.json enc라벨"""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
from mem_jacobian import gru_fn  # noqa: E402
from f1sim.learn.plan_policy import load_actor2  # noqa: E402
from torch.func import jacrev, vmap  # noqa: E402
torch.set_num_threads(4)
ckp, recp, encp, encl = sys.argv[1:5]
K = 73
actor = load_actor2(torch.load(ckp, map_location="cpu", weights_only=False), "cpu", check_mount=False).float()
cell = gru_fn([p.detach() for p in (actor.gru.weight_ih, actor.gru.weight_hh, actor.gru.bias_ih, actor.gru.bias_hh)])
m = np.load(recp[:-4] + "_mem.npz"); z = np.load(recp); bv = np.load(recp[:-4] + "_boxvis.npz")
feat, mem, rs, sid, ds = m["feat"], m["mem"], z["rs"], z["sid"], bv["ds"].astype(np.float32)
E = json.load(open(encp))[encl]["enc"]; by = {}
for e in E:
    by.setdefault((e["b"], e["j"]), []).append(e)
rng = np.random.default_rng(0); S = []
for (b, j), L in by.items():
    L.sort(key=lambda e: e["t0"]); sl = np.nonzero(sid[0, b] >= 0)[0]
    for pv, cu in zip(L[:-1], L[1:]):
        lo, hi = pv["t1"] + 1, cu["t0"]
        c = np.nonzero((ds[lo:hi, b, sl[j]] > 0) & (ds[lo:hi, b, sl[j]] <= 8.0))[0]
        if len(c) and lo + c[0] > K + 2 and not rs[lo + c[0] - K - 1:lo + c[0] + 1, b].any():
            S.append((b, lo + int(c[0])))
S = [S[i] for i in rng.permutation(len(S))[:32]]
F = torch.tensor(np.stack([feat[t - K + 1:t + 1, b] for b, t in S]), dtype=torch.float32)
H = torch.tensor(np.stack([mem[t - K:t, b] for b, t in S]), dtype=torch.float32)       # h_{s-1} for s = t*-K+1..t*
JA = vmap(jacrev(cell, argnums=0))
P = torch.eye(128).expand(len(S), 128, 128).clone()
with torch.no_grad():
    for i in range(K - 1, -1, -1):
        P = P @ JA(H[:, i], F[:, i])
sv = torch.linalg.svdvals(P).numpy()
print(f"{os.path.basename(ckp.rstrip('/state_latest.pt'))}: 한 바퀴(73결정) 뒤 특잇값 > 1: 중앙 {np.median((sv > 1).sum(1)):.0f}개, > 0.5: {np.median((sv > 0.5).sum(1)):.0f}개, "
      f"> 0.1: {np.median((sv > 0.1).sum(1)):.0f}개, > 0.01: {np.median((sv > 0.01).sum(1)):.0f}개 (128개 중, 표본 {len(S)})")
