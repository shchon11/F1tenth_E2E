"""기억 구조 후보의 기울기 통로 (학습 없음): 기록된 정책 입력(결정마다 GRU가 읽은 292개) 위에서, 초기 상태의 각 구조가
'지금 내놓는 상태'를 k결정 전 입력으로 미분한 크기를 지금 입력으로 미분한 크기와 견줌(k = 1, 10, 40, 73(한 바퀴), 146(두 바퀴)).
v . out_T 를 무작위 단위 벡터 v로 줄여 한 번 거꾸로 돌리면 모든 k의 기울기가 한꺼번에 나옴(||J||_F^2 / n 의 불편 추정).
비교용으로 학습된 hs43b u900의 GRU도 같은 입력에서 잼. 연산량(FlopCounterMode)과 CPU 한 스레드 배치 1 한 걸음 시간도.
출력: /data/pm-arch-review-2026-11-29/mem_grad.json"""
import json, math, os, sys, time
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mem_cells import candidates, GRU1

torch.set_num_threads(int(os.environ.get("NT", "4")))
REC = "/data/pm-memory-use-2026-11-29/mem_hs43b_s1112_mem.npz"
CK = "/home/shchon11/f1sim_runs/pick_hs43b_u900/state_latest.pt"
OUT = "/data/pm-arch-review-2026-11-29/mem_grad.json"
L, NSEQ, NV, SEEDS = 160, 48, 8, 3
LAGS = [0, 1, 5, 10, 20, 40, 73, 100, 146]

feat = np.load(REC)["feat"]                       # (1200, 128, 292) float16
rng = np.random.default_rng(0)
ends = rng.integers(L + 50, feat.shape[0], NSEQ)
cars = rng.choice(feat.shape[1], NSEQ, replace=False)
X = torch.tensor(np.stack([feat[e - L:e, c] for e, c in zip(ends, cars)], 1).astype(np.float32))   # (L, NSEQ, 292)
print("inputs", tuple(X.shape), flush=True)


def lag_norms(model, X):
    xs = X.clone().requires_grad_(True)
    s = model.init_state(X.shape[1])
    out = None
    for t in range(X.shape[0]):
        out, s = model.step(xs[t], s)
    acc = torch.zeros(X.shape[0])
    for _ in range(NV):
        v = torch.randn(out.shape[1]); v = v / v.norm()
        g, = torch.autograd.grad((out * v).sum(), xs, retain_graph=True)
        acc += (g ** 2).sum(-1).mean(1)               # per time step, mean over sequences
    return (acc / NV).sqrt().numpy()[::-1]          # index = lag (0 = the newest input)


def cost(model):
    x = torch.randn(1, 292); s = model.init_state(1)
    for _ in range(5):
        _, s = model.step(x, s)
    with FlopCounterMode(display=False) as fc:
        model.step(x, s)
    fl = fc.get_total_flops()
    torch.set_num_threads(1)
    with torch.no_grad():
        s = model.init_state(1)
        for _ in range(200):
            _, s = model.step(x, s)
        t0 = time.perf_counter()
        for _ in range(2000):
            _, s = model.step(x, s)
        ms = (time.perf_counter() - t0) / 2000 * 1e3
    torch.set_num_threads(int(os.environ.get("NT", "4")))
    n_par = sum(p.numel() for p in model.parameters())
    return fl, ms, n_par


res = {}
for name, make, desc in candidates():
    rows = []
    for sd in range(SEEDS):
        torch.manual_seed(sd)
        m = make()
        rows.append(lag_norms(m, X))
    r = np.mean(rows, 0)
    fl, ms, npar = cost(make())
    res[name] = {"desc": desc, "ratio": {str(k): float(r[k] / r[0]) for k in LAGS}, "abs0": float(r[0]),
                 "flops_step": int(fl), "cpu1_ms_step": ms, "params": int(npar)}
    print(f"{name:14s} " + " ".join(f"{k}:{r[k] / r[0]:.2e}" for k in LAGS) + f" | {fl / 1e6:.3f} MFLOP {ms:.3f} ms {npar}", flush=True)

# the trained GRU of hs43b u900 on the same inputs
ck = torch.load(CK, map_location="cpu", weights_only=False)
g = GRU1()
g.cell.weight_ih.data = ck["actor"]["gru.weight_ih"].float(); g.cell.weight_hh.data = ck["actor"]["gru.weight_hh"].float()
g.cell.bias_ih.data = ck["actor"]["gru.bias_ih"].float(); g.cell.bias_hh.data = ck["actor"]["gru.bias_hh"].float()
r = lag_norms(g, X)
fl, ms, npar = cost(g)
res["gru_trained_hs43b"] = {"desc": "학습된 hs43b u900의 GRU (참고)", "ratio": {str(k): float(r[k] / r[0]) for k in LAGS}, "abs0": float(r[0]),
                            "flops_step": int(fl), "cpu1_ms_step": ms, "params": int(npar)}
print(f"{'gru_trained':14s} " + " ".join(f"{k}:{r[k] / r[0]:.2e}" for k in LAGS), flush=True)
json.dump({"lags": LAGS, "L": L, "nseq": NSEQ, "nv": NV, "seeds": SEEDS, "rec": REC, "res": res}, open(OUT, "w"), indent=1)
print("saved", OUT)
