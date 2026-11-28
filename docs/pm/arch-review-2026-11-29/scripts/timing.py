"""1회 추론 시간과 연산량 (배치 1). 구조 심사 2026-11-29.
지금 actor(hs43b u900 그대로: 스캔 인코더 + GRU 128 + 트렁크 2x256 + 머리)와, 인코더만 후보로 바꾼 actor(GRU·트렁크·머리 같음).
이 PC: CPU 한 스레드(AMD Ryzen 7 260), GPU RTX 4070 SUPER(eager / CUDA graph). 연산량은 torch FlopCounterMode(곱셈-덧셈 1 = 2 FLOP).
격자(bev)는 스캔 -> 격자 찍기까지 포함한 시간도 따로.
결과: /data/pm-arch-review-2026-11-29/timing.json"""
import json, os, sys, time
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/data/pm-arch-review-2026-11-29/src/f1sim")
from probe_models import ScanEncoderSame, DeepCNN1D, BeamTransformer, BEVCNN, rasterise, MidCNN1D
from f1sim.learn.plan_policy import load_actor2

CK = "/home/shchon11/f1sim_runs/pick_hs43b_u900/state_latest.pt"
ck = torch.load(CK, map_location="cpu", weights_only=False)
base = load_actor2(ck, torch.device("cpu"), check_mount=False)
base.eval()


class Wrap(nn.Module):
    """the actor's decision: encoder -> [enc, norm(state)] -> GRU -> trunk -> heads, with the encoder swappable"""

    def __init__(self, enc, n_scans=3, bev=False, trunk_h=256, gru_h=128):
        super().__init__()
        self.enc, self.bev, self.n = enc, bev, n_scans
        d = enc.out_dim
        self.gru = nn.GRUCell(d + 36, gru_h)
        self.trunk = nn.Sequential(nn.Linear(d + 36 + gru_h, trunk_h), nn.Tanh(), nn.Linear(trunk_h, trunk_h), nn.Tanh())
        self.pi = nn.Linear(trunk_h, 20); self.v = nn.Linear(trunk_h, 1)
        self.ang = torch.linspace(-2.356, 2.356, 1081)

    def forward(self, scans, state, h):
        if self.bev == "grid":                                                   # the network alone, on a ready grid
            x = torch.rand(1, self.n, 128, 128, device=scans.device)
        elif self.bev:
            r = scans * 10.0
            a = self.ang.to(scans.device)
            pts = torch.stack([r * torch.cos(a), r * torch.sin(a)], -1)            # (1, N, n, 2) (own-frame; the cost is the same)
            x = rasterise(pts, r < 9.99)
        else:
            x = scans
        f = torch.cat([self.enc(x), state], 1)
        h1 = self.gru(f, h)
        t = self.trunk(torch.cat([f, h1], 1))
        return self.pi(t), self.v(t), h1


class Cur(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.a = a

    def forward(self, scans, state, h):
        m, ls, v = self.a(scans, state, h)
        return m, v, self.a.h_out


def models():
    return [("current_actor (hs43b)", lambda: Cur(base), 3),
            ("enc same arch, wider trunk 1024x2", lambda: Wrap(ScanEncoderSame(3), trunk_h=1024), 3),
            ("enc mid 1D CNN (stride 1,2,2,2,2)", lambda: Wrap(MidCNN1D(3)), 3),
            ("enc lite residual 1D CNN (32-128 ch, 1 block)", lambda: Wrap(DeepCNN1D(3, out=256, widths=(32, 64, 64, 128, 128), blocks=1)), 3),
            ("enc deep 1D CNN", lambda: Wrap(DeepCNN1D(3)), 3),
            ("enc deep 1D CNN, 10 scans", lambda: Wrap(DeepCNN1D(10), 10), 10),
            ("enc beam transformer", lambda: Wrap(BeamTransformer(3)), 3),
            ("enc BEV CNN (net only)", lambda: Wrap(BEVCNN(3), bev="grid"), 3),
            ("enc BEV CNN + rasterise", lambda: Wrap(BEVCNN(3), bev=True), 3),
            ("enc BEV CNN 10 scans + rasterise", lambda: Wrap(BEVCNN(10), 10, bev=True), 10)]


def flops(m, n):
    x, s, h = torch.rand(1, n, 1081), torch.randn(1, 36), torch.zeros(1, 128)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x, s, h)
    return fc.get_total_flops()


def bench(m, n, dev, graph=False, reps=300):
    m = m.to(dev).eval()
    x, s, h = torch.rand(1, n, 1081, device=dev), torch.randn(1, 36, device=dev), torch.zeros(1, 128, device=dev)
    with torch.no_grad():
        for _ in range(30):
            m(x, s, h)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        if graph:
            g = torch.cuda.CUDAGraph()
            st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(3):
                    m(x, s, h)
            torch.cuda.current_stream().wait_stream(st)
            with torch.cuda.graph(g):
                out = m(x, s, h)
            for _ in range(10):
                g.replay()
            torch.cuda.synchronize()
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter(); g.replay(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        else:
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter(); m(x, s, h)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
    ts = sorted(ts)
    return 1e3 * ts[len(ts) // 2], 1e3 * ts[int(len(ts) * 0.95)]


res = {}
gdev = torch.device("cuda")
assert "4070" in torch.cuda.get_device_name(0)
for name, make, n in models():
    torch.manual_seed(0)
    m = make()
    npar = sum(p.numel() for p in m.parameters())
    fl = flops(m, n)
    torch.set_num_threads(1)
    c50, c95 = bench(make() if name.startswith("current") is False else m, n, torch.device("cpu"), reps=200)
    g50, g95 = bench(make(), n, gdev)
    try:
        gg50, gg95 = bench(make(), n, gdev, graph=True)
    except Exception as e:                       # rasterise uses data-dependent indexing (not graph-capturable as written)
        gg50 = gg95 = None
    res[name] = {"params": npar, "mflop": fl / 1e6, "cpu1_ms_med": c50, "cpu1_ms_p95": c95, "gpu_ms_med": g50, "gpu_ms_p95": g95,
                 "gpu_graph_ms_med": gg50, "n_scans": n}
    print(f"{name:40s} params {npar / 1e6:.3f} M  {fl / 1e6:8.1f} MFLOP  cpu1 {c50:.3f} ms  gpu {g50:.3f} ms  graph {gg50}", flush=True)
json.dump(res, open("/data/pm-arch-review-2026-11-29/timing.json", "w"), indent=1)
