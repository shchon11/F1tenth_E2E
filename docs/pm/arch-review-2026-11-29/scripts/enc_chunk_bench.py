"""잔차 스캔 인코더(plan_policy.ResScanEncoder)를 몇 개씩 나눠 계산할지 GPU마다 고르는 1분짜리 측정 (2026-11-29 구조 옵션).
레시피 net.enc_chunk의 값: 기울기 계산(체크포인트 포함)과 추론의 스캔 묶음 1개당 시간·메모리 정점.
RTX 4070 SUPER(L2 48 MB): 128개씩 0.103 ms / 0.5 GB(기울기), 1024개씩 0.139 ms / 3.9 GB. A6000(L2 6 MB)은 재 보지 않음.
python enc_chunk_bench.py   (PYTHONPATH=<repo>/f1sim, CUDA_VISIBLE_DEVICES로 GPU 하나)"""
import time
import torch
from f1sim.learn.plan_policy import ResScanEncoder

dev = torch.device("cuda")
print(torch.cuda.get_device_name(0), flush=True)
e = ResScanEncoder(1081).to(dev)
x = torch.rand(4096, 3, 1081, device=dev)
for c in (32, 64, 128, 256, 512, 1024):
    e.chunk = c

    def step():
        e.zero_grad(set_to_none=True)
        e(x).square().mean().backward()
    for _ in range(2):
        step()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); m0 = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    for _ in range(4):
        step()
    torch.cuda.synchronize()
    g = (time.perf_counter() - t0) / 4 / x.shape[0] * 1e3
    pk = (torch.cuda.max_memory_allocated() - m0) / 2 ** 30
    with torch.no_grad():
        xx = x[:1536]
        for _ in range(3):
            e(xx)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(10):
            e(xx)
        torch.cuda.synchronize()
    n = (time.perf_counter() - t0) / 10 / xx.shape[0] * 1e3
    print(f"chunk {c:5d}: fwd+bwd {g:.3f} ms/stack, peak {pk:.2f} GB | no grad (1536 cars) {n:.4f} ms/stack", flush=True)
