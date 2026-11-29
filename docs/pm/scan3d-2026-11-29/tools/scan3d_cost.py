"""The 3D LiDAR input's costs (f1sim/learn/scan3d.py, 2026-11-29): per training grid the rays a training fleet traces (against
the 2D scan's 1081 x 40 Hz), the rollout buffer per decision, the encoder's weights and FLOPs, and the whole actor's inference
time at batch 1 (CPU 1 thread; GPU eager and CUDA graph) plus the encoder over a 1536-car rollout batch (GPU, chunks of 256).

  python scan3d_cost.py cpu  OUT.json            (CUDA hidden)
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python scan3d_cost.py cuda OUT.json   (the RTX 5060; =1 the 4070 SUPER)
FLOPs = 2 x multiply-adds of every conv / linear / GRU cell (norms and activations left out, as the architecture review's)."""
import json
import os
import statistics
import sys
import time

import torch
import torch.nn as nn

from f1sim.learn import scan3d as S3
from f1sim.learn.plan_policy import Actor2, ResScanEncoder, ScanEncoder, STATE_DIM2, N_SCANS

FLEET = 1536
BEAMS = 1081


def flops(model: nn.Module, *inputs) -> float:
    tot = [0.0]

    def hook(m, i, o):
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            k = 1
            for s in m.kernel_size:
                k *= s
            tot[0] += 2.0 * o.numel() / o.shape[0] * (m.in_channels // m.groups) * k
        elif isinstance(m, nn.Linear):
            tot[0] += 2.0 * m.in_features * m.out_features * (o.numel() / o.shape[0] / m.out_features)
        elif isinstance(m, nn.GRUCell):
            tot[0] += 2.0 * 3 * m.hidden_size * (m.input_size + m.hidden_size)
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear, nn.GRUCell))]
    with torch.no_grad():
        model(*inputs)
    for h in hs:
        h.remove()
    return tot[0]


def actor_for(kind):
    """the actor of the current runs (memory 128 in front of the trunk) with the given scan input"""
    if kind == "conv":
        return Actor2(BEAMS, memory=128, mem_front=True, mean_bound=1.5)
    if kind == "res":
        return Actor2(BEAMS, memory=128, mem_front=True, mean_bound=1.5, scan_enc="res")
    return Actor2(BEAMS, memory=128, mem_front=True, mean_bound=1.5, scan_in=S3.scan_input_spec(S3.PRESETS[kind], "standin"))


def inputs(kind, n, dev):
    if kind in ("conv", "res"):
        x = torch.rand(n, N_SCANS, BEAMS, device=dev)
    else:
        g = S3.PRESETS[kind]
        x = torch.rand(n, N_SCANS, 2, g.rows, g.cols, device=dev).half()
    return x, torch.randn(n, STATE_DIM2, device=dev), torch.zeros(n, 128, device=dev)


def median_ms(fn, n=200, warm=20, sync=None):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        if sync:
            sync()
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def main():
    dev_kind, out = sys.argv[1], sys.argv[2]
    kinds = ["conv", "res"] + list(S3.PRESETS)
    rows = {}
    if dev_kind == "cpu":
        torch.set_num_threads(1)
        for k in kinds:
            torch.manual_seed(0)
            a = actor_for(k).eval()
            x, s, h = inputs(k, 1, "cpu")
            r = {"enc_params": sum(p.numel() for p in a.enc.parameters()), "actor_params": sum(p.numel() for p in a.parameters()),
                 "enc_mflop": flops(a.enc, x) / 1e6, "actor_mflop": flops(a, x, s, h) / 1e6}
            with torch.no_grad():
                r["cpu1_ms"] = median_ms(lambda: a(x, s, h), n=100 if k in ("16x1024", "32x1024") else 200)
            if k in S3.PRESETS:
                g = S3.PRESETS[k]
                r.update(cells=g.cells, rays_fleet=g.cells * FLEET, rays_vs_2d_frame=g.cells / BEAMS,
                         rays_vs_2d_per_s=g.cells * 10.0 / (BEAMS * 40.0),
                         buffer_kb_per_decision=N_SCANS * 2 * g.cells * 2 / 1024.0)
            else:
                r.update(cells=BEAMS, rays_fleet=BEAMS * FLEET, rays_vs_2d_frame=1.0, rays_vs_2d_per_s=1.0,
                         buffer_kb_per_decision=N_SCANS * BEAMS * 4 / 1024.0)
            rows[k] = r
            print(k, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in r.items()}, flush=True)
    else:
        assert torch.cuda.is_available()
        name = torch.cuda.get_device_name(0)
        if "5060" not in name and "4070" not in name:
            raise SystemExit(f"GPU 0 is {name}: this measurement runs on this PC's RTX 5060 (CUDA_DEVICE_ORDER=PCI_BUS_ID "
                             f"CUDA_VISIBLE_DEVICES=0) or, when it is free, the RTX 4070 SUPER (=1), within 3 GB")
        torch.cuda.set_per_process_memory_fraction(min(1.0, 3.0 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
        dev = torch.device("cuda")
        sync = torch.cuda.synchronize
        for k in kinds:
            torch.manual_seed(0)
            a = actor_for(k).to(dev).eval()
            x, s, h = inputs(k, 1, dev)
            r = {}
            with torch.no_grad():
                r["gpu_eager_ms"] = median_ms(lambda: a(x, s, h), sync=sync)
                st = torch.cuda.Stream()
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    for _ in range(3):
                        a(x, s, h)
                torch.cuda.current_stream().wait_stream(st)
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    a(x, s, h)
                r["gpu_graph_ms"] = median_ms(gr.replay, sync=sync)
                del gr
                # the rollout: the encoder over every car of a 1536-car fleet, in chunks of 256 (the trainer's net.enc_chunk path)
                xb = inputs(k, FLEET, dev)[0]
                if hasattr(a.enc, "chunk"):
                    a.enc.chunk = 256
                torch.cuda.reset_peak_memory_stats()
                r["gpu_fleet_enc_ms"] = median_ms(lambda: a.enc(xb), n=20, warm=3, sync=sync)
                r["gpu_fleet_enc_peak_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
                del xb
                # the stand-in image for the whole fleet (simulation side), from a 2D scan
                if k in S3.PRESETS:
                    si = S3.StandIn(torch.linspace(-2.35619449, 2.35619449, BEAMS, device=dev), S3.PRESETS[k], 0.11, device=dev)
                    r2 = torch.rand(FLEET, BEAMS, device=dev) * 10.0
                    ty = torch.full((FLEET, BEAMS), 2, dtype=torch.int32, device=dev)
                    torch.cuda.reset_peak_memory_stats()
                    r["gpu_fleet_standin_ms"] = median_ms(lambda: si(r2, ty), n=20, warm=3, sync=sync)
                    r["gpu_fleet_standin_peak_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
                    del si, r2, ty
            del a
            torch.cuda.empty_cache()
            rows[k] = r
            print(k, {kk: round(v, 3) for kk, v in r.items()}, flush=True)
        rows["_gpu"] = name
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
