"""서버 빠른 길(`server/fast.py`, 11-30): 그래프로 돌린 함수가 원래 함수와 비트 단위로 같은 답을 내는가.
그래프 시험은 CUDA가 있을 때만(서버 시험 묶음은 CPU로 돈다); 동기화 없는 한계표·조향표 끝 값은 CPU에서도.
"""
import dataclasses
import math

import pytest
import torch

from f1sim import plan_steps as PS
from f1sim import plan_tw
from f1sim.map_controller import GRIP_LEVELS, POLICY_MAP, MAPController, MAPParams, SteerLUT
from f1sim.server import fast as F

CUDA = torch.cuda.is_available()
WB, SMAX = 0.3302, 0.4189


def _bits_equal(a, b) -> bool:
    if torch.is_tensor(a):
        return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.cpu().view(torch.uint8) if a.dtype.is_floating_point
                                                                          else a.cpu(), b.cpu().view(torch.uint8)
                                                                          if b.dtype.is_floating_point else b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_bits_equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_bits_equal(x, y) for x, y in zip(a, b))
    return a == b


def _lut(device):
    steers = torch.linspace(0.0, SMAX, 12, device=device)
    vels = torch.linspace(0.5, 10.0, 8, device=device)
    g = torch.tensor(GRIP_LEVELS, device=device)[:, None, None]
    return SteerLUT(steers, vels, torch.tan(steers)[None, :, None] * (vels[None, None, :] ** 2) / WB * g.clamp(max=1.0))


def _limits(device):
    lut = _lut(device)
    nominal = {"lf": 0.15875, "lr": 0.17145, "s_max": SMAX, "sv_max": 3.2, "a_max": 7.5, "a_brake": 9.0}
    return PS.Limits.from_nominal(nominal, lut, GRIP_LEVELS.index(1.0), device, margin=1.0)


def test_steer_lut_ends_are_read_once_and_equal():
    lut = _lut("cpu")
    assert lut._v_ends == (float(lut.vels[0]), float(lut.vels[-1]))
    assert lut.to("cpu")._v_ends == lut._v_ends


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
def test_sync_free_limits_bit_identical(device):
    lim = _limits(device)
    sf = F.sync_free_limits(lim)
    assert dataclasses.asdict(sf).keys() == dataclasses.asdict(lim).keys()
    g = torch.Generator(device="cpu").manual_seed(0)
    v = (torch.rand(4096, generator=g) * 16.0 - 2.0).to(device)
    assert _bits_equal(sf.kappa_at(v), lim.kappa_at(v))
    a = (torch.rand(64, PS.ACT_DIM, generator=g) * 2 - 1).to(device)
    v0 = (torch.rand(64, generator=g) * 9).to(device)
    d0 = (torch.rand(64, generator=g) * 0.6 - 0.3).to(device)
    assert _bits_equal(PS.roll(a, v0, d0, sf), PS.roll(a, v0, d0, lim))


@pytest.mark.skipif(not CUDA, reason="CUDA 그래프")
def test_graphs_replay_bit_identical_to_eager():
    """같은 그래프에 서로 다른 입력을 여러 번 넣어도(정적 버퍼 복사 -> 재생 -> 복제) 원래 함수와 비트 단위로 같다."""
    F._install_module_graphs()
    dev = "cuda"
    g = torch.Generator(device="cpu").manual_seed(1)
    lim = F.sync_free_limits(_limits(dev))
    eager_dense, eager_run, eager_roll = plan_tw.dense.eager, plan_tw.run_path.eager, PS.roll.eager
    with F.stepping():
        for rep in range(4):
            B = 2
            k = ((torch.rand(B, 10, generator=g) * 2 - 1) * plan_tw.KAPPA_MAX).to(dev)
            v = (torch.rand(B, 10, generator=g) * 12 - 2).to(dev)
            if rep == 2:
                v[0, 4:] = -1.0                           # a change of direction inside the plan
            assert _bits_equal(plan_tw.dense(k, v), eager_dense(k, v))
            assert _bits_equal(plan_tw.run_path(k, v, 0.1, 141), eager_run(k, v, 0.1, 141))
            a = (torch.rand(B, PS.ACT_DIM, generator=g) * 2 - 1).to(dev)
            v0 = (torch.rand(B, generator=g) * 9).to(dev)
            d0 = (torch.rand(B, generator=g) * 0.6 - 0.3).to(dev)
            assert _bits_equal(PS.roll(a, v0, d0, lim), eager_roll(a, v0, d0, lim))
    assert F._PATCHED["dense"][3].replays >= 4 and F._PATCHED["roll"][3].replays >= 4
    # 진행 중이 아니면 원래 함수
    n = F._PATCHED["dense"][3].replays
    plan_tw.dense(k, v)
    assert F._PATCHED["dense"][3].replays == n


@pytest.mark.skipif(not CUDA, reason="CUDA 그래프")
def test_graphed_map_bit_identical_and_keeps_state():
    dev = "cuda"
    B, n = 2, 60
    p = MAPParams.from_dict(POLICY_MAP)
    ref = MAPController(_lut(dev), p, B, dev, SMAX)
    fast = F.GraphedMAP(MAPController(_lut(dev), p, B, dev, SMAX))
    g = torch.Generator(device="cpu").manual_seed(2)
    with F.stepping():
        for rep in range(5):
            s = torch.arange(n, dtype=torch.float32) * 0.1
            kap = (torch.rand(B, 1, generator=g) - 0.5) * 0.8
            path = torch.stack([torch.sin(kap * s + 1e-6) / (kap + 1e-6) * 0 + s, 0.5 * kap * s * s], -1).to(dev)
            pv = (torch.rand(B, n, generator=g) * 6 + 1).to(dev)
            pk = kap.expand(B, n).contiguous().to(dev)
            pos = (torch.rand(B, 2, generator=g) * 0.2 - 0.1).to(dev)
            yaw = (torch.rand(B, generator=g) * 0.2 - 0.1).to(dev)
            v_now = (torch.rand(B, generator=g) * 6).to(dev)
            sp = torch.full((B,), 0.1, device=dev)
            z = torch.zeros(B, device=dev)
            grip = torch.full((B,), GRIP_LEVELS.index(1.0), dtype=torch.long, device=dev)
            yr = (torch.rand(B, generator=g) - 0.5).to(dev)
            dl = torch.full((B,), 0.03, device=dev)
            for m in (ref, fast):
                m.push_imu((torch.rand(B, 1, generator=torch.Generator().manual_seed(rep)) * 4 - 2).to(dev))
            a = ref(pos, yaw, v_now, path, pv, pk, sp, z, grip, yaw_rate=yr, delay=dl)
            b = fast(pos, yaw, v_now, path, pv, pk, sp, z, grip, yaw_rate=yr, delay=dl)
            assert _bits_equal(a, b)
            for k_ in ("curr_steer", "i_gap", "curv_wp", "acc_now"):
                assert _bits_equal(getattr(ref, k_), getattr(fast, k_)), k_
            for k_ in ("l1_point", "l1", "idx_near", "lat_acc"):
                assert _bits_equal(ref.last[k_], fast.last[k_]), k_
    assert object.__getattribute__(fast, "_g").replays == 5
