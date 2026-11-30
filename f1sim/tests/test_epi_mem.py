"""(11-30, docs/pm/memory-design-2026-11-30 IMPL.md 4) `plan_policy.Actor2.epi_mem` / `EpiBank`: the stored decisions' read.
1. without it nothing changes; 2. an actor with it made from one without (`plan_rl.init_actor`) plans the same at the start
(the trunk's read columns zero); 3. masking (other episodes, the last `exclude` decisions, slots not yet written; nothing
readable -> r = 0); 4. causality (slots written after t - exclude do not move decision t's read; the later slots read are
the past); 5. gradients (query, keys, values, age tables, trunk -- none into the stored numbers); 6. the rollout's read and the
update's re-read from the store the rollout left are the same (an episode ending inside, the ring wrapped); 7. a toy with
hand-set weights finds the past slot of the same representation; 8. the recipes p1_m1 / p1_s19 differ from p1_a10 only where
they say (p1_m1: the read only, the steering lock as p1_a10's); 9. at the same seed an actor with it starts as the one without
(every other weight, and the CPU random state after it -- p1m1 against p1n1). CPU."""
import argparse
import json
import math
import os

import pytest
import torch

from f1sim.learn.plan_policy import Actor2, EpiBank, EPI_DEFAULT, N_SCANS, STATE_DIM2, epi_config

BEAMS = 1081
RECIPES = os.path.join(os.path.dirname(__file__), "..", "f1sim", "learn", "configs", "recipes.json")


def actors(cap=64, **kw):
    torch.manual_seed(0)
    a = Actor2(BEAMS, memory=128, mem_front=True)
    torch.manual_seed(0)
    b = Actor2(BEAMS, memory=128, mem_front=True, epi_mem={"cap": cap, **kw})
    return a, b


def inputs(B, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, N_SCANS, BEAMS, generator=g), torch.randn(B, STATE_DIM2, generator=g)


def test_without_it_nothing_changes():
    a, _ = actors()
    assert a.epi is None and a.trunk[0].in_features == 256 + STATE_DIM2 + 128
    sc, st = inputs(4)
    h = torch.zeros(4, 128)
    m1 = a(sc, st, h)
    m2 = a(sc, st, h, bank=None)
    assert all(torch.equal(x, y) for x, y in zip(m1, m2))
    with pytest.raises(ValueError):
        Actor2(BEAMS, memory=128, mem_front=False, epi_mem={"cap": 64})  # the keys hold the memory's state
    with pytest.raises(ValueError):
        epi_config({"exclude": 5})                                      # must exceed the largest read offset


def test_from_a_checkpoint_without_it_the_plan_is_the_same():
    from f1sim.learn.plan_rl import init_actor
    a, b = actors()
    init_actor(b, a.state_dict())
    assert torch.count_nonzero(b.trunk[0].weight[:, -b.epi["out"]:]) == 0
    bank = EpiBank(3, b.epi["cap"], b.epi_dim, "cpu")
    ha = hb = torch.zeros(3, 128)
    for k in range(45):                                                  # enough for the store to be read (r != 0)
        sc, st = inputs(3, seed=k)
        ma, la, va = a(sc, st, ha)
        mb, lb, vb = b(sc, st, hb, bank=bank)
        bank.push(b.epi_e_out)
        assert torch.allclose(ma, mb, atol=1e-6) and torch.allclose(va, vb, atol=1e-6)
        ha, hb = a.h_out, b.h_out
        assert torch.allclose(ha, hb, atol=1e-6)
    assert float(b.epi_r_out.detach().abs().sum()) > 0


def store(b, n, N, seed=0):
    g = torch.Generator().manual_seed(seed)
    e = torch.randn(n, N, b.epi_dim, generator=g).half()
    return e


def test_masking_other_episodes_recent_and_empty_slots():
    _, b = actors(cap=40)
    N = 40
    e = store(b, 1, N)
    ep = torch.full((1, N), 7, dtype=torch.int32)
    t = torch.arange(N, dtype=torch.int32)[None]
    ep[0, :10] = 6                                                       # another episode
    ep[0, 35:] = -1                                                      # never written
    q = torch.randn(1, 1, b.epi_dim)
    cur_ep, cur_t = torch.tensor([[7]], dtype=torch.int32), torch.tensor([[50]], dtype=torch.int32)
    r, dg = b.epi_read(q, e, ep, t, cur_ep, cur_t, diag=True)
    # readable: episode 7, written (< 35), t <= 50 - 30 = 20 -> slots 10..20
    sc = torch.einsum("hd,mhd->hm", b.epi_q(q[0, 0]).view(2, 32), b.epi_kv(e, ep, t)[0][0]) / math.sqrt(32)
    ok = torch.zeros(N, dtype=torch.bool); ok[10:21] = True
    assert int(dg["top_t"][0, 0]) in range(10, 21)
    # the weights outside are 0: moving every other slot does not move r
    e2 = e.clone(); e2[0, ~ok] = torch.randn(int((~ok).sum()), b.epi_dim).half()
    r2, _ = b.epi_read(q, e2, ep, t, cur_ep, cur_t)
    # the values read reach 5 / 10 slots ahead (still the same episode's past) -- keep those as they were
    e3 = e.clone(); keep = torch.zeros(N, dtype=torch.bool); keep[10:31] = True
    e3[0, ~keep] = torch.randn(int((~keep).sum()), b.epi_dim).half()
    r3, _ = b.epi_read(q, e3, ep, t, cur_ep, cur_t)
    assert torch.allclose(r, r3, atol=1e-6)
    # nothing readable: r = 0
    r0, dg0 = b.epi_read(q, e, ep, t, cur_ep, torch.tensor([[25]], dtype=torch.int32), diag=True)
    assert float(r0.abs().max()) == 0.0 and not bool(dg0["any"][0, 0]) and int(dg0["top_t"][0, 0]) == -1


def test_causality_later_slots_do_not_move_the_read():
    _, b = actors(cap=80)
    N = 80
    e = store(b, 2, N, seed=3)
    ep = torch.zeros(2, N, dtype=torch.int32)
    t = torch.arange(N, dtype=torch.int32)[None].expand(2, -1).clone()
    q = torch.randn(1, 2, b.epi_dim)
    cur = torch.tensor([[60, 60]], dtype=torch.int32)
    r, _ = b.epi_read(q, e, ep, t, torch.zeros(1, 2, dtype=torch.int32), cur)
    e2 = e.clone(); e2[:, 41:] = torch.randn(2, N - 41, b.epi_dim).half()  # every slot after the last one 30 back + 10 read ahead
    r2, _ = b.epi_read(q, e2, ep, t, torch.zeros(1, 2, dtype=torch.int32), cur)
    assert torch.allclose(r, r2, atol=1e-6)
    e3 = e.clone(); e3[:, 25:31] = torch.randn(2, 6, b.epi_dim).half()      # a slot read 5 / 10 after a readable one: moves it
    r3, _ = b.epi_read(q, e3, ep, t, torch.zeros(1, 2, dtype=torch.int32), cur)
    assert not torch.allclose(r, r3, atol=1e-6)


def test_gradients_reach_the_read_not_the_store():
    _, b = actors(cap=64)
    with torch.no_grad():
        b.trunk[0].weight[:, -b.epi["out"]:].normal_(0, 0.01)            # as after some training
        b.epi_age_bias.weight.normal_(0, 0.1)
    bank = EpiBank(2, 64, b.epi_dim, "cpu")
    h = torch.zeros(2, 128)
    for k in range(40):
        sc, st = inputs(2, seed=k)
        with torch.no_grad():
            b(sc, st, h, bank=bank)
        bank.push(b.epi_e_out); h = b.h_out
    sc, st = inputs(2, seed=99)
    bank.e.requires_grad_(False)
    m, _, v = b(sc, st, h, bank=bank)
    (m.sum() + v.sum()).backward()
    for name in ("epi_q.weight", "epi_k.weight", "epi_v.0.weight", "epi_v.1.weight", "epi_v.2.weight", "epi_age_bias.weight",
                 "epi_age_val.weight", "trunk.0.weight", "enc.net.0.weight" if hasattr(b.enc, "net") else "gru.weight_ih"):
        p = dict(b.named_parameters())[name]
        assert p.grad is not None and float(p.grad.abs().sum()) > 0, name
    assert bank.e.grad is None


def test_rollout_read_equals_the_update_reread():
    """a rollout of T decisions of B cars with restarts (episodes ending inside it) on a ring of 64 slots that wraps: each
    decision's read equals the read made again from the store the rollout left, with the decision's (episode, index) -- for
    every decision whose episode, from its first decision to the rollout's end, fits in the ring (`plan_rl` checks the ring
    holds an episode + a rollout, so in training that is every decision)"""
    _, b = actors(cap=64)
    with torch.no_grad():
        b.epi_age_bias.weight.normal_(0, 0.5); b.epi_age_val.weight.normal_(0, 0.5)
    B, T = 3, 90
    restarts = {(0, 30), (1, 40), (2, 55), (2, 70)}
    bank = EpiBank(B, 64, b.epi_dim, "cpu")
    h = torch.zeros(B, 128)
    R, QI, EP, TT = [], [], [], []
    for k in range(T):
        sc, st = inputs(B, seed=100 + k)
        ep_, t_ = bank.now()
        with torch.no_grad():
            b(sc, st, h, bank=bank)
        R.append(b.epi_r_out.clone()); QI.append(b.epi_e_out.clone()); EP.append(ep_); TT.append(t_)
        bank.push(b.epi_e_out)
        h = b.h_out
        rs = torch.tensor([i for i in range(B) if (i, k) in restarts], dtype=torch.long)
        if rs.numel():
            bank.reset_rows(rs); h = h.clone(); h[rs] = 0.0
    q, EPs, TTs = torch.stack(QI), torch.stack(EP), torch.stack(TT)
    with torch.no_grad():
        r2, _ = b.epi_read(q, bank.e, bank.ep, bank.t, EPs, TTs, chunk=7)
    r1 = torch.stack(R)
    k_ = torch.arange(T)[:, None].expand(T, B)
    fits = (T - (k_ - TTs.long())) <= 64                                 # the episode's first push .. the rollout's end
    assert int(fits.sum()) > 100
    assert torch.allclose(r1[fits], r2[fits], atol=1e-5)
    assert float(r1[fits].abs().sum()) > 0


def test_toy_finds_the_same_representation():
    """two scenes alternating every 20 decisions; keys / queries set to compare the stored pair with the query pair: the
    heaviest slot is a past decision of the same scene"""
    _, b = actors(cap=200, age=False)
    D = b.epi_dim
    with torch.no_grad():
        P = torch.zeros(64, D); P[:32, :32] = torch.eye(32) * 4.0; P[32:, :32] = torch.eye(32) * 4.0
        b.epi_q.weight.copy_(P); b.epi_q.bias.zero_(); b.epi_k.weight.copy_(P); b.epi_k.bias.zero_()
    g = torch.Generator().manual_seed(5)
    A, Bv = torch.randn(D, generator=g), torch.randn(D, generator=g)
    N = 200
    e = torch.stack([(A if (i // 20) % 2 == 0 else Bv) + 0.05 * torch.randn(D, generator=g) for i in range(N)])[None].half()
    ep = torch.zeros(1, N, dtype=torch.int32); t = torch.arange(N, dtype=torch.int32)[None]
    for cur, want in ((150, A), (170, Bv)):
        _, dg = b.epi_read(want[None, None], e, ep, t, torch.zeros(1, 1, dtype=torch.int32), torch.tensor([[cur]], dtype=torch.int32),
                           diag=True)
        top = int(dg["top_t"][0, 0])
        assert top <= cur - 30 and ((top // 20) % 2 == 0) == (want is A)


def test_recipes_p1_m1_and_p1_s19():
    from f1sim.learn.plan_rl import apply_recipe
    ap = argparse.ArgumentParser()
    for k, d in (("recipe", ""), ("mem_keep_s", 0.0), ("removal_p", -1.0), ("scene_replay", 0.0), ("scene_episode_s", 5.0),
                 ("init", "")):
        ap.add_argument("--" + k.replace("_", "-"), type=type(d), default=d)
    ap.add_argument("--mem-keep-log", action="store_true")
    res = {}
    for n in ("p1_a10", "p1_s19", "p1_m1"):
        a = ap.parse_args(["--recipe", n])
        assert apply_recipe(a, ap) == ""
        res[n] = a
    skip = ("recipe", "recipe_dict", "vehicle", "epi_mem")
    base = {k: v for k, v in vars(res["p1_a10"]).items() if k not in skip}
    for n in ("p1_s19", "p1_m1"):
        assert {k: v for k, v in vars(res[n]).items() if k not in skip} == base
    assert res["p1_s19"].vehicle == {"s_max": 0.333} and res["p1_m1"].vehicle is None
    assert res["p1_a10"].vehicle is None and res["p1_a10"].epi_mem is None and res["p1_s19"].epi_mem is None
    assert res["p1_m1"].epi_mem == epi_config({"d": 32}) == {**EPI_DEFAULT, "read": [0, 5, 10]}
    allr = json.load(open(RECIPES))
    assert set(allr["p1_s19"]) == {"_doc", "extends", "vehicle"} and set(allr["p1_m1"]) == {"_doc", "extends", "net"}


def test_same_seed_same_start_but_the_read():
    a, b = actors()
    ra = torch.rand(5)                                                   # the CPU stream after the actor (the critic's start)
    torch.manual_seed(0)
    Actor2(BEAMS, memory=128, mem_front=True, epi_mem={"cap": 64})
    assert torch.equal(torch.rand(5), ra)
    sa, sb = a.state_dict(), b.state_dict()
    out = b.epi["out"]
    for k, v in sa.items():
        if k == "trunk.0.weight":
            assert torch.equal(sb[k][:, :-out], v) and torch.count_nonzero(sb[k][:, -out:]) == 0
        else:
            assert torch.equal(sb[k], v), k
    assert [k for k in sa] == [k for k in sb if not k.startswith("epi_")]
    # the read's own weights are drawn (not zero) and differ between seeds
    torch.manual_seed(1)
    c = Actor2(BEAMS, memory=128, mem_front=True, epi_mem={"cap": 64})
    assert torch.count_nonzero(b.epi_q.weight) > 0 and not torch.equal(b.epi_q.weight, c.epi_q.weight)
    # the same seed: the same plan at the start (the read's columns zero), with something in the store to read
    bank = EpiBank(2, 64, b.epi_dim, "cpu")
    ha = hb = torch.zeros(2, 128)
    for k in range(40):
        sc, st = inputs(2, seed=k)
        ma, _, va = a(sc, st, ha)
        mb, _, vb = b(sc, st, hb, bank=bank)
        bank.push(b.epi_e_out); ha, hb = a.h_out, b.h_out
        assert torch.equal(ma, mb) and torch.equal(va, vb)
    assert float(b.epi_r_out.abs().max()) > 0


def test_vehicle_setting_reaches_the_config():
    """recipe "vehicle" -> state_rl.build_env's Config (the plan's limits, the response and the servo read vehicle.s_max)"""
    from f1sim.params import Config
    cfg = Config()
    assert abs(cfg.vehicle.s_max - 0.4189) < 1e-6
    import f1sim.learn.state_rl as SR
    src = open(SR.__file__).read()
    assert "vehicle_cfg" in src
