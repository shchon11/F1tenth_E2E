"""(2026-12-01) recipe p3_a (plan_rl `apply_recipe` / `apply_venue`, plan_reward `BoxLapPrice` / `StopLap` / PlanReward.box_mode,
plan_policy Actor2 `gsde` / EpiBank `snapshot` / `restore`, plan_rl `mem_prefix_seq`):
1. the recipe is p1_m1 plus exactly its four sections (and the re-encounter scenes' kept memory), its flags (no held noise, no
   return cut, the floors, the window) are its own, and on IFAC 2026 every venue-relative constant is p1_m1's;
2. on another venue they scale with its lap; a world of several venues is refused;
3. a box contact costs a lap once per box and pass, a hard one a lap more, the next pass again; a stop after a contact a lap;
   without the recipe a box contact is priced as before;
4. gSDE: the std of the two RL outputs is sqrt(sum sigma^2 phi^2) under the floors, the same draw gives the same noise in the
   same state, a new draw another, the noise is N(0, 1) over draws; every other weight as without it;
5. a scene's stored past: the read after `restore` is the read the car had at the scene's moment;
6. the write path: a slot written inside the replayed window and read later carries the gradient to what wrote it;
7. (GPU, this machine) a p1_m1 rollout is bit for bit the one before the recipe (golden digests from commit 5164eea1).
CPU except 7."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import pytest
import torch

from f1sim.learn import plan_reward as R
from f1sim.learn.plan_policy import Actor2, EpiBank, N_SCANS, STATE_DIM2, p1_actor_kwargs
from f1sim import plan_steps as PS

HERE = os.path.dirname(__file__)
CONFIGS = os.path.join(HERE, "..", "f1sim", "learn", "configs")
RECIPES = os.path.join(CONFIGS, "recipes.json")
IFAC = os.path.join(CONFIGS, "plan_world_korea26scan_qual.json")
BEAMS = 1081


def recipe_args(name, world=IFAC, **cli):
    from f1sim.learn.plan_rl import apply_recipe, apply_venue
    ap = argparse.ArgumentParser()
    for k, d in (("recipe", ""), ("world", world), ("mem_keep_s", 0.0), ("removal_p", -1.0), ("scene_replay", 0.0),
                 ("scene_episode_s", 5.0), ("init", ""), ("plan_hit_share", 0.1), ("plan_hit_ramp", ""), ("noise_corr", 0.0),
                 ("noise_corr_box", ""), ("noise_corr_car", ""), ("noise_corr_ramp", ""), ("noise_corr_free", 0.0),
                 ("noise_corr_stall", ""), ("stuck_noise", 0.0), ("noise_corr_known", ""), ("steer_std_floor", 0.0),
                 ("speed_std_floor", 0.0), ("mem_prev", 0), ("horizon", 64), ("horizon_auto", 1)):
        ap.add_argument("--" + k.replace("_", "-"), type=type(d), default=d)
    for k in ("mem_keep_log", "plan_hit_lap", "hard_contact_ends", "noise_corr_steer"):
        ap.add_argument("--" + k.replace("_", "-"), action="store_true")
    argv = ["--recipe", name]
    for k, v in cli.items():
        argv += ["--" + k.replace("_", "-")] + ([] if v is True else [str(v)])
    a = ap.parse_args(argv)
    return a, (apply_recipe(a, ap) or apply_venue(a))


# ------------------------------------------------------------------------------------------------------------ 1. the recipe
def test_recipe_is_p1_m1_plus_its_sections():
    allr = json.load(open(RECIPES))
    assert allr["p3_a"]["extends"] == "p1_m1"
    assert set(allr["p3_a"]) == {"_doc", "extends", "plan_hit", "reencounter", "contact", "explore", "memory", "venue"}
    r1 = dict(allr["p1_a10"]["reencounter"]); r3 = dict(allr["p3_a"]["reencounter"])
    assert {k: v for k, v in r3.items() if k != "memory_start"} == {k: v for k, v in r1.items() if k != "memory_start"}
    assert r1["memory_start"] == "zero" and r3["memory_start"] == "kept"
    m1, why1 = recipe_args("p1_m1", horizon=64, horizon_auto=4)
    m3, why3 = recipe_args("p3_a", horizon=64, horizon_auto=4, steer_std_floor=0.4, speed_std_floor=0.4)
    assert why1 == "" and why3 == ""
    # p1_m1 untouched by the new sections
    assert m1.contact_price is None and m1.explore is None and m1.mem_cfg is None and m1.venue_scale is None
    assert m1.epi_mem["cap"] == 1456 and m1.mem_prev == 0
    # p3_a: its flags
    assert m3.plan_hit_share == 0.0 and m3.plan_hit_lap is False and m3.hard_contact_ends is False
    assert m3.noise_corr == 0.0 and not m3.noise_corr_steer and m3.noise_corr_box == "" and m3.noise_corr_ramp == ""
    assert m3.explore["kind"] == "gsde" and m3.explore["features"] == "unit"           # (12-01 night) unit-normalised features
    assert m3.explore["stopped"] == "independent"                    # (12-01 night) a stopped car's noise drawn every decision
    assert m3.steer_std_floor == 0.4 and m3.speed_std_floor == 0.4
    # (12-01 evening) box laps on, the stop-after-contact lap off (StopLap kept, unused: standing still with no contact costs
    # 0, so a lap per stop made "don't move" the early optimum -- the smoke's -1.8..-4.8 laps/min against +1.4..1.7 shaping)
    assert m3.contact_price["box"] == "venue_lap" and m3.contact_price["box_hard_lap"] is True
    assert m3.contact_price["stop_lap"] is False and m3.contact_price["return_cut"] is False
    # IFAC 2026: s_v = 1, so every scaled constant is p1_m1's; the window is a lap (ceil(1.2 x 41.82 / 3 / 0.1) = 168)
    assert abs(m3.venue_scale - 1.0) < 1e-6 and abs(m3.venue_lap_m - 41.817818) < 1e-3
    for k in ("session", "box_hist"):
        assert getattr(m3, k) == getattr(m1, k), k
    assert {k: v for k, v in m3.reenc.items() if k != "memory_start"} == {k: v for k, v in m1.reenc.items() if k != "memory_start"}
    assert m3.scene_episode_s == m1.scene_episode_s == 30.0 and m3.mem_keep_s == m1.mem_keep_s == 30.0
    assert m3.venue_prop_keep == 3 and m3.mem_prev == 168
    # the ring: (the episode's 1200, or a scene's 1200 past + 300 own) + the rollout's 256 + a scene's past 1200
    assert m3.epi_mem["cap"] == 1500 + 256 + 1200
    assert {k: v for k, v in m3.epi_mem.items() if k != "cap"} == {k: v for k, v in m1.epi_mem.items() if k != "cap"}


def test_p3_b_is_p3_a_with_p1_exploration():
    """(12-01 night) recipe p3_b = p3_a with explore "corr": p1's std, floors and noise flags as the command line gives them
    (nothing set by the recipe), the draw made consistent from u100 to u150; every other p3_a section as it was"""
    allr = json.load(open(os.path.join(CONFIGS, "recipes.json")))
    assert allr["p3_b"]["extends"] == "p3_a" and set(allr["p3_b"]) == {"_doc", "extends", "explore"}
    p1 = dict(noise_corr=0.9, noise_corr_steer=True, noise_corr_box="1.5,4.0", noise_corr_ramp="200,250", steer_std_floor=0.3,
              speed_std_floor=0.4, horizon_auto=4)
    m, why = recipe_args("p3_b", **p1)
    assert why == "", why
    assert m.explore["kind"] == "corr" and list(m.explore["beta_ramp"]) == [100, 150] and m.explore["stopped"] == "independent"
    assert (m.noise_corr, m.noise_corr_steer, m.noise_corr_box, m.noise_corr_ramp) == (0.9, True, "1.5,4.0", "200,250")
    assert (m.steer_std_floor, m.speed_std_floor, m.horizon_auto) == (0.3, 0.4, 4)                    # p1's, untouched
    a3, _ = recipe_args("p3_a", steer_std_floor=0.4, speed_std_floor=0.4, horizon_auto=4)
    assert m.contact_price == a3.contact_price and m.mem_cfg == a3.mem_cfg and m.mem_prev == a3.mem_prev
    assert m.hard_contact_ends is False and m.plan_hit_share == 0.0 and m.epi_mem == a3.epi_mem


def test_corr_draw_and_beta():
    """(12-01 night, explore corr) beta 0 to u100, linear to 1 at u150; the consistent part w . phi^ is N(0, 1) per output
    whatever the features' scale; beta 0 is the white draw itself; beta 1 the same draw for the same state and w; a stopped
    row keeps its white draw"""
    from f1sim.learn.plan_rl import corr_beta_at, corr_draw
    r = (100, 150)
    assert [corr_beta_at(u, r) for u in (1, 100, 101, 125, 150, 300)] == [0.0, 0.0, 0.02, 0.5, 1.0, 1.0]
    assert corr_beta_at(1, (0, 0)) == 1.0
    torch.manual_seed(0)
    n, h = 4000, 256
    zw = torch.randn(n, 2)
    f = torch.randn(1, h).expand(n, -1).contiguous() * 7.0                 # one state, many episodes' w
    w = torch.randn(n, 2, h)
    z1 = corr_draw(zw, w, f, 1.0)
    assert float(z1.mean().abs()) < 0.06 and float(z1.std()) == pytest.approx(1.0, abs=0.05)
    assert torch.allclose(corr_draw(zw, w, f * 10.0, 1.0), z1, atol=1e-5)  # the features' scale does not matter
    assert torch.equal(corr_draw(zw, w, f, 0.0), zw)
    zm = corr_draw(zw, w, f, 0.5)
    assert float(zm.std()) == pytest.approx(1.0, abs=0.05)                 # the mix stays N(0, 1)
    still = torch.zeros(n, dtype=torch.bool); still[:10] = True
    zs = corr_draw(zw, w, f, 1.0, still)
    assert torch.equal(zs[:10], zw[:10]) and torch.equal(zs[10:], z1[10:])


def test_recipe_refuses_the_flags_it_sets():
    for k, v in (("noise_corr", 0.9), ("noise_corr_steer", True), ("noise_corr_box", "1.5,4.0"), ("mem_prev", 80),
                 ("hard_contact_ends", True), ("steer_std_floor", 0.2)):
        _, why = recipe_args("p3_a", **{k: v})
        assert "leave it to the recipe" in why and "--" + k.replace("_", "-") in why, (k, why)


# --------------------------------------------------------------------------------------------------------- 2. another venue
def test_write_gradient_refuses_term_split():
    """(12-01 review) --term-split's warm-up rollouts carry the GRU prefix but not the store's write slots: refused with
    memory.write_grad (measurement mode only)"""
    from f1sim.learn import plan_rl
    with pytest.raises(SystemExit, match="memory.write_grad: not with --term-split"):
        plan_rl.main(["--check-args", "--name", "x", "--recipe", "p3_a", "--world", IFAC, "--envs", "8", "--memory", "128",
                      "--mem-front", "--mem-chunk-rollout", "--tail-consistency", "1.0", "--term-split", "lap,contact"])


def test_venue_constants_scale_with_the_lap(monkeypatch, tmp_path):
    from f1sim.learn import plan_rl as PR
    monkeypatch.setattr(PR, "venue_lap_m", lambda world: 1.5 * 41.817818)
    w = json.load(open(IFAC)); w["prop_count"] = "max3"
    wp = tmp_path / "w.json"; json.dump(w, open(wp, "w"))
    a, why = recipe_args("p3_a", world=str(wp), horizon=64, horizon_auto=4, steer_std_floor=0.4, speed_std_floor=0.4)
    assert why == ""
    assert abs(a.venue_scale - 1.5) < 1e-9
    assert a.session["episode_s"] == 180.0 and a.session["remove_at_s"] == 90.0
    assert a.reenc["episode_s"] == 45.0 and a.reenc["history_s"] == 45.0 and a.scene_episode_s == 45.0
    assert a.box_hist["time_scale_s"] == 15.0 and a.mem_keep_s == 45.0 and a.venue_prop_keep == round(3 * 1.5)
    assert a.mem_prev == math.ceil(1.2 * 1.5 * 41.817818 / 3.0 / 0.1)
    assert a.epi_mem["cap"] == (1800 + 450) + 256 + 1800


def test_venue_refuses_several_venues(tmp_path):
    w = json.load(open(IFAC)); w["tracks"] = "real:icra2022+duct+smooth,real:pnu2025+smooth"
    wp = tmp_path / "w2.json"; json.dump(w, open(wp, "w"))
    _, why = recipe_args("p3_a", world=str(wp), steer_std_floor=0.4, speed_std_floor=0.4)
    assert "single-venue" in why


# ---------------------------------------------------------------------------------------------------- 3. contact prices
def boxes_at(x):
    """one box slot at (x, 0), live; the car's place, and the box's"""
    pos = torch.tensor([[[x, 0.0]]])
    return pos, torch.ones(1, 1, dtype=torch.bool)


def test_box_lap_once_per_box_and_pass():
    bl = R.BoxLapPrice(1, 1, "cpu", near_m=2.0)
    pos, live = boxes_at(10.0)
    one, zero, no = torch.ones(1), torch.zeros(1), torch.zeros(1, dtype=torch.bool)
    step = lambda x, on, hard=zero, rs=no: bl.step(torch.tensor([[x, 0.0]]), pos, live, on, hard, rs)
    assert [float(x) for x in step(5.0, zero)] == [0.0, 0.0]               # far: nothing
    on1, hd1 = step(9.5, one)                                              # a light touch: a lap
    assert float(on1) == 1.0 and float(hd1) == 0.0
    on2, hd2 = step(9.8, torch.tensor([2.0]), one)                         # more onsets in the same pass, one hard: no
    assert float(on2) == 0.0 and float(hd2) == 1.0                         # second contact lap; the hard lap once
    on3, hd3 = step(10.2, one, one)
    assert float(on3) == 0.0 and float(hd3) == 0.0                         # the same pass: nothing more
    step(13.0, zero)                                                       # the pass ends (> 2 m)
    on4, hd4 = step(9.6, one, one)                                         # the next lap's pass: charged again
    assert float(on4) == 1.0 and float(hd4) == 1.0
    on5, _ = step(9.6, one, zero, torch.ones(1, dtype=torch.bool))         # restarted in it: charged, then forgotten
    assert float(on5) == 0.0
    on6, _ = step(9.6, one)
    assert float(on6) == 1.0                                               # a new episode: a new pass
    bl2 = R.BoxLapPrice(1, 1, "cpu")
    on7, _ = bl2.step(torch.tensor([[0.0, 0.0]]), pos, live, one, zero, no)   # no box within reach: still a lap
    assert float(on7) == 1.0 and float(bl2.n_free) == 1.0


def test_box_lap_holds_through_a_non_finite_reading():
    """(12-01 review) one decision whose along-track reading is not finite (the car inside the field's wall margin: every slot
    not live while its box is present) keeps the slot's last finite reading -- the pass goes on and the same box is not charged
    again (before: the pass ended and the next contact was a second lap). A box taken away (not present) still forgets"""
    pos, live = boxes_at(10.0)
    one, zero, no = torch.ones(1), torch.zeros(1), torch.zeros(1, dtype=torch.bool)
    present = torch.ones(1, 1, dtype=torch.bool)
    for held, want in ((True, 0.0), (False, 1.0)):                          # with `present`: held; without: as before
        bl = R.BoxLapPrice(1, 1, "cpu")
        kw = {"present": present} if held else {}
        assert float(bl.step(torch.tensor([[9.7, 0.0]]), pos, live, one, zero, no, **kw)[0]) == 1.0
        bl.step(torch.tensor([[9.6, 0.0]]), pos, torch.zeros_like(live), zero, zero, no, **kw)    # not finite once
        assert float(bl.step(torch.tensor([[9.7, 0.0]]), pos, live, one, zero, no, **kw)[0]) == want
    bl = R.BoxLapPrice(1, 1, "cpu")
    bl.step(torch.tensor([[9.7, 0.0]]), pos, live, one, zero, no, present=present)
    bl.step(torch.tensor([[9.6, 0.0]]), pos, torch.zeros_like(live), zero, zero, no, present=~present)   # taken away
    assert float(bl.step(torch.tensor([[9.7, 0.0]]), pos, live, one, zero, no, present=present)[0]) == 1.0   # a new box


def test_stop_lap_is_the_wedged_rule():
    st = R.StopLap(1, "cpu", v_max=0.3, still_s=1.0, contact_within_s=3.0, dt=0.1)
    no = torch.zeros(1, dtype=torch.bool)
    out = []
    for k in range(60):
        con = torch.tensor([k == 5])
        v = torch.tensor([1.0 if k < 20 else 0.0])                         # drives on for 1.5 s after the contact, then stands
        out.append(float(st.step(v, con, no)))
    assert sum(out) == 1.0 and out.index(1.0) == 29                         # charged once, when the standing reaches 1 s
    st2 = R.StopLap(1, "cpu")
    out2 = [float(st2.step(torch.tensor([0.0]), torch.tensor([k == 0]), no)) for k in range(80)]
    assert sum(out2) == 1.0                                                 # standing for 8 s: one stop, one lap
    st3 = R.StopLap(1, "cpu")                                               # a stop without a contact within 3 s: free
    out3 = [float(st3.step(torch.tensor([0.0 if k > 45 else 1.0]), torch.tensor([k == 0]), no)) for k in range(70)]
    assert sum(out3) == 0.0


def test_box_mode_lap_prices_only_hard_impacts():
    """PlanReward.control_step: 'impact' (default) charges every box onset by impact; 'lap' only a hard one's impact, and
    counts the onsets for the trainer"""
    from test_plan_hit_lap import ring
    out = {}
    for mode in ("impact", "lap"):
        mp = pytest.MonkeyPatch()
        try:
            pr, state, env, boxes = ring(mp)
            pr.box_mode = mode
            for imp in (0.3, 1.4):
                env.last_result = SimpleNamespace(contact_onsets=torch.tensor([[0, 1, 0]]),
                                                  contact_impacts=torch.tensor([[0.0, imp, 0.0]]))
                pr.control_step()
            out[mode] = (float(pr.cost[0]), float(pr.box_on[0]), float(pr.box_hard[0]))
        finally:
            mp.undo()
    cs = 1.0 / R.T_REF
    assert out["impact"][0] == pytest.approx(cs * ((R.CONTACT_S + 0.3) + (R.CONTACT_S + 1.4)))
    assert out["impact"][1:] == (0.0, 0.0)
    assert out["lap"][0] == pytest.approx(cs * (R.CONTACT_S + 1.4))
    assert out["lap"][1:] == (2.0, 1.0)


# --------------------------------------------------------------------------------------------------------------- 4. gSDE
def inputs(B, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, N_SCANS, BEAMS, generator=g), torch.randn(B, STATE_DIM2, generator=g)


def test_gsde_std_noise_and_start():
    torch.manual_seed(0)
    a = Actor2(BEAMS, memory=128, mem_front=True)
    torch.manual_seed(0)
    g = Actor2(BEAMS, memory=128, mem_front=True, gsde=True)
    sa, sg = a.state_dict(), g.state_dict()
    assert set(sg) - set(sa) == {"gsde_log_sigma", "gsde_calib"}
    assert all(torch.equal(sa[k], sg[k]) for k in sa)                      # every other weight as without it
    g.log_std_floor[0] = math.log(0.3); g.log_std_floor[PS.N_STEP] = math.log(0.4)
    sc, st = inputs(64)
    h = torch.zeros(64, 128)
    m0, l0, _ = a(sc, st, h)
    m1, l1, _ = g(sc, st, h)
    assert torch.equal(m0, m1)                                             # the mean (driving) unchanged
    s = g.gsde_calibrate(g.phi_out, 0.6)
    _, l1, _ = g(sc, st, h)
    phi = g.phi_out
    raw = (phi.pow(2).sum(1) * s * s).sqrt()
    assert torch.allclose(l1[:, 0].exp(), torch.maximum(raw, torch.tensor(0.3)), rtol=1e-5)
    assert torch.allclose(l1[:, PS.N_STEP].exp(), torch.maximum(raw, torch.tensor(0.4)), rtol=1e-5)
    assert float(raw.pow(2).mean().sqrt()) == pytest.approx(0.6, rel=1e-4)  # the start's std: 0.6 (root mean square)
    others = [i for i in range(PS.ACT_DIM) if i not in (0, PS.N_STEP)]
    assert torch.equal(l1[:, others], l0[:, others])
    # the same draw, the same state -> the same noise; another draw -> another; over draws N(0, 1)
    z = torch.randn(64, 2, phi.shape[1])
    e1 = g.gsde_noise(z)
    g(sc, st, h)
    assert torch.equal(g.gsde_noise(z), e1)
    assert not torch.allclose(g.gsde_noise(torch.randn_like(z)), e1)
    zz = torch.randn(4000, 2, phi.shape[1])
    g.phi_out = phi[:1].expand(4000, -1); g.gsde_ls_raw = g.gsde_log_std(g.phi_out)[0]
    e = g.gsde_noise(zz)
    assert float(e.mean().abs()) < 0.05 and float(e.std()) == pytest.approx(1.0, abs=0.05)
    # the std's gradient reaches sigma only (phi detached)
    g.zero_grad()
    _, l2, _ = g(sc, st, h)
    l2[:, 0].sum().backward()
    assert float(g.gsde_log_sigma.grad.abs().sum()) > 0 and g.trunk[0].weight.grad is None
    # (12-01 review) the update scores the std with the features the rollout drew it with (`gsde_phi_fixed`): other inputs
    # (a moved normaliser, a rebuilt memory start) change the mean only
    g.zero_grad()
    _, l_roll, _ = g(sc, st, h)
    phi_roll = g.phi_out.clone()
    g.norm.update(st * 3.0 + 1.0)                                          # the input normaliser's statistics move
    _, l_new, _ = g(sc, st, h)
    assert not torch.allclose(l_new[:, 0], l_roll[:, 0])                   # recomputed features: the std drifts
    g.gsde_phi_fixed = phi_roll
    m_fx, l_fx, _ = g(sc, st, h)
    g.gsde_phi_fixed = None
    assert torch.equal(l_fx[:, [0, PS.N_STEP]], l_roll[:, [0, PS.N_STEP]])  # stored features: the rollout's std exactly
    l_fx[:, 0].sum().backward()
    assert float(g.gsde_log_sigma.grad.abs().sum()) > 0                    # sigma still learns through it
    # a checkpoint with it loads with it
    assert p1_actor_kwargs({"actor": g.state_dict(), "args": {}})["gsde"] is True
    assert "gsde" not in p1_actor_kwargs({"actor": a.state_dict(), "args": {}})


def _fit_rank(rank, world, init, out_dir):
    import torch.distributed as dist
    from f1sim.learn.plan_rl import gsde_fit_sigma
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    try:
        g = Actor2(BEAMS, memory=128, mem_front=True, gsde=True)
        phi = torch.full((8 + 24 * rank, 4), 1.0 + rank)                  # rank 0: 8 states |phi|^2 4; rank 1: 32 states 16
        sig, n, m = gsde_fit_sigma(g, phi, 0.6, dist)
        json.dump({"sig": sig, "n": n, "m": m, "w": float(g.gsde_log_sigma[0, 0].exp())},
                  open(os.path.join(out_dir, f"r{rank}.json"), "w"))
    finally:
        dist.destroy_process_group()


def test_gsde_sigma_once_and_the_same_on_every_process(tmp_path):
    """(12-01 review) sigma is fitted once from the first decision's states; --dist-world: from every process's (one all_reduce),
    so the processes hold the same sigma (before: each its own after the weights' broadcast)"""
    import torch.multiprocessing as mp
    from f1sim.learn.plan_rl import gsde_fit_sigma
    g = Actor2(BEAMS, memory=128, mem_front=True, gsde=True)
    sig, n, m = gsde_fit_sigma(g, torch.full((8, 4), 1.0), 0.6)
    assert (n, m) == (8.0, 4.0) and sig == pytest.approx(0.3) and float(g.gsde_calib) == 1.0
    mp.spawn(_fit_rank, args=(2, f"file://{tmp_path / 'store'}", str(tmp_path)), nprocs=2, join=True)
    r0, r1 = (json.load(open(tmp_path / f"r{k}.json")) for k in (0, 1))
    assert r0 == r1 and r0["n"] == 40.0
    assert r0["m"] == pytest.approx((8 * 4.0 + 32 * 16.0) / 40.0) and r0["w"] == pytest.approx(0.6 / math.sqrt(r0["m"]), rel=1e-6)


def test_gsde_unit_features_std_independent_of_the_trunk_scale():
    """(12-01 night, recipe p3_a explore.features "unit") phi^ = phi / |phi| (detached) in the noise and in the std: the std
    sqrt(sum_j sigma_ij^2 phi^_j^2) is a weighted mean of sigma_i.^2 -- exactly std0 = 0.6 at the start in every state (sigma
    starts at 0.6, nothing fitted), unchanged when the trunk's features are 10x larger (p3i1 / p3x1 on Hinton: the raw
    features' steer std went 0.69 -> 1.54 with sigma flat), the per-state noise the same, within [min, max] of sigma after it
    learns; the update's log-prob from the stored phi^ is the rollout's; the checkpoint says which"""
    torch.manual_seed(0)
    a = Actor2(BEAMS, memory=128, mem_front=True)
    torch.manual_seed(0)
    g = Actor2(BEAMS, memory=128, mem_front=True, gsde="unit")
    sa, sg = a.state_dict(), g.state_dict()
    assert set(sg) - set(sa) == {"gsde_log_sigma", "gsde_calib", "gsde_unit_flag"}
    assert all(torch.equal(sa[k], sg[k]) for k in sa)                      # every other weight as without it
    assert float(g.gsde_calib) == 1.0                                      # nothing to fit
    g.log_std_floor[0] = math.log(0.3); g.log_std_floor[PS.N_STEP] = math.log(0.4)
    sc, st = inputs(64)
    h = torch.zeros(64, 128)
    m0, _, _ = a(sc, st, h)
    m1, l1, _ = g(sc, st, h)
    assert torch.equal(m0, m1)                                             # the mean (driving) unchanged
    # 1. exactly 0.6 at the start, every state
    assert torch.allclose(l1[:, [0, PS.N_STEP]].exp(), torch.full((64, 2), 0.6), rtol=1e-6)
    assert torch.allclose(g.phi_out.norm(dim=1), torch.ones(64), rtol=1e-6)
    # 2. the trunk's features 10x larger: the same std and the same noise per state (the same episode draw Z)
    with torch.no_grad():
        g.gsde_log_sigma.normal_(math.log(0.5), 0.3)                       # a learnt sigma (entries differ)
    f = torch.randn(64, g.gsde_log_sigma.shape[1]) * 3.0 + 0.5
    z = torch.randn(64, 2, f.shape[1])
    out = []
    for k in (1.0, 10.0):
        with torch.no_grad():
            g.heads(f * k)
            out.append((g.gsde_ls_raw.clone(), g.gsde_noise(z).clone(), g.phi_out.clone()))
    assert torch.allclose(out[0][0], out[1][0], atol=1e-6) and torch.allclose(out[0][1], out[1][1], atol=1e-5)
    # 3. within [min sigma, max sigma] of each output, whatever the state
    sig = g.gsde_log_sigma.detach().exp()
    raw = out[0][0].exp()
    assert bool((raw >= sig.min(1).values[None, :] * (1 - 1e-6)).all()) and bool((raw <= sig.max(1).values[None, :] * (1 + 1e-6)).all())
    zz = torch.randn(4000, 2, f.shape[1])                                  # the noise is N(0, 1) per output
    with torch.no_grad():
        g.heads(f[:1].expand(4000, -1).contiguous())
        e = g.gsde_noise(zz)
    assert float(e.mean().abs()) < 0.05 and float(e.std()) == pytest.approx(1.0, abs=0.05)
    # 4. the update's log-prob from the stored phi^ = the rollout's (and its std survives a moved normaliser)
    def lp(mean, ls, u):
        return (-0.5 * ((u - mean) / ls.exp()) ** 2 - ls - 0.5 * math.log(2 * math.pi))[:, [0, PS.N_STEP]].sum(1)
    with torch.no_grad():
        mr, lr, _ = g(sc, st, h)
        phi_roll = g.phi_out.clone()
        u = mr + lr.exp() * torch.randn_like(mr)
        lp_roll = lp(mr, lr, u)
        g.gsde_phi_fixed = phi_roll
        mu_, lu_, _ = g(sc, st, h)
        assert torch.equal(lp(mu_, lu_, u), lp_roll)
        g.norm.update(st * 3.0 + 1.0)                                      # the input normaliser moves (the rollout's drift)
        _, lm_, _ = g(sc, st, h)
        g.gsde_phi_fixed = None
        assert torch.equal(lm_[:, [0, PS.N_STEP]], lr[:, [0, PS.N_STEP]])
    g.zero_grad()
    g.gsde_phi_fixed = phi_roll
    _, l5, _ = g(sc, st, h)
    g.gsde_phi_fixed = None
    l5[:, 0].sum().backward()
    assert float(g.gsde_log_sigma.grad.abs().sum()) > 0                    # sigma learns through it
    assert p1_actor_kwargs({"actor": g.state_dict(), "args": {}})["gsde"] == "unit"
    assert p1_actor_kwargs({"actor": Actor2(BEAMS, memory=128, mem_front=True, gsde=True).state_dict(), "args": {}})["gsde"] is True


# --------------------------------------------------------------------------------------------------- 5. a scene's past
def test_scene_starts_with_the_store_it_had():
    torch.manual_seed(0)
    b = Actor2(BEAMS, memory=128, mem_front=True, epi_mem={"cap": 200})
    with torch.no_grad():
        b.epi_age_bias.weight.normal_(0, 0.5); b.epi_age_val.weight.normal_(0, 0.5)
    bank = EpiBank(2, 200, b.epi_dim, "cpu")
    h = torch.zeros(2, 128)
    for k in range(70):
        sc, st = inputs(2, seed=k)
        with torch.no_grad():
            b(sc, st, h, bank=bank)
        bank.push(b.epi_e_out); h = b.h_out
    ep0, t0 = bank.now()                                                   # the scene's moment
    h_then = h.clone()
    sc, st = inputs(2, seed=500)
    with torch.no_grad():
        m_then, _, _ = b(sc, st, h, bank=bank)
    r_then = b.epi_r_out.clone()
    rows = torch.tensor([1])
    e_s, t0s, found = bank.snapshot(rows, ep0[rows], t0[rows], 120)
    assert int(found[0]) == int(t0[1]) == 70 and int(t0s[0]) == 0
    for k in range(40):                                                    # the car drives on, its episode ends, another
        with torch.no_grad():
            b(*inputs(2, seed=1000 + k), h, bank=bank)
        bank.push(b.epi_e_out); h = b.h_out
    bank.reset_rows(torch.tensor([0, 1])); h = h.clone(); h[1] = 0.0
    bank.restore(rows, e_s, t0s, t0[rows])                                 # the scene starts: its past back
    with torch.no_grad():
        b(sc, st, h_then, bank=bank)
    assert torch.allclose(b.epi_r_out[1], r_then[1], atol=1e-5)            # the same read as the car had then
    assert int(bank.ep_t[1]) == 70
    e_c, t0c, f_c = bank.snapshot(rows, bank.ep_id[rows], bank.ep_t[rows], 30)   # a capped past: the last 30, ages kept
    assert int(t0c[0]) == 40 and int(f_c[0]) == 30


# --------------------------------------------------------------------------------------------------- 6. the write path
def test_prefix_states_and_write_gradient():
    from f1sim.learn.plan_rl import mem_prefix, mem_prefix_seq
    torch.manual_seed(0)
    gru = torch.nn.GRUCell(8, 4)
    pF, pHM = torch.randn(6, 3, 8).half(), torch.zeros(6, 3, 4)
    pD = torch.zeros(6, 3); pD[2, 1] = 1.0
    cars = torch.tensor([0, 1, 2])
    h_now = torch.randn(3, 4)
    a = mem_prefix(gru, pF, pHM, pD, cars, h_now)
    b, hs = mem_prefix_seq(gru, pF, pHM, pD, cars, h_now)
    assert torch.equal(a, b) and hs.shape == (6, 3, 4) and torch.equal(hs[-1], b)
    # a slot of the store replaced by a value made with the gradient: a later read's loss reaches what made it
    torch.manual_seed(0)
    act = Actor2(BEAMS, memory=128, mem_front=True, epi_mem={"cap": 64})
    with torch.no_grad():
        act.epi_age_val.weight.normal_(0, 0.5)
    N = 64
    e = torch.randn(1, N, act.epi_dim).half()
    ep = torch.zeros(1, N, dtype=torch.int32); t = torch.arange(N, dtype=torch.int32)[None]
    w = torch.randn(1, act.epi_dim, requires_grad=True)
    e_rd = e.index_put((torch.tensor([0]), torch.tensor([5])), w.half())
    q = torch.randn(1, 1, act.epi_dim)
    r, _ = act.epi_read(q, e_rd, ep, t, torch.zeros(1, 1, dtype=torch.int32), torch.tensor([[50]], dtype=torch.int32))
    r.sum().backward()
    assert w.grad is not None and float(w.grad.abs().sum()) > 0
    w.grad = None
    e_rd = e.index_put((torch.tensor([0]), torch.tensor([5])), w.half())
    r2, _ = act.epi_read(q, e_rd, ep, t, torch.zeros(1, 1, dtype=torch.int32), torch.tensor([[20]], dtype=torch.int32))
    r2.sum().backward()                                                     # slot 5 is 15 old: masked (exclude 30)
    assert w.grad is None or float(w.grad.abs().sum()) == 0.0


# -------------------------------------------------------------------------------------- 7. p1_m1 bit for bit (GPU, local)
GOLDEN = os.path.join(HERE, "data", "p1_m1_rollout_golden.json")
STD = ("--memory 128 --mem-front --mem-value 0.15 --mem-prev 80 --mem-chunk-rollout --tail-consistency 1.0 --hard-contact-ends "
       "--plan-hit-share 0.0 --tail-target next --tail-trunk --tail-trunk-ratio 0.5 --mem-chunk 128 --opp-restart-s 2.0 "
       "--scene-keep-unsolved --scene-from 100 --noise-corr 0.9 --noise-corr-steer --noise-corr-box 1.5,4.0 --noise-corr-car 2.0,4.0 "
       "--noise-corr-ramp 200,250 --speed-std-floor 0.4 --steer-std-floor 0.3 --shaping-fade 100,150 --plan-lat-margin 0.95 "
       "--lidar-mount-x 0.12555 --online-boxes 0.5 --online-late 4.0 --box-range 12.0 --horizon-auto 4 --horizon-auto-min 2 "
       "--horizon-auto-mult 2.0 --horizon-auto-down --accum-actor-auto --accum-ratchet --accum-auto-frac 0.5 --noise-probe-every 4 "
       "--opp-every 4 --compile-leaves --align-episodes").split()


def _golden_ready():
    if not torch.cuda.is_available():
        return "no CUDA"
    g = json.load(open(GOLDEN))
    if torch.cuda.get_device_name(0) != g["device"] or torch.__version__ != g["torch"]:
        return f"golden made on {g['device']} / torch {g['torch']}"
    bank = json.load(open(IFAC)).get("prop_bank", "")
    if not os.path.isdir(os.path.expanduser(bank)):
        return f"no box bank {bank}"
    return ""


@pytest.mark.skipif(bool(_golden_ready()), reason=_golden_ready() or "ready")
def test_p1_m1_rollout_unchanged(tmp_path):
    """16 cars, 3 rollouts of 16 decisions (--dump-rollout: no update), the IFAC 2026 world, the standard arguments: every
    array the dump saves -- actions, log-probabilities' inputs, advantages, values, rewards and their parts, contacts, poses --
    is the same bit for bit as the code before recipe p3_a made it"""
    root = os.path.normpath(os.path.join(HERE, ".."))
    env = dict(os.environ, PYTHONPATH=root, PYTHONHASHSEED="0")
    cmd = [sys.executable, "-W", "ignore", "-m", "f1sim.learn.plan_rl", "--name", "golden", "--runs", str(tmp_path),
           "--recipe", "p1_m1", "--world", IFAC, "--envs", "16", "--updates", "3", "--save-every", "1", "--seed", "1"] + STD + \
          ["--horizon", "8", "--minibatches", "2", "--dump-rollout", str(tmp_path / "dump")]
    subprocess.run(cmd, env=env, check=True, cwd=os.path.dirname(root), stdout=subprocess.DEVNULL, timeout=1800)
    import numpy as np
    g = json.load(open(GOLDEN))["updates"]
    for u, keys in g.items():
        z = np.load(tmp_path / "dump" / f"{u}.npz")
        assert sorted(z.files) == sorted(keys), u
        for k, h in keys.items():
            assert hashlib.sha256(np.ascontiguousarray(z[k]).tobytes()).hexdigest()[:16] == h, (u, k)


# ------------------------------------------------------------------------------------------ the rules exam's venue (world_of)
def test_rules_exam_on_the_run_s_own_venue(tmp_path):
    """exam_record rules_ifac2026 without F1SIM_EXAM_WORLD: a single-venue world with its exam bank here is examined as it is (an
    IFAC 2026 run as before, another venue on its own); several venues fall back to IFAC 2026's; a single venue whose exam bank
    is not here is an error (12-01 review: it fell back to IFAC silently)"""
    tools = os.path.join(HERE, "..", "..", "docs", "research", "plan-output-2026-11-01", "tools")
    sys.path.insert(0, os.path.abspath(tools))
    try:
        from world_of import rules_world, venues, ExamBankMissing
    finally:
        sys.path.pop(0)
    bank = tmp_path / "bank"; bank.mkdir()
    ifac_bank = tmp_path / "ifac_bank"; ifac_bank.mkdir()

    def mk(n, tracks, eb):
        (tmp_path / n).write_text(json.dumps({"tracks": tracks, "exam_bank": str(eb)}))
        return str(tmp_path / n)
    ifac = mk("plan_world_korea26scan_qual.json", "real:korea26_scan+duct+smooth", ifac_bank)
    iv = mk("iv.json", "real:iv2026+smooth", bank)
    p2 = mk("p2.json", "real:icra2022+duct+smooth,real:iv2026+smooth", bank)
    nob = mk("nob.json", "real:icra2022+duct+smooth", tmp_path / "missing")
    assert venues(p2) == ["real:icra2022+duct+smooth", "real:iv2026+smooth"]
    assert rules_world(ifac, [ifac]) == ifac and rules_world(iv, [ifac]) == iv
    assert rules_world(p2, [ifac]) == ifac and rules_world(p2, [str(tmp_path / "none.json")]) == ""
    with pytest.raises(ExamBankMissing, match="not on this machine"):
        rules_world(nob, [ifac])
    for n in ("plan_world_iv2026_qual.json", "plan_world_iv2026_qual_d1.json"):     # IV 2026's worlds (kept, unused): one venue
        w = json.load(open(os.path.join(CONFIGS, n)))
        assert w["tracks"] == "real:iv2026+smooth" and w["warps"] == 0 and w["exam_name"] == "exam3"
    for n in ("plan_world_icra2022_qual.json", "plan_world_icra2022_qual_d1.json"):  # the second venue (12-01 evening): one
        w = json.load(open(os.path.join(CONFIGS, n)))                             # venue, IFAC's judged box-bank family
        assert w["tracks"] == "real:icra2022+duct+smooth" and w["warps"] == 0 and w["exam_name"] == "exam3"
        assert w["prop_place"] == "pattern" and w["prop_bank"] and w["prop_shapes"] == "real_boxes"
        assert w["exam_bank"].endswith("prop_banks_exam3_icra2022") and len(venues(os.path.join(CONFIGS, n))) == 1
