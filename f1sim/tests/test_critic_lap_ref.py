"""(12-01, p2m2 stood still on 10 maps) the critic's distance left when the world mixes venues of different lengths and the
lap reward is paid per reference length (recipe reward.lap "distance"): `plan_policy.critic_lap_ref` turns it on only for
several venues (a venue's +hose / +warp re-layings are the same venue), and `PlanObs.priv` then gives the distance left in
reference laps (d / ref) and this map's lap in reference laps (L / ref). One venue -- the p1 world (IFAC 2026 scan + 16 hose
layings) -- keeps the critic's inputs bit for bit as before. Env-free (CPU)."""
import json
import math
import os
from types import SimpleNamespace

import torch

from f1sim.gym_env import PRIV_V2_KEYS
from f1sim.learn import plan_policy as PP

CONFIGS = os.path.join(os.path.dirname(__file__), "..", "f1sim", "learn", "configs")
REF = 41.817818


def world_names(fn):
    """the track names `state_rl.build_env` makes from a world file (bases, each with its --warps variants)"""
    w = json.load(open(os.path.join(CONFIGS, fn)))
    bases = [t.strip() for t in w["tracks"].split(",") if t.strip()]
    vk = "+hose" if str(w.get("variant", "") or "warp") == "hose" else "+warp"
    return [x for b in bases for x in [b] + ([f"{b}{vk}{k}" for k in range(int(w["warps"]))] if w["warps"] else [])]


def recipe_reward(name):
    """a recipe's "reward" section, following "extends" as `plan_rl.apply_recipe` does"""
    rs = json.load(open(os.path.join(CONFIGS, "recipes.json")))
    while name:
        r = rs[name]
        if "reward" in r:
            return r["reward"]
        name = r.get("extends")
    return None


def test_gate_one_venue_and_its_layings_is_off():
    lr = {"lap": "distance", "ref_m": REF}
    p1 = world_names("plan_world_korea26scan_qual_d1.json")          # p1m2 / p1m1's world
    assert len(p1) == 17 and len({PP._RELAID.sub("", n) for n in p1}) == 1
    assert PP.critic_lap_ref(p1, lr) is None
    assert PP.critic_lap_ref(["real:korea26_scan+duct+smooth"], lr) is None
    assert PP.critic_lap_ref(["a", "a+warp0", "a+warp1"], lr) is None


def test_gate_several_venues_with_the_distance_reward_is_on():
    lr = recipe_reward("p1_m2")
    assert lr["lap"] == "distance"
    p2 = world_names("plan_world_p2_all.json")                       # p2m2's world: 10 venues
    assert len(p2) == 10
    assert PP.critic_lap_ref(p2, lr) == float(lr["ref_m"])
    assert PP.critic_lap_ref(world_names("plan_world_p1b_base8.json"), lr) == float(lr["ref_m"])
    assert PP.critic_lap_ref(p2, None) is None                       # +1 a lap (no per-length reward): laps of the own map
    # a size variant is another lap length, not a re-laying
    assert PP.critic_lap_ref(["a", "a+warp0+scale080"], {"ref_m": 10.0}) == 10.0


class FakeGoal:
    """distance left = a fixed value per row (NaN = in a wall), laps per track"""

    def __init__(self, d, laps):
        self.d, self.lap = d, laps

    def remaining(self, xy, tid):
        return self.d.clone()


def fake_obs(d, tid, laps, ep_step, max_steps=4800):
    n = d.numel()
    torch.manual_seed(0)
    pv = torch.randn(n, len(PRIV_V2_KEYS) + 5)
    env = SimpleNamespace(privileged_v2=lambda: pv, sim=SimpleNamespace(state=torch.randn(n, 8), tid=tid),
                          ep_step=ep_step, ecfg=SimpleNamespace(max_steps=max_steps))
    o = PP.PlanObs.__new__(PP.PlanObs)
    o.env, o.goal, o.lid, o.line_d0, o.lap_ref = env, FakeGoal(d, laps), torch.arange(n), None, None
    return o, pv


def priv_before(o):
    """`PlanObs.priv` as it was before 12-01 (copied): the distance left as a share of the car's own lap"""
    env = o.env
    pv = env.privileged_v2()[o.lid].float()
    keep = torch.ones(pv.shape[1], dtype=torch.bool); keep[PP._PRIV_DROP] = False
    pv = pv[:, keep]
    tid = env.sim.tid[o.lid]
    d = o.goal.remaining(env.sim.state[o.lid, :2], tid)
    L = o.goal.lap[tid]
    extra = [torch.where(torch.isfinite(d), d / L, torch.ones_like(d))[:, None]]
    t_left = 1.0 - env.ep_step[o.lid].float() / float(env.ecfg.max_steps)
    extra.append(t_left[:, None])
    return torch.cat([pv] + extra, 1)


def test_one_venue_inputs_unchanged_bit_for_bit():
    laps = torch.tensor([41.8, 42.0, 41.5])                          # the p1 world's laps: one venue's layings
    d = torch.tensor([0.3, 20.0, float("nan"), 41.0, 5.5])
    tid = torch.tensor([0, 1, 2, 0, 2])
    o, _ = fake_obs(d, tid, laps, torch.tensor([0, 100, 4799, 2400, 7]))
    assert o.lap_ref is None
    assert torch.equal(o.priv(), priv_before(o))


def test_several_venues_distance_in_reference_laps_and_the_laps_worth():
    laps = torch.tensor([98.0, 30.1])                                # ICRA 2025 and German Open 2022: 2.34 and 0.72 reference laps
    d = torch.tensor([49.0, 49.0, 15.05, float("nan")])
    tid = torch.tensor([0, 0, 1, 1])
    o, _ = fake_obs(d, tid, laps, torch.tensor([0, 2400, 1200, 0]))
    old = priv_before(o)
    o.lap_ref = REF
    new = o.priv()
    assert new.shape[1] == old.shape[1] + 1
    assert torch.equal(new[:, :old.shape[1] - 2], old[:, :-2])          # the env's columns unchanged
    dist, worth, t_left = new[:, -3], new[:, -2], new[:, -1]
    assert torch.allclose(dist, torch.tensor([49.0, 49.0, 15.05, 30.1]) / REF)   # in a wall: a whole lap left, as before
    assert torch.allclose(worth, torch.tensor([98.0, 98.0, 30.1, 30.1]) / REF)
    assert torch.equal(t_left, old[:, -1])
    # half a lap left reads the same share on both maps before, and what it is worth after (2.34 / 0.72 x 0.5)
    assert float(old[0, -2]) == float(old[2, -2]) == 0.5
    assert math.isclose(float(dist[0]) / float(dist[2]), 98.0 / 30.1, rel_tol=1e-5)
