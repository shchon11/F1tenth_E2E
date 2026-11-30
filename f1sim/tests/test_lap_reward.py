"""(11-30, recipe reward.lap_value "laptime" / reward.line "car"; `learn.plan_reward.PlanReward.set_lap_reward`) the lap's worth
by its time, clean laps only, counted from each car's own line: a clean lap at the reference time is worth 1, faster laps
(t_ref / T)^p up to the cap, a lap that touched a box 0, the first (partial) lap of a fixed line its share x 1, a backward
crossing takes the last lap back and crossing again pays the whole lap once; the overshoot past the line is taken off the
lap's time; with the car's own line the map's finish line pays nothing; the default (+1 a crossing) is unchanged; the recipe
p1_r1 is p1_a10 with this reward and nothing else. Env-free (CPU), on the straight strip of test_plan_wrong_way."""
import json
import os
from types import SimpleNamespace

import pytest
import torch

from f1sim.track import TrackTensors
from f1sim.learn import plan_reward as R

LAP = 40.0
RES = 0.05
X0, X1, Y0, Y1 = -5.0, 5.0, -1.0, 1.0           # a straight strip, driven towards +x; the finish line at x = 0
RECIPES = os.path.join(os.path.dirname(__file__), "..", "f1sim", "learn", "configs", "recipes.json")


def strip_goal():
    W, H = int(round((X1 - X0) / RES)) + 1, int(round((Y1 - Y0) / RES)) + 1
    jj, ii = torch.meshgrid(torch.arange(W), torch.arange(H), indexing="xy")
    x = X0 + jj * RES
    D = torch.remainder(LAP - x, LAP)
    tr = SimpleNamespace(edt=torch.zeros(H * W), t_res=torch.tensor([RES]), t_origin=torch.tensor([[X0, Y0]]),
                         t_H=torch.tensor([H]), t_W=torch.tensor([W]), t_off=torch.tensor([0]))
    tr.sample_edt = lambda xy, tid, field=None, with_inside=False: TrackTensors.sample_edt(tr, xy, tid, field, with_inside)
    g = R.GoalField.__new__(R.GoalField)
    g.track, g.field, g.lap = tr, D.reshape(-1).float(), torch.tensor([LAP])
    return g


def strip_reward(monkeypatch, n, mode=None, own=False):
    g = strip_goal()
    monkeypatch.setattr(R, "GoalField", lambda track, device: g)
    state = torch.zeros(n, 8)
    sim = SimpleNamespace(state=state, tid=torch.zeros(n, dtype=torch.long), track=None, control_dt=0.025,
                          corners=torch.tensor([[0.29, 0.155], [0.29, -0.155], [-0.29, -0.155], [-0.29, 0.155]]))
    env = SimpleNamespace(sim=sim, learner_ids=torch.arange(n), last_result=None, procedural=None)
    pr = R.PlanReward(env, 0.995, "cpu")
    if mode is not None:
        pr.set_lap_reward(mode, own_line=own, t_ref_s=7.5, ref_m=LAP, p=4.0, cap=2.0)
    return pr, state, env


def drive(pr, state, xs, steps=4, box=None, env=None):
    """one decision: `steps` control steps (a box contact onset on the rows of `box` in the first), then the car at `xs`"""
    for k in range(steps):
        if env is not None:
            on = torch.zeros(state.shape[0], 3)
            if box is not None and k == 0:
                on[box, 1] = 1.0
            env.last_result = SimpleNamespace(contact_onsets=on, contact_impacts=torch.zeros(state.shape[0], 3))
        pr.control_step()
    state[:, 0] = torch.tensor(xs)
    return pr.decision(torch.zeros(state.shape[0], 10, 2), restarted=torch.zeros(state.shape[0], dtype=torch.bool))


# ------------------------------------------------------------------------------------------------- the worth, unit by unit
def unit(monkeypatch, n=1):
    pr, _, _ = strip_reward(monkeypatch, n, "laptime")
    pr.lap_first[:] = False
    return pr


def val(pr, lap, d=LAP, adv=0.0):
    t = lambda v: torch.full((pr.lap_t.numel(),), float(v))
    return pr._lap_value(t(lap), t(d), t(adv), t(LAP), torch.zeros(pr.lap_t.numel(), dtype=torch.long))


def test_clean_lap_worth_by_time_with_a_cap(monkeypatch):
    pr = unit(monkeypatch)
    pr.lap_t[:] = 7.5
    assert float(val(pr, 1)) == pytest.approx(1.0)
    pr.lap_t[:] = 9.0
    assert float(val(pr, 1)) == pytest.approx((7.5 / 9.0) ** 4)
    pr.lap_t[:] = 5.0                                   # (7.5 / 5)^4 = 5.06 -> the cap
    assert float(val(pr, 1)) == pytest.approx(2.0)
    assert float(val(pr, 0)) == 0.0                     # no crossing, nothing


def test_box_lap_is_void_and_the_next_starts_clean(monkeypatch):
    pr = unit(monkeypatch)
    pr.lap_t[:] = 7.5; pr.lap_dirty[:] = True
    assert float(val(pr, 1)) == 0.0
    assert not bool(pr.lap_dirty) and float(pr.lap_t) == pytest.approx(0.0)
    pr.lap_t[:] = 7.5
    assert float(val(pr, 1)) == pytest.approx(1.0)


def test_first_partial_lap_of_a_fixed_line(monkeypatch):
    pr, _, _ = strip_reward(monkeypatch, 1, "laptime")
    pr.lap_first[:] = True; pr.first_frac[:] = 0.3; pr.lap_t[:] = 2.0
    assert float(val(pr, 1)) == pytest.approx(0.3)      # its share of a lap, whatever its time
    pr.lap_first[:] = True; pr.lap_dirty[:] = True
    assert float(val(pr, 1)) == 0.0                     # ... and 0 with a box contact


def test_overshoot_is_taken_off_the_lap_time(monkeypatch):
    pr = unit(monkeypatch)
    # the decision drove 1 m in 0.1 s and ended 0.5 m past the line: 0.05 s of it belong to the next lap
    pr.lap_t[:] = 7.55; pr.dec_t[:] = 0.1
    assert float(val(pr, 1, d=LAP - 0.5, adv=1.0)) == pytest.approx(1.0, abs=1e-5)
    assert float(pr.lap_t) == pytest.approx(0.05)


def test_backward_crossing_takes_the_lap_back_and_the_lap_is_paid_once(monkeypatch):
    pr = unit(monkeypatch)
    pr.lap_t[:] = 7.5
    v1 = float(val(pr, 1))                              # 1.0
    pr.lap_t[:] = 0.5
    v2 = float(val(pr, -1))                             # back over the line: minus that lap
    pr.lap_t[:] += 0.5
    v3 = float(val(pr, 1))                              # over again: the whole lap, 7.5 + 0.5 + 0.5 s
    assert v2 == pytest.approx(-v1)
    assert v1 + v2 + v3 == pytest.approx((7.5 / 8.5) ** 4)


def test_backward_with_nothing_to_take_back_is_owed(monkeypatch):
    pr = unit(monkeypatch)
    pr.lap_t[:] = 1.0
    assert float(val(pr, -1)) == 0.0 and float(pr.debt) == 1.0
    assert float(val(pr, 1)) == 0.0 and float(pr.debt) == 0.0     # crossing back pays nothing and the lap goes on
    assert float(pr.lap_t) == pytest.approx(1.0)


def test_a_box_contact_onset_voids_the_lap_through_control_step(monkeypatch):
    pr, st, env = strip_reward(monkeypatch, 2, "laptime")
    st[:, 0] = torch.tensor([-1.0, -1.0])
    pr.begin(torch.arange(2))
    out = drive(pr, st, [-0.5, -0.5], box=torch.tensor([1]), env=env)
    assert out["lap_value"].tolist() == [0.0, 0.0]
    assert pr.lap_dirty.tolist() == [False, True]
    assert pr.lap_t.tolist() == pytest.approx([0.1, 0.1])


# ------------------------------------------------------------------------------------------------- the line, the default
def test_default_count_is_unchanged(monkeypatch):
    pr, st, _ = strip_reward(monkeypatch, 2)
    st[:, 0] = torch.tensor([-0.3, 1.0])
    pr.begin(torch.arange(2))
    out = drive(pr, st, [0.3, 1.2])
    assert out["lap"].tolist() == [1.0, 0.0]
    assert torch.equal(out["lap_value"], out["lap"])
    assert torch.allclose(out["reward"], out["lap"] + out["shaping"] + out["contact"] + out["plan_hit"] + out["wrong_way"])


def test_fixed_line_laptime_pays_the_first_partial_lap(monkeypatch):
    pr, st, env = strip_reward(monkeypatch, 1, "laptime")
    st[:, 0] = -1.0                                     # 1 m before the finish line: a 1/40 lap
    pr.begin(torch.arange(1))
    out = drive(pr, st, [0.2], env=env)
    assert float(out["lap"]) == 1.0 and float(out["lap_value"]) == pytest.approx(1.0 / LAP)


def test_own_line_ignores_the_finish_line_and_counts_from_the_start(monkeypatch):
    pr, st, env = strip_reward(monkeypatch, 1, "laptime", own=True)
    st[:, 0] = -2.0
    pr.begin(torch.arange(1))
    assert float(pr.d_prev) == pytest.approx(LAP)       # at its own line, a lap ahead
    out = drive(pr, st, [0.5], env=env)                 # over the map's line: nothing
    assert float(out["lap"]) == 0.0 and float(out["lap_value"]) == 0.0
    assert float(out["progress"]) == pytest.approx(2.5, abs=0.06)
    # back over its own line (behind the start): owed, then forwards over it again: nothing, and the lap goes on
    st[:, 0] = -2.0
    drive(pr, st, [-2.0], env=env)
    out = drive(pr, st, [-2.5], env=env)
    assert float(out["lap"]) == -1.0 and float(out["lap_value"]) == 0.0
    out = drive(pr, st, [-1.5], env=env)
    assert float(out["lap"]) == 1.0 and float(out["lap_value"]) == 0.0 and float(pr.debt) == 0.0


def test_own_line_distance_mapping(monkeypatch):
    pr, _, _ = strip_reward(monkeypatch, 3, "laptime", own=True)
    pr.line_d0[:] = torch.tensor([10.0, 10.0, 10.0])
    L = torch.full((3,), LAP)
    d = torch.tensor([9.0, 10.0, float("nan")])
    r = pr._line(d, L)
    assert r[0] == pytest.approx(39.0) and r[1] == pytest.approx(LAP) and torch.isnan(r[2])


def test_the_log_counts_clean_laps_and_their_median(monkeypatch):
    pr = unit(monkeypatch, 3)
    pr.lap_t[:] = torch.tensor([7.5, 8.0, 7.0]); pr.lap_dirty[:] = torch.tensor([False, True, False])
    v = val(pr, 1)
    st = pr.lap_stats_reset()
    assert st["laps_completed"] == 3 and st["lap_clean_share"] == pytest.approx(2 / 3)
    assert st["lap_value_mean"] == pytest.approx(float(v.sum()) / 3)
    assert st["lap_clean_time_med"] == pytest.approx(7.025, abs=0.03)     # the lower of 7.0 / 7.5 (histogram bins)
    assert pr.lap_stats_reset()["laps_completed"] == 0


def test_set_lap_reward_checks_its_values(monkeypatch):
    pr, _, _ = strip_reward(monkeypatch, 1)
    with pytest.raises(ValueError):
        pr.set_lap_reward("time")
    with pytest.raises(ValueError):
        pr.set_lap_reward("laptime", p=0.0)
    pr.set_lap_reward("laptime", t_ref_s=7.5, ref_m=LAP / 2)
    assert float(pr.lap_tref[0]) == pytest.approx(15.0)  # a track twice the reference length: twice the reference lap


# ----------------------------------------------------------------------------------------------------------- the recipe
def test_recipe_p1_r1_is_p1_a10_with_the_lap_reward_only():
    from f1sim.learn.plan_rl import apply_recipe
    allr = json.load(open(RECIPES))
    assert allr["p1_r1"]["extends"] == "p1_a10" and set(allr["p1_r1"]) == {"_doc", "extends", "reward"}

    import argparse
    ap = argparse.ArgumentParser()
    for k, d in (("recipe", ""), ("mem_keep_s", 0.0), ("removal_p", -1.0), ("scene_replay", 0.0), ("scene_episode_s", 5.0),
                 ("init", "")):
        ap.add_argument("--" + k.replace("_", "-"), type=type(d), default=d)
    ap.add_argument("--mem-keep-log", action="store_true")

    def resolved(name):
        a = ap.parse_args(["--recipe", name])
        assert apply_recipe(a, ap) == ""
        return a
    a, b = resolved("p1_a10"), resolved("p1_r1")
    ra, rb = dict(a.recipe_dict), dict(b.recipe_dict)
    for r_ in (ra, rb):
        r_.pop("_doc", None)
    assert {k: v for k, v in ra.items() if k != "reward"} == {k: v for k, v in rb.items() if k != "reward"}
    assert {k: v for k, v in vars(a).items() if k not in ("recipe", "recipe_dict", "lap_reward")} == \
        {k: v for k, v in vars(b).items() if k not in ("recipe", "recipe_dict", "lap_reward")}
    assert {k: v for k, v in ra["reward"].items() if k != "_doc"} == {"lap": "distance", "ref_m": 41.817818}
    assert b.lap_reward["lap_value"] == "laptime" and b.lap_reward["line"] == "car"
    assert (b.lap_reward["t_ref_s"], b.lap_reward["p"], b.lap_reward["cap"]) == (7.5, 4.0, 2.0)
