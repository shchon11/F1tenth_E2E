"""(recipe contact_lagrange; 11-30 p1_k1) `box_history.ContactLagrange`: hard wall / box contacts priced lam x base instead of
ending the return; per update lam <- clip(lam + lr (rate / target - 1), 0, max), walls per reference lap, boxes per pass; the
targets measured over the first K updates with the multipliers held (calibrate_updates); and the recipe p1_k1 = p1_a10 + this.
CPU, env-free."""
import argparse
import math

import pytest
import torch

from f1sim.learn.box_history import ContactLagrange

BASE, REF = 0.164, 41.8


def clg(**kw):
    cfg = {"wall": {"target_per_ref_lap": 0.01, "init": 16.0, "lr": 0.4, "max": 32.0},
           "box": {"target_per_pass": 0.02, "init": 16.0, "lr": 0.4, "max": 32.0}}
    cfg.update(kw)
    return ContactLagrange(cfg, BASE, REF, "cpu")


def one_update(c, wall, box, laps, passes):
    c.drive(torch.tensor([laps * REF]), torch.tensor([True]))
    c.count(torch.tensor([float(wall)]), torch.tensor([float(box)]), torch.tensor([True]))
    return c.update(passes)


def test_price_is_the_multiplier_times_the_base():
    c = clg()
    assert float(c.price(torch.tensor([1.0]), torch.tensor([0.0]))) == pytest.approx(16 * BASE)
    assert float(c.price(torch.tensor([1.0]), torch.tensor([2.0]))) == pytest.approx(3 * 16 * BASE)


def test_update_rule_and_its_limits():
    c = clg()
    out = one_update(c, wall=0, box=0, laps=100, passes=50)            # no contacts: the largest fall, -lr a update
    assert out["lam_wall"] == 16.0 and out["lam_wall_next"] == pytest.approx(16.0 - 0.4)
    assert out["lam_box_next"] == pytest.approx(16.0 - 0.4)
    out = one_update(c, wall=3, box=3, laps=100, passes=50)            # 3x / 3x the targets: + lr x 2
    assert out["wall_per_ref_lap"] == pytest.approx(0.03) and out["box_per_pass"] == pytest.approx(0.06)
    assert out["lam_wall_next"] == pytest.approx(15.6 + 0.8) and out["lam_box_next"] == pytest.approx(15.6 + 0.8)
    for _ in range(200):
        one_update(c, wall=0, box=0, laps=100, passes=50)
    assert c.lam == [0.0, 0.0]                                        # floored at 0
    for _ in range(200):
        one_update(c, wall=100, box=100, laps=1, passes=1)
    assert c.lam == [32.0, 32.0]                                      # capped
    lam = list(c.lam)
    one_update(c, wall=0, box=0, laps=0, passes=0)                    # nothing driven: held
    assert c.lam == lam


def test_calibration_measures_the_targets_and_holds_the_multipliers():
    c = clg(calibrate_updates=2, wall={"target_per_ref_lap": None, "init": 16.0, "lr": 0.4, "max": 32.0},
            box={"target_per_pass": None, "init": 16.0, "lr": 0.4, "max": 32.0})
    a = one_update(c, wall=1, box=2, laps=50, passes=40)
    b = one_update(c, wall=3, box=0, laps=50, passes=60)
    assert a["calibrating"] and b["calibrating"] and c.lam == [16.0, 16.0]
    assert c.t_w == pytest.approx(4 / 100) and c.t_b == pytest.approx(2 / 100)
    out = one_update(c, wall=4, box=2, laps=100, passes=100)          # at the measured level: held
    assert not out["calibrating"] and c.lam == pytest.approx([16.0, 16.0])
    z = clg(calibrate_updates=1)
    one_update(z, wall=0, box=0, laps=10, passes=10)                  # nothing measured: the floor, not 0
    assert z.t_w == pytest.approx(1e-4) and z.t_b == pytest.approx(1e-4)
    with pytest.raises(ValueError):
        clg(wall={"target_per_ref_lap": None, "init": 1.0})


def test_recipe_p1_k1_is_p1_a10_with_the_multiplier_only():
    from f1sim.learn.plan_rl import apply_recipe
    ap = argparse.ArgumentParser()
    for k, d in (("recipe", ""), ("mem_keep_s", 0.0), ("removal_p", -1.0), ("scene_replay", 0.0), ("scene_episode_s", 5.0),
                 ("init", "")):
        ap.add_argument("--" + k.replace("_", "-"), type=type(d), default=d)
    ap.add_argument("--mem-keep-log", action="store_true")
    a, b = ap.parse_args(["--recipe", "p1_a10"]), ap.parse_args(["--recipe", "p1_k1"])
    assert apply_recipe(a, ap) == "" and apply_recipe(b, ap) == ""
    assert a.contact_lg is None and b.contact_lg["calibrate_updates"] == 10
    skip = ("recipe", "recipe_dict", "contact_lg")
    assert {k: v for k, v in vars(a).items() if k not in skip} == {k: v for k, v in vars(b).items() if k not in skip}
    c = ContactLagrange(b.contact_lg, BASE, REF, "cpu")
    assert c.lam == [16.0, 16.0] and c.lr == [0.4, 0.4] and c.mx == [32.0, 32.0]
    assert 16 * BASE == pytest.approx(2.62, abs=0.01)                 # ~ the ended return's worth (V ~ 2.7 reference laps)
