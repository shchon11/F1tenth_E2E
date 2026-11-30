"""(11-30) a hard contact that ends the return (plan_rl --hard-contact-ends) keeps the potential of where the car is
(`plan_reward.hard_end_shaping`): along a path that ends in a crash the shaping sums to the progress really made / lap (no
payout of the distance left -- the old Phi_T = 0, plan_rl's hidden --hard-end-phi-zero, paid it), a path without a crash
gets the same reward as before, a finish-line crossing is as before (lap +1 and the potential's jump), and a crash just past
the line keeps the lap. Env-free (CPU), on the straight strip of test_lap_reward (driven towards +x, the line at x = 0)."""
import pytest
import torch

from f1sim.learn import plan_reward as R
from test_lap_reward import LAP, strip_reward


def run(monkeypatch, xs, crash_at=None, gamma=1.0, phi_zero=False):
    """one car along `xs` (one decision each, its plan's ten points where it then stands); a hard contact ending the return
    at decision `crash_at`: the trainer's correction applied there. -> (shaping, lap) per decision of the segment"""
    pr, state, _ = strip_reward(monkeypatch, 1)
    pr.gamma = gamma
    state[:, 0] = xs[0]
    pr.begin(torch.arange(1))
    sh, lp = [], []
    for k, x in enumerate(xs[1:], 1):
        state[:, 0] = x
        pts = torch.tensor([[[x, 0.0]] * 10])
        out = pr.decision(pts, restarted=torch.zeros(1, dtype=torch.bool))
        s = out["shaping"]
        if crash_at is not None and k == crash_at:
            s = s - R.hard_end_shaping(pr.phi, torch.ones(1, dtype=torch.bool), gamma, pr.shaping_w, phi_zero)
        sh.append(float(s)); lp.append(float(out["lap"]))
        if crash_at is not None and k == crash_at:
            break
    return sh, lp


def test_a_crash_keeps_only_the_progress_made(monkeypatch):
    xs = [-4.0 + 0.3 * k for k in range(8)]                  # 2.1 m towards the line, then a hard contact
    sh, lp = run(monkeypatch, xs, crash_at=7)
    assert sum(sh) == pytest.approx((xs[7] - xs[0]) / LAP, abs=1e-6) and sum(lp) == 0
    # the old Phi_T = 0: the whole distance left (4 m) was paid, whatever was driven
    sh0, _ = run(monkeypatch, xs, crash_at=7, phi_zero=True)
    assert sum(sh0) == pytest.approx((0.0 - xs[0]) / LAP, abs=1e-6)
    # discounted: the segment's shaping is gamma^T Phi(s_T) - Phi(s_0)
    g = 0.99
    shg, _ = run(monkeypatch, xs, crash_at=7, gamma=g)
    disc = sum(g ** t * s for t, s in enumerate(shg))
    assert disc == pytest.approx(g ** 7 * (-(0.0 - xs[7]) / LAP) + (0.0 - xs[0]) / LAP, abs=1e-6)


def test_a_crash_standing_still_earns_nothing(monkeypatch):
    sh, _ = run(monkeypatch, [-3.0] * 6, crash_at=5)          # a car against a wall: crash after crash, nothing driven
    assert sum(sh) == pytest.approx(0.0, abs=1e-6)
    sh0, _ = run(monkeypatch, [-3.0] * 6, crash_at=5, phi_zero=True)
    assert sum(sh0) == pytest.approx(3.0 / LAP, abs=1e-6)    # before: 3 m of the 40 m lap for every crash


def test_no_crash_is_as_before_and_the_line_too(monkeypatch):
    xs = [-2.0 + 0.4 * k for k in range(11)]                 # over the finish line at x = 0
    sh, lp = run(monkeypatch, xs)
    sh0, lp0 = run(monkeypatch, xs, phi_zero=True)            # no hard contact: the switch changes nothing
    assert sh == sh0 and lp == lp0
    assert sum(lp) == 1.0 and sum(sh) + sum(lp) == pytest.approx((xs[-1] - xs[0]) / LAP, abs=1e-6)
    assert float(R.hard_end_shaping(torch.tensor([-0.3]), torch.zeros(1, dtype=torch.bool), 0.995, 1.0, True)) == 0.0


def test_a_crash_past_the_line_keeps_the_lap(monkeypatch):
    xs = [-1.0 + 0.4 * k for k in range(6)]                  # over the line, then a hard contact 1 m past it
    sh, lp = run(monkeypatch, xs, crash_at=5)
    assert sum(lp) == 1.0 and sum(sh) + sum(lp) == pytest.approx((xs[5] - xs[0]) / LAP, abs=1e-6)
    sh0, lp0 = run(monkeypatch, xs, crash_at=5, phi_zero=True)   # before: the next lap's distance paid on top
    assert sum(sh0) + sum(lp0) == pytest.approx((xs[5] - xs[0]) / LAP + (LAP - xs[5]) / LAP, abs=1e-6)


def test_the_trainer_uses_it_with_the_hidden_switch_off_by_default():
    from f1sim.learn import plan_rl as P
    src = open(P.__file__).read()
    assert "hard_end_shaping(pr.phi, _end, args.gamma, pr.shaping_w, args.hard_end_phi_zero)" in src
    assert "args.gamma * pr.phi * _end" not in src
    act = [a for a in P.main.__code__.co_consts if isinstance(a, str) and a == "--hard-end-phi-zero"]
    assert act, "the hidden switch is a plan_rl argument"
    assert '"--hard-end-phi-zero", action="store_true", help=argparse.SUPPRESS' in src
