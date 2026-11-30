"""(12-01) plan_rl --plan-hit-lap (`learn.plan_reward.LapKnown`): the plan-hit price only for the boxes a car knows by a lap of
its own driving. On a ring course (lane 3.6-4.4 m from the centre, driven counter-clockwise, the finish line on +x): (a) in
the first lap a plan through a box hidden behind the island pays nothing, (b) after a lap the same plan pays, (c) driving
back and forth over a stretch counts it once, (d) a restart begins the count at 0, (e) a removed box is never priced and a
box placed later counts from its placement, (f) a plan that only grazes a wall pays nothing, (g) without the option the
price is the old one, and the recipe p1_m2 is p1_m1 with exactly the option and the 0.025 share. The view test of the log
(`boxes_in_view`) and the first-hit slots (`first_hit_slots`) on the same ring. Env-free (CPU): the real `PlanReward`
(`plan_cost`, `decision`'s progress) and `TrackTensors.sample_edt` on ring grids, boxes as axis-aligned rectangles."""
import json
import math
import os
from types import SimpleNamespace

import pytest
import torch

from f1sim.track import TrackTensors
from f1sim.learn import plan_reward as R
from f1sim.learn.plan_rl import boxes_in_view, first_hit_slots

RC, RI, RO = 4.0, 3.6, 4.4                      # the lane's centre radius, the island's edge, the outer wall
LAP = 2.0 * math.pi * RC                        # [m] the distance field's lap (progress = angle x RC)
RES, EXT = 0.05, 5.0
TH0 = 0.25                                      # [rad] where the car starts (just past the finish line at angle 0)
THB = TH0 + 1.05                                # [rad] the box: 60 deg round the bend -- behind the island from TH0
WORLD = os.path.join(os.path.dirname(__file__), "..", "f1sim", "learn", "configs", "plan_world_korea26scan_qual.json")
CORNERS = torch.tensor([[0.29, 0.155], [0.29, -0.155], [-0.29, 0.155], [-0.29, -0.155]])


def ring_track():
    """the walls (`edt`: metres to the nearest wall, <= 0 in the island / outside) and the goal field (distance left to the
    finish line along the ring, NaN in the walls), on one grid read by the real `TrackTensors.sample_edt`"""
    n = int(round(2 * EXT / RES)) + 1
    jj, ii = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="xy")
    x, y = -EXT + jj * RES, -EXT + ii * RES
    r = torch.hypot(x, y)
    edt = torch.minimum(r - RI, RO - r)
    D = torch.remainder(-torch.atan2(y, x), 2 * math.pi) * RC
    D = torch.where(edt > 0, D, torch.full_like(D, float("nan")))
    tr = SimpleNamespace(edt=edt.reshape(-1).float(), t_res=torch.tensor([RES]), t_origin=torch.tensor([[-EXT, -EXT]]),
                         t_H=torch.tensor([n]), t_W=torch.tensor([n]), t_off=torch.tensor([0]))
    tr.sample_edt = lambda xy, tid, field=None, with_inside=False: TrackTensors.sample_edt(tr, xy, tid, field, with_inside)
    g = R.GoalField.__new__(R.GoalField)
    g.track, g.field, g.lap = tr, D.reshape(-1).float(), torch.tensor([LAP])
    return tr, g


class RingBoxes:
    """`ProceduralObstacles`' surface the price and the log read: slots with ids (`p_sid`, -1 = none) and poses, `clearance`
    (with `slot_mask`) and `slot_clearance` -- here axis-aligned 0.22 x 0.18 m boxes, negative inside"""

    def __init__(self, n, C=2, hx=0.11, hy=0.09):
        self.C, self.hx, self.hy = C, hx, hy
        self.p_sid = torch.full((n, C), -1, dtype=torch.long)
        self.p_poses = torch.zeros(n, C, 4)

    def place(self, slot, theta, sid=0, r=RC):
        self.p_sid[:, slot] = sid
        self.p_poses[:, slot, 0], self.p_poses[:, slot, 1] = r * math.cos(theta), r * math.sin(theta)

    def remove(self, slot):
        self.p_sid[:, slot] = -1

    def slot_clearance(self, xy, eid=None):
        P = self.p_poses[eid]
        d = torch.maximum((xy[:, None, 0] - P[..., 0]).abs() - self.hx, (xy[:, None, 1] - P[..., 1]).abs() - self.hy)
        return torch.where(self.p_sid[eid] >= 0, d, torch.full_like(d, float("inf")))

    def clearance(self, xy, eid=None, k=8, slot_mask=None):
        d = self.slot_clearance(xy, eid)
        if slot_mask is not None:
            d = torch.where(slot_mask, d, torch.full_like(d, float("inf")))
        return d.min(1).values


def ring(monkeypatch, n=1):
    """a PlanReward on the ring, its boxes and the car's state, the car at TH0"""
    tr, g = ring_track()
    monkeypatch.setattr(R, "GoalField", lambda track, device: g)
    state = torch.zeros(n, 8)
    sim = SimpleNamespace(state=state, tid=torch.zeros(n, dtype=torch.long), eid=torch.arange(n), track=tr,
                          control_dt=0.025, corners=CORNERS)
    boxes = RingBoxes(n)
    env = SimpleNamespace(sim=sim, learner_ids=torch.arange(n), last_result=None, procedural=boxes)
    put(state, TH0)
    pr = R.PlanReward(env, 0.995, "cpu")
    return pr, state, env, boxes


def put(state, theta):
    state[:, 0], state[:, 1], state[:, 2] = RC * math.cos(theta), RC * math.sin(theta), theta + math.pi / 2


def drive_to(pr, lk, state, theta, restarted=False):
    """one decision ending with the car at `theta` [rad] (any sign / turns: put on the ring), then the count on"""
    put(state, theta)
    rs = torch.full((state.shape[0],), bool(restarted))
    out = pr.decision(state[:, None, :2].expand(-1, 10, -1).clone(), restarted=rs)
    lk.driven(out["progress"], rs)
    return out


def drive(pr, lk, state, th_from, th_to, step=0.2):
    """decisions every `step` rad (0.8 m, well under half a lap) from th_from to th_to, either way"""
    k = max(1, int(math.ceil(abs(th_to - th_from) / step)))
    for i in range(1, k + 1):
        drive_to(pr, lk, state, th_from + (th_to - th_from) * i / k)


def arc_plan(theta0, v=5.0, r=RC, n=41):
    """a plan along the ring at radius r from angle theta0, v m/s for 1 s: dense poses every 0.025 s (index 0 = the car)"""
    s = torch.arange(n, dtype=torch.float32) * 0.025 * v
    th = theta0 + s / r
    return (r * torch.cos(th))[None], (r * torch.sin(th))[None], (th + math.pi / 2)[None], torch.full((1, n), v)


def known_price(pr, lk, boxes, plan):
    pr.plan_known = lk.known_now(boxes.p_sid, pr.goal.lap[torch.zeros(boxes.p_sid.shape[0], dtype=torch.long)])
    pr.plan_known_walls = False
    return pr.plan_cost(*plan)


def setup_lap(monkeypatch):
    pr, state, env, boxes = ring(monkeypatch)
    boxes.place(0, THB)
    lk = R.LapKnown(1, boxes.C, "cpu")
    lk.known_now(boxes.p_sid, torch.tensor([LAP]))                   # the first decision's look: the box there from the start
    return pr, state, env, boxes, lk


# --------------------------------------------------------------------------------------------- (a) / (b): the first lap, then
def test_first_lap_free_then_the_same_hidden_box_pays(monkeypatch):
    pr, state, env, boxes, lk = setup_lap(monkeypatch)
    plan = arc_plan(TH0)
    # the plan runs through the box, which is hidden behind the island from where it is drawn
    assert not bool(boxes_in_view(env, torch.arange(1), boxes.p_poses[:, :, :2], boxes.p_sid >= 0, 0.12555, 10.0)[0, 0])
    first = known_price(pr, lk, boxes, plan)
    assert not bool(first["hit"][0]) and float(first["price"][0]) == 0.0          # (a) the first lap: nothing known
    drive(pr, lk, state, TH0, TH0 + 0.9 * 2 * math.pi)                             # 0.9 of a lap: still not
    assert float(known_price(pr, lk, boxes, plan)["price"][0]) == 0.0
    drive(pr, lk, state, TH0 + 0.9 * 2 * math.pi, TH0 + 1.02 * 2 * math.pi)        # a whole lap since the start
    assert float(lk.cum[0]) == pytest.approx(1.02 * LAP, rel=0.01)
    after = known_price(pr, lk, boxes, plan)
    assert bool(after["hit"][0]) and float(after["price"][0]) > 0.0                # (b) known now: the same plan pays
    # ... at --plan-hit-share of the contact at the plan's speed where it first meets the box
    assert float(after["price"][0]) == pytest.approx(0.1 * (R.CONTACT_S + R.CONTACT_S_PER_MPS * 5.0) / R.T_REF)
    # still hidden from the car's place now (back at TH0): known by the lap, not by sight
    assert not bool(boxes_in_view(env, torch.arange(1), boxes.p_poses[:, :, :2], lk.known, 0.12555, 10.0)[0, 0])
    clear = known_price(pr, lk, boxes, arc_plan(THB + 0.3))                        # a plan past the box: clear
    assert not bool(clear["hit"][0])


def test_a_box_in_view_is_seen_by_the_log_test(monkeypatch):
    # the view test the log reads (`boxes_in_view`) on this ring: 25 deg round the bend the line of sight is clear
    pr, state, env, boxes, lk = setup_lap(monkeypatch)
    boxes.place(1, TH0 + 0.45, sid=1)
    v = boxes_in_view(env, torch.arange(1), boxes.p_poses[:, :, :2], boxes.p_sid >= 0, 0.12555, 10.0)
    assert v.tolist() == [[False, True]]


# ----------------------------------------------------------------------------------- (c) backwards is taken off, a latch
def test_back_and_forth_counts_a_stretch_once(monkeypatch):
    pr, state, env, boxes, lk = setup_lap(monkeypatch)
    plan = arc_plan(TH0)
    tw = 2 * math.pi
    drive(pr, lk, state, TH0, TH0 + 0.6 * tw)                       # forward 0.6 lap
    drive(pr, lk, state, TH0 + 0.6 * tw, TH0 + 0.3 * tw)            # back 0.3
    drive(pr, lk, state, TH0 + 0.3 * tw, TH0 + 0.6 * tw)            # forward 0.3 again: the same stretch
    assert float(lk.cum[0]) == pytest.approx(0.6 * LAP, rel=0.02)   # 1.2 laps driven, 0.6 counted
    assert float(known_price(pr, lk, boxes, plan)["price"][0]) == 0.0
    drive(pr, lk, state, TH0 + 0.6 * tw, TH0 + 1.02 * tw)          # on to a lap
    assert float(known_price(pr, lk, boxes, plan)["price"][0]) > 0.0
    drive(pr, lk, state, TH0 + 1.02 * tw, TH0 + 0.9 * tw)           # backing up after it: still known
    assert bool(lk.known[0, 0]) and float(known_price(pr, lk, boxes, plan)["price"][0]) > 0.0


def test_backwards_across_the_line_is_unwrapped(monkeypatch):
    # backing over the finish line and driving a lap the other way round is not a lap: the progress is signed
    pr, state, env, boxes, lk = setup_lap(monkeypatch)
    drive(pr, lk, state, TH0, TH0 - 1.0 * 2 * math.pi)
    assert float(lk.cum[0]) == pytest.approx(-LAP, rel=0.02)
    assert float(known_price(pr, lk, boxes, arc_plan(TH0))["price"][0]) == 0.0


# --------------------------------------------------------------------------------------------- (d) a restart begins at 0
def test_a_restart_starts_the_count_again(monkeypatch):
    pr, state, env, boxes, lk = setup_lap(monkeypatch)
    plan = arc_plan(TH0)
    drive(pr, lk, state, TH0, TH0 + 1.05 * 2 * math.pi)
    assert float(known_price(pr, lk, boxes, plan)["price"][0]) > 0.0
    out = drive_to(pr, lk, state, TH0 + 0.5, restarted=True)        # a new episode (a scene's start alike): progress 0 there
    assert float(out["progress"][0]) == 0.0 and float(lk.cum[0]) == 0.0
    assert float(known_price(pr, lk, boxes, plan)["price"][0]) == 0.0
    drive(pr, lk, state, TH0 + 0.5, TH0 + 0.5 + 0.95 * 2 * math.pi)
    assert float(known_price(pr, lk, boxes, plan)["price"][0]) == 0.0
    drive(pr, lk, state, TH0 + 0.5 + 0.95 * 2 * math.pi, TH0 + 0.5 + 1.01 * 2 * math.pi)
    assert float(known_price(pr, lk, boxes, plan)["price"][0]) > 0.0


# ------------------------------------------------------------------------------- (e) a removed box; a box placed later
def test_a_removed_box_is_never_priced(monkeypatch):
    pr, state, env, boxes, lk = setup_lap(monkeypatch)
    plan = arc_plan(TH0)
    drive(pr, lk, state, TH0, TH0 + 1.05 * 2 * math.pi)
    assert float(known_price(pr, lk, boxes, plan)["price"][0]) > 0.0
    boxes.remove(0)                                                  # the session takes the boxes away
    out = known_price(pr, lk, boxes, plan)
    assert not bool(lk.known.any()) and not bool(out["hit"][0]) and float(out["price"][0]) == 0.0


def test_a_box_placed_later_counts_from_its_placement(monkeypatch):
    pr, state, env, boxes = ring(monkeypatch)
    lk = R.LapKnown(1, boxes.C, "cpu")
    plan = arc_plan(TH0)
    known_price(pr, lk, boxes, plan)                                 # no box yet
    drive(pr, lk, state, TH0, TH0 + 0.5 * 2 * math.pi)
    boxes.place(0, THB, sid=3)                                       # placed half a lap into the episode
    assert float(known_price(pr, lk, boxes, plan)["price"][0]) == 0.0
    drive(pr, lk, state, TH0 + 0.5 * 2 * math.pi, TH0 + 1.2 * 2 * math.pi)   # 1.2 laps since the start, 0.7 since the box
    assert float(known_price(pr, lk, boxes, plan)["price"][0]) == 0.0
    drive(pr, lk, state, TH0 + 1.2 * 2 * math.pi, TH0 + 1.52 * 2 * math.pi)  # a lap since the box
    assert float(known_price(pr, lk, boxes, plan)["price"][0]) > 0.0
    boxes.place(0, THB, sid=4)                                       # another box in that slot: counted from now
    assert float(known_price(pr, lk, boxes, plan)["price"][0]) == 0.0


# ----------------------------------------------------------------------------------------- (f) walls are never priced
def test_a_plan_grazing_a_wall_pays_nothing(monkeypatch):
    pr, state, env, boxes, lk = setup_lap(monkeypatch)
    graze = arc_plan(TH0 + 2.0, r=4.30)                              # the outer corners 4.455 m out: in the outer wall
    pr.plan_known = None                                             # the default price: the wall is there and is priced
    assert bool(pr.plan_cost(*graze)["hit"][0])
    drive(pr, lk, state, TH0, TH0 + 1.05 * 2 * math.pi)
    out = known_price(pr, lk, boxes, graze)
    assert bool(lk.known[0, 0])                                      # a known box, elsewhere on the ring
    assert not bool(out["hit"][0]) and float(out["price"][0]) == 0.0


# ------------------------------------------------------------------------------------------ (g) the option off: as before
def test_without_the_option_the_price_is_the_old_one(monkeypatch):
    pr, state, env, boxes, lk = setup_lap(monkeypatch)
    assert pr.plan_known is None and pr.plan_known_walls is False   # what plan_rl leaves without --plan-hit-lap
    out = pr.plan_cost(*arc_plan(TH0))                               # the box at once, hidden or not, first lap or not
    assert bool(out["hit"][0]) and float(out["price"][0]) == pytest.approx(0.1 * (R.CONTACT_S + 5.0) / R.T_REF)
    pr.plan_hit_share = 0.0                                          # p1_m1: --plan-hit-share 0.0
    assert float(pr.plan_cost(*arc_plan(TH0))["price"][0]) == 0.0


def check_args(capsys, *extra):
    from f1sim.learn import plan_rl
    with pytest.raises(SystemExit) as e:
        plan_rl.main(["--name", "t", "--world", WORLD, "--memory", "128", "--check-args", *extra])
    return e.value.code, capsys.readouterr().out


def test_recipe_p1_m2_is_p1_m1_with_the_option_and_the_share(capsys):
    code, out = check_args(capsys, "--recipe", "p1_m1", "--plan-hit-share", "0.0")
    assert code == 0
    a = json.loads(out)["args"]
    code, out = check_args(capsys, "--recipe", "p1_m2")
    assert code == 0
    b = json.loads(out)["args"]
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)} - {"recipe_dict"}
    assert diff == {"recipe", "plan_hit_lap", "plan_hit_share"}
    assert (a["plan_hit_lap"], a["plan_hit_share"]) == (False, 0.0) and (b["plan_hit_lap"], b["plan_hit_share"]) == (True, 0.025)
    assert b["plan_hit_ramp"] == ""                                   # no ramp: the first lap is the gentle start
    code, _ = check_args(capsys, "--recipe", "p1_m2", "--plan-hit-share", "0.0")   # the recipe is the one place
    assert "leave it to the recipe" in str(code)


def test_the_option_refuses_what_it_does_not_go_with(capsys):
    for bad in (["--plan-hit-lap", "--plan-hit-share", "0"], ["--plan-hit-lap", "--plan-hit-seen", "--plan-hit-wall-s", "0.5"]):
        code, _ = check_args(capsys, *bad)
        assert "--plan-hit-lap" in str(code) or "--plan-hit-seen" in str(code)
    code, out = check_args(capsys, "--plan-hit-lap", "--plan-hit-ramp", "50,100")
    assert code == 0 and json.loads(out)["args"]["plan_hit_lap"] is True
    code, out = check_args(capsys)
    assert code == 0 and json.loads(out)["args"]["plan_hit_lap"] is False


# ----------------------------------------------------------------------------------------------- the log's first hit
def test_first_hit_slots_names_the_box_the_plan_runs_into(monkeypatch):
    pr, state, env, boxes, lk = setup_lap(monkeypatch)
    boxes.place(1, THB + 1.5, sid=1)                                 # another box, not on this plan
    plan = arc_plan(TH0)
    pc = pr.plan_cost(*plan)
    hs = first_hit_slots(env, torch.arange(1), pr, *plan[:3], pc)
    assert hs.tolist() == [[True, False]]
    pc2 = pr.plan_cost(*arc_plan(THB + 2.0))                          # clear of both
    assert first_hit_slots(env, torch.arange(1), pr, *arc_plan(THB + 2.0)[:3], pc2).tolist() == [[False, False]]
