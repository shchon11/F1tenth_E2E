"""The walls-only distance field on a reversed map (2026-11-29).

`real:map12x16+smooth~rev` had a 1.01 m 'lap': the reversed centre line starts on a 0.23 rad kink at the loop's seam,
the finish line drawn square to that heading lay along the long straight next to the start hairpin and cut the lane
lengthwise. The line is now the lane's cross-section in that case (`plan_reward._line_runs_along` / `_chord_normal`);
every map whose square line already crossed the lane keeps its field (and its cache key) as it was.
"""
import numpy as np
import pytest
import torch

from f1sim.learn import plan_reward as PR


def _tt(name):
    from f1sim.learn import common
    from f1sim.track import TrackTensors
    trs, _ = common.load_tracks([name], racelines=False)
    return trs[0], TrackTensors(trs, torch.device("cpu"))


def _start(ts):
    H, W = int(ts.t_H[0]), int(ts.t_W[0])
    g = ts.edt.float().numpy()[:H * W].reshape(H, W)
    xy0, yaw0 = ts.pose_at_s(torch.zeros(1), torch.arange(1))
    return g, float(ts.t_res[0]), ts.t_origin[0].numpy(), xy0[0].numpy(), float(yaw0[0])


@pytest.mark.slow
@pytest.mark.parametrize("name", ["real:map12x16+smooth", "real:korea26_scan+duct+smooth", "real:korea26_scan+duct+smooth~rev",
                                  "real:map16x07+smooth~rev"])
def test_square_line_kept_where_it_crosses_the_lane(name):
    _, ts = _tt(name)
    assert not PR._line_runs_along(*_start(ts))


@pytest.mark.slow
def test_reversed_map12x16_has_a_lap():
    tr_f, ts_f = _tt("real:map12x16+smooth")
    tr_r, ts_r = _tt("real:map12x16+smooth~rev")
    assert PR._line_runs_along(*_start(ts_r))
    lap_f = float(PR.GoalField(ts_f, torch.device("cpu")).lap[0])
    gf = PR.GoalField(ts_r, torch.device("cpu"))
    lap_r = float(gf.lap[0])
    assert abs(lap_r - lap_f) < 0.05 * lap_f, (lap_r, lap_f)
    # the distance left falls along the race direction everywhere on the reversed centre line
    cl = torch.as_tensor(np.asarray(tr_r.centerline), dtype=torch.float32)
    r = gf.remaining(cl, torch.zeros(len(cl), dtype=torch.long)).numpy()
    assert np.isfinite(r).all()
    d = np.diff(r)
    d = np.where(d > 0.5 * lap_r, d - lap_r, d)
    assert (d > 0.05).mean() < 0.01
