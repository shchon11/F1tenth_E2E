"""The 3D LiDAR input (f1sim/learn/scan3d.py, 2026-11-29): the range image's projection (analytic cases), the stand-in, the
range-image encoder (shapes, gradients, the azimuth wrap), the actor / critic with it (save, load, forks refused) and the
recipe -- and that the default path (the 2D scan) is what it was."""
import json
import math
import os
from types import SimpleNamespace

import pytest
import torch

from f1sim.learn import plan_rl as PR
from f1sim.learn import scan3d as S3
from f1sim.learn.plan_policy import (Actor2, Critic, N_SCANS, PlanObs2, RIMG, STATE_DIM2, critic_kwargs, load_actor2,
                                     load_critic, scan_encoder_of, set_enc_chunk)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LIDARS3D = os.path.join(REPO, "docs", "pm", "sensors-2026-11-29", "lidars3d.yaml")
G8 = S3.RangeGrid(8, 64, -15.0, 15.0, -180.0, 180.0)          # small grids for the tests
G8N = S3.RangeGrid(8, 64, -15.0, 15.0, -135.0, 135.0)


def _imgs(n, grid, seed=0, frames=N_SCANS):
    g = torch.Generator().manual_seed(seed)
    r = torch.rand(n, frames, 1, grid.rows, grid.cols, generator=g)
    v = (torch.rand(n, frames, 1, grid.rows, grid.cols, generator=g) > 0.2).float()
    return torch.cat([r * v, v], 2)


# ------------------------------------------------------------------------------------------------ grid
def test_grid_presets_and_round_trips():
    assert {k: g.cells for k, g in S3.PRESETS.items()} == {"8x270": 2160, "16x360": 5760, "16x1024": 16384, "32x1024": 32768}
    assert S3.PRESETS["16x360"].wrap and not S3.PRESETS["8x270"].wrap
    g = S3.PRESETS["16x360"]
    assert S3.RangeGrid.from_dict(g.to_dict()) == g and S3.RangeGrid.from_vector(g.vector()) == g
    assert S3.resolve_grid("16x360") == g and S3.resolve_grid(g.to_dict()) == g
    e = torch.rad2deg(g.row_el())
    assert torch.allclose(e[[0, -1]], torch.tensor([-15.0 + 30 / 32, 15.0 - 30 / 32]))
    with pytest.raises(ValueError):
        S3.resolve_grid("99x9")
    with pytest.raises(ValueError):
        S3.RangeGrid(8, 64, 15.0, -15.0, -180.0, 180.0)


def test_grid_for_sensor_rule():
    yaml = pytest.importorskip("yaml")
    if not os.path.isfile(LIDARS3D):
        pytest.skip("lidars3d.yaml is not in this checkout")
    by = {d["model"]: d for d in yaml.safe_load(open(LIDARS3D))}
    # Livox Mid-360 (non-repetitive, -7..52 deg): the band -7..15, 20000 points a frame, 22/59 of them in the band, 2 a cell
    g, notes = S3.grid_for_sensor(by["Livox Mid-360"], cap="16x360")
    assert (g.el_lo, g.el_hi, g.az_lo, g.az_hi, g.cols, g.r_max) == (-7.0, 15.0, -180.0, 180.0, 360, 10.0)
    assert g.rows == min(16, int(200000 / 10 * 22 / 59 // (2 * 360)))
    assert any("evenly" in n for n in notes)
    # RoboSense Airy Lite (rotating, 24 ch at 1.96 deg, -11.5..33.5): its channels in -11.5..15 -> round(26.5 / 1.96) = 14
    g, _ = S3.grid_for_sensor(by["RoboSense Airy Lite"], cap="16x360")
    assert (g.rows, g.cols, g.el_lo, g.el_hi) == (14, 360, -11.5, 15.0)
    # Hesai JT16 (rotating, 40 deg assumed symmetric, 2.67 deg): -15..15 -> 11 rows; the cap's columns over 360 deg
    g, notes = S3.grid_for_sensor(by["Hesai JT16"], cap="16x360")
    assert (g.rows, g.cols) == (11, 360) and any("symmetric" in n for n in notes)
    # Ouster OS1-32 (32 channels over 45 deg, no step in the sheet): 1.45 deg -> 21 in the band, capped at 16
    g, notes = S3.grid_for_sensor(by["Ouster OS1-32"], cap="16x360")
    assert g.rows == 16 and any("32 channels" in n for n in notes)
    for d in by.values():                                      # every sensor with a field of view gives a grid
        if d.get("excluded") or d.get("fov_h_deg") is None:
            continue
        g, _ = S3.grid_for_sensor(d, cap="32x1024")
        assert 1 <= g.rows <= 32 and 2 <= g.cols <= 1024


# ------------------------------------------------------------------------------------------------ projection
def test_rotating_table_on_the_grid_is_a_gather():
    g = G8
    el = g.row_el().repeat_interleave(g.cols); az = g.col_az().repeat(g.rows)        # one beam at each cell's centre
    perm = torch.randperm(g.cells, generator=torch.Generator().manual_seed(1))       # in any order
    az, el = az[perm], el[perm]
    r = torch.rand(3, g.cells, generator=torch.Generator().manual_seed(2)) * 14.0
    r[0, :5] = math.inf; r[1, :3] = 0.0; r[2, :2] = math.nan                          # no returns
    P = S3.RangeProjector(az, el, g)
    assert P.src is not None
    img = P(r)
    assert img.shape == (3, 8, 64, 2)
    assert torch.equal(img, S3.project(az, el, r, g))                                # the gather = the scatter
    want = torch.empty(3, g.cells); want[:, perm] = S3.range_value(r, g.r_max)
    assert torch.equal(img[..., 0].reshape(3, -1), want) and bool((img[..., 1] == 1).all())
    assert float(img[0].reshape(-1, 2)[perm[0], 0]) == 1.0                           # no return reads 1 (as range_max)
    assert float(want.max()) == 1.0 and float(want.min()) >= 0.0


def test_scatter_is_the_nearest_per_cell():
    g = G8N
    gen = torch.Generator().manual_seed(3)
    B, N = 2, 700                                                # a per-row table (a non-repetitive pattern's frame)
    az = (torch.rand(B, N, generator=gen) * 300.0 - 150.0).deg2rad()
    el = (torch.rand(B, N, generator=gen) * 40.0 - 20.0).deg2rad()
    r = torch.rand(B, N, generator=gen) * 12.0
    r[:, ::17] = math.inf
    img = S3.project(az, el, r, g)
    want = torch.zeros(B, g.rows, g.cols, 2)
    a_d, e_d = az.rad2deg(), el.rad2deg()
    for b in range(B):
        for n in range(N):
            a, e = float(a_d[b, n]), float(e_d[b, n])
            if not (-135.0 <= a <= 135.0 and -15.0 <= e <= 15.0):
                continue
            i = min(int(math.floor((e + 15.0) / 30.0 * g.rows)), g.rows - 1)
            j = min(int(math.floor((a + 135.0) / 270.0 * g.cols)), g.cols - 1)
            v = 1.0 if not math.isfinite(float(r[b, n])) else min(float(r[b, n]) / g.r_max, 1.0)
            want[b, i, j, 0] = v if want[b, i, j, 1] == 0 else min(float(want[b, i, j, 0]), v)
            want[b, i, j, 1] = 1.0
    assert torch.allclose(img, want, rtol=0, atol=1e-6)
    assert 0 < float(img[..., 1].mean()) < 1                     # some cells empty: (0, 0)
    assert bool((img[..., 0][img[..., 1] == 0] == 0).all())


def test_azimuth_wrap_and_edges():
    g, gn = G8, G8N
    deg = lambda *x: torch.tensor(x).deg2rad()
    # (exactly +-180 deg is the seam: float32 radians put it on either side)
    cells = S3.beam_cells(deg(-179.99, 179.99, 180.01, 540.0 - 0.01, 0.0), deg(0.1, 0.1, 0.1, 0.1, 20.0), g)
    row = 4 * g.cols                                             # elevation 0.1 deg: row 4 of 8 over -15..15
    assert cells.tolist() == [row + 0, row + 63, row + 0, row + 63, -1]
    cells = S3.beam_cells(deg(-135.0, 135.0, 135.1, -135.1), deg(-15.0, 15.0, 0.0, 0.0), gn)
    assert cells.tolist() == [0, 7 * gn.cols + 63, -1, -1]       # the edges belong to the grid, beyond is dropped


def test_standin_is_the_analytic_geometry():
    g = S3.RangeGrid(8, 360, -15.0, 15.0, -180.0, 180.0)
    n = 1081
    az2d = torch.linspace(-2.35619449, 2.35619449, n)             # the 2D scanner: 270 deg
    h, d = 0.11, 3.0
    si = S3.StandIn(az2d, g, h)
    r2 = torch.full((2, n), d); r2[1, 500:600] = math.inf
    ty = torch.full((2, n), S3.StandIn.HIT_TALL, dtype=torch.int32); ty[0, :540] = S3.StandIn.HIT_DUCT   # right half: hose
    img = si(r2, ty)
    e = g.row_el()
    col = g.cols // 2                                             # straight ahead (left half of the scan: walls)
    for k in range(g.rows):
        ek = float(e[k])
        if ek < 0 and h / math.tan(-ek) < d:
            want = h / math.sin(-ek)                              # the floor first
        else:
            want = d / math.cos(ek)                               # the wall's face (walls infinitely high)
        assert abs(float(img[0, k, col + 1, 0]) - want / g.r_max) < 1e-6, k
    # over the hose (top 0.25 m): the beams above it read no return (1, sampled), the rest its face
    jc = int((float(az2d[200].rad2deg()) + 180.0) // 1.0)
    for k in range(g.rows):
        ek = float(e[k])
        over = ek >= 0 and h + d * math.tan(ek) >= 0.25
        if ek >= 0:
            assert float(img[0, k, jc, 0]) == pytest.approx(1.0 if over else d / math.cos(ek) / g.r_max, abs=1e-6)
    # behind the car (outside the 2D scanner's 270 deg) nothing was sampled; no 2D return = the floor below, none above
    assert float(img[:, :, 0:40, 1].max()) == 0.0 and float(img[:, :, 0:40, 0].max()) == 0.0
    j_none = int((float(az2d[550].rad2deg()) + 180.0) // 1.0)
    assert float(img[1, -1, j_none, 0]) == 1.0 and float(img[1, 0, j_none, 0]) < 1.0


# ------------------------------------------------------------------------------------------------ the encoder
@pytest.mark.parametrize("H,W", [(8, 180), (8, 270), (16, 360), (16, 1024), (32, 360), (32, 1024)])
def test_encoder_shapes_and_gradient(H, W):
    torch.manual_seed(H + W)
    g = S3.RangeGrid(H, W, -15.0, 15.0, -180.0, 180.0) if W != 270 else S3.RangeGrid(H, W, -15.0, 15.0, -135.0, 135.0)
    e = S3.RangeImageEncoder(g)
    x = _imgs(2, g, 4).half()                                     # stored half precision, read in float
    y = e(x)
    assert y.shape == (2, 256) and y.dtype == torch.float32
    y.square().sum().backward()
    for k, p in e.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0, k
    with pytest.raises(ValueError):
        e(torch.zeros(2, N_SCANS, 2, H, W + 2))


def test_encoder_azimuth_wraps_around():
    g = S3.RangeGrid(8, 256, -15.0, 15.0, -180.0, 180.0)        # 4 stride-2 stages: 16 columns in = 1 position out
    gn = S3.RangeGrid(8, 256, -15.0, 15.0, -128.0, 128.0)
    x = _imgs(2, g, 5)
    torch.manual_seed(6); e = S3.RangeImageEncoder(g)
    torch.manual_seed(6); en = S3.RangeImageEncoder(gn)
    assert all(torch.equal(v, en.state_dict()[k]) for k, v in e.state_dict().items() if k != "grid_spec")
    with torch.no_grad():
        f, fr = e.features_map(x), e.features_map(torch.roll(x, 16, -1))
        assert torch.allclose(torch.roll(f, 1, -1), fr, rtol=0, atol=1e-5)                 # turned 16 columns: 1 position
        fn, fnr = en.features_map(x), en.features_map(torch.roll(x, 16, -1))
        assert not torch.allclose(torch.roll(fn, 1, -1), fnr, rtol=0, atol=1e-3)          # zero padding: not a circle


def test_encoder_chunks_give_the_same_numbers():
    torch.manual_seed(7)
    e = S3.RangeImageEncoder(G8)
    x = _imgs(7, G8, 8)
    y0 = e(x); y0.square().sum().backward()
    g0 = {k: p.grad.clone() for k, p in e.named_parameters()}
    e.zero_grad(set_to_none=True)
    assert set_enc_chunk(e, 3) == 1 and e.chunk == 3
    y1 = e(x); y1.square().sum().backward()
    assert torch.allclose(y0, y1, rtol=0, atol=1e-6)
    for k, p in e.named_parameters():
        assert torch.allclose(g0[k], p.grad, rtol=1e-4, atol=1e-5), k


# ------------------------------------------------------------------------------------------------ actor, critic, checkpoints
def _spec(grid, source="standin"):
    return S3.scan_input_spec(grid, source)


def test_actor_critic_save_load_and_forks():
    torch.manual_seed(9)
    si = _spec(G8)
    a = Actor2(1081, memory=16, mem_front=True, mem_value=True, scan_in=si)
    c = Critic(1081, 20, state_dim=STATE_DIM2, head="res", head_width=64, head_blocks=1, scan_in=si)
    assert isinstance(a.enc, S3.RangeImageEncoder) and isinstance(c.enc, S3.RangeImageEncoder) and a.scan_enc == RIMG
    x, st, pv = _imgs(5, G8, 10).half(), torch.randn(5, STATE_DIM2), torch.randn(5, 20)
    mean, log_std, v_hat = a(x, st, torch.zeros(5, 16))
    v = c(x, st, pv)
    assert mean.shape == (5, 20) and v.shape == (5,)
    (mean.square().sum() + v.square().sum()).backward()
    assert a.enc.stem.conv.weight.grad.abs().sum() > 0 and c.enc.stem.conv.weight.grad.abs().sum() > 0
    ck = {"actor": a.state_dict(), "critic": c.state_dict(), "beams": 1081, "priv_dim": 20, "scan_input": si,
          "args": {"memory": 16, "mem_front": True, "std0": 0.6}}
    assert scan_encoder_of(ck["actor"]) == RIMG and S3.same_input(S3.scan_input_of(ck["actor"]), si)
    assert critic_kwargs(ck["critic"]) == {"enc": RIMG, "scan_in": S3.scan_input_of(ck["critic"]), "head": "res",
                                           "head_width": 64, "head_blocks": 1}
    a2, c2 = load_actor2(ck, "cpu", check_mount=False), load_critic(ck, "cpu", STATE_DIM2)
    a.eval(); c.eval()
    with torch.no_grad():
        assert torch.equal(a(x, st, torch.zeros(5, 16))[0], a2(x, st, torch.zeros(5, 16))[0])
        assert torch.equal(c(x, st, pv), c2(x, st, pv))
    # the record and the weights must agree
    bad = dict(ck, scan_input=_spec(S3.RangeGrid(8, 64, -10.0, 15.0, -180.0, 180.0)))
    with pytest.raises(ValueError):
        load_actor2(bad, "cpu", check_mount=False)
    # forks: from a 2D checkpoint, to a 2D actor, onto another grid of the same shapes -- refused
    with pytest.raises(ValueError):
        PR.init_actor(Actor2(1081, memory=16, mem_front=True, mem_value=True, scan_in=si),
                      Actor2(1081, memory=16, mem_front=True, mem_value=True).state_dict())
    with pytest.raises(ValueError):
        PR.init_actor(Actor2(1081, memory=16, mem_front=True, mem_value=True), ck["actor"])
    other = _spec(S3.RangeGrid(8, 64, -10.0, 20.0, -180.0, 180.0))
    with pytest.raises(ValueError):
        PR.init_actor(Actor2(1081, memory=16, mem_front=True, mem_value=True, scan_in=other), ck["actor"])
    a3 = Actor2(1081, memory=16, mem_front=True, mem_value=True, scan_in=si)            # the same grid: fine
    PR.init_actor(a3, ck["actor"])
    with torch.no_grad():
        a3.eval()
        assert torch.equal(a3(x, st, torch.zeros(5, 16))[0], a2(x, st, torch.zeros(5, 16))[0])
    # the other car's prediction head reads the same image through a copy of the policy's encoder
    ap = Actor2(1081, memory=16, mem_front=True, pred_opp=True, scan_in=si)
    assert isinstance(ap.pred.enc, S3.RangeImageEncoder)
    assert all(torch.equal(v_, ap.pred.enc.state_dict()[k_]) for k_, v_ in ap.enc.state_dict().items())
    with pytest.raises(ValueError):
        Actor2(1081, scan_enc="res", scan_in=si)
    with pytest.raises(ValueError):
        Actor2(1081, scan_enc=RIMG)


def test_requires_lidar():
    assert S3.requires_lidar({"beams": 1081}) == {"kind": "2d", "beams": 1081}
    r = S3.requires_lidar({"scan_input": _spec(S3.PRESETS["16x360"])})
    assert (r["kind"], r["input"], r["source"], r["frames"], r["cells"], r["range_max_m"]) == ("3d", "range_image", "standin",
                                                                                              3, 5760, 10.0)
    with pytest.raises(ValueError):
        _spec(G8, "lidar")


# ------------------------------------------------------------------------------------------------ the observation
def _env(B=3, n=1081, seed=11):
    g = torch.Generator().manual_seed(seed)
    scan = torch.rand(B, n, generator=g) * 12.0
    scan[:, ::50] = math.inf
    ty = torch.full((B, n), 2, dtype=torch.int32)
    lid = SimpleNamespace(angles=torch.linspace(-2.35619449, 2.35619449, n))
    cfg = SimpleNamespace(lidar=SimpleNamespace(range_max=10.0, mount_z=0.11))
    sim = SimpleNamespace(lidar=lid, cfg=cfg, state=torch.randn(B, 8, generator=g), cmd=torch.zeros(B, 2))
    return SimpleNamespace(learner_ids=torch.arange(B), sim=sim, device=torch.device("cpu"),
                           last_result=SimpleNamespace(scan=scan, scan_type=ty, imu=None))


def test_plan_obs_default_path_is_unchanged():
    env = _env()
    obs = PlanObs2(env, None)
    old = lambda: (env.last_result.scan[env.learner_ids].float() / 10.0).clamp(0.0, 1.0)    # the code before 2026-11-29
    assert obs.scans.shape == (3, N_SCANS, 1081) and obs.scans.dtype == torch.float32
    assert torch.equal(obs.scans, old()[:, None, :].expand(-1, N_SCANS, -1))
    ref = obs.scans.clone()
    env.last_result.scan = env.last_result.scan.flip(1)
    rows = torch.tensor([True, False, True])
    obs.push_scan(rows)
    new = torch.cat([old()[:, None, :], ref[:, :-1]], 1)
    assert torch.equal(obs.scans, torch.where(rows[:, None, None], new, ref))
    ref = obs.scans.clone()
    obs.reset_rows(torch.tensor([1]))
    ref[torch.tensor([1])] = old()[torch.tensor([1])][:, None, :].expand(-1, N_SCANS, -1)
    assert torch.equal(obs.scans, ref)


def test_plan_obs_range_image():
    env = _env()
    obs = PlanObs2(env, None)
    g = S3.PRESETS["8x270"]
    src = S3.RangeImageInput(env, g, "standin")
    obs.use_scan_input(src)
    assert obs.scans.shape == (3, N_SCANS, 2, 8, 270) and obs.scans.dtype == torch.float16
    f0 = src.frame(env, env.learner_ids)
    assert torch.equal(obs.scans[:, 0], f0) and torch.equal(obs.scans[:, 2], f0)
    assert bool((obs.scans[:, :, 1] == 1).all())                  # the 270 deg grid: every cell has a 2D beam (4 a column)
    env.last_result.scan = env.last_result.scan * 0.5
    obs.push_scan(torch.tensor([True, False, True]))
    f1 = src.frame(env, env.learner_ids)
    assert torch.equal(obs.scans[0, 0], f1[0]) and torch.equal(obs.scans[0, 1], f0[0]) and torch.equal(obs.scans[1, 0], f0[1])
    obs.reset_rows(torch.tensor([1]))
    assert all(torch.equal(obs.scans[1, k], f1[1]) for k in range(N_SCANS))
    with pytest.raises(RuntimeError):                            # no 3D sensor model in this environment yet
        S3.RangeImageInput(env, g, "sensor")
    # the hook: an environment with a beam table is read through `project`
    gg = S3.RangeGrid(8, 64, -15.0, 15.0, -180.0, 180.0)
    env.sim.lidar = SimpleNamespace(angles=gg.col_az().repeat(gg.rows), elevations=gg.row_el().repeat_interleave(gg.cols))
    env.last_result.scan = torch.rand(3, gg.cells) * 9.0
    img = S3.RangeImageInput(env, gg, "sensor").frame(env, env.learner_ids)
    assert img.shape == (3, 2, 8, 64)
    assert torch.allclose(img[:, 0].float().reshape(3, -1), (env.last_result.scan / 10.0), rtol=0, atol=1e-3)


# ------------------------------------------------------------------------------------------------ the recipe
def _check(argv):
    with pytest.raises(SystemExit) as e:
        PR.main(["--name", "x"] + argv + ["--check-args"])
    return e.value.code


BASE = ["--memory", "16", "--mem-front", "--box-range", "12"]


def test_recipe_range_image(tmp_path, capsys):
    allr = json.load(open(PR.RECIPES))
    assert allr["p1_a3_rimg_standin"]["_doc"]
    assert _check(BASE + ["--recipe", "p1_a3_rimg_standin"]) == 0
    a = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["args"]
    assert (a["scan_input"], a["range_grid"], a["range_source"], a["actor_enc"], a["critic_enc"], a["enc_chunk"]) == \
        ("range_image", "16x360", "standin", RIMG, RIMG, 128)
    assert _check(BASE + ["--recipe", "p1_a3_critic"]) == 0                    # without it: the 2D scan, as before
    a = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["args"]
    assert (a["scan_input"], a["range_grid"], a["actor_enc"]) == ("beams", None, "conv")
    rec = json.loads(json.dumps(allr["p1_a3_rimg_standin"]))
    p = tmp_path / "r.json"

    def bad(**net):
        r = dict(rec); r.pop("extends")
        r = {**allr["p1_a3"], **{k: v for k, v in r.items()}}
        r["net"] = {**rec["net"], **net}
        r["net"] = {k: v for k, v in r["net"].items() if v is not None}
        p.write_text(json.dumps(r))
        return str(_check(BASE + ["--recipe", str(p)]))
    assert "leave actor_scan_encoder" in bad(actor_scan_encoder="res")
    assert "range_grid" in bad(range_grid="99x9")
    assert "range_grid" in bad(range_source="lidar")
    assert "enc_chunk" in bad(enc_chunk=0)
    assert "scan_input one of" in bad(scan_input="voxels")
    assert "go with net.scan_input" in bad(scan_input=None)
    assert bad(range_grid={"rows": 8, "cols": 64, "el_lo": -15, "el_hi": 15, "az_lo": -180, "az_hi": 180}) == "0"
    assert "--self-opp" in str(_check(BASE + ["--recipe", "p1_a3_rimg_standin", "--self-opp", "0.5"]))
    # forks: a 2D checkpoint refused; a range-image one on another grid refused; on the same grid fine
    conv = tmp_path / "conv.pt"
    torch.save({"actor": Actor2(1081, memory=16, mem_front=True).state_dict(), "critic": {}, "args": {"mem_front": True},
                "beams": 1081}, conv)
    why = str(_check(BASE + ["--init", str(conv), "--recipe", "p1_a3_rimg_standin"]))
    assert "scan encoder" in why and "train from scratch" in why
    for grid, ok in ((S3.PRESETS["8x270"], False), (S3.PRESETS["16x360"], True)):
        ckp = tmp_path / f"r{grid.rows}.pt"
        torch.save({"actor": Actor2(1081, memory=16, mem_front=True, scan_in=_spec(grid)).state_dict(), "critic": {},
                    "args": {"mem_front": True}, "beams": 1081, "scan_input": _spec(grid)}, ckp)
        why = str(_check(BASE + ["--init", str(ckp), "--recipe", "p1_a3_rimg_standin"]))
        assert (why == "0") if ok else ("another range image" in why), why
