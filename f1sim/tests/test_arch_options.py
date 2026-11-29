"""The networks' structure options of the 2026-11-29 architecture review (docs/pm/arch-review-2026-11-29/REPORT.md; plan_rl
recipe section "net"): the light residual scan encoder (actor / critic), the critic's residual 1024 x 4 head, the critic's extra
privileged inputs (true clearances, box encounters). Off by default: the defaults build the modules of every run before."""
import importlib.util
import json
import os

import pytest
import torch

from f1sim.learn import plan_rl as PR
from f1sim.learn.box_history import BoxHistory
from f1sim.learn.plan_policy import (Actor2, Critic, N_SCANS, ResScanEncoder, ScanEncoder, STATE_DIM2, critic_kwargs,
                                     load_actor2, load_critic, make_scan_encoder, scan_encoder_of, set_enc_chunk)

BEAMS = 360
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROBE_MODELS = os.path.join(REPO, "docs", "pm", "arch-review-2026-11-29", "scripts", "probe_models.py")


def _scans(n, seed, beams=BEAMS):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, N_SCANS, beams, generator=g)


def test_res_encoder_is_the_reviews_light_cnn():
    torch.manual_seed(0)
    e = ResScanEncoder(1081)
    assert sum(p.numel() for p in e.parameters()) == 1100384           # the review's probe log: "encoder 1100384"
    assert tuple(e.conv(torch.zeros(1, N_SCANS, 1081)).shape) == (1, 32, 67)
    assert e(torch.rand(2, N_SCANS, 1081)).shape == (2, 256)
    if not os.path.isfile(PROBE_MODELS):
        pytest.skip("the review's probe_models.py is not in this checkout")
    spec = importlib.util.spec_from_file_location("probe_models_review", PROBE_MODELS)
    pm = importlib.util.module_from_spec(spec); spec.loader.exec_module(pm)
    torch.manual_seed(0)
    ref = pm.DeepCNN1D(N_SCANS, out=256, widths=(32, 64, 64, 128, 128), blocks=1)
    # the same modules made in the same order: the same names and shapes, and from the same seed the same weights
    assert {k: tuple(v.shape) for k, v in ref.state_dict().items()} == {k: tuple(v.shape) for k, v in e.state_dict().items()}
    assert all(torch.equal(ref.state_dict()[k], v) for k, v in e.state_dict().items())
    x = torch.rand(3, N_SCANS, 1081)
    with torch.no_grad():
        assert torch.allclose(ref(x), e(x), rtol=0, atol=1e-6)


def test_grad_chunks_give_the_same_numbers():
    torch.manual_seed(1)
    e = ResScanEncoder(BEAMS)
    x = _scans(10, 2)
    y0 = e(x); y0.square().sum().backward()
    g0 = {k: p.grad.clone() for k, p in e.named_parameters()}
    e.zero_grad(set_to_none=True)
    assert set_enc_chunk(e, 4) == 1 and e.chunk == 4
    y1 = e(x); y1.square().sum().backward()                            # chunks of 4, 4, 2 under checkpointing
    assert torch.allclose(y0, y1, rtol=0, atol=1e-6)
    for k, p in e.named_parameters():                                  # (the batch's sum in another order: float noise)
        assert torch.allclose(g0[k], p.grad, rtol=1e-4, atol=1e-5), k
    # autograd.grad (the trainer's noise probe) and a second pass over a kept graph (its tail measurement) work too
    y2 = e(x).sum()
    ga = torch.autograd.grad(y2, list(e.parameters()), retain_graph=True)
    gb = torch.autograd.grad(y2, list(e.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(ga, gb))
    with torch.no_grad():                                              # no gradient: one plain pass
        assert torch.allclose(e(x), y0, rtol=0, atol=1e-6)


def test_defaults_are_the_old_modules():
    c = Critic(BEAMS, 20, state_dim=STATE_DIM2)
    assert isinstance(c.enc, ScanEncoder) and c.head_kind == "mlp" and not hasattr(c, "head")
    assert sorted(c.state_dict()) == sorted(
        ["enc.conv.0.weight", "enc.conv.0.bias", "enc.conv.2.weight", "enc.conv.2.bias", "enc.conv.4.weight", "enc.conv.4.bias",
         "enc.conv.6.weight", "enc.conv.6.bias", "enc.fc.1.weight", "enc.fc.1.bias", "norm.mean", "norm.var", "norm.count",
         "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias", "mlp.4.weight", "mlp.4.bias"])
    assert critic_kwargs(c.state_dict()) == {}
    a = Actor2(BEAMS, memory=16, mem_front=True)
    assert isinstance(a.enc, ScanEncoder) and a.scan_enc == "conv" and scan_encoder_of(a.state_dict()) == "conv"
    # the same seed, the same weights whether the default is named or not (the option draws nothing when off)
    torch.manual_seed(3); a1 = Actor2(BEAMS, memory=16, mem_front=True)
    torch.manual_seed(3); a2 = Actor2(BEAMS, memory=16, mem_front=True, scan_enc="conv")
    assert all(torch.equal(v, a2.state_dict()[k]) for k, v in a1.state_dict().items())
    torch.manual_seed(4); c1 = Critic(BEAMS, 20, state_dim=STATE_DIM2)
    torch.manual_seed(4); c2 = Critic(BEAMS, 20, state_dim=STATE_DIM2, enc="conv", head="mlp")
    assert all(torch.equal(v, c2.state_dict()[k]) for k, v in c1.state_dict().items())
    with pytest.raises(ValueError):
        make_scan_encoder("bev", BEAMS)
    with pytest.raises(ValueError):
        Critic(BEAMS, 20, head="quantile")


def test_res_actor_and_critic_train_save_load():
    torch.manual_seed(5)
    a = Actor2(BEAMS, memory=16, mem_front=True, mem_value=True, scan_enc="res")
    c = Critic(BEAMS, 20, state_dim=STATE_DIM2, enc="res", head="res", head_width=64, head_blocks=2)
    assert isinstance(a.enc, ResScanEncoder) and isinstance(c.enc, ResScanEncoder)
    assert set_enc_chunk(a, 3) == 1 and set_enc_chunk(c, 3) == 1
    sc, st, pv = _scans(5, 6), torch.randn(5, STATE_DIM2), torch.randn(5, 20)
    mean, log_std, v_hat = a(sc, st, torch.zeros(5, 16))
    v = c(sc, st, pv)
    (mean.square().sum() + v_hat.square().sum() + v.square().sum()).backward()
    for m in (a, c):
        for k, p in m.named_parameters():
            if k.startswith(("v_mem.", "log_std")):
                continue
            assert p.grad is not None and torch.isfinite(p.grad).all(), k
    assert a.enc.conv[0].weight.grad.abs().sum() > 0 and c.enc.conv[0].weight.grad.abs().sum() > 0
    # a checkpoint says what it is by its keys: loaded back as trained
    ck = {"actor": a.state_dict(), "critic": c.state_dict(), "beams": BEAMS, "priv_dim": 20,
          "args": {"memory": 16, "mem_front": True, "std0": 0.6}}
    assert scan_encoder_of(ck["actor"]) == "res"
    assert critic_kwargs(ck["critic"]) == {"enc": "res", "head": "res", "head_width": 64, "head_blocks": 2}
    a2 = load_actor2(ck, "cpu", check_mount=False)
    c2 = load_critic(ck, "cpu", STATE_DIM2)
    a.eval(); c.eval()
    with torch.no_grad():
        # without gradient the chunks only split the batch: the same numbers up to float rounding
        m_ch, v_ch = a(sc, st, torch.zeros(5, 16))[0], c(sc, st, pv)
        set_enc_chunk(a, 0); set_enc_chunk(c, 0)
        assert torch.equal(a(sc, st, torch.zeros(5, 16))[0], a2(sc, st, torch.zeros(5, 16))[0])
        assert torch.equal(c(sc, st, pv), c2(sc, st, pv))
        assert torch.allclose(m_ch, a2(sc, st, torch.zeros(5, 16))[0], rtol=1e-4, atol=1e-6)
        assert torch.allclose(v_ch, c2(sc, st, pv), rtol=1e-4, atol=1e-6)
    # an actor of the other kind refuses it (strict load), and a fork across kinds is refused
    with pytest.raises(RuntimeError):
        Actor2(BEAMS, memory=16, mem_front=True, mem_value=True).load_state_dict(ck["actor"])
    with pytest.raises(ValueError):
        PR.init_actor(Actor2(BEAMS, memory=16, mem_front=True, mem_value=True), ck["actor"])
    with pytest.raises(ValueError):
        PR.init_actor(Actor2(BEAMS, memory=16, mem_front=True, mem_value=True, scan_enc="res"),
                      Actor2(BEAMS, memory=16, mem_front=True, mem_value=True).state_dict())


def test_pred_head_encoder_follows_the_policys():
    a = Actor2(BEAMS, memory=16, mem_front=True, pred_opp=True, scan_enc="res")
    assert isinstance(a.pred.enc, ResScanEncoder)
    assert all(torch.equal(v, a.pred.enc.state_dict()[k]) for k, v in a.enc.state_dict().items())


def test_widen_critic_state_on_the_res_head():
    c = Critic(BEAMS, 20, state_dim=STATE_DIM2, head="res", head_width=32, head_blocks=1)
    w = PR.widen_critic_state(c.state_dict(), STATE_DIM2, 1)
    wide = Critic(BEAMS, 20, state_dim=STATE_DIM2 + 1, head="res", head_width=32, head_blocks=1)
    wide.load_state_dict(w)
    sc, st, pv = _scans(3, 7), torch.randn(3, STATE_DIM2), torch.randn(3, 20)
    c.eval(); wide.eval()
    with torch.no_grad():
        assert torch.allclose(c(sc, st, pv), wide(sc, torch.cat([st, torch.randn(3, 1)], 1), pv), rtol=0, atol=1e-5)


def _drive(bh, xs, pos, clr_fn, live=None, prop=None):
    """the car along y = 0 at the x of each decision; boxes at `pos` (1, C, 2)"""
    C = pos.shape[1]
    live = torch.ones(1, C, dtype=torch.bool) if live is None else live
    for i, x in enumerate(xs):
        car = torch.tensor([[float(x), 0.0]])
        ds = pos[..., 0] - car[:, None, 0]
        on = torch.tensor([bool(prop and i in prop)])
        bh.step(ds, live, pos, car, on, torch.zeros(1, dtype=torch.bool), torch.zeros(1, dtype=torch.bool),
                torch.ones(1, dtype=torch.bool), clr=None if clr_fn is None else clr_fn(car))


def test_box_history_encounter_clearance_and_count():
    pos = torch.tensor([[[5.0, 0.4], [20.0, -0.5]]])                   # two boxes beside the line
    clr_fn = lambda car: (pos - car[:, None, :]).norm(dim=-1) - 0.3      # a clearance that is smallest abreast
    xs = [float(x) for x in torch.arange(0.0, 9.01, 0.5)]               # past box 0 (within 2 m from x 3.0 to 7.0)
    bh = BoxHistory(1, 2, "cpu"); ref = BoxHistory(1, 2, "cpu")
    _drive(bh, xs, pos, clr_fn); _drive(ref, xs, pos, None)
    # the existing columns are the same whether the clearances are kept or not
    assert torch.equal(bh.last, ref.last) and torch.equal(bh.t_since, ref.t_since)
    car = torch.tensor([[9.0, 0.0]]); ds = pos[..., 0] - car[:, None, 0]; live = torch.ones(1, 2, dtype=torch.bool)
    assert torch.equal(bh.critic_cols(ds, live, 30.0, 3), ref.critic_cols(ds, live, 30.0, 3))
    assert float(bh.n_met[0, 0]) == 1.0 and float(bh.n_met[0, 1]) == 0.0
    assert abs(float(bh.last_clr[0, 0]) - (0.4 - 0.3)) < 1e-6           # abreast at x = 5.0: 0.4 m to the centre - 0.3
    # ahead now: box 1 (never met) and box 0 behind (-4 m: out of the window) -> slot 0 = box 1 reads unmet
    cp = bh.critic_cols_plus(ds, live, 30.0, 3).view(3, 2)
    assert torch.allclose(cp[0], torch.tensor([BoxHistory.CLR_HI, 0.0])) and torch.equal(cp[1:], torch.zeros(2, 2))
    # seen from before box 0: it comes first, its last encounter's clearance and one encounter
    car = torch.tensor([[2.0, 0.0]]); ds = pos[..., 0] - car[:, None, 0]
    cp = bh.critic_cols_plus(ds, live, 30.0, 3).view(3, 2)
    assert torch.allclose(cp[0], torch.tensor([0.1, 0.2])) and torch.allclose(cp[1], torch.tensor([1.0, 0.0]))
    # a second pass, closer: the newest encounter's smallest, two encounters
    _drive(bh, xs, pos, lambda car: (pos - car[:, None, :]).norm(dim=-1) - 0.45)
    assert float(bh.n_met[0, 0]) == 2.0 and abs(float(bh.last_clr[0, 0]) - (0.4 - 0.45)) < 1e-6
    # a box taken away forgets; a restart forgets everything
    _drive(bh, [9.0], pos, clr_fn, live=torch.tensor([[False, True]]))
    assert float(bh.n_met[0, 0]) == 0.0 and torch.isinf(bh.last_clr[0, 0])
    bh.reset_rows(torch.tensor([True]))
    assert float(bh.n_met.sum()) == 0.0 and torch.isinf(bh.last_clr).all() and torch.isinf(bh.cur_clr).all()


def _check(argv):
    with pytest.raises(SystemExit) as e:
        PR.main(["--name", "x"] + argv + ["--check-args"])
    return e.value.code


def test_recipes(capsys):
    allr = json.load(open(PR.RECIPES))
    for name in ("p1_base2", "p1_base2_enc"):
        assert name in allr and allr[name]["_doc"]
    base = ["--memory", "128", "--mem-front", "--box-range", "12"]
    assert _check(base + ["--recipe", "p1_base2_enc"]) == 0
    a = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["args"]
    assert (a["actor_enc"], a["critic_enc"], a["critic_head"], a["critic_plus"], a["enc_chunk"]) == ("res", "res", "res", True, 128)
    assert a["plan_start"] == "estimate" and a["prev_plan_in"] == "on"          # p1_base_est underneath
    assert _check(base + ["--recipe", "p1_base2"]) == 0
    a = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["args"]
    assert (a["actor_enc"], a["critic_enc"], a["critic_head"], a["critic_plus"]) == ("conv", "conv", "res", True)
    assert _check(base + ["--recipe", "p1_base_est"]) == 0
    a = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["args"]
    assert (a["actor_enc"], a["critic_enc"], a["critic_head"], a["critic_plus"], a["enc_chunk"]) == ("conv", "conv", "mlp", False, 0)
    # critic_plus reads the boxes along the track: without --box-range refused
    assert "critic_plus" in str(_check(["--memory", "128", "--mem-front", "--recipe", "p1_base2"]))


def test_recipe_net_refusals(tmp_path, capsys):
    allr = json.load(open(PR.RECIPES))
    bad = {**allr["p1_base"], "actor": allr["p1_base_est"]["actor"], "net": {"critic_head": "res", "critic_plus": True, "dropout": 0.1}}
    p = tmp_path / "bad.json"; p.write_text(json.dumps(bad))
    assert "unknown keys" in str(_check(["--memory", "128", "--mem-front", "--box-range", "12", "--recipe", str(p)]))
    bad["net"] = {"actor_scan_encoder": "transformer"}
    p.write_text(json.dumps(bad))
    assert "one of" in str(_check(["--memory", "128", "--mem-front", "--box-range", "12", "--recipe", str(p)]))
    # a fork across encoder kinds is refused before anything is built
    a = Actor2(BEAMS, memory=16, mem_front=True)
    ck = tmp_path / "conv.pt"
    torch.save({"actor": a.state_dict(), "critic": {}, "args": {"mem_front": True}, "beams": BEAMS}, ck)
    why = str(_check(["--memory", "16", "--mem-front", "--box-range", "12", "--init", str(ck), "--recipe", "p1_base2_enc"]))
    assert "scan encoder" in why and "train from scratch" in why
