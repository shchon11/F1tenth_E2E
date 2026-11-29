"""Default-path regression of the 3D LiDAR input change (2026-11-29): an existing checkpoint's actor and critic, loaded by the
code on PYTHONPATH, on fixed inputs (seeded scans, states, memory states, privileged inputs) -- run once with the code before
and once after, then `compare`: every output must be bit-identical.

  PYTHONPATH=<code> python ck_regress.py run CK OUT.pt
  python ck_regress.py compare A.pt B.pt"""
import sys

import torch


def run(ck_path, out):
    from f1sim.learn.plan_policy import N_SCANS, load_actor2, load_critic
    torch.set_num_threads(2)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    a = load_actor2(ck, "cpu", check_mount=False)
    s_dim = int(ck["actor"]["norm.mean"].numel())
    c_state = int(ck["critic"]["norm.mean"].numel()) - int(ck["priv_dim"])
    c = load_critic(ck, "cpu", c_state)
    g = torch.Generator().manual_seed(1129)
    n = 64
    beams = int(ck["beams"])
    scans = torch.rand(n, N_SCANS, beams, generator=g)
    scans[:, :, ::37] = 1.0
    st = torch.randn(n, s_dim, generator=g)
    h = torch.randn(n, a.memory, generator=g) * 0.3 if a.memory else None
    pv = torch.randn(n, int(ck["priv_dim"]), generator=g)
    cs = torch.randn(n, c_state, generator=g)
    with torch.no_grad():
        mean, log_std, v_hat = a(scans, st, h)
        res = {"mean": mean, "log_std": log_std, "v_hat": v_hat, "value": c(scans, cs, pv),
               "enc": a.enc(scans), "h_out": a.h_out if a.memory else torch.zeros(0)}
    torch.save(res, out)
    print(ck_path, {k: tuple(v.shape) for k, v in res.items()})


def compare(pa, pb):
    a, b = torch.load(pa), torch.load(pb)
    same = {k: bool(torch.equal(a[k], b[k])) for k in a}
    print(same, "BIT_EXACT" if all(same.values()) and set(a) == set(b) else "DIFFERENT")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        compare(sys.argv[2], sys.argv[3])
