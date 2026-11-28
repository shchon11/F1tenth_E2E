"""표현 병목 검사 (진단용 지도학습만, 정책 학습 아님). 구조 심사 2026-11-29.
python probe_run.py TASK MODEL N EPOCHS [TAG]
  TASK  solo (기록 solo_ideal_s + solo_map: 상자·벽·곡률) | race (race_ideal: 상대 차)
  MODEL frozen_lin | frozen_mlp | frozen_mem (고정된 정책 인코더 특징 [+ GRU 상태]) | frozen_hs (hs43b 인코더를 스캔에 다시 돌림, 고정)
        same (지금 인코더 구조를 처음부터) | deep (깊은 1D CNN) | tf (빔 묶음 트랜스포머) | bev (차 기준 격자 2D CNN, 지난 장은 참 자세로 옮김)
  N     스캔 장수 (0.1 s 간격; frozen_*는 정책과 같이 3)
나눔: 세션 b % 4 == 0 을 따로 둠(상자 배치 기준으로도 따로 -- 세션 i = 배치 i). 결과: /data/pm-arch-review-2026-11-29/probe/TAG.json"""
import json, os, sys, time, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_models import Probe, ScanEncoderSame, DeepCNN1D, BeamTransformer, BEVCNN, rasterise, MidCNN1D

D = "/data/pm-arch-review-2026-11-29"
task, model_name, N, EPOCHS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
TAG = sys.argv[5] if len(sys.argv) > 5 else f"{task}_{model_name}_n{N}"
os.makedirs(f"{D}/probe", exist_ok=True)
dev = torch.device("cuda")
assert "4070" in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0)
torch.manual_seed(0); np.random.seed(0)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
RECS = ["solo_ideal_s", "solo_map"] if task == "solo" else os.environ.get("RACE_RECS", "race_ideal").split(",")
RACE_NEAR = os.environ.get("RACE_NEAR", "") == "1"         # race: only decisions with the other car within 12 m (opp_near)

# ---------------- data (records side by side along the car axis)
def cat_b(arrs):
    return np.concatenate(arrs, 1)

sc, ft, mm, st, mt, lab = [], [], [], [], [], []
for r in RECS:
    zs = np.load(f"{D}/{r}_scan.npz"); zm = np.load(f"{D}/{r}_mem.npz"); z = np.load(f"{D}/{r}.npz", allow_pickle=True)
    sc.append(zs["scan"]); ft.append(zm["feat"]); mm.append(zm["mem"]); st.append(z["st"]); mt.append(np.repeat(zs["mount"][None], 1, 0))
    lab.append(dict(np.load(f"{D}/lab_{r}.npz")))
    angles = zs["angles"]
SC = torch.tensor(cat_b(sc), device=dev)                 # (T, Btot, beams) half, /range_max
FT = torch.tensor(cat_b(ft), device=dev)                 # (T, Btot, 292) half
MM = torch.tensor(cat_b(mm), device=dev)
ST = torch.tensor(cat_b(st), device=dev).float()         # (T+1, Btot, 4)
MT = torch.tensor(np.concatenate([m[0] for m in mt], 0), device=dev).float()   # (Btot, 3)
ANG = torch.tensor(angles, device=dev).float()
T, Bt, NB = SC.shape
Bper = [s.shape[1] for s in sc]
L = {k: cat_b([l[k] for l in lab]) if lab[0][k].ndim >= 2 and lab[0][k].shape[0] == T else None for k in lab[0]}
for k in ("path_w", "path_k"):
    L[k] = np.concatenate([l[k] for l in lab], 2)        # (4, T, Btot)
sess = np.concatenate([np.arange(b) for b in Bper])        # session index within its record (= the box layout)
print(task, model_name, "N", N, "T", T, "B", Bt, flush=True)

# ---------------- targets
REG, CLS = [], []                                          # (name, (T, B) values, (T, B) mask, unit)
if task == "solo":
    for d in (2, 4, 6, 8):
        on = L[f"box_on{d}"].astype(bool)
        for q in ("xn", "yl", "yr"):
            REG.append((f"box{d}_{q}", L[f"box_{q}{d}"], on))
        CLS.append((f"box{d}_on", on.astype(np.float32), np.ones_like(on)))
    allm = np.ones((T, Bt), bool)
    REG += [("wall_l0", L["wall_l0"], allm), ("wall_r0", L["wall_r0"], allm), ("wall_fwd", L["wall_fwd"], allm),
            ("path_wmin", L["path_wmin"], np.isfinite(L["path_wmin"]))]
    for i, s in enumerate((2, 4, 6, 8)):
        REG.append((f"path_w{s}", L["path_w"][i], np.isfinite(L["path_w"][i])))
        REG.append((f"path_k{s}", L["path_k"][i], np.isfinite(L["path_k"][i])))
else:
    on = L["opp_on"].astype(bool); ok5 = on & L["opp_ok5"].astype(bool)
    xy, v, f5 = L["opp_xy"], L["opp_v"], L["opp_f5"]
    REG += [("opp_x", xy[..., 0], on), ("opp_y", xy[..., 1], on), ("opp_vx", v[..., 0], on), ("opp_vy", v[..., 1], on),
            ("opp_f5x", f5[..., 0], ok5), ("opp_f5y", f5[..., 1], ok5)]
    CLS.append(("opp_on", on.astype(np.float32), np.ones_like(on)))
    DIST = np.linalg.norm(xy, axis=-1)
names = [r[0] for r in REG] + [c[0] for c in CLS]
Y = torch.tensor(np.stack([np.nan_to_num(r[1]) for r in REG] + [c[1] for c in CLS], -1), device=dev).float()   # (T, B, K)
M = torch.tensor(np.stack([r[2] for r in REG] + [c[2] for c in CLS], -1), device=dev).bool()
NR = len(REG)

ok = L["ok"].astype(bool).copy()
if task == "race" and RACE_NEAR:
    ok &= L["opp_near"].astype(bool)
ok[:max(N, 3) + 10] = False
test_b = (sess % 4 == 0)
tt, bb = np.nonzero(ok)
is_test = test_b[bb]
tr_idx = np.stack([tt[~is_test], bb[~is_test]], 1); te_idx = np.stack([tt[is_test], bb[is_test]], 1)
print("samples train", len(tr_idx), "test", len(te_idx), flush=True)
tr_t = torch.tensor(tr_idx, device=dev).long(); te_t = torch.tensor(te_idx, device=dev).long()
# standardise the regression targets on the train split
Ytr, Mtr = Y[tr_t[:, 0], tr_t[:, 1]], M[tr_t[:, 0], tr_t[:, 1]]
mu = torch.zeros(Y.shape[-1], device=dev); sd = torch.ones(Y.shape[-1], device=dev)
for k in range(NR):
    v_ = Ytr[Mtr[:, k], k]
    mu[k], sd[k] = v_.mean(), v_.std().clamp_min(1e-3)
pos_w = torch.ones(Y.shape[-1] - NR, device=dev)
for j in range(Y.shape[-1] - NR):
    p = Ytr[:, NR + j].mean().clamp(1e-3, 1 - 1e-3); pos_w[j] = ((1 - p) / p).sqrt()      # moderate re-weighting of rare classes


# ---------------- inputs
def scans_of(idx, n):
    t, b = idx[:, 0], idx[:, 1]
    return torch.stack([SC[t - k, b] for k in range(n)], 1).float()       # (n, N, beams), newest first


def bev_of(idx, n):
    t, b = idx[:, 0], idx[:, 1]
    r = scans_of(idx, n) * 10.0
    valid = r < 9.99
    mx, my, myaw = MT[b, 0][:, None, None], MT[b, 1][:, None, None], MT[b, 2][:, None, None]
    a = ANG[None, None, :] + myaw
    px, py = mx + r * torch.cos(a), my + r * torch.sin(a)               # each scan in its own car frame (t - k)
    P0 = ST[t, b, :3]
    out = []
    for k in range(n):
        Pk = ST[t - k, b, :3]
        ck, sk = torch.cos(Pk[:, 2])[:, None], torch.sin(Pk[:, 2])[:, None]
        wx = Pk[:, 0:1] + px[:, k] * ck - py[:, k] * sk; wy = Pk[:, 1:2] + px[:, k] * sk + py[:, k] * ck
        c0, s0 = torch.cos(P0[:, 2])[:, None], torch.sin(P0[:, 2])[:, None]
        dx, dy = wx - P0[:, 0:1], wy - P0[:, 1:2]
        out.append(torch.stack([dx * c0 + dy * s0, -dx * s0 + dy * c0], -1))
    return rasterise(torch.stack(out, 1), valid)


class FrozenEnc(nn.Module):
    def __init__(self, ck_path):
        super().__init__()
        from probe_models import ScanEncoderSame
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        self.e = ScanEncoderSame(3)
        self.e.load_state_dict({k[4:]: v for k, v in ck["actor"].items() if k.startswith("enc.")})
        for p in self.e.parameters():
            p.requires_grad_(False)
        self.out_dim = 256

    def forward(self, x):
        with torch.no_grad():
            return self.e(x)


d_state = 36
d_extra = 0
enc = None
if model_name == "frozen_lin" or model_name == "frozen_mlp":
    d_extra = 256
elif model_name == "frozen_mem":
    d_extra = 256 + 128
elif model_name == "frozen_hs":
    enc = FrozenEnc("/home/shchon11/f1sim_runs/pick_hs43b_u900/state_latest.pt"); assert N == 3
elif model_name == "same":
    enc = ScanEncoderSame(N)
elif model_name == "deep":
    enc = DeepCNN1D(N)
elif model_name == "mid":
    enc = MidCNN1D(N)
elif model_name == "lite":
    enc = DeepCNN1D(N, out=256, widths=(32, 64, 64, 128, 128), blocks=1)
elif model_name == "tf":
    enc = BeamTransformer(N)
elif model_name == "bev":
    enc = BEVCNN(N)
else:
    raise SystemExit(model_name)
net = Probe(enc, d_state, d_extra, Y.shape[-1], linear=(model_name == "frozen_lin")).to(dev)
n_par = sum(p.numel() for p in net.parameters() if p.requires_grad)
n_enc = sum(p.numel() for p in enc.parameters()) if enc is not None else 0
print("params trainable", n_par, "encoder", n_enc, flush=True)


def inputs(idx):
    t, b = idx[:, 0], idx[:, 1]
    state = FT[t, b, 256:].float()
    extra = None
    if model_name in ("frozen_lin", "frozen_mlp"):
        extra = FT[t, b, :256].float()
    elif model_name == "frozen_mem":
        extra = torch.cat([FT[t, b, :256].float(), MM[t, b].float()], 1)
    if enc is None:
        x = None
    elif model_name == "bev":
        x = bev_of(idx, N)
    else:
        x = scans_of(idx, N)
    return x, state, extra


def loss_of(out, y, m):
    yr = (y[:, :NR] - mu[:NR]) / sd[:NR]
    lr = Fn.huber_loss(out[:, :NR].float(), yr, reduction="none", delta=1.0)
    mr = m[:, :NR].float()
    l_reg = (lr * mr).sum(0) / mr.sum(0).clamp_min(1.0)
    lc = Fn.binary_cross_entropy_with_logits(out[:, NR:].float(), y[:, NR:], reduction="none", pos_weight=pos_w)
    return torch.cat([l_reg, lc.mean(0)]).mean()


BS = 256
lr0 = 5e-4 if model_name == "tf" else 1e-3
opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr0, weight_decay=1e-4)
steps = EPOCHS * (len(tr_idx) // BS)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr0, total_steps=steps, pct_start=0.1)


def auc(score, lab):
    o = np.argsort(score); r = np.empty(len(o)); r[o] = np.arange(1, len(o) + 1)
    n1 = lab.sum(); n0 = len(lab) - n1
    return float((r[lab > 0].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


@torch.no_grad()
def evaluate(idx_t, max_n=None):
    net.eval()
    if max_n is not None and len(idx_t) > max_n:
        idx_t = idx_t[torch.randperm(len(idx_t), device=dev)[:max_n]]
    outs, ys, ms = [], [], []
    for i in range(0, len(idx_t), 1024):
        ix = idx_t[i:i + 1024]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = net(*inputs(ix))
        outs.append(o.float()); ys.append(Y[ix[:, 0], ix[:, 1]]); ms.append(M[ix[:, 0], ix[:, 1]])
    o = torch.cat(outs); y = torch.cat(ys); m = torch.cat(ms)
    pred = o[:, :NR] * sd[:NR] + mu[:NR]
    res = {}
    err_all = (pred - y[:, :NR]).abs().cpu().numpy(); m_np = m.cpu().numpy(); y_np = y.cpu().numpy()
    for k in range(NR):
        e = err_all[m_np[:, k], k]
        base = np.abs(y_np[m_np[:, k], k] - float(mu[k]))           # predicting the mean
        res[names[k]] = {"n": int(len(e)), "med": float(np.median(e)) if len(e) else None, "p90": float(np.percentile(e, 90)) if len(e) else None,
                         "mae": float(e.mean()) if len(e) else None, "base_med": float(np.median(base)) if len(e) else None}
    for j in range(Y.shape[-1] - NR):
        k = NR + j
        res[names[k]] = {"auc": auc(o[:, k].cpu().numpy(), y_np[:, k]), "pos": float(y_np[:, k].mean())}
    if task == "race":                                              # by distance now
        ix_np = idx_t.cpu().numpy(); dist = DIST[ix_np[:, 0], ix_np[:, 1]]
        for lo, hi in ((1, 3), (3, 5), (5, 7), (7, 10)):
            sel = (dist >= lo) & (dist < hi)
            for nm in ("opp_x", "opp_y", "opp_vx", "opp_vy", "opp_f5x", "opp_f5y"):
                k = names.index(nm); mk = m_np[:, k] & sel
                e = err_all[mk, k]
                res[f"{nm}@{lo}-{hi}m"] = {"n": int(mk.sum()), "med": float(np.median(e)) if len(e) else None,
                                            "p90": float(np.percentile(e, 90)) if len(e) else None}
            k1, k2 = names.index("opp_f5x"), names.index("opp_f5y")
            mk = m_np[:, k1] & sel
            e2 = np.hypot(pred[:, k1].cpu().numpy() - y_np[:, k1], pred[:, k2].cpu().numpy() - y_np[:, k2])[mk]
            res[f"opp_f5_dist@{lo}-{hi}m"] = {"n": int(mk.sum()), "med": float(np.median(e2)) if len(e2) else None,
                                               "p90": float(np.percentile(e2, 90)) if len(e2) else None}
            k1, k2 = names.index("opp_vx"), names.index("opp_vy")
            mk = m_np[:, k1] & sel
            e2 = np.hypot(pred[:, k1].cpu().numpy() - y_np[:, k1], pred[:, k2].cpu().numpy() - y_np[:, k2])[mk]
            res[f"opp_v_norm@{lo}-{hi}m"] = {"n": int(mk.sum()), "med": float(np.median(e2)) if len(e2) else None,
                                              "p90": float(np.percentile(e2, 90)) if len(e2) else None}
    net.train()
    return res


t0 = time.time()
hist = []
step = 0
for ep in range(EPOCHS):
    perm = torch.randperm(len(tr_t), device=dev)
    tot = 0.0; nb = 0
    for i in range(0, len(perm) - BS + 1, BS):
        ix = tr_t[perm[i:i + BS]]
        x, s, e = inputs(ix)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x, s, e)
        loss = loss_of(out, Y[ix[:, 0], ix[:, 1]], M[ix[:, 0], ix[:, 1]])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step < steps - 1:
            sch.step()
        step += 1
        tot += float(loss); nb += 1
    ev = evaluate(te_t, 20000)
    key = "box8_yl" if task == "solo" else "opp_f5y"
    hist.append({"ep": ep, "loss": tot / max(nb, 1), key: ev[key]["med"], "t": time.time() - t0})
    print(f"ep {ep} loss {tot / max(nb, 1):.4f} {key} med {ev[key]['med']:.3f} ({time.time() - t0:.0f} s)", flush=True)
res_te = evaluate(te_t)
res_tr = evaluate(tr_t, 30000)
json.dump({"task": task, "model": model_name, "N": N, "epochs": EPOCHS, "params_trainable": n_par, "params_encoder": n_enc,
           "train_s": time.time() - t0, "n_train": len(tr_idx), "n_test": len(te_idx), "test": res_te, "train": res_tr, "hist": hist},
          open(f"{D}/probe/{TAG}.json", "w"), indent=1)
print("saved", TAG, f"{time.time() - t0:.0f} s", flush=True)
for k in names:
    r = res_te[k]
    print(f"  {k:12s} " + (f"med {r['med']:.3f} p90 {r['p90']:.3f} (mean-pred {r['base_med']:.3f}) n {r['n']}" if "med" in r and r["med"] is not None else f"auc {r.get('auc', float('nan')):.3f}"), flush=True)
