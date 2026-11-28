"""critic 병목 검사 (오프라인, 정책 학습 아님). 구조 심사 2026-11-29.
기록 solo_ideal_s(이상 실행 + 학습 잡음) + solo_map(실차 방식)의 결정마다 학습과 같은 보상(바퀴 +1, 접촉 비용 x0.82, 세게 닿으면 그
결정에서 return 끝)으로 return G(gamma 0.995, lambda 1)를 계산하고, 후보 critic을 G에 지도학습해 따로 둔 세션에서 비교:
  rec      : 기록된 지금 critic 값 (hs43b u900, 학습 그대로)
  cur      : 지금과 같은 크기(338 -> 256 -> 256 -> 1, tanh)를 이 자료로 처음부터 (critic 인코더 특징은 고정)
  cur_ft   : 지금 critic 머리를 체크포인트에서 시작해 이 자료로 더 맞춤 (분포 차이 몫)
  big      : 잔차 MLP 1024 x 4 (LayerNorm, SiLU)
  big_plus : big + 특권 입력 추가(계획 10점의 벽·상자까지 참 여유, 지금 차의 참 여유, 앞 상자 2개의 지난 만남 결과·최소 여유·만난 횟수)
  quant    : big_plus 입력 + 분위수 32개 가치 (평균 = 분위수 평균, 위험 = 아래 10 % 평균)
지표: 전체 설명분산, 세게 닿기 0.3-1.5 s 전(과 1.6-3 s 전) 결정의 '잃은 return 중 값에 들어간 몫' =
  sum(V_대조 - V) / sum(G_대조 - G), 대조 = 같은 기록·같은 자리(트랙 따라 0.5 m 칸)에서 3 s 안에 세게 닿지 않은 결정, 그리고 AUC.
결과: /data/pm-arch-review-2026-11-29/critic_probe.json"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/data/pm-arch-review-2026-11-29/src/f1sim")
from geo import Field, to_frame, box_corners, fp_table

D = "/data/pm-arch-review-2026-11-29"
dev = torch.device("cuda")
assert "4070" in torch.cuda.get_device_name(0)
torch.manual_seed(0); np.random.seed(0)
GAMMA = 0.995
RECS = ["solo_ideal_s", "solo_map"]
CK = "/home/shchon11/f1sim_runs/pick_hs43b_u900/state_latest.pt"
EPOCHS = int(os.environ.get("EPOCHS", "30"))
FOLD = int(os.environ.get("FOLD", "0"))          # held-out sessions: b % 4 == FOLD
T_USE = 700                                     # decisions used: 12..700 (the return's tail past 120 s weighs <= 0.995^500 = 0.08)
ck = torch.load(CK, map_location="cpu", weights_only=False)
from f1sim.learn.plan_policy import Critic, RunningNorm

critic = Critic(1081, int(ck["priv_dim"]), state_dim=36).to(dev)
critic.load_state_dict(ck["critic"]); critic.eval()
an = RunningNorm(36); an.load_state_dict({k[5:]: v for k, v in ck["actor"].items() if k.startswith("norm.")}); an = an.to(dev)

rows = []          # per record dict of (T, B) arrays
for r in RECS:
    z = np.load(f"{D}/{r}.npz", allow_pickle=True); zs = np.load(f"{D}/{r}_scan.npz"); zm = np.load(f"{D}/{r}_mem.npz")
    zp = np.load(f"{D}/{r}_priv.npz"); lab = np.load(f"{D}/lab_{r}.npz")
    T, B = z["rs"].shape
    sc = torch.tensor(zs["scan"], device=dev)
    feat = torch.tensor(zm["feat"], device=dev).float()
    priv = torch.tensor(zp["priv"], device=dev).float(); val = torch.tensor(zp["value"], device=dev).float()
    # the raw state from the actor-normalised one (clipped at +-10 only far out)
    raw = feat[..., 256:] * torch.sqrt(an.var + 1e-8) + an.mean
    enc_c = torch.zeros(T, B, 256, device=dev); vchk = torch.zeros(T, B, device=dev)
    with torch.no_grad():
        for t in range(T):
            idx = [max(t - k, 0) for k in range(3)]
            x = torch.stack([sc[i] for i in idx], 1).float()
            enc_c[t] = critic.enc(x)
            vchk[t] = critic(x, raw[t], priv[t])
    err = (vchk[12:] - val[12:]).abs()
    print(r, "recomputed critic vs recorded: max", float(err.max()), "median", float(err.median()), flush=True)
    sn = critic.norm(torch.cat([raw, priv], -1))                       # (T, B, 82) the critic's own normalisation
    # rewards and the hard-contact cut
    rl = z["r_lap"].astype(np.float32); rc = z["r_con"].astype(np.float32)
    cnt = z["cnt"]                                                     # (T, B, 6) cumulative after each decision
    hard = np.diff(np.concatenate([np.zeros((1, B, 6), np.float32), cnt], 0), axis=0)[..., 3:6].sum(-1) > 0
    onset_prop = np.diff(np.concatenate([np.zeros((1, B, 6), np.float32), cnt], 0), axis=0)[..., 1] > 0
    rew = rl + rc
    G = np.zeros((T, B), np.float32)
    g = val[-1].cpu().numpy()
    for t in range(T - 1, -1, -1):
        g = rew[t] + GAMMA * np.where(hard[t], 0.0, g)
        G[t] = g
    rem = z["rem"][:T]
    # ---- extra privileged inputs (big_plus): true clearances of the plan's points and of the car, last encounters of boxes ahead
    F = Field(z, device=dev)
    pl = torch.tensor(z["pl"], device=dev).float()                     # (T, B, 10, 2)
    st = torch.tensor(z["st"][:T], device=dev).float()
    sid = torch.tensor(z["sid"][:T], device=dev).long(); bp = torch.tensor(z["pose"][:T], device=dev).float()
    keep = (sid >= 0).any(0).any(0); sid, bp = sid[..., keep], bp[:, :, keep]
    fpt = fp_table(z).to(dev); fp = fpt[sid.clamp_min(0)]
    hl, hw = fp[..., 0].abs().amax(-1), fp[..., 1].abs().amax(-1)       # (T, B, S)
    CAR_R = 0.155

    def box_dist(p):                                                   # p (T, B, n, 2) world -> (T, B, n) distance to nearest box surface
        dx = p[:, :, :, None, 0] - bp[:, :, None, :, 0]; dy = p[:, :, :, None, 1] - bp[:, :, None, :, 1]
        c, s_ = torch.cos(bp[..., 2])[:, :, None], torch.sin(bp[..., 2])[:, :, None]
        lx, ly = (dx * c + dy * s_).abs() - hl[:, :, None], (-dx * s_ + dy * c).abs() - hw[:, :, None]
        d = torch.sqrt(lx.clamp_min(0) ** 2 + ly.clamp_min(0) ** 2) + torch.minimum(torch.maximum(lx, ly), torch.zeros_like(lx))
        d = torch.where((sid >= 0)[:, :, None, :], d, torch.full_like(d, 9.0))
        return d.min(-1)[0]
    pw = F.sample(pl) - CAR_R                                          # wall clearance at the plan points
    pb = box_dist(pl) - CAR_R
    cw = F.sample(st[..., :2]) - CAR_R; cb = box_dist(st[:, :, None, :2])[..., 0] - CAR_R
    pm = torch.minimum(pw, pb)
    ex1 = torch.stack([pw.min(-1)[0], pb.min(-1)[0], pm.min(-1)[0], pm.argmin(-1).float() / 10.0, pm[..., 2], pm[..., 4], pm[..., 9],
                       cw, cb], -1).clamp(-1.0, 3.0)
    # encounters: a box is passed when its centre crosses x = 0 in the car's frame (with |y| < 2 m); per pass the min clearance
    # (car centre to box surface - car radius) over the 1.5 s before and whether a prop contact began then
    ctr = torch.tensor(lab["box_ctr"], device=dev).float()            # (T, B, S, 2)
    S = ctr.shape[2]
    dcar = box_dist_all = None
    dx = st[:, :, None, 0] - bp[..., 0]; dy = st[:, :, None, 1] - bp[..., 1]
    c, s_ = torch.cos(bp[..., 2]), torch.sin(bp[..., 2])
    lx, ly = (dx * c + dy * s_).abs() - hl, (-dx * s_ + dy * c).abs() - hw
    dper = (torch.sqrt(lx.clamp_min(0) ** 2 + ly.clamp_min(0) ** 2) + torch.minimum(torch.maximum(lx, ly), torch.zeros_like(lx)) - CAR_R).cpu().numpy()
    ctr_np = ctr.cpu().numpy()
    last_hit = np.zeros((T, B, S), np.float32); last_clr = np.full((T, B, S), 1.0, np.float32); n_pass = np.zeros((T, B, S), np.float32)
    for b in range(B):
        lh = np.zeros(S); lc = np.ones(S); npass = np.zeros(S); t_last = np.full(S, -99)
        for t in range(T):
            last_hit[t, b] = lh; last_clr[t, b] = lc; n_pass[t, b] = npass
            if t == 0:
                continue
            crossed = (ctr_np[t - 1, b, :, 0] > 0) & (ctr_np[t, b, :, 0] <= 0) & (np.abs(ctr_np[t, b, :, 1]) < 2.0)
            for j in np.nonzero(crossed)[0]:
                t0_ = max(0, t - 15)
                lc[j] = float(dper[t0_:t + 3, b, j].min()); lh[j] = float(onset_prop[t0_:t + 3, b].any() and lc[j] < 0.03)
                npass[j] += 1
    # the two boxes ahead (centre x in 0..12 m, |y| < 2.5): their last encounter's result, clearance, passes; ordered by distance
    key = np.where((ctr_np[..., 0] > 0) & (ctr_np[..., 0] < 12) & (np.abs(ctr_np[..., 1]) < 2.5), ctr_np[..., 0], 99.0)
    order = np.argsort(key, -1)[..., :2]
    ex2 = []
    for q in range(2):
        j = order[..., q]
        has = np.take_along_axis(key, j[..., None], -1)[..., 0] < 99
        f = lambda a: np.where(has, np.take_along_axis(a, j[..., None], -1)[..., 0], 0.0)
        ex2 += [has.astype(np.float32), f(ctr_np[..., 0]) / 12.0, f(ctr_np[..., 1]) / 2.5, f(last_hit), np.clip(f(last_clr), -0.5, 1.0),
                np.minimum(f(n_pass), 5) / 5.0]
    ex2 = torch.tensor(np.stack(ex2, -1), device=dev).float()
    extra = torch.cat([ex1, ex2], -1)
    rows.append(dict(name=r, T=T, B=B, enc=enc_c, sn=sn, val=val, G=torch.tensor(G, device=dev), hard=hard, rem=rem,
                     extra=extra, rec=r))
    n_h = int(hard[12:T_USE].sum())
    print(r, "hard contacts in decisions 12..%d:" % T_USE, n_h, "| return mean", float(G[12:T_USE].mean()), flush=True)

E = rows[0]["extra"].shape[-1]


class Res(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n = nn.LayerNorm(d); self.a = nn.Linear(d, 4 * d // 4 * 1); self.b = nn.Linear(4 * d // 4 * 1, d)

    def forward(self, x):
        return x + self.b(Fn.silu(self.a(self.n(x))))


class BigV(nn.Module):
    def __init__(self, d_in, d_out=1, h=1024, n=4):
        super().__init__()
        self.inp = nn.Linear(d_in, h); self.blocks = nn.Sequential(*[Res(h) for _ in range(n)]); self.n = nn.LayerNorm(h)
        self.out = nn.Linear(h, d_out)

    def forward(self, x):
        return self.out(self.n(self.blocks(self.inp(x))))


class CurV(nn.Module):
    def __init__(self, d_in, h=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_in, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))

    def forward(self, x):
        return self.mlp(x)


def gather(rowset, split):
    X, Xe, Y, info = [], [], [], []
    for ri, R in enumerate(rowset):
        T, B = R["T"], R["B"]
        bsel = np.array([b for b in range(B) if (b % 4 == FOLD) == (split == "test")])
        tt, bb = np.meshgrid(np.arange(12, T_USE), bsel, indexing="ij")
        tt, bb = tt.ravel(), bb.ravel()
        ti, bi = torch.tensor(tt, device=dev), torch.tensor(bb, device=dev)
        X.append(torch.cat([R["enc"][ti, bi], R["sn"][ti, bi]], -1)); Xe.append(R["extra"][ti, bi]); Y.append(R["G"][ti, bi])
        info.append(np.stack([np.full(len(tt), ri), tt, bb], 1))
    return torch.cat(X), torch.cat(Xe), torch.cat(Y), np.concatenate(info)


Xtr, Etr, Ytr, Itr = gather(rows, "train"); Xte, Ete, Yte, Ite = gather(rows, "test")
mx, sx = Etr.mean(0), Etr.std(0).clamp_min(1e-3)
Etr_n, Ete_n = (Etr - mx) / sx, (Ete - mx) / sx
ymu = float(Ytr.mean())
print("train", len(Ytr), "test", len(Yte), flush=True)
NQ = 32
TAU = (torch.arange(NQ, device=dev).float() + 0.5) / NQ


def train(kind):
    plus = kind in ("big_plus", "quant")
    d_in = Xtr.shape[1] + (E if plus else 0)
    if kind in ("cur", "cur_ft"):
        net = CurV(d_in).to(dev)
        if kind == "cur_ft":
            net.mlp.load_state_dict(critic.mlp.state_dict())
    else:
        net = BigV(d_in, NQ if kind == "quant" else 1).to(dev)
    lr = 3e-4 if kind != "cur_ft" else 1e-4
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    BS = 1024
    steps = EPOCHS * (len(Ytr) // BS)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    Xa = torch.cat([Xtr, Etr_n], 1) if plus else Xtr
    t0 = time.time()
    for ep in range(EPOCHS):
        perm = torch.randperm(len(Ytr), device=dev)
        for i in range(0, len(perm) - BS + 1, BS):
            ix = perm[i:i + BS]
            out = net(Xa[ix])
            y = Ytr[ix]
            if kind == "quant":
                u = y[:, None] - out                                      # quantile Huber (QR-DQN)
                hub = torch.where(u.abs() <= 0.1, 0.5 * u ** 2 / 0.1, u.abs() - 0.05)
                loss = ((TAU[None] - (u < 0).float()).abs() * hub).mean()
            else:
                pred = out[:, 0] if kind not in ("cur", "cur_ft") else out[:, 0]
                loss = Fn.mse_loss(pred, y - (ymu if kind not in ("cur", "cur_ft") else 0.0))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad():
        Xb = torch.cat([Xte, Ete_n], 1) if plus else Xte
        o = torch.cat([net(Xb[i:i + 8192]) for i in range(0, len(Xb), 8192)])
        if kind == "quant":
            mean = o.mean(1); risk = o.sort(1)[0][:, :NQ // 10].mean(1)
            return mean.cpu().numpy(), risk.cpu().numpy(), time.time() - t0
        v = o[:, 0] + (ymu if kind not in ("cur", "cur_ft") else 0.0)
        return v.cpu().numpy(), None, time.time() - t0


# ---- metrics on the test split
Ynp = Yte.cpu().numpy()
recv = np.array([0.0] * len(Ite), np.float32)
for ri in range(len(rows)):
    m = Ite[:, 0] == ri
    recv[m] = rows[ri]["val"].cpu().numpy()[Ite[m, 1], Ite[m, 2]]
# pre-hit windows and controls
hard_te = np.zeros(len(Ite), bool); lead = np.full(len(Ite), -1); locb = np.zeros(len(Ite), np.int64); ctrl = np.zeros(len(Ite), bool)
pos = {(int(a), int(b), int(c)): i for i, (a, b, c) in enumerate(Ite)}
for ri, R in enumerate(rows):
    hd = R["hard"]
    for b in range(R["B"]):
        if b % 4 != FOLD:
            continue
        th = np.nonzero(hd[:, b])[0]
        nxt = np.full(R["T"], 10 ** 6)                                  # decisions to the next hard contact
        last = 10 ** 6
        for t in range(R["T"] - 1, -1, -1):
            if hd[t, b]:
                last = t
            nxt[t] = last - t
        for t in range(12, T_USE):
            i = pos[(ri, t, b)]
            lead[i] = nxt[t] if nxt[t] < 10 ** 6 else -1
            ctrl[i] = nxt[t] > 30
        rm = R["rem"][:, b]
        for t in range(12, T_USE):
            i = pos[(ri, t, b)]
            locb[i] = ri * 100000 + int(np.nan_to_num(rm[t], nan=0.0) / 0.5)


def window_stats(V, score=None):
    """fraction of the lost return the values hold, by lead time; AUC of (V_ctrl(place) - V) for pre-hit vs control"""
    out = {}
    # control means per place bin
    from collections import defaultdict
    sG, sV, n = defaultdict(float), defaultdict(float), defaultdict(int)
    for i in np.nonzero(ctrl)[0]:
        k = locb[i]; sG[k] += Ynp[i]; sV[k] += V[i]; n[k] += 1
    for lo, hi in ((0, 2), (3, 6), (7, 10), (11, 15), (16, 30)):
        sel = np.nonzero((lead >= lo) & (lead <= hi))[0]
        dG = dV = 0.0; m = 0
        for i in sel:
            k = locb[i]
            if n[k] >= 5:
                dG += sG[k] / n[k] - Ynp[i]; dV += sV[k] / n[k] - V[i]; m += 1
        out[f"{lo / 10:.1f}-{hi / 10:.1f}s"] = {"n": m, "lost_G": dG / max(m, 1), "lost_V": dV / max(m, 1), "frac": dV / dG if abs(dG) > 1e-9 else None}
    # AUC: pre-hit 0.3-1.5 s vs controls, score = V_ctrl(place) - V (or risk)
    sc = V if score is None else score
    sS = defaultdict(float)
    for i in np.nonzero(ctrl)[0]:
        sS[locb[i]] += sc[i]
    pre = np.nonzero((lead >= 3) & (lead <= 15))[0]; cc = np.nonzero(ctrl)[0]
    s1 = [sS[locb[i]] / n[locb[i]] - sc[i] for i in pre if n[locb[i]] >= 5]
    s0 = [sS[locb[i]] / n[locb[i]] - sc[i] for i in cc if n[locb[i]] >= 5]
    s = np.array(s1 + s0); l = np.array([1] * len(s1) + [0] * len(s0))
    o = np.argsort(s); r = np.empty(len(o)); r[o] = np.arange(1, len(o) + 1)
    out["auc_pre_0.3-1.5s"] = float((r[l > 0].sum() - len(s1) * (len(s1) + 1) / 2) / max(len(s1) * len(s0), 1))
    return out


def ev(V):
    return float(1.0 - np.var(Ynp - V) / np.var(Ynp))


RES = {"n_train": int(len(Ytr)), "n_test": int(len(Yte)), "hard_test_events": int(sum(rows[ri]["hard"][12:T_USE, FOLD::4].sum() for ri in range(len(rows)))),
       "pre_hit_test_decisions_0.3-1.5": int(((lead >= 3) & (lead <= 15)).sum()), "models": {}}
RES["models"]["rec"] = {"ev": ev(recv), "win": window_stats(recv)}
print("rec", RES["models"]["rec"], flush=True)
PRED = {"rec": recv}
for kind_s in [f"{k}@{sd}" for sd in range(int(os.environ.get("SEEDS", "1"))) for k in ("cur", "cur_ft", "big", "big_plus", "quant")]:
    kind, sd_ = kind_s.split("@"); torch.manual_seed(int(sd_))
    V, risk, secs = train(kind)
    PRED[kind_s] = V
    if risk is not None:
        PRED[kind_s + "_risk"] = risk
    r_ = {"ev": ev(V), "win": window_stats(V), "train_s": secs}
    if risk is not None:
        r_["win_risk"] = window_stats(V, risk)
    RES["models"][kind_s] = r_
    print(kind_s, json.dumps(r_), flush=True)
json.dump(RES, open(f"{D}/critic_probe_f{FOLD}.json", "w"), indent=1)
np.savez(f"{D}/critic_pred_f{FOLD}.npz", Y=Ynp, lead=lead, locb=locb, ctrl=ctrl, ite=Ite, **PRED)
print("saved", flush=True)
