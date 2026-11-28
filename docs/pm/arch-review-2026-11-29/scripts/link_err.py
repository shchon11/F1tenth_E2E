"""표현 오차와 박음의 연결 (CPU, 학습 없음 -- 진단용 읽어내기만). 구조 심사 2026-11-29.
지금 정책의 고정 특징(스캔 인코더 256 + 정규화한 상태 36)에서 상자 옆 끝(왼·오른)을 맞히는 작은 MLP를 세션 4겹으로 따로 맞춰,
모든 결정의 '겹 밖' 예측 오차를 얻고, 상자 접근을 결과(세게 / 스침 / 깨끗)로 나눠 2-6 m 앞에서의 옆 끝 오차를 비교.
결과: /data/pm-arch-review-2026-11-29/link_err.json"""
import json
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(4); torch.manual_seed(0)
D = "/data/pm-arch-review-2026-11-29"
RECS = ["solo_ideal_s", "solo_map"]
BINS = (2, 4, 6)
X, Y, M, META = [], [], [], []
for ri, r in enumerate(RECS):
    f = np.load(f"{D}/{r}_mem.npz")["feat"].astype(np.float32)          # (T, B, 292)
    L = np.load(f"{D}/lab_{r}.npz")
    T, B = L["ok"].shape
    ys, ms = [], []
    for d in BINS:
        on = L[f"box_on{d}"].astype(bool)
        ys += [L[f"box_yl{d}"], L[f"box_yr{d}"]]; ms += [on, on]
    y = np.stack(ys, -1); m = np.stack(ms, -1) & L["ok"][..., None]
    tt, bb = np.nonzero(L["ok"])
    X.append(f[tt, bb]); Y.append(y[tt, bb]); M.append(m[tt, bb])
    META.append(np.stack([np.full(len(tt), ri), tt, bb], 1))
X, Y, M, META = (np.concatenate(a) for a in (X, Y, M, META))
Xt, Yt, Mt = torch.tensor(X), torch.tensor(np.nan_to_num(Y)).float(), torch.tensor(M)
mu = (Yt * Mt).sum(0) / Mt.sum(0); sd = torch.sqrt((((Yt - mu) ** 2) * Mt).sum(0) / Mt.sum(0))
pred = np.zeros_like(Y, dtype=np.float32)
for fold in range(4):
    te = META[:, 2] % 4 == fold
    net = nn.Sequential(nn.Linear(292, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, Y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    tri = np.nonzero(~te)[0]
    for ep in range(6):
        perm = np.random.default_rng(ep).permutation(tri)
        for i in range(0, len(perm) - 511, 512):
            ix = perm[i:i + 512]
            out = net(Xt[ix])
            l = ((nn.functional.huber_loss(out, (Yt[ix] - mu) / sd, reduction="none")) * Mt[ix]).sum() / Mt[ix].sum().clamp_min(1)
            opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad():
        pred[te] = (net(Xt[te]) * sd + mu).numpy()
    print("fold", fold, flush=True)
err = np.abs(pred - np.nan_to_num(Y))                                  # (N, 6)
# approaches and their outcomes (as output_head.py)
res = {}
key = {(int(a), int(b), int(c)): i for i, (a, b, c) in enumerate(META)}
rows = {"hard": [], "graze": [], "clean": []}
for ri, r in enumerate(RECS):
    z = np.load(f"{D}/{r}.npz", allow_pickle=True); L = np.load(f"{D}/lab_{r}.npz")
    T, B = L["ok"].shape
    ctr = L["box_ctr"]; S = ctr.shape[2]
    dcnt = np.diff(np.concatenate([np.zeros((1, B, 6)), z["cnt"]], 0), axis=0)
    on_p, hard_p = dcnt[..., 1] > 0, dcnt[..., 4] > 0
    for b in range(B):
        for j in range(S):
            x = ctr[:, b, j, 0]; y = ctr[:, b, j, 1]
            near = (x > 0.3) & (x < 7.0) & (np.abs(y) < 2.0)
            t = 0
            while t < T:
                if not near[t]:
                    t += 1; continue
                t1 = t
                while t1 < T and near[t1]:
                    t1 += 1
                tw = slice(t, min(T, t1 + 6))
                close = (np.abs(ctr[tw, b, j, 0]) < 0.8) & (np.abs(ctr[tw, b, j, 1]) < 0.8)
                oc = "hard" if (hard_p[tw, b] & close).any() else ("graze" if (on_p[tw, b] & close).any() else "clean")
                for tt in range(t, t1):
                    k = key.get((ri, tt, b))
                    if k is None:
                        continue
                    for bi, d in enumerate(BINS):
                        if L[f"box_on{d}"][tt, b] and int(L[f"box_j{d}"][tt, b]) == j:
                            rows[oc].append((d, 0.5 * (err[k, 2 * bi] + err[k, 2 * bi + 1])))
                t = t1
for oc, v in rows.items():
    v = np.array(v) if v else np.zeros((0, 2))
    res[oc] = {f"{d}m": {"n": int((v[:, 0] == d).sum()), "med_cm": float(100 * np.median(v[v[:, 0] == d, 1])) if (v[:, 0] == d).any() else None,
                         "p90_cm": float(100 * np.percentile(v[v[:, 0] == d, 1], 90)) if (v[:, 0] == d).any() else None} for d in BINS}
    print(oc, res[oc], flush=True)
json.dump(res, open(f"{D}/link_err.json", "w"), indent=1)
