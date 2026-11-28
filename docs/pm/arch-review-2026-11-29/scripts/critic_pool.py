"""critic 검사 4겹(세션 b % 4) 결과를 모아, 세게 닿기 직전 창의 '잃은 return 중 값에 들어간 몫'과 AUC를 사건 단위 붓스트랩으로.
읽음: critic_pred_f{0..3}.npz. 씀: critic_pool.json"""
import json, glob
from collections import defaultdict
import numpy as np

D = "/data/pm-arch-review-2026-11-29"
fs = sorted(glob.glob(f"{D}/critic_pred_f*.npz"))
Z = [dict(np.load(f)) for f in fs]
models = [k for k in Z[0] if k not in ("Y", "lead", "locb", "ctrl", "ite") and not k.endswith("_risk")]
cat = lambda k: np.concatenate([z[k] for z in Z])
import os
SUB = os.environ.get("SUB", "")                    # "" all, "0" the ideal-execution record only, "1" the MAP record only
Y, lead, locb, ctrl, ite = cat("Y"), cat("lead"), cat("locb"), cat("ctrl"), cat("ite")
KEEP = np.ones(len(Y), bool) if SUB == "" else (ite[:, 0] == int(SUB))
Y, lead, locb, ctrl, ite = Y[KEEP], lead[KEEP], locb[KEEP], ctrl[KEEP], ite[KEEP]
_cat = cat
cat = lambda k: _cat(k)[KEEP] if k not in ("Y", "lead", "locb", "ctrl", "ite") else _cat(k)
ev_id = np.where(lead >= 0, ite[:, 0] * 10 ** 7 + ite[:, 2] * 10 ** 4 + ite[:, 1] + lead, -1)
WIN = {"0.3-0.6s": (3, 6), "0.7-1.0s": (7, 10), "1.1-1.5s": (11, 15), "1.6-3.0s": (16, 30), "0.3-1.5s": (3, 15)}
# control means per place
def ctrl_mean(v):
    s, n = defaultdict(float), defaultdict(int)
    for i in np.nonzero(ctrl)[0]:
        s[locb[i]] += v[i]; n[locb[i]] += 1
    return np.array([s[k] / n[k] if n[k] >= 5 else np.nan for k in locb])
cG = ctrl_mean(Y)
rng = np.random.default_rng(0)
out = {"n_files": len(fs), "n_test_decisions": int(len(Y)), "hard_events": int(len(np.unique(ev_id[(lead >= 0) & (lead <= 30)]))), "models": {}}
dG = cG - Y
pre = {w: np.nonzero((lead >= a) & (lead <= b) & np.isfinite(cG))[0] for w, (a, b) in WIN.items()}
evs = {w: np.unique(ev_id[pre[w]]) for w in WIN}
BOOT = 2000
boot_ix = {}
for w in WIN:
    groups = defaultdict(list)
    for i in pre[w]:
        groups[ev_id[i]].append(i)
    keys = list(groups)
    boot_ix[w] = [np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))]) for _ in range(BOOT)]
base = {}
for m in models + [k for k in Z[0] if k.endswith("_risk")]:
    V = cat(m)
    dV = ctrl_mean(V) - V
    r = {"ev": float(1 - np.var(Y - V) / np.var(Y))}
    for w in WIN:
        ix = pre[w]
        frac = dV[ix].sum() / dG[ix].sum()
        bs = np.array([dV[b].sum() / dG[b].sum() for b in boot_ix[w]])
        r[w] = {"frac": float(frac), "ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], "n_dec": int(len(ix)), "n_ev": int(len(evs[w])),
                "lost_G": float(dG[ix].mean())}
        base[(m, w)] = bs
    # AUC pre-hit (0.3-1.5 s) vs controls on the predicted loss dV
    s1 = dV[pre["0.3-1.5s"]]; s0 = dV[np.nonzero(ctrl & np.isfinite(dV))[0]]
    s = np.concatenate([s1, s0]); l = np.r_[np.ones(len(s1)), np.zeros(len(s0))]
    o = np.argsort(s); rk = np.empty(len(o)); rk[o] = np.arange(1, len(o) + 1)
    r["auc_0.3-1.5s"] = float((rk[l > 0].sum() - len(s1) * (len(s1) + 1) / 2) / (len(s1) * len(s0)))
    out["models"][m] = r
    print(f"{m:16s} ev {r['ev']:.3f} " + " ".join(f"{w} {r[w]['frac']:.2f}[{r[w]['ci90'][0]:.2f},{r[w]['ci90'][1]:.2f}]" for w in WIN) + f" auc {r['auc_0.3-1.5s']:.3f}")
# paired differences vs the same-size refit (seed 0)
ref = "cur@0"
out["paired_vs_cur@0_0.3-1.5s"] = {}
for m in models:
    if m == ref or (m, "0.3-1.5s") not in base:
        continue
    d = base[(m, "0.3-1.5s")] - base[(ref, "0.3-1.5s")]
    out["paired_vs_cur@0_0.3-1.5s"][m] = [float(np.percentile(d, 5)), float(np.median(d)), float(np.percentile(d, 95))]
print(json.dumps(out["paired_vs_cur@0_0.3-1.5s"], indent=0))
print("events", out["hard_events"], {w: len(evs[w]) for w in WIN})
json.dump(out, open(f"{D}/critic_pool{('_sub' + SUB) if SUB else ''}.json", "w"), indent=1)
