"""실험 1(비키기 유지)·2(자리·방향 밀기) 분석. clone_lab.py 기록(CL_MODE=box)을 읽음.

정의 (사건 = 원본 앞 1.5-4 m 상자, 복제 순간 모든 행이 같은 차·같은 세계):
- 학습 return: G_k = sum_{j>=k} gamma^(j-k) r_j + gamma^(H-k) V_H, hs43b(--hard-contact-ends)는 세게 닿은 결정에서 끊김(끝값 0).
- 학습식 advantage: GAE(gamma, lambda) — delta_k = r_k + gamma V_{k+1} (끊기면 0) - V_k, 창 끝에서 V_H로 bootstrap.
- 비키기 갈래(L/R n): 'away' = 그대로 복제(A)들이 상자를 지난 쪽으로 미는 갈래(여유가 넓어지는 쪽), 'toward' = 반대.
  A의 지난 쪽 = 표적 상자와 여유가 가장 작은 순간 상자 중심의 차 틀 옆 위치 yb의 중앙값 부호(yb<0: 상자가 오른쪽 -> 왼쪽이 away).
- 비교는 모두 같은 사건 안에서 갈래 - (A 세 개 평균). 구간은 사건 단위 bootstrap 95 %.
- 실험 2의 '쪽': 여유 최소 순간 yb의 부호. 원본(src)과 다르면 '바뀜'. 원본이 상자를 0.6 m 안으로 지난 사건만.
인자: 출력접두 기록.npz [기록.npz ...] (여러 기록이면 정책별로 따로 표)"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for _f in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if any(_f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _f; break
plt.rcParams["axes.unicode_minus"] = False

OUT = sys.argv[1]
FILES = sys.argv[2:]
RNG = np.random.default_rng(0)
LOG = open(OUT + ".txt", "w")


def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)


def boot(x, f=np.nanmean, n=2000):
    x = np.asarray(x, float); x = x[np.isfinite(x)] if x.ndim == 1 else x
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    idx = RNG.integers(0, len(x), (n, len(x)))
    s = np.array([f(x[i]) for i in idx])
    return f(x), np.nanpercentile(s, 2.5), np.nanpercentile(s, 97.5)


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n; z = 1.96
    d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0, c - h), min(1, c + h)


def fmt(t, k=3, pct=False):
    m, lo, hi = t
    s = 100 if pct else 1
    return f"{m * s:.{k}f} [{lo * s:.{k}f}, {hi * s:.{k}f}]"


def returns(D):
    """(E, K, H+1) return-to-go G_k (training's, with the cut) and GAE advantages (E, K, H)"""
    r, V, hard = D["r"].astype(float), D["V"].astype(float), D["hard"].astype(float)
    g, lam, hce = float(D["gamma"]), float(D["lam"]), bool(D["hce"])
    E, K, H = r.shape
    term = (hard > 0) if hce else np.zeros_like(hard, bool)
    G = np.zeros((E, K, H + 1)); G[..., H] = V[..., H]
    A = np.zeros((E, K, H)); gae = np.zeros((E, K))
    for k in range(H - 1, -1, -1):
        vn = np.where(term[..., k], 0.0, V[..., k + 1])
        G[..., k] = r[..., k] + g * np.where(term[..., k], 0.0, G[..., k + 1])
        delta = r[..., k] + g * vn - V[..., k]
        gae = delta + g * lam * np.where(term[..., k], 0.0, gae)
        A[..., k] = gae
    return G, A


def analyse(fn):
    D = dict(np.load(fn, allow_pickle=True))
    arms = [str(a) for a in D["arms"]]
    name = os.path.basename(os.path.dirname(str(D["name"])))
    E, K, H = D["r"].shape
    Lap = float(D["lapL"][0])
    say(f"\n==== {name}: 사건 {E}개, 갈래 {arms}, H {H}, kappa {float(D['kappa'])}, std#0 {float(D['sig0']):.3f}, "
        f"세게 닿으면 끊기 {bool(D['hce'])} ====")
    A_i = [i for i, a in enumerate(arms) if a == "A"]
    G, AD = returns(D)
    clr = D["clr"].astype(float)
    kmin = np.nanargmin(np.where(np.isfinite(clr), clr, np.inf), axis=2)               # (E, K)
    mc = np.take_along_axis(clr, kmin[..., None], 2)[..., 0]
    yb = np.take_along_axis(D["yb"].astype(float), kmin[..., None], 2)[..., 0]
    meta = D["meta"]; d0 = meta[:, 2]; dy0 = meta[:, 3]; v0 = meta[:, 4]
    say(f"사건 순간: 상자까지 {np.median(d0):.2f} m (중앙), 옆 {np.median(np.abs(dy0)):.2f} m, 속도 {np.median(v0):.2f} m/s")
    mcA = np.nanmean(mc[:, A_i], 1)
    hardA = np.nanmean(np.nanmax(D["hard"][:, A_i], 2), 1)
    hard_box = np.nanmax(D["hardk"][..., 1], 2)          # (E, K) any hard box contact in the window
    hard_wall = np.nanmax(D["hardk"][..., 0], 2)
    say(f"그대로(A) 복제: 표적 상자 최소 여유 중앙 {np.nanmedian(mcA) * 100:.1f} cm, 10 cm 안 {np.mean(mcA < 0.10) * 100:.0f} %, "
        f"창 안 세게 닿음(상자) {np.nanmean(hard_box[:, A_i]) * 100:.2f} % · (벽) {np.nanmean(hard_wall[:, A_i]) * 100:.2f} % (복제-사건당)")
    # noise baseline: A vs A
    say(f"A 복제끼리 차이(잡음 바닥): 여유 sd {np.nanmean(np.nanstd(mc[:, A_i], 1)) * 100:.2f} cm, G_0 sd {np.nanmean(np.nanstd(G[:, A_i, 0], 1)):.4f} 바퀴")
    awaysgn = -np.sign(np.nanmedian(yb[:, A_i], 1))                                      # +1: steer left widens
    res = {}
    advsd = np.nanstd(AD[:, A_i, :])
    say(f"학습식 advantage의 A 행 결정 전체 표준편차 {advsd:.4f} 바퀴 (정규화 단위)")
    say("\n[실험 1] 비키기 유지: 갈래 - A평균 (사건 단위 평균 [95 % 구간])")
    say("  유지 | 쪽 | 여유 증가 cm | 세게(상자) 갈래 / A % | 학습 return 차 G_0 [바퀴] | 진행+접촉(비할인, 창 5 s) [바퀴] | "
        "critic 값 차 V_n [바퀴] | 실제 return 차 G_n [바퀴] | 개입 결정 advantage 평균 차 [바퀴] (A sd 단위)")
    rows_fig = []
    for n in sorted({int(a[1:]) for a in arms if a[0] in "LR"}):
        iL, iR = arms.index(f"L{n}"), arms.index(f"R{n}")
        for side in ("away", "toward"):
            pick = np.where((awaysgn > 0) == (side == "away"), iL, iR)
            e = np.arange(E)
            dmc = mc[e, pick] - mcA
            hb = hard_box[e, pick]
            dG0 = G[e, pick, 0] - np.nanmean(G[:, A_i, 0], 1)
            free = (np.nansum(D["prog"], 2) / Lap + np.nansum(D["r"] - D["lap"], 2))     # progress laps - contact cost
            dfree = free[e, pick] - np.nanmean(free[:, A_i], 1)
            dVn = D["V"][e, pick, n] - np.nanmean(D["V"][:, A_i, n], 1)
            dGn = G[e, pick, n] - np.nanmean(G[:, A_i, n], 1)
            dA = np.nanmean(AD[e, pick, :n], 1) - np.nanmean(AD[:, A_i, :n], (1, 2))
            res[(n, side)] = dict(dmc=dmc, hb=hb, dG0=dG0, dfree=dfree, dVn=dVn, dGn=dGn, dA=dA)
            say(f"  {n / 10:.1f} s | {side:6s} | {fmt(boot(dmc), 1, True)} | {np.nanmean(hb) * 100:.2f} / {np.nanmean(hard_box[:, A_i]) * 100:.2f} | "
                f"{fmt(boot(dG0), 4)} | {fmt(boot(dfree), 4)} | {fmt(boot(dVn), 4)} | {fmt(boot(dGn), 4)} | "
                f"{fmt(boot(dA), 4)} ({np.nanmean(dA) / advsd:+.3f} sd)")
            rows_fig.append((n, side, res[(n, side)]))
    # does the critic's difference track the realized one (per event)?
    say("\n  critic이 아는가: 사건마다 (V_n 차) 대 (G_n 차)의 상관·기울기 (away+toward, 유지별)")
    for n in sorted({k[0] for k in res}):
        x = np.concatenate([res[(n, s)]["dVn"] for s in ("away", "toward")])
        y = np.concatenate([res[(n, s)]["dGn"] for s in ("away", "toward")])
        ok = np.isfinite(x) & np.isfinite(y)
        c = np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 3 else np.nan
        b = np.polyfit(y[ok], x[ok], 1)[0] if ok.sum() > 3 else np.nan
        say(f"  {n / 10:.1f} s: 상관 {c:.3f}, V차를 G차에 회귀한 기울기 {b:.3f} (1이면 critic이 실제 차이를 그대로 앎), "
            f"V차 sd {np.nanstd(x):.4f} / G차 sd {np.nanstd(y):.4f}")
    # narrow passes (A clearance < 10 cm) only
    nar = mcA < 0.10
    say(f"\n  좁은 통과(A 여유 10 cm 안, 사건 {int(nar.sum())}개)만:")
    for n in sorted({k[0] for k in res}):
        R_ = res[(n, "away")]
        say(f"  {n / 10:.1f} s away: 여유 {fmt(boot(R_['dmc'][nar]), 1, True)} cm, 세게(상자) {np.nanmean(R_['hb'][nar]) * 100:.2f} vs A "
            f"{np.nanmean(hard_box[nar][:, A_i]) * 100:.2f} %, G_0 차 {fmt(boot(R_['dG0'][nar]), 4)}, 개입 advantage 차 {fmt(boot(R_['dA'][nar]), 4)}")
    say("\n  사건 순간 상자까지 거리별 (away):")
    for lo_, hi_ in ((1.5, 2.5), (2.5, 4.01)):
        mm = (d0 >= lo_) & (d0 < hi_)
        for n in sorted({k[0] for k in res}):
            R_ = res[(n, "away")]
            say(f"  {lo_:.1f}-{min(hi_, 4.0):.1f} m ({int(mm.sum())}개) {n / 10:.1f} s: 여유 {fmt(boot(R_['dmc'][mm]), 1, True)} cm, 세게 {np.nanmean(R_['hb'][mm]) * 100:.2f} vs A "
                f"{np.nanmean(hard_box[mm][:, A_i]) * 100:.2f} %, G_0 차 {fmt(boot(R_['dG0'][mm]), 4)}, critic V_n 차 {fmt(boot(R_['dVn'][mm]), 4)}")
    # revert: lateral offset vs the A mean path
    x, y, yaw = D["x"].astype(float), D["y"].astype(float), D["yaw"].astype(float)
    xa, ya = np.nanmean(x[:, A_i], 1), np.nanmean(y[:, A_i], 1)
    ha = np.angle(np.nanmean(np.exp(1j * yaw[:, A_i]), 1))
    lat = -(x - xa[:, None]) * np.sin(ha[:, None]) + (y - ya[:, None]) * np.cos(ha[:, None])
    say("\n  정책이 되돌리는가: away 쪽으로 옮겨진 옆 자리 [cm] (A 평균 길 기준, 중앙), 결정 k 후")
    ks = [3, 6, 10, 15, 20, 30, 40, 50]
    say("  유지 | " + " | ".join(f"k={k}" for k in ks))
    rev = {}
    for n in sorted({k[0] for k in res}):
        iL, iR = arms.index(f"L{n}"), arms.index(f"R{n}")
        pick = np.where(awaysgn > 0, iL, iR)
        lat_aw = lat[np.arange(E), pick] * awaysgn[:, None]
        rev[n] = np.nanmedian(lat_aw, 0)
        say(f"  {n / 10:.1f} s | " + " | ".join(f"{rev[n][k] * 100:.1f}" for k in ks))
    # how likely is such a held push under the training noise (AR(1) 0.9 near boxes): P(run of n decisions all >= kappa sd)
    kap = float(D["kappa"])
    sim = RNG.standard_normal((200000, 12)); ar = np.zeros_like(sim); ar[:, 0] = sim[:, 0]
    for t in range(1, 12):
        ar[:, t] = 0.9 * ar[:, t - 1] + np.sqrt(1 - 0.81) * sim[:, t]
    say(f"\n  학습 잡음(AR(1) 0.9)으로 같은 쪽 {kap:g} sd 이상이 n 결정 이어질 확률: "
        + ", ".join(f"n={n}: {np.mean((ar[:, :n] >= kap).all(1)) * 100:.3f} %" for n in (3, 6, 10)) +
        f"; {kap / 2:g} sd 이상: " + ", ".join(f"n={n}: {np.mean((ar[:, :n] >= kap / 2).all(1)) * 100:.2f} %" for n in (3, 6, 10)))
    # ---- experiment 2: side flips ----
    say("\n[실험 2] 지나는 쪽 민감도 (원본이 표적 상자를 0.6 m 안으로 지난 사건)")
    src = arms.index("src")
    near = np.isfinite(mc[:, src]) & (mc[:, src] < 0.6)
    side = np.sign(yb)                                                                   # box on the left (+) / right (-) of the car
    flip = (side != side[:, [src]]) & np.isfinite(yb)
    say(f"  사건 {int(near.sum())}개 / {E}")
    groups = [("A(센서 잡음만)", [i for i, a in enumerate(arms) if a == "A"])]
    for c in ("1", "2", "5", "10"):
        groups.append((f"옆 ±{c} cm", [arms.index(f"Y+{c}"), arms.index(f"Y-{c}")] if f"Y+{c}" in arms else []))
    for c in ("1", "3"):
        groups.append((f"방향 ±{c}°", [arms.index(f"P+{c}"), arms.index(f"P-{c}")] if f"P+{c}" in arms else []))
    flip_tab = []
    head = near & (np.abs(dy0) < 0.3)
    say(f"  (정면 상자: 사건 순간 옆 0.3 m 안 {int(head.sum())}개 — 괄호 안)")
    for nm, ix in groups:
        if not ix:
            continue
        f_ = flip[near][:, ix]; ok = np.isfinite(yb[near][:, ix])
        k_, n_ = int(f_[ok].sum()), int(ok.sum())
        hb_ = hard_box[near][:, ix]
        p = wilson(k_, n_)
        flip_tab.append((nm, p))
        # hard contacts of flipped vs kept rows
        hf = np.nanmean(hb_[f_ & ok]) if (f_ & ok).any() else np.nan
        hk = np.nanmean(hb_[~f_ & ok]) if (~f_ & ok).any() else np.nan
        fh = flip[head][:, ix]; okh = np.isfinite(yb[head][:, ix]); ph = wilson(int(fh[okh].sum()), int(okh.sum()))
        say(f"  {nm:14s}: 쪽 바뀜 {p[0] * 100:5.1f} % [{p[1] * 100:.1f}-{p[2] * 100:.1f}] ({k_}/{n_}) (정면 {ph[0] * 100:.1f} % [{ph[1] * 100:.1f}-{ph[2] * 100:.1f}]) | "
            f"세게(상자): 바뀐 행 {hf * 100:.1f} % · 그대로 {hk * 100:.2f} %")
    # where the side splits: rows of the same event that went left vs right -- the critic's view and the realized returns
    allrows = [i for i, a in enumerate(arms) if a != "src" and not a.startswith(("L", "R"))]
    split_dV, split_dG, split_dG5, split_dV5, split_hit = [], [], [], [], []
    for e in np.nonzero(near)[0]:
        s_ = side[e, allrows]; ok = np.isfinite(s_)
        rws = np.array(allrows)[ok]; s_ = s_[ok]
        if (s_ > 0).any() and (s_ < 0).any():
            lft, rgt = rws[s_ > 0], rws[s_ < 0]                 # box on the left (car passes right), box on the right
            for kk, lstV, lstG in ((5, split_dV5, split_dG5), (10, split_dV, split_dG)):
                lstV.append(np.nanmean(D["V"][e, lft, kk]) - np.nanmean(D["V"][e, rgt, kk]))
                lstG.append(np.nanmean(G[e, lft, kk]) - np.nanmean(G[e, rgt, kk]))
            split_hit.append((np.nanmean(hard_box[e, lft]), np.nanmean(hard_box[e, rgt])))
    n_split = len(split_dV)
    say(f"  같은 사건 안에서 두 쪽이 다 나온 사건 {n_split}개 ({n_split / max(1, int(near.sum())) * 100:.1f} %)")
    if n_split > 3:
        for kk, V_, G_ in ((5, split_dV5, split_dG5), (10, split_dV, split_dG)):
            V_, G_ = np.array(V_), np.array(G_)
            c = np.corrcoef(V_, G_)[0, 1] if len(V_) > 3 else np.nan
            say(f"   결정 {kk}개 뒤({kk / 10:.1f} s): |critic 값 차| 중앙 {np.nanmedian(np.abs(V_)):.4f}, |실제 return 차| 중앙 {np.nanmedian(np.abs(G_)):.4f} 바퀴, "
                f"부호 일치 {np.mean(np.sign(V_) == np.sign(G_)) * 100:.0f} %, 상관 {c:.2f}")
        hit = np.array(split_hit)
        say(f"   그 사건들의 세게(상자): 왼쪽으로 지난 행 {np.nanmean(hit[:, 1]) * 100:.1f} % · 오른쪽 {np.nanmean(hit[:, 0]) * 100:.1f} % (상자가 오른쪽/왼쪽)")
    return dict(name=name, res=res, rev=rev, flip=flip_tab, advsd=advsd, E=E)


OUTS = [analyse(f) for f in FILES]
# ---- figure ----
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
for j, O in enumerate(OUTS):
    ns = sorted({k[0] for k in O["res"]})
    for side, ls in (("away", "-"), ("toward", ":")):
        m = [np.nanmean(O["res"][(n, side)]["dmc"]) * 100 for n in ns]
        ax[0].plot([n / 10 for n in ns], m, ls, marker="o", color=cols[j], label=f"{O['name']} {side}")
        g = [boot(O["res"][(n, side)]["dGn"]) for n in ns]
        v = [boot(O["res"][(n, side)]["dVn"]) for n in ns]
        ax[1].errorbar([n / 10 + (0.01 if side == 'away' else -0.01) + 0.02 * j for n in ns], [x[0] for x in g],
                       yerr=[[x[0] - x[1] for x in g], [x[2] - x[0] for x in g]], fmt=ls + "o", color=cols[j], capsize=3,
                       label=f"{O['name']} {side}: 실제 return 차 G_n")
        ax[1].plot([n / 10 + 0.02 * j for n in ns], [x[0] for x in v], ls + "x", color=cols[j], ms=9, label=f"{O['name']} {side}: critic 값 차")
    for n in sorted(O["rev"]):
        ax[2].plot(np.arange(len(O["rev"][n])) * 0.1, O["rev"][n] * 100, color=cols[j], alpha=0.4 + 0.2 * (n / 10),
                   label=f"{O['name']} {n / 10:.1f} s 유지")
ax[0].set_xlabel("비키기 유지 [s]"); ax[0].set_ylabel("최소 여유 증가 [cm] (A 대비)"); ax[0].axhline(0, color="k", lw=0.5); ax[0].legend(fontsize=7)
ax[1].set_xlabel("비키기 유지 [s]"); ax[1].set_ylabel("[바퀴]"); ax[1].axhline(0, color="k", lw=0.5); ax[1].legend(fontsize=6)
ax[1].set_title("유지 끝 시점: 실제 return 차 G_n(점·구간) vs critic 값 차 V_n(x)", fontsize=9)
ax[2].set_xlabel("사건 뒤 [s]"); ax[2].set_ylabel("away 쪽 옆 자리 [cm]"); ax[2].axhline(0, color="k", lw=0.5); ax[2].legend(fontsize=6)
plt.tight_layout(); plt.savefig(OUT + "_dodge.png", dpi=110)
fig, ax = plt.subplots(figsize=(6, 4))
for j, O in enumerate(OUTS):
    nm = [x[0] for x in O["flip"]]; p = np.array([x[1] for x in O["flip"]])
    ax.errorbar(np.arange(len(nm)) + 0.1 * j, p[:, 0] * 100, yerr=[(p[:, 0] - p[:, 1]) * 100, (p[:, 2] - p[:, 0]) * 100], fmt="o",
                color=cols[j], capsize=3, label=O["name"])
    ax.set_xticks(np.arange(len(nm))); ax.set_xticklabels(nm, rotation=30, fontsize=8)
ax.set_ylabel("지나는 쪽이 원본과 달라진 비율 [%]"); ax.legend(); plt.tight_layout(); plt.savefig(OUT + "_flip.png", dpi=110)
say(f"\n그림 {OUT}_dodge.png, {OUT}_flip.png")
