"""2번 질문: 정책의 GRU 기억(결정 뒤 상태 h_t, 128)에 무엇이 남는가 -- 학습 없이, 기록에서 읽어내기(probe)만.

기록: run_rec.sh가 남긴 시험 기록 + _mem.npz(feat = GRU가 읽은 입력 292 = 스캔 부호 256 + 정규화한 상태 36, mem = 그 결정 뒤 h) +
_boxvis.npz(상자 칸마다 트랙 따라 앞 거리 ds, 살아 있음, LiDAR에 보임). 만남은 enc_extract.py json.
읽어내기: 선형(로지스틱 / 능선 회귀)과 작은 비선형(은닉 64 MLP). 교차 검증은 상자 배치(64개) 단위로 4묶음 -> 같은 배치가 학습·평가 양쪽에
들어가지 않음. 비교 입력: 기억 h / 지금 입력 feat / 자리(트랙 따라 위치의 푸리에 32개 -- 분석용 참값, '자리만 알면 얼마나 맞히나'의
기준) / 자리+기억. 우연 기준: 라벨을 통째로 섞고 같은 교차 검증 5번(평균 ± sd).
과제
 A. 만남(가장 가까운 순간 te) 뒤 Δ = 5 / 20 / 50결정(0.5 / 2 / 5 s)에 '방금 그 상자에 닿았나' (닿음 = 약한 것 포함).
 B. 같은 상자의 다음 만남 직전 -- (8m) 상자가 트랙 따라 8 m 앞이 된 첫 결정, (pre_view) 그 상자가 LiDAR에 다시 보이기 바로 전 결정 --
    에 '직전 만남에서 이 상자에 닿았나'. 대조: 두 만남 사이 시간 간격만.
 B2. 일반 흔적 대조: 다가가는 상자의 직전 만남은 깨끗했을 때(8 m 앞), '그 사이(한 바퀴 안)에 다른 상자에 닿았나'. B와 B2가 같으면
    기억은 '어디서'가 아니라 '최근에 뭔가 박음'만 담음.
 B3. 어느 상자인가: 40..130결정 전에 어떤 상자에 닿은 적이 있는 접근 순간(8 m 앞)만 모아, '지금 다가가는 상자가 그 닿은 상자인가'.
 C. 닿은 뒤 2..150결정 동안 '닿은 뒤 몇 결정'(log) 회귀 R². 대조: 닿지 않고 지난 만남 뒤의 같은 회귀.
 D. 다음 상자가 아직 안 보일 때(2..15 m 앞) 그 상자까지 트랙 따라 거리 회귀 R²: 이미 한 번 지난 상자(known) / 처음 만나는 상자(new).
인자: out_prefix rec.npz:라벨:enc.json:enc라벨 [...]  (같은 정책의 여러 기록을 묶음)"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_lib import GroupKFold, StandardScaler, LogisticRegression, Ridge, MLPClassifier, MLPRegressor, roc_auc_score, r2_score
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/docs/research/plan-output-2026-11-01/tools")
from rec_lib import along_track  # noqa: E402

rng = np.random.default_rng(7)
NPERM = int(os.environ.get("NPERM", "5"))


def load(spec):
    fn, lab, ej, el = spec.split(":")
    z = np.load(fn)
    m = np.load(fn[:-4] + "_mem.npz"); bv = np.load(fn[:-4] + "_boxvis.npz")
    E = json.load(open(ej))[el]
    T = m["mem"].shape[0]
    s, lap, Lap = along_track(z, T)
    k = np.arange(1, 17)
    ang = 2 * np.pi * s[..., None] * k / Lap
    place = np.concatenate([np.sin(ang), np.cos(ang)], -1).astype(np.float32)          # (T, B, 32)
    return dict(lab=lab, feat=m["feat"], mem=m["mem"], ds=bv["ds"].astype(np.float32), live=bv["live"], view=bv["view"],
                sid=z["sid"], rs=z["rs"], enc=E["enc"], rm_k=E["rm_k"], place=place)


def slots_of(D, b):
    return np.nonzero(D["sid"][0, b] >= 0)[0]


def cv_clf(X, y, g, kind, perm=False):
    X = np.asarray(X, np.float32); y = np.asarray(y).astype(int).copy(); g = np.asarray(g)
    if perm:
        y = rng.permutation(y)
    if y.sum() < 4 or (1 - y).sum() < 4:
        return np.nan
    pred = np.full(len(y), np.nan)
    for tr, te in GroupKFold(4).split(X, y, g):
        ytr = y[tr]
        if ytr.sum() < 2 or (1 - ytr).sum() < 2:
            continue
        sc = StandardScaler().fit(X[tr]); A = sc.transform(X[tr]); B = sc.transform(X[te])
        if kind == "lin":
            pred[te] = LogisticRegression(C=0.05, class_weight="balanced", max_iter=300).fit(A, ytr).decision_function(B)
        else:
            pos = np.nonzero(ytr == 1)[0]; neg = np.nonzero(ytr == 0)[0]
            k = max(1, len(neg) // max(len(pos), 1))
            idx = np.concatenate([neg, np.repeat(pos, k)])
            pred[te] = MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-2, max_iter=200).fit(A[idx], ytr[idx]).predict_proba(B)[:, 1]
    ok = np.isfinite(pred)
    if len(np.unique(y[ok])) < 2:
        return np.nan
    return float(roc_auc_score(y[ok], pred[ok]))


def cv_reg(X, y, g, kind, perm=False, X_extra=None, y_extra=None, g_extra=None):
    X = np.asarray(X, np.float32); y = np.asarray(y, np.float64).copy(); g = np.asarray(g)
    if perm:
        y = rng.permutation(y)
    pred = np.full(len(y), np.nan)
    pe = None if X_extra is None else np.full(len(y_extra), np.nan)
    for tr, te in GroupKFold(4).split(X, y, g):
        sc = StandardScaler().fit(X[tr]); A = sc.transform(X[tr]); B = sc.transform(X[te])
        mdl = (Ridge(alpha=10.0) if kind == "lin" else MLPRegressor(hidden_layer_sizes=(64,), alpha=1e-2, max_iter=200)).fit(A, y[tr])
        pred[te] = mdl.predict(B)
        if X_extra is not None:
            held = np.isin(g_extra, np.unique(g[te]))
            if held.any():
                pe[held] = mdl.predict(sc.transform(np.asarray(X_extra[held], np.float32)))
    r = float(r2_score(y, pred))
    if X_extra is not None:
        ok = np.isfinite(pe)
        return r, (float(r2_score(y_extra[ok], pe[ok])) if ok.sum() > 10 else np.nan)
    return r


def clf_suite(Xh, Xf, Xp, y, g, extra=None):
    r = dict(n=int(len(y)), pos=int(np.sum(y)))
    if r["pos"] < 4:
        return r
    r["h_lin"] = cv_clf(Xh, y, g, "lin"); r["h_mlp"] = cv_clf(Xh, y, g, "mlp")
    r["f_lin"] = cv_clf(Xf, y, g, "lin"); r["f_mlp"] = cv_clf(Xf, y, g, "mlp")
    r["s_lin"] = cv_clf(Xf[:, :262], y, g, "lin"); r["s_mlp"] = cv_clf(Xf[:, :262], y, g, "mlp")
    r["p_lin"] = cv_clf(Xp, y, g, "lin"); r["p_mlp"] = cv_clf(Xp, y, g, "mlp")
    r["ph_lin"] = cv_clf(np.concatenate([Xp, Xh], 1), y, g, "lin")
    r["pf_lin"] = cv_clf(np.concatenate([Xp, Xf], 1), y, g, "lin")
    nul = [cv_clf(Xh, y, g, "lin", perm=True) for _ in range(NPERM)]
    r["null_mean"], r["null_sd"] = float(np.nanmean(nul)), float(np.nanstd(nul))
    if extra is not None:
        for k, X in extra.items():
            r[k] = cv_clf(X, y, g, "lin")
    return r


def fmt_clf(nm, r, extra_keys=()):
    if "h_lin" not in r:
        return f"{nm}: 표본 {r['n']}, 양성 {r['pos']} (너무 적음)"
    s = (f"{nm} (표본 {r['n']}, 양성 {r['pos']}): 기억 {r['h_lin']:.2f}/{r['h_mlp']:.2f} · 지금 입력 {r['f_lin']:.2f}/{r['f_mlp']:.2f} · "
         f"스캔+IMU만 {r['s_lin']:.2f}/{r['s_mlp']:.2f} · 자리 {r['p_lin']:.2f}/{r['p_mlp']:.2f} · 자리+기억 {r['ph_lin']:.2f} · 자리+입력 {r['pf_lin']:.2f} · 섞은 라벨 {r['null_mean']:.2f}±{r['null_sd']:.2f}")
    for k in extra_keys:
        s += f" · {k} {r.get(k, np.nan):.2f} (교차 검증 없이 그 값 자체 {r.get(k + '_raw', np.nan):.2f})"
    return s


def main():
    pref = sys.argv[1]
    Ds = [load(s) for s in sys.argv[2:]]
    out, L = {}, ["(AUC: 선형/MLP; 0.5 = 정보 없음)"]
    # ---------------------------------------------------------------- A
    for dlt in (5, 20, 50):
        Xh, Xf, Xp, y, g = [], [], [], [], []
        for ri, D in enumerate(Ds):
            T = D["mem"].shape[0]
            for e in D["enc"]:
                te = int(np.floor(e["tmin"])); t = te + dlt
                if t >= min(T, D["rm_k"]) or D["rs"][te:t + 1, e["b"]].any():
                    continue
                Xh.append(D["mem"][t, e["b"]]); Xf.append(D["feat"][t, e["b"]]); Xp.append(D["place"][t, e["b"]])
                y.append(int(e["any"] > 0 or e["hard"] > 0)); g.append(e["b"] % 64)
        r = clf_suite(*(np.array(a) for a in (Xh, Xf, Xp, y, g)))
        out[f"A_{dlt}"] = r
        L.append(fmt_clf(f"A 만남 뒤 {dlt / 10:.1f} s '방금 닿았나'", r))
    # ---------------------------------------------------------------- B, B2, B3
    for mode in ("8m", "pre_view"):
        Xh, Xf, Xp, y, g, gap = [], [], [], [], [], []
        X2h, X2f, X2p, y2, g2 = [], [], [], [], []
        X3h, X3f, X3p, y3, g3 = [], [], [], [], []
        for D in Ds:
            by = {}
            for e in D["enc"]:
                by.setdefault((e["b"], e["j"]), []).append(e)
            hits_by_b = {}
            for e in D["enc"]:
                if e["any"] > 0 or e["hard"] > 0:
                    hits_by_b.setdefault(e["b"], []).append((int(np.floor(e["tmin"])), e["j"]))
            for (b, j), Lst in by.items():
                Lst.sort(key=lambda e: e["t0"])
                sl = slots_of(D, b)
                if j >= len(sl):
                    continue
                s = sl[j]
                for pv, cu in zip(Lst[:-1], Lst[1:]):
                    lo, hi = pv["t1"] + 1, cu["t0"]
                    if hi - lo < 5 or D["rs"][pv["t0"]:hi, b].any():
                        continue
                    ds = D["ds"][lo:hi, b, s]; vw = D["view"][lo:hi, b, s]
                    if mode == "8m":
                        c = np.nonzero((ds > 0) & (ds <= 8.0))[0]
                        if len(c) == 0:
                            continue
                        t = lo + int(c[0])
                    else:
                        k = len(vw) - 1
                        while k >= 0 and not (vw[k] and ds[k] > 0):
                            k -= 1
                        while k >= 0 and vw[k]:
                            k -= 1
                        if k < 0 or ds[k] <= 0 or ds[k] > 12:
                            continue
                        t = lo + k
                    prev_hit = int(pv["any"] > 0 or pv["hard"] > 0)
                    Xh.append(D["mem"][t, b]); Xf.append(D["feat"][t, b]); Xp.append(D["place"][t, b])
                    y.append(prev_hit); g.append(b % 64); gap.append(t - pv["t1"])
                    if mode == "8m":
                        other = [h for h in hits_by_b.get(b, []) if h[1] != j and pv["t1"] < h[0] < t]
                        if not prev_hit:
                            X2h.append(D["mem"][t, b]); X2f.append(D["feat"][t, b]); X2p.append(D["place"][t, b])
                            y2.append(int(len(other) > 0)); g2.append(b % 64)
                        recent = [h for h in hits_by_b.get(b, []) if 40 <= t - h[0] <= 130]
                        if recent:
                            X3h.append(D["mem"][t, b]); X3f.append(D["feat"][t, b]); X3p.append(D["place"][t, b])
                            y3.append(int(any(h[1] == j for h in recent))); g3.append(b % 64)
        gap = np.array(gap, float)[:, None]
        r = clf_suite(*(np.array(a) for a in (Xh, Xf, Xp, y, g)), extra={"gap": gap})
        out[f"B_{mode}"] = r
        nm = "상자 8 m 앞" if mode == "8m" else "상자가 다시 보이기 바로 전"
        L.append(fmt_clf(f"B 다음 만남 직전({nm}) '직전 만남에서 이 상자에 닿았나'", r, ("gap",)))
        if mode == "8m":
            r2 = clf_suite(*(np.array(a) for a in (X2h, X2f, X2p, y2, g2)))
            out["B2"] = r2
            L.append(fmt_clf("B2 (일반 흔적 대조) 이 상자는 지난번 깨끗, '그 사이 다른 상자에 닿았나'", r2))
            r3 = clf_suite(*(np.array(a) for a in (X3h, X3f, X3p, y3, g3)))
            out["B3"] = r3
            L.append(fmt_clf("B3 (4..13 s 전에 어딘가 닿은 접근만) '지금 다가가는 상자가 그 닿은 상자인가'", r3))
    # ---------------------------------------------------------------- C
    for kind_ in ("hit", "clean"):
        Xh, Xf, y, g = [], [], [], []
        for D in Ds:
            T = D["mem"].shape[0]
            ev = [e for e in D["enc"] if ((e["any"] > 0 or e["hard"] > 0) if kind_ == "hit" else (e["any"] == 0 and e["hard"] == 0))]
            if kind_ == "clean":
                ev = [ev[i] for i in rng.permutation(len(ev))[:300]]
            for e in ev:
                te = int(np.floor(e["tmin"]))
                for k in range(2, 151, 4):
                    t = te + k
                    if t >= T or D["rs"][te:t + 1, e["b"]].any():
                        break
                    Xh.append(D["mem"][t, e["b"]]); Xf.append(D["feat"][t, e["b"]]); y.append(np.log(k)); g.append(e["b"] % 64)
        Xh, Xf, y, g = np.array(Xh), np.array(Xf), np.array(y), np.array(g)
        r = dict(n=len(y), h_lin=cv_reg(Xh, y, g, "lin"), h_mlp=cv_reg(Xh, y, g, "mlp"), f_lin=cv_reg(Xf, y, g, "lin"),
                 f_mlp=cv_reg(Xf, y, g, "mlp"), s_mlp=cv_reg(Xf[:, :262], y, g, "mlp"), null=float(np.mean([cv_reg(Xh, y, g, "lin", perm=True) for _ in range(3)])))
        out[f"C_{kind_}"] = r
        nm = "닿은 뒤" if kind_ == "hit" else "안 닿고 지난 뒤(대조)"
        L.append(f"C {nm} 몇 결정 지났나(log, 2..150) R² (표본 {r['n']}): 기억 {r['h_lin']:.2f}/{r['h_mlp']:.2f} · 지금 입력 {r['f_lin']:.2f}/{r['f_mlp']:.2f} · 스캔+IMU만 MLP {r['s_mlp']:.2f} · 섞은 라벨 {r['null']:.2f}")
    # ---------------------------------------------------------------- D
    rows = {"known": [], "new": []}
    for D in Ds:
        T = min(D["mem"].shape[0], D["rm_k"])
        for b in range(D["ds"].shape[1]):
            sl = slots_of(D, b)
            if len(sl) == 0 or D["rs"][:T, b].any():
                continue
            first_close = {e["j"]: int(np.floor(e["tmin"])) for e in D["enc"] if e["b"] == b and e["n"] == 0}
            closes = np.array(sorted(int(np.floor(e["tmin"])) for e in D["enc"] if e["b"] == b))
            for t in range(10, T, 2):
                ds = D["ds"][t, b, sl]
                ahead = np.where(ds > 0, ds, np.inf)
                j = int(np.argmin(ahead))
                if not (2.0 <= ahead[j] <= 15.0) or D["view"][t, b, sl[j]]:
                    continue
                known = first_close.get(j, 10 ** 9) < t
                past = closes[closes < t]
                since = float(t - past[-1]) if len(past) else np.nan
                rows["known" if known else "new"].append((D["mem"][t, b], D["feat"][t, b], D["place"][t, b], ahead[j], b % 64, since))
    for nm in ("known", "new"):
        if len(rows[nm]) > 25000:
            rows[nm] = [rows[nm][i] for i in rng.permutation(len(rows[nm]))[:25000]]
    K = [np.array([r[i] for r in rows["known"]]) for i in range(6)]
    N = [np.array([r[i] for r in rows["new"]]) for i in range(6)]
    rd = dict(n_known=len(K[3]), n_new=len(N[3]))
    for key, i in (("h", 0), ("f", 1), ("p", 2)):
        for kind in ("lin", "mlp"):
            rd[f"{key}_{kind}_known"], rd[f"{key}_{kind}_new_by_known"] = cv_reg(K[i], K[3], K[4], kind, X_extra=N[i], y_extra=N[3], g_extra=N[4])
    rd["ph_mlp_known"], rd["ph_mlp_new_by_known"] = cv_reg(np.concatenate([K[2], K[0]], 1), K[3], K[4], "mlp",
                                                           X_extra=np.concatenate([N[2], N[0]], 1), y_extra=N[3], g_extra=N[4])
    rd["null"] = cv_reg(K[0], K[3], K[4], "lin", perm=True)
    rd["s_mlp_known"] = cv_reg(K[1][:, :262], K[3], K[4], "mlp")
    okk = np.isfinite(K[5])
    rd["since_mlp_known"] = cv_reg(np.stack([K[5][okk], np.log1p(K[5][okk])], 1), K[3][okk], K[4][okk], "mlp")
    rd["since_place_mlp_known"] = cv_reg(np.concatenate([K[2][okk], np.stack([K[5][okk], np.log1p(K[5][okk])], 1)], 1), K[3][okk], K[4][okk], "mlp")
    out["D"] = rd
    L.append(f"D 아직 안 보이는 다음 상자까지 거리(2..15 m) R² [선형/MLP], 이미 지난 상자(표본 {rd['n_known']}): 기억 {rd['h_lin_known']:.2f}/{rd['h_mlp_known']:.2f} · "
             f"지금 입력 {rd['f_lin_known']:.2f}/{rd['f_mlp_known']:.2f} · 자리 {rd['p_lin_known']:.2f}/{rd['p_mlp_known']:.2f} · 자리+기억 MLP {rd['ph_mlp_known']:.2f} · 스캔+IMU만 MLP {rd['s_mlp_known']:.2f} · 마지막 상자 지난 뒤 시간만 MLP {rd['since_mlp_known']:.2f} · 자리+그 시간 MLP {rd['since_place_mlp_known']:.2f} · 섞은 라벨 {rd['null']:.2f} | "
             f"같은 읽어내기로 처음 만나는 상자(표본 {rd['n_new']}): 기억 {rd['h_lin_new_by_known']:.2f}/{rd['h_mlp_new_by_known']:.2f} · 지금 입력 {rd['f_lin_new_by_known']:.2f}/{rd['f_mlp_new_by_known']:.2f} · "
             f"자리 {rd['p_lin_new_by_known']:.2f}/{rd['p_mlp_new_by_known']:.2f} · 자리+기억 MLP {rd['ph_mlp_new_by_known']:.2f}")
    txt = "\n".join(L)
    print(txt)
    open(pref + ".md", "w").write(txt)
    json.dump(out, open(pref + ".json", "w"), default=float)


if __name__ == "__main__":
    main()
