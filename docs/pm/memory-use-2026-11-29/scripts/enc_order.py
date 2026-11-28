"""1번 질문: 같은 상자의 만남 순번별 접촉률, 직전 만남 결과별 다음 만남 결과(전이표), '같은 접근 -> 같은 결과'가 반복 충돌을 얼마나 설명하나.

입력: enc_extract.py의 json들. 조건(묶음)은 라벨 앞부분(_s 앞)으로 묶음: scan31b_s1112 + scan31b_s1 ... -> scan31b(이상 실행, 시드 4개).
구간: 세션 단위로 다시 뽑는 부트스트랩 95 % (2000번).
결과 범주(만남 하나): 세게 = 세게 닿음 있음 / 스침 = 닿았지만 세게는 아님 / 좁게 = 안 닿음, 최소 여유 < 10 cm / 넓게 = 안 닿음, 10 cm 이상.
인자: out_prefix enc1.json [enc2.json ...]   (환경 변수 GROUPS="이름=라벨1,라벨2;..." 로 묶음을 직접 줄 수 있음)"""
import os, sys, json
import numpy as np

rng = np.random.default_rng(0)
NB = 2000


def cat_of(e):
    if e["hard"] > 0:
        return "H"
    if e["any"] > 0:
        return "S"
    return "N" if e["clear"] < 0.10 else "W"


CATS = ["W", "N", "S", "H"]
CNAME = {"W": "안 닿음, 여유 10 cm 이상", "N": "안 닿음, 여유 10 cm 미만", "S": "스침(약하게만 닿음)", "H": "세게 닿음"}


def boot_rate(rows, key, cl):
    """rows: list of dicts with 'sess' and boolean key; rate and session-bootstrap CI"""
    if not rows:
        return np.nan, np.nan, np.nan, 0
    sess = np.array([r["sess"] for r in rows])
    y = np.array([float(r[key]) for r in rows])
    us, inv = np.unique(sess, return_inverse=True)
    num = np.bincount(inv, weights=y, minlength=len(us)); den = np.bincount(inv, minlength=len(us)).astype(float)
    p = y.mean()
    idx = rng.integers(0, len(us), (NB, len(us)))
    bn, bd = num[idx].sum(1), den[idx].sum(1)
    bp = bn / np.maximum(bd, 1)
    return float(p), float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5)), len(rows)


def fmt(p, lo, hi, n, pct=True):
    if not np.isfinite(p):
        return "–"
    s = 100.0 if pct else 1.0
    return f"{s * p:.2f} [{s * lo:.2f}–{s * hi:.2f}] (n {n})"


def main():
    pref = sys.argv[1]
    E = {}
    for fn in sys.argv[2:]:
        E.update(json.load(open(fn)))
    groups = {}
    if os.environ.get("GROUPS"):
        for g in os.environ["GROUPS"].split(";"):
            nm, labs = g.split("=")
            groups[nm] = labs.split(",")
    else:
        for lab in E:
            groups.setdefault(lab.split("_s")[0] if "_s1" in lab or lab.endswith("_s1") else lab, []).append(lab)
    res = {}
    lines = []
    for gname, labs in groups.items():
        rows = []
        for lab in labs:
            for e in E[lab]["enc"]:
                r = dict(e)
                r["sess"] = f"{lab}:{e['b']}"
                r["cat"] = cat_of(e)
                r["anyc"] = (e["any"] > 0) or (e["hard"] > 0)
                r["hardc"] = e["hard"] > 0
                r["lab"] = lab
                rows.append(r)
        # chains per (session, box)
        by = {}
        for r in rows:
            by.setdefault((r["sess"], r["j"]), []).append(r)
        pairs = []
        for k, L in by.items():
            L.sort(key=lambda r: r["t0"])
            ever_any = False; ever_hard = False
            for i, r in enumerate(L):
                r["ever_any_before"] = ever_any; r["ever_hard_before"] = ever_hard
                if i > 0:
                    p = L[i - 1]
                    pairs.append(dict(sess=r["sess"], prev=p, cur=r, prev_cat=p["cat"], anyc=r["anyc"], hardc=r["hardc"],
                                      dt=(r["t0"] - p["t1"]), dt_app=(r.get("k_app", r["t0"]) - p.get("k_app", p["t0"]))))
                ever_any = ever_any or r["anyc"]; ever_hard = ever_hard or r["hardc"]
        G = dict(n_sess=len(set(r["sess"] for r in rows)), n_enc=len(rows))
        lines.append(f"\n## {gname}  (세션 {G['n_sess']}, 만남 {G['n_enc']}, 닿음 {sum(r['anyc'] for r in rows)}, 세게 {sum(r['hardc'] for r in rows)})")
        # 1) by encounter index
        lines.append("\n만남 순번별 (순번 = 그 세션에서 그 상자를 몇 번째로 지나는가; 상자 치우기 전 60 s)")
        lines.append("| 순번 | 만남 | 닿음 % | 세게 % | 여유 중앙 cm | 여유 10 cm 안(안 닿음) % | 앞 만남까지 한 번이라도 닿은 상자의 몫 % |")
        lines.append("|---|---|---|---|---|---|---|")
        byn = {}
        for n in range(0, 10):
            sel = [r for r in rows if (r["n"] == n if n < 9 else r["n"] >= 9)]
            if not sel:
                continue
            pa = boot_rate(sel, "anyc", None); ph = boot_rate(sel, "hardc", None)
            for r in sel:
                r["narrow"] = (not r["anyc"]) and r["clear"] < 0.10
            pn = boot_rate(sel, "narrow", None)
            cl = np.median([r["clear"] for r in sel]) * 100
            ev = np.mean([r["ever_any_before"] for r in sel]) * 100
            byn[n] = dict(any=pa, hard=ph, narrow=pn, clear_med=float(cl), ever=float(ev))
            lines.append(f"| {n + 1}{'+' if n == 9 else ''} | {len(sel)} | {fmt(*pa)[:-0] if False else fmt(*pa).split(' (n')[0]} | "
                         f"{fmt(*ph).split(' (n')[0]} | {cl:.1f} | {fmt(*pn).split(' (n')[0]} | {ev:.1f} |")
        # slope: logistic-ish via linear probability on n (1..), session bootstrap
        nn_ = np.array([min(r["n"], 9) for r in rows], float); ya = np.array([r["anyc"] for r in rows], float)
        yh = np.array([r["hardc"] for r in rows], float)
        sess = np.array([r["sess"] for r in rows]); us, inv = np.unique(sess, return_inverse=True)

        def slope(y, m=None):
            m = np.ones(len(y), bool) if m is None else m
            x = nn_[m]; yy = y[m]
            if len(np.unique(x)) < 2:
                return np.nan
            return float(np.polyfit(x, yy, 1)[0])
        sl = {}
        for nm, y, m in (("any_all", ya, None), ("hard_all", yh, None), ("any_n2plus", ya, nn_ >= 1), ("hard_n2plus", yh, nn_ >= 1)):
            s0 = slope(y, m)
            bs = []
            groups_idx = [np.nonzero(inv == i)[0] for i in range(len(us))]
            for _ in range(400):
                pick = rng.integers(0, len(us), len(us))
                ii = np.concatenate([groups_idx[i] for i in pick])
                mm = np.ones(len(ii), bool) if m is None else m[ii]
                x = nn_[ii][mm]; yy = y[ii][mm]
                bs.append(np.polyfit(x, yy, 1)[0] if len(np.unique(x)) > 1 else np.nan)
            sl[nm] = (s0, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5)))
        lines.append(f"\n순번 1 늘 때 접촉률 변화(직선 기울기, %p/만남): 닿음 {100 * sl['any_all'][0]:+.3f} [{100 * sl['any_all'][1]:+.3f}, {100 * sl['any_all'][2]:+.3f}], "
                     f"세게 {100 * sl['hard_all'][0]:+.3f} [{100 * sl['hard_all'][1]:+.3f}, {100 * sl['hard_all'][2]:+.3f}]; "
                     f"2번째 이후만: 닿음 {100 * sl['any_n2plus'][0]:+.3f} [{100 * sl['any_n2plus'][1]:+.3f}, {100 * sl['any_n2plus'][2]:+.3f}]")
        # 2) transition table
        lines.append("\n직전 만남 결과 -> 이번 만남 결과 (같은 상자, 연속 두 만남)")
        lines.append("| 직전 결과 | 쌍 | 이번 닿음 % | 이번 세게 % | 이번 넓게(10 cm 이상) % | 이번 여유 중앙 cm | 직전 대비 여유 변화 중앙 cm |")
        lines.append("|---|---|---|---|---|---|---|")
        trans = {}
        for c in CATS:
            sel = [p for p in pairs if p["prev_cat"] == c]
            if not sel:
                continue
            for p in sel:
                p["wide"] = p["cur"]["cat"] == "W"
            pa = boot_rate(sel, "anyc", None); ph = boot_rate(sel, "hardc", None); pw = boot_rate(sel, "wide", None)
            cm = np.median([p["cur"]["clear"] for p in sel]) * 100
            dcm = np.median([p["cur"]["clear"] - p["prev"]["clear"] for p in sel]) * 100
            trans[c] = dict(any=pa, hard=ph, wide=pw, clear_med=float(cm), dclear_med=float(dcm))
            lines.append(f"| {CNAME[c]} | {len(sel)} | {fmt(*pa).split(' (n')[0]} | {fmt(*ph).split(' (n')[0]} | {fmt(*pw).split(' (n')[0]} | {cm:.1f} | {dcm:+.1f} |")
        # contacted-before vs not (rate ratio)
        selc = [p for p in pairs if p["prev_cat"] in ("S", "H")]; seln = [p for p in pairs if p["prev_cat"] in ("W", "N")]
        ra = boot_rate(selc, "anyc", None); rn = boot_rate(seln, "anyc", None)
        rha = boot_rate(selc, "hardc", None); rhn = boot_rate(seln, "hardc", None)
        # ratio CI by joint bootstrap
        def ratio_ci(A, B, key):
            sa = np.array([p["sess"] for p in A]); ya_ = np.array([float(p[key]) for p in A])
            sb = np.array([p["sess"] for p in B]); yb_ = np.array([float(p[key]) for p in B])
            us_ = np.unique(np.concatenate([sa, sb]))
            ia = {u: [] for u in us_}; ib = {u: [] for u in us_}
            for i, s in enumerate(sa):
                ia[s].append(i)
            for i, s in enumerate(sb):
                ib[s].append(i)
            na = np.array([ya_[ia[u]].sum() for u in us_]); da = np.array([len(ia[u]) for u in us_], float)
            nb_ = np.array([yb_[ib[u]].sum() for u in us_]); db = np.array([len(ib[u]) for u in us_], float)
            idx = rng.integers(0, len(us_), (NB, len(us_)))
            r_ = (na[idx].sum(1) / np.maximum(da[idx].sum(1), 1)) / np.maximum(nb_[idx].sum(1) / np.maximum(db[idx].sum(1), 1), 1e-9)
            r0 = (ya_.mean() if len(ya_) else np.nan) / max(yb_.mean() if len(yb_) else np.nan, 1e-9)
            return float(r0), float(np.percentile(r_, 2.5)), float(np.percentile(r_, 97.5))
        rr_any = ratio_ci(selc, seln, "anyc") if selc and seln else (np.nan,) * 3
        rr_hard = ratio_ci(selc, seln, "hardc") if selc and seln else (np.nan,) * 3
        lines.append(f"\n직전에 닿은 뒤 / 안 닿은 뒤: 닿음 {fmt(*ra)} / {fmt(*rn)} -> 비 {rr_any[0]:.1f} [{rr_any[1]:.1f}–{rr_any[2]:.1f}]; "
                     f"세게 {fmt(*rha)} / {fmt(*rhn)} -> 비 {rr_hard[0]:.1f} [{rr_hard[1]:.1f}–{rr_hard[2]:.1f}]")
        # time between consecutive encounters
        dts = np.array([p["dt_app"] for p in pairs if "k_app" in p["cur"] and "k_app" in p["prev"]])
        dts_c = np.array([p["dt_app"] for p in selc if "k_app" in p["cur"] and "k_app" in p["prev"]])
        dts_h = np.array([p["cur"].get("k_app", p["cur"]["t0"]) - (p["prev"]["t0"]) for p in pairs if p["prev_cat"] == "H"])
        if len(dts):
            lines.append(f"연속 두 만남의 접근 시점 간격 [결정]: 전체 중앙 {np.median(dts):.0f} (p10 {np.percentile(dts, 10):.0f}, p90 {np.percentile(dts, 90):.0f}); "
                         f"직전에 닿은 쌍 중앙 {np.median(dts_c) if len(dts_c) else np.nan:.0f} (p90 {np.percentile(dts_c, 90) if len(dts_c) else np.nan:.0f}); "
                         f"세게 닿은 만남 시작 -> 다음 접근 중앙 {np.median(dts_h) if len(dts_h) else np.nan:.0f}")
        # 3) same approach -> same outcome
        lines.append("\n같은 접근 -> 같은 결과: 연속 두 만남의 접근 상태(상자 중심 4 m 앞에서 차 틀로 본 상자 옆 위치 y, 속도 v) 차이별")
        lines.append("| 직전 결과 | 접근 옆 위치 차 |Δy| | 쌍 | 이번 닿음 % | 이번 세게 % | 지난 쪽과 같은 쪽 % |")
        lines.append("|---|---|---|---|---|---|")
        same3 = {}
        for cgrp, cname in ((("S", "H"), "닿음(스침·세게)"), (("W", "N"), "안 닿음")):
            sel = [p for p in pairs if p["prev_cat"] in cgrp and "y_app" in p["cur"] and "y_app" in p["prev"]]
            for lo, hi in ((0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 9)):
                ss = [p for p in sel if lo <= abs(p["cur"]["y_app"] - p["prev"]["y_app"]) < hi]
                if not ss:
                    continue
                for p in ss:
                    p["same_side"] = p["cur"]["side"] == p["prev"]["side"]
                pa = boot_rate(ss, "anyc", None); ph = boot_rate(ss, "hardc", None); psd = boot_rate(ss, "same_side", None)
                same3[f"{cname}|{lo}-{hi}"] = dict(any=pa, hard=ph, same=psd)
                lines.append(f"| {cname} | {100 * lo:.0f}–{'∞' if hi > 5 else f'{100 * hi:.0f}'} cm | {len(ss)} | {fmt(*pa).split(' (n')[0]} | "
                             f"{fmt(*ph).split(' (n')[0]} | {fmt(*psd).split(' (n')[0]} |")
        # how much of the re-hits does "same approach" explain: share of re-contacts whose approach was within 5 cm / 0.3 m/s of the previous contacted pass
        rc = [p for p in pairs if p["prev_cat"] in ("S", "H") and p["anyc"] and "y_app" in p["cur"] and "y_app" in p["prev"]]
        rc_all = [p for p in pairs if p["prev_cat"] in ("S", "H") and "y_app" in p["cur"] and "y_app" in p["prev"]]
        if rc:
            dy = np.array([abs(p["cur"]["y_app"] - p["prev"]["y_app"]) for p in rc]); dv = np.array([abs(p["cur"]["v_app"] - p["prev"]["v_app"]) for p in rc])
            dy_all = np.array([abs(p["cur"]["y_app"] - p["prev"]["y_app"]) for p in rc_all])
            dv_all = np.array([abs(p["cur"]["v_app"] - p["prev"]["v_app"]) for p in rc_all])
            dyn = np.array([abs(p["cur"]["y_app"] - p["prev"]["y_app"]) for p in pairs if p["prev_cat"] in ("W", "N") and "y_app" in p["cur"] and "y_app" in p["prev"]])
            dvn = np.array([abs(p["cur"]["v_app"] - p["prev"]["v_app"]) for p in pairs if p["prev_cat"] in ("W", "N") and "y_app" in p["cur"] and "y_app" in p["prev"]])
            lines.append(f"다시 닿은 {len(rc)}쌍의 접근 차: |Δy| 중앙 {100 * np.median(dy):.1f} cm (p90 {100 * np.percentile(dy, 90):.1f}), |Δv| 중앙 {np.median(dv):.2f} m/s; "
                         f"닿은 뒤 모든 쌍 |Δy| 중앙 {100 * np.median(dy_all):.1f} cm, |Δv| {np.median(dv_all):.2f}; 안 닿은 뒤 쌍 |Δy| {100 * np.median(dyn):.1f} cm, |Δv| {np.median(dvn):.2f}. "
                         f"다시 닿은 쌍 중 접근이 5 cm·0.3 m/s 안에서 반복된 몫 {100 * np.mean((dy < 0.05) & (dv < 0.3)):.0f} %")
            G["rehit_dy_med"] = float(np.median(dy)); G["rehit_same_share"] = float(np.mean((dy < 0.05) & (dv < 0.3)))
        G.update(byn=byn, trans=trans, slope=sl, rr_any=rr_any, rr_hard=rr_hard, same=same3,
                 dt_app_med=float(np.median(dts)) if len(dts) else None, dt_app=dts.tolist(), dt_app_c=dts_c.tolist(),
                 dt_hit_next=dts_h.tolist())
        res[gname] = G
    txt = "\n".join(lines)
    print(txt)
    open(pref + ".md", "w").write(txt)
    json.dump(res, open(pref + ".json", "w"), default=float)


if __name__ == "__main__":
    main()
