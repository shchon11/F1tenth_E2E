"""compbench2 tables (2026-11-29): per-map tables, the equal-weight average over the unseen maps, paired driver comparisons,
the bridge to the 11-28 tables. Reads the scored records under DATA (default /data/compbench2) -> markdown on stdout.
Usage: python tables.py [DATA]"""
import os
import sys
import glob
import json

import numpy as np

sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
from f1sim.compbench.score import boot, paired, recontact_boot  # noqa: E402

DATA = next((a for a in sys.argv[1:] if not a.startswith("--")), "/data/compbench2")
RAW = os.path.join(DATA, "raw", "realmaps-2.0.0")
MAPS = ["k26scan", "kr25_iccas", "icra2022", "iv2026", "icra2026_classic", "icra2025", "pnu2025", "iccas2024", "iv2024", "cdc2024",
        "icra2023_long", "icra2023_short", "german2022"]
UNSEEN = MAPS[1:]
MAP_NAME = {"k26scan": "IFAC 2026", "kr25_iccas": "ICCAS 2025", "icra2022": "ICRA 2022", "iv2026": "IV 2026",
            "icra2026_classic": "ICRA 2026 Classic", "icra2025": "ICRA 2025", "pnu2025": "PNU 2025", "iccas2024": "ICCAS 2024",
            "iv2024": "IV 2024", "cdc2024": "CDC 2024", "icra2023_long": "ICRA 2023 긴", "icra2023_short": "ICRA 2023 짧은",
            "german2022": "German Open 2022"}
BOXED = {"k26scan", "kr25_iccas", "icra2022", "icra2026_classic", "pnu2025", "iccas2024", "iv2024", "cdc2024", "icra2023_long",
         "icra2023_short"}
DRV = ["oct", "scan31b_u475", "hs43b_u900", "rc42a_u950", "ftg_at_k26comp"]
DRV_NAME = {"oct": "10월 선정 정책", "scan31b_u475": "scan31b u475", "hs43b_u900": "hs43b u900", "rc42a_u950": "rc42a u950",
            "ftg_at_k26comp": "Follow-the-Gap"}
RC_MIN = 50          # pairs after a touched encounter below this: "판정 불가"
KEYS = ("best", "streak_hard", "clean", "dnf", "wall_hard", "box_hard", "spins", "n_laps")


def load(cond, seed=20261129):
    """{(driver, map): [session rows]}"""
    out = {}
    for f in glob.glob(os.path.join(RAW, "qual", cond, "*", f"*_s{seed}.score.json")):
        R = json.load(open(f))
        d = os.path.basename(os.path.dirname(f))
        rows = [dict(r, map_id=R["map_id"], seed=R["seed"], progress=R.get("progress", "field")) for r in R["sessions"]]
        out[(d, R["map_id"])] = rows
    return out


def col(rows, k):
    return np.array([r.get(k, np.nan) for r in rows], float)


def f(t, d=2, pct=False):
    e, lo, hi = t
    if not np.isfinite(e):
        return "–"
    if pct:
        return f"{100 * e:.0f} % [{100 * lo:.0f}–{100 * hi:.0f}]"
    return f"{e:.{d}f} [{lo:.{d}f}–{hi:.{d}f}]"


def per_map_line(rows, boxed):
    cl = [r["layout"] for r in rows]
    best = col(rows, "best")
    return [f"{np.nanmedian(best):.2f}" if np.isfinite(best).any() else "–",
            f(boot(col(rows, "streak_hard"), cl), 1), f(boot(col(rows, "clean"), cl), pct=True), f(boot(col(rows, "dnf"), cl), pct=True),
            f(boot(col(rows, "wall_hard"), cl)), f(boot(col(rows, "box_hard"), cl)) if boxed else "(상자 없음)",
            f(boot(col(rows, "spins"), cl)), f"{np.nanmean(col(rows, 'n_laps')):.1f}"]


HEAD = "| 드라이버 | 세션 | 최고 랩 s (세션 중앙) | 무충돌 연속 바퀴 | 한 번도 세게 안 닿은 세션 | 완주 실패 | 벽 세게/세션 | 상자 세게/세션 | 스핀/세션 | 바퀴 수 |\n|---|---|---|---|---|---|---|---|---|---|"


def strat_boot(per_map_vals, n=2000, seed=0):
    """equal-weight mean over maps of per-map session means; bootstrap: layouts resampled within each map"""
    rng = np.random.default_rng(seed)
    est = float(np.mean([np.nanmean(v) for v, _ in per_map_vals]))
    bs = np.empty(n)
    groups = []
    for v, cl in per_map_vals:
        u = sorted(set(cl))
        groups.append([np.flatnonzero(np.asarray(cl) == k) for k in u])
    for i in range(n):
        m = []
        for (v, cl), g in zip(per_map_vals, groups):
            pick = rng.integers(0, len(g), len(g))
            m.append(np.nanmean(v[np.concatenate([g[j] for j in pick])]))
        bs[i] = np.mean(m)
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    out = []
    conds = ["real", "stress", "ideal", "legacy"]
    data = {c: load(c) for c in conds}
    # best lap reference per map: the fastest driver's median best in 'real'
    ref = {}
    for m in MAPS:
        meds = [np.nanmedian(col(data["real"][(d, m)], "best")) for d in DRV if (d, m) in data["real"]
                and np.isfinite(col(data["real"][(d, m)], "best")).any()]
        ref[m] = min(meds) if meds else np.nan
    for c in conds:
        out.append(f"\n## 조건 {c}\n")
        for m in MAPS:
            lines = []
            for d in DRV:
                rows = data[c].get((d, m))
                if not rows:
                    continue
                lines.append("| " + " | ".join([DRV_NAME[d], str(len(rows))] + per_map_line(rows, m in BOXED)) + " |")
            if lines:
                pg = data[c][next(k for k in data[c] if k[1] == m)][0]["progress"]
                out.append(f"\n### {MAP_NAME[m]} ({m}{', 진행 = 코스 중심선' if pg == 'centerline' else ''})\n\n{HEAD}\n" + "\n".join(lines))
        # equal-weight over the unseen maps
        lines = []
        for d in DRV:
            have = [m for m in UNSEEN if (d, m) in data[c]]
            if len(have) < len(UNSEEN):
                if have:
                    lines.append(f"| {DRV_NAME[d]} | 지도 {len(have)}/12 | (모자람) |")
                continue
            pm = lambda k, ms=have: [(col(data[c][(d, m)], k), [r["layout"] for r in data[c][(d, m)]]) for m in ms]
            ratio = [np.nanmedian(col(data[c][(d, m)], "best")) / ref[m] for m in have
                     if np.isfinite(col(data[c][(d, m)], "best")).any() and np.isfinite(ref[m])]
            nolap = sum(1 for m in have if not np.isfinite(col(data[c][(d, m)], "best")).any())
            boxed = [m for m in have if m in BOXED]
            lines.append("| " + " | ".join([
                DRV_NAME[d], f"{len(have)}",
                (f"{100 * (np.exp(np.mean(np.log(ratio))) - 1):+.1f} %" if ratio else "–") + (f" (한 바퀴도 못 돈 지도 {nolap})" if nolap else ""),
                f(strat_boot(pm("streak_hard")), 1), f(strat_boot(pm("clean")), pct=True), f(strat_boot(pm("dnf")), pct=True),
                f(strat_boot(pm("wall_hard"))), f(strat_boot(pm("box_hard", boxed))), f(strat_boot(pm("spins")))]) + " |")
        if lines:
            out.append("\n### 처음 보는 지도 12개를 같은 무게로 합침\n\n최고 랩은 지도마다 `real` 조건 1위 드라이버의 세션 중앙값 대비(기하평균, + = 느림). "
                       "상자 세게 닿음은 상자를 놓는 지도 9개만.\n\n| 드라이버 | 지도 | 최고 랩 (1위 대비) | 무충돌 연속 바퀴 | 한 번도 세게 안 닿은 세션 | 완주 실패 | "
                       "벽 세게/세션 | 상자 세게/세션 | 스핀/세션 |\n|---|---|---|---|---|---|---|---|---|\n" + "\n".join(lines))
    # re-contact (PM 11-29): consecutive encounters of the same box, session bootstrap
    out.append("\n## 재접촉 (같은 상자의 연속 두 만남, 상자 치우기 전; 세션 단위 부트스트랩 95 % 구간)\n")
    out.append("재접촉률 = P(이번 닿음 | 직전 닿음), 재접촉 비 = 재접촉률 ÷ P(이번 닿음 | 직전 깨끗, 둘째 이후 만남), "
               f"다시 세게 = 이미 닿았던 상자에 다시 세게 닿은 횟수 / 상자 세션. 직전에 닿은 쌍이 {RC_MIN}개 미만이면 판정 불가.\n")
    out.append("| 조건 | 드라이버 | 지도 | 상자 세션 | 직전 닿은 쌍 | 재접촉률 % | 재접촉 비 | 다시 세게/세션 |\n|---|---|---|---|---|---|---|---|")
    for c in ("real", "stress", "legacy", "ideal"):
        for d in DRV:
            for scope, ms in (("IFAC 2026", ["k26scan"]), ("처음 보는 상자 지도 9개", [m for m in UNSEEN if m in BOXED])):
                rows = [r for m in ms for r in data[c].get((d, m), [])]
                have = sum(1 for m in ms if (d, m) in data[c])
                if not rows or have < len(ms):
                    continue
                est, lo, hi = recontact_boot(rows)
                nb = sum(1 for r in rows if r.get("box"))
                tag = "" if est[3] >= RC_MIN else " (판정 불가)"
                out.append(f"| {c} | {DRV_NAME[d]} | {scope} | {nb} | {int(est[3])}{tag} | {est[0]:.0f} [{lo[0]:.0f}–{hi[0]:.0f}] | "
                           f"{est[1]:.1f} [{lo[1]:.1f}–{hi[1]:.1f}] | {est[2]:.2f} [{lo[2]:.2f}–{hi[2]:.2f}] |")
    # paired comparisons (real): each November driver and FTG against the October pick, IFAC 2026 and unseen pooled
    out.append("\n## 짝 비교 (real, 같은 세션끼리; B − 10월 선정 정책; 구간이 0을 포함하면 '같음')\n")
    out.append("| B | 지도 | 무충돌 연속 바퀴 | 무충돌 세션 | 완주 실패 | 벽 세게/세션 | 상자 세게/세션 | 스핀/세션 |\n|---|---|---|---|---|---|---|---|")
    for d in DRV[1:]:
        for scope, ms in (("IFAC 2026", ["k26scan"]), ("처음 보는 12개", UNSEEN)):
            A = [r for m in ms for r in data["real"].get(("oct", m), [])]
            Bv = [r for m in ms for r in data["real"].get((d, m), [])]
            if not A or not Bv:
                continue
            cells = []
            for k in ("streak_hard", "clean", "dnf", "wall_hard", "box_hard", "spins"):
                p = paired(A, Bv, k)
                cells.append(f"{p['est']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]{'' if p['same'] else ' *'}")
            out.append(f"| {DRV_NAME[d]} | {scope} | " + " | ".join(cells) + " |")
    out.append("\n(* = 구간이 0을 포함하지 않음)\n")
    print("\n".join(out))


if __name__ == "__main__" and "--race" not in sys.argv:
    main()


def race_summary(cond="real", seed=20261129):
    """1v1 (race4, the driver's own copy): per driver x pace, half-lap starts (and 5 m behind) -> markdown"""
    out = ["| 드라이버 | 상대 배율 | 출발 | 경기 | 승률 | 따라잡은 경기 | 따라잡은 뒤 앞지름/경기 | 따라잡은 뒤 잃은 시간 s | 차 접촉/경기 (세게) | "
           "우리 과실 접촉/경기 | 벽·상자 세게/경기 | 스핀/경기 | 완주 실패 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for fn in sorted(glob.glob(os.path.join(RAW, "race", cond, "*", f"selfcopy_race4_s{seed}.score.json"))):
        R = json.load(open(fn))
        d = os.path.basename(os.path.dirname(fn))
        rows, ses = R["race"], R["sessions"]
        for c, cn in ((0, "반대편"), (1, "5 m 뒤")):
            for p in sorted({r["c_pace"] for r in rows}):
                idx = [i for i, r in enumerate(rows) if r["c_start"] == c and r["c_pace"] == p]
                if not idx:
                    continue
                rr = [rows[i] for i in idx]; ss = [ses[i] for i in idx]
                cl = [r["layout"] for r in rr]
                g = lambda k: np.array([r[k] for r in rr], float)
                gs = lambda k: np.array([s.get(k, np.nan) for s in ss], float)
                cau = g("caught") > 0
                out.append("| " + " | ".join([d, f"{p:.2f}", cn, str(len(rr)), f(boot(g("win"), cl), pct=True),
                                               f"{100 * cau.mean():.0f} %",
                                               f"{np.nanmean(g('passes_after')[cau]):.2f}" if cau.any() else "–",
                                               f"{np.nanmean(g('lost_after_s')[cau]):.1f}" if cau.any() else "–",
                                               f"{g('car_onsets').mean():.2f} ({g('car_hard').mean():.2f})", f"{g('ego_fault').mean():.2f}",
                                               f"{(gs('wall_hard') + gs('box_hard')).mean():.2f}", f"{np.nanmean(gs('spins')):.2f}",
                                               f"{100 * gs('dnf').mean():.0f} %"]) + " |")
    return "\n".join(out)


if __name__ == "__main__" and "--race" in sys.argv:
    print(race_summary())
