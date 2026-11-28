"""The training-judgement baseline (PM 11-29): 3 maps x 3 drivers, real condition, dev sessions.
Per (driver, map): consecutive clean laps, re-contact ratio, best lap, empty-section speed / lap, lap after the removal
(docs/pm/redesign-2026-11-29/RUN_PLAN.md section 1, items 1-2):
  empty decision = no live box from 1 m behind to 10 m ahead along the track (here: along the course centre line), after the
    first start-line crossing, not within 1 s of a restart; 0.5 m bins round the lap, v_b = mean speed of the empty decisions
    in a bin (all sessions pooled); empty lap = sum(0.5 / v_b) over covered bins / covered share
  lap after removal = laps counted from the first start-line crossing after the removal, the first 2 dropped, the median of the
    rest (all sessions pooled)
Usage: python judge_baseline.py DATA (scored records under DATA/raw/realmaps-2.0.0)"""
import os
import sys
import json

import numpy as np

sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
from f1sim.compbench import score as S  # noqa: E402

D = sys.argv[1] if len(sys.argv) > 1 else "/data/compbench2/data"
RAW = os.path.join(D, "raw", "realmaps-2.0.0", "qual", "real")
DRV = [("scan31b_u475", "scan31b u475"), ("hs43b_u900", "hs43b u900"), ("oct", "10월 선정 정책")]
MAPS = [("k26scan", "IFAC 2026"), ("icra2026_classic", "ICRA 2026 Classic"), ("kr25_iccas", "ICCAS 2025")]


def proj_s(xy, line):
    """(N,) arc length of the nearest centre-line point of each xy (N, 2)"""
    cl, s_cl, _ = line
    out = np.empty(len(xy))
    for i in range(0, len(xy), 4096):
        d2 = ((xy[i:i + 4096, None, :] - cl[None]) ** 2).sum(-1)
        out[i:i + 4096] = s_cl[d2.argmin(1)]
    return out


def extra(fn, R):
    z = np.load(fn, allow_pickle=False)
    job = json.load(open(fn[:-4] + ".job.json"))
    line = S.course_line(job["track"])
    cl, s_cl, Lc = line
    dt = float(z["dt"]); rs = z["rs"].astype(bool); T, B = rs.shape
    st = z["st"].astype(float)
    k_rm = int(round(float(z["rm_t"]) / dt))
    rem_c = S.centerline_rem(st[:, :, :2], rs, line)          # car along the centre line (windowed)
    s_car = np.mod(Lc - rem_c[:T], Lc)
    sid, pose = z["sid"], z["pose"]
    # the progress the scorer used (field or centre line) for laps
    if R.get("progress") == "centerline":
        rem, L = rem_c, np.full(B, Lc)
    else:
        rem = z["rem"]; L = z["lapL"][z["tid"][0].astype(int)].astype(float)
    P = S.progress(rem, L)
    nb = int(np.ceil(Lc / 0.5))
    vsum = np.zeros(nb); vcnt = np.zeros(nb)
    after = []
    for b in range(B):
        k0 = S.first_crossing(rem[:, b], L[b])
        if k0 is None:
            continue
        # live boxes along the line, per decision (boxes can be pushed: their pose at that decision; none after removal)
        live = (sid[:T, b] >= 0) & (np.arange(T) < k_rm)[:, None]
        bs = np.full(live.shape, np.nan)
        if live.any():
            kk, jj = np.nonzero(live)
            bs[kk, jj] = proj_s(pose[kk, b, jj, :2].astype(float), line)
        ahead = np.mod(bs - s_car[:, b][:, None] + 0.5 * Lc, Lc) - 0.5 * Lc       # box minus car along the line
        blocked = np.nan_to_num((ahead >= -1.0) & (ahead <= 10.0), nan=0).astype(bool).any(1)
        ok = np.zeros(T, bool); ok[k0:] = True
        for k in np.nonzero(rs[:, b])[0]:
            ok[k:k + int(round(1.0 / dt)) + 1] = False
        emp = ok & ~blocked
        bins = (s_car[emp, b] / 0.5).astype(int).clip(0, nb - 1)
        np.add.at(vsum, bins, np.abs(st[:T, b, 3][emp]))
        np.add.at(vcnt, bins, 1.0)
        # laps from the first crossing after the removal, first 2 dropped
        r = S.fill_nan(rem[:, b][:, None])[:, 0]
        j = np.nonzero((r[k_rm + 1:] - r[k_rm:-1]) > 0.5 * L[b])[0]
        if len(j):
            _, lt = S.laps_from_progress(k_rm + int(j[0]) + 1, P[:, b], L[b], dt)
            after += lt[2:]
    cov = vcnt > 0
    v_b = vsum[cov] / vcnt[cov]
    empty_lap = float((0.5 / v_b).sum() / cov.mean()) if cov.any() else np.nan
    return dict(empty_speed=float(vsum.sum() / max(vcnt.sum(), 1)), empty_lap=empty_lap, covered=float(cov.mean()),
                after_lap=float(np.median(after)) if after else np.nan, after_n=len(after))


def main():
    print("| 지도 | 드라이버 | 세션 | 무충돌 연속 바퀴 [95 %] | 재접촉 비 [95 %] (직전 닿은 쌍) | 최고 랩 s | 빈 구간 속도 m/s | 빈 구간 랩 s (덮은 몫) | 치운 뒤 랩 s (바퀴 수) | 완주 실패 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m, mn in MAPS:
        for d, dn in DRV:
            fn = os.path.join(RAW, d, f"{m}_s20261129.npz")
            if not os.path.exists(fn[:-4] + ".score.json"):
                print(f"| {mn} | {dn} | (기록 없음) |")
                continue
            R = S.score_record(fn)
            json.dump(R, open(fn[:-4] + ".score.json", "w"), default=float)
            rows = R["sessions"]
            cl = [r["layout"] for r in rows]
            stv = S.boot(np.array([r["streak_hard"] for r in rows], float), cl)
            est, lo, hi = S.recontact_boot(rows)
            e = extra(fn, R)
            best = np.array([r["best"] for r in rows], float)
            dnf = np.mean([r["dnf"] for r in rows])
            tag = "" if est[3] >= 50 else ", 판정 불가"
            print(f"| {mn} | {dn} | {len(rows)} | {stv[0]:.1f} [{stv[1]:.1f}–{stv[2]:.1f}] | {est[1]:.1f} [{lo[1]:.1f}–{hi[1]:.1f}] ({int(est[3])}{tag}) | "
                  f"{np.nanmedian(best):.2f} | {e['empty_speed']:.2f} | {e['empty_lap']:.2f} ({100 * e['covered']:.0f} %) | "
                  f"{e['after_lap']:.2f} ({e['after_n']}) | {100 * dnf:.0f} % |", flush=True)


if __name__ == "__main__":
    main()
