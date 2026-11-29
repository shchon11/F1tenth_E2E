"""대회 주행 bag(/scan, UST-10LX)으로 LiDAR 누락과 거리 잡음을 다시 잼 (11-30, 정지 측정 한 장면의 값을 주행으로 교차 확인).
읽기: sqlite3 + CDR 직접(docs/pm/realcar-2026-11-29/scan_invalid.py와 같은 방식).
 1. 누락: 무효 = 유한하지 않음 / rmin 이하 / rmax 이상 / 0. 고립 누락 = 무효인데 양옆 빔이 유효하고 둘 다 가까움(< 6 m, 이웃 차
    < 0.3 m: 벽 위의 점이 혼자 빠짐) -- 먼 곳 무반사와 구분. 비율 = 고립 누락 / (양옆이 그 조건인 빔 전체).
 2. 무효가 몰리는 곳: 방위 30° 구간별 무효 비율, 무효 빔의 이웃 유효 거리 분포(먼 쪽이면 최대 거리 밖 무반사).
 3. 거리 잡음: 이웃 21빔(5°)이 한 직선(벽)에 놓인 구간을 찾아(직선 맞춤 뒤 잔차 rms < 3 cm, 모든 빔 유효), 가운데 빔의 직선
    잔차를 거리 구간·입사각 구간별로 모아 표준편차의 중앙. 한 스캔 안(25 ms)의 차 움직임은 5° 구간에서 무시할 만함. 벽 자체의
    거칠기가 섞여 있어 위쪽 한계.
인자: 출력 json bag.db3 ..."""
import json
import sqlite3
import struct
import sys

import numpy as np


def scans(db, topic="/scan", every=1):
    c = sqlite3.connect(db)
    tid = [r[0] for r in c.execute("select id from topics where name=?", (topic,))]
    if not tid:
        return
    n = 0
    for (data,) in c.execute("select data from messages where topic_id=? order by timestamp", (tid[0],)):
        n += 1
        if n % every:
            continue
        o = 4 + 8
        (ln,) = struct.unpack_from("<I", data, o); o += 4 + ln; o += (-(o - 4)) % 4
        amin, amax, ainc, tinc, st, rmin, rmax = struct.unpack_from("<7f", data, o); o += 28
        (cnt,) = struct.unpack_from("<I", data, o); o += 4
        yield amin, ainc, rmin, rmax, np.frombuffer(data, "<f4", cnt, o).astype(np.float64)


def main():
    out = {}
    R_EDGES = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]; I_EDGES = [0.0, 50.0, 65.0, 80.0, 90.01]
    for db in sys.argv[2:]:
        R = []; meta = None
        for amin, ainc, rmin, rmax, r in scans(db, every=2):
            R.append(r); meta = (amin, ainc, rmin, rmax)
        R = np.stack(R); amin, ainc, rmin, rmax = meta
        n = R.shape[1]
        ang = amin + ainc * np.arange(n)
        inv = ~np.isfinite(R) | (R <= rmin) | (R >= rmax) | (R == 0)
        Rv = np.where(inv, np.nan, R)
        # 1. isolated dropouts
        l, rr = Rv[:, :-2], Rv[:, 2:]
        cond = np.isfinite(l) & np.isfinite(rr) & (l < 6.0) & (rr < 6.0) & (np.abs(l - rr) < 0.3)
        iso = cond & inv[:, 1:-1]
        # 2. where invalid beams sit
        sector = {}
        for lo in range(-135, 135, 30):
            m = (np.degrees(ang) >= lo) & (np.degrees(ang) < lo + 30)
            sector[f"{lo}..{lo + 30}"] = round(float(inv[:, m].mean()), 4)
        nb = np.nanmax(np.stack([np.pad(Rv, ((0, 0), (1, 0)), constant_values=np.nan)[:, :-1],
                                 np.pad(Rv, ((0, 0), (0, 1)), constant_values=np.nan)[:, 1:]]), 0)
        nbi = nb[inv]
        far_share = float(np.mean(nbi[np.isfinite(nbi)] > 8.0)) if np.isfinite(nbi).any() else None
        # 3. range noise on straight walls
        W = 10
        res_by = {}
        xs = np.cos(ang); ys = np.sin(ang)
        rng = np.random.default_rng(0)
        rows = rng.choice(R.shape[0], size=min(600, R.shape[0]), replace=False)
        samples = []
        for t in rows:
            r = Rv[t]
            for c0 in range(W, n - W, 7):
                seg = r[c0 - W: c0 + W + 1]
                if not np.isfinite(seg).all() or seg.max() > 9.5:
                    continue
                X = seg * xs[c0 - W: c0 + W + 1]; Y = seg * ys[c0 - W: c0 + W + 1]
                P = np.stack([X, Y], 1); mu = P.mean(0); U, S, Vt = np.linalg.svd(P - mu)
                nrm = Vt[1]
                d = (P - mu) @ nrm
                if np.sqrt(np.mean(d ** 2)) > 0.03:
                    continue
                inc = np.degrees(np.arccos(min(1.0, abs(nrm @ np.array([xs[c0], ys[c0]])))))
                cosb = abs(nrm @ np.array([xs[c0], ys[c0]]))
                samples.append((r[c0], inc, d[W] / max(cosb, 0.05)))     # the residual along the beam
        S_ = np.array(samples)
        by_r = {}
        for k in range(5):
            m = (S_[:, 0] >= R_EDGES[k]) & (S_[:, 0] < R_EDGES[k + 1])
            if m.sum() >= 50:
                v = S_[m, 2]; v = v[np.abs(v) < 0.2]
                by_r[f"{R_EDGES[k]}-{R_EDGES[k + 1]}"] = dict(n=int(m.sum()), sd_mm=round(float(1e3 * 1.4826 * np.median(np.abs(v - np.median(v)))), 2))
        by_i = {}
        for k in range(4):
            m = (S_[:, 1] >= I_EDGES[k]) & (S_[:, 1] < I_EDGES[k + 1]) & (S_[:, 0] >= 1) & (S_[:, 0] < 4)
            if m.sum() >= 50:
                v = S_[m, 2]; v = v[np.abs(v) < 0.2]
                by_i[f"{I_EDGES[k]}-{I_EDGES[k + 1]}"] = dict(n=int(m.sum()), sd_mm=round(float(1e3 * 1.4826 * np.median(np.abs(v - np.median(v)))), 2))
        name = db.split("/")[-1]
        out[name] = dict(scans=int(R.shape[0]), rmin=float(rmin), rmax=float(rmax), invalid_all=round(float(inv.mean()), 4),
                         isolated_dropout=round(float(iso.sum() / max(cond.sum(), 1)), 5), isolated_n=int(cond.sum()),
                         invalid_by_sector_deg=sector, invalid_neighbour_beyond_8m_share=far_share,
                         wall_noise_by_range=by_r, wall_noise_by_incidence_1_4m=by_i, wall_samples=int(len(S_)))
        print(name, json.dumps(out[name]), flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
