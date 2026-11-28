"""출력 쪽 검사 (학습 없음, CPU). 구조 심사 2026-11-29.
상자 접근마다(상자 중심이 차 기준 앞 0.3-5 m, 옆 2 m 안) 결정마다 '계획이 상자 자리에서 지나는 옆 위치' o = 계획 경로의 y(상자 x에서) - 상자 중심 y.
|o| < 상자 옆 반폭 + 차 반폭(0.155 m) 이면 계획이 상자를 관통(평균이 두 쪽 사이 = 상자 위). 접근 결과(세게 / 스침 / 깨끗)별로
거리 칸마다 관통 비율, 마지막 1.5 s 안의 쪽 바뀜 비율, 그리고 '학습 잡음 1 sd'(첫 단계 조향 pre-tanh 0.3)가 1 s 점을 옆으로 옮기는
크기와 관통 여유(상자 밖으로 나가는 데 필요한 옆 이동)의 비.
결과: /data/pm-arch-review-2026-11-29/output_head.json"""
import json, os, sys
import numpy as np

D = "/data/pm-arch-review-2026-11-29"
RES = {}
for r in ("solo_ideal_s", "solo_map"):
    z = np.load(f"{D}/{r}.npz", allow_pickle=True); L = np.load(f"{D}/lab_{r}.npz")
    st = z["st"]; pl = z["pl"]; cnt = z["cnt"]
    T, B = z["rs"].shape
    ctr = L["box_ctr"]                                   # (T, B, S, 2) car frame
    sid = z["sid"][:T]; keep = (sid >= 0).any(0).any(0); sid = sid[..., keep]; pose = z["pose"][:T][:, :, keep]
    S = ctr.shape[2]
    fp = {int(k[3:]): z[k] for k in z.files if k.startswith("fp_")}
    dcnt = np.diff(np.concatenate([np.zeros((1, B, 6)), cnt], 0), axis=0)
    on_p, hard_p = dcnt[..., 1] > 0, dcnt[..., 4] > 0
    # plan points in the car frame at each decision
    c, s_ = np.cos(st[:T, :, 2]), np.sin(st[:T, :, 2])
    dx = pl[..., 0] - st[:T, :, None, 0]; dy = pl[..., 1] - st[:T, :, None, 1]
    px = dx * c[..., None] + dy * s_[..., None]; py = -dx * s_[..., None] + dy * c[..., None]      # (T, B, 10)
    rows = []
    for b in range(B):
        for j in range(S):
            if sid[0, b, j] < 0:
                continue
            f = fp[int(sid[0, b, j])]; half_lat = float(np.abs(f[:, 1]).max())     # approx: box yaw relative to the car ignored below
            x = ctr[:, b, j, 0]; y = ctr[:, b, j, 1]
            near = (x > 0.3) & (x < 5.0) & (np.abs(y) < 2.0)
            # split into approaches (runs of `near`)
            t = 0
            while t < T:
                if not near[t]:
                    t += 1; continue
                t1 = t
                while t1 < T and near[t1]:
                    t1 += 1
                # outcome: a prop contact onset in the approach or 0.5 s after, while this box is the nearest (|x| < 0.8)
                tw = slice(t, min(T, t1 + 6))
                close = (np.abs(ctr[tw, b, j, 0]) < 0.8) & (np.abs(ctr[tw, b, j, 1]) < 0.8)
                hit_h = bool((hard_p[tw, b] & close).any()); hit_any = bool((on_p[tw, b] & close).any())
                out = "hard" if hit_h else ("graze" if hit_any else "clean")
                for tt in range(t, t1):
                    reach = px[tt, b, -1]
                    if reach < x[tt]:
                        o = np.nan                                   # the plan ends before the box
                    else:
                        o = float(np.interp(x[tt], np.concatenate([[0.0], px[tt, b]]), np.concatenate([[0.0], py[tt, b]]))) - y[tt]
                    rows.append((b, j, t, tt, x[tt], o, half_lat + 0.155, out))
                t = t1
    if not rows:
        continue
    arr = np.array([(a[0], a[1], a[2], a[3], a[4], a[5], a[6]) for a in rows], np.float64)
    outc = np.array([a[7] for a in rows])
    res = {}
    for oc in ("hard", "graze", "clean"):
        m = outc == oc
        n_app = len({(int(a[0]), int(a[1]), int(a[2])) for a in arr[m]})
        res[oc] = {"approaches": n_app}
        for lo, hi in ((0.3, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 5.0)):
            mm = m & (arr[:, 4] >= lo) & (arr[:, 4] < hi) & np.isfinite(arr[:, 5])
            thr = arr[mm, 6]; o = arr[mm, 5]
            res[oc][f"through_box@{lo}-{hi}m"] = float((np.abs(o) < thr).mean()) if mm.any() else None
            res[oc][f"abs_offset_med@{lo}-{hi}m"] = float(np.median(np.abs(o))) if mm.any() else None
        # side flips in the last 1.5 s of the approach (x < ~7.5 m at 5 m/s ... use the last 15 decisions)
        flips = []
        keys = sorted({(int(a[0]), int(a[1]), int(a[2])) for a in arr[m]})
        for k in keys:
            mk = m & (arr[:, 0] == k[0]) & (arr[:, 1] == k[1]) & (arr[:, 2] == k[2]) & np.isfinite(arr[:, 5])
            o = arr[mk, 5][-15:]
            sg = np.sign(o[np.abs(o) > 0.02])
            flips.append(bool((np.diff(sg) != 0).any()) if len(sg) > 1 else False)
        res[oc]["side_flip_last_1.5s"] = float(np.mean(flips)) if flips else None
    RES[r] = res
    print(r, json.dumps(res, indent=0), flush=True)
json.dump(RES, open(f"{D}/output_head.json", "w"), indent=1)
