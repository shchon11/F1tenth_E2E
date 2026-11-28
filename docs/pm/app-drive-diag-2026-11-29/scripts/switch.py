"""PM 추가 과제 1·2: 추종기가 실제로 낸 조향 명령(40 Hz)의 계획 전환 계단과 스펙트럼, 서보·차체에 남는 몫, 흔들림의 주파수.
python switch.py 이름 ... -> 표 + /data/pm-app-drive-diag-2026-11-29/switch.json

구간: t > 3 s, 실제 속력 > 2 m/s, 차체 미끄럼각 |β| < 20°, 앞뒤 0.5 s 안에 벽 접촉 없음.
'완만한 구간': 1 s 이동 평균 경로 곡률 |r/v| < 0.15 1/m (직선·완만한 굽이).
스펙트럼: 1.6 s 창(64점, 해닝, 주파수 간격 0.625 Hz), 50 % 겹침, 위 구간 안에 통째로 들어가는 창만. 대역 진폭 = 대역 RMS [deg] (진폭 = √2 × RMS).
결정(계획 전환) 주기: 제어 4주기 = 0.1 s. 결정 주기의 명령 = 새 계획으로 낸 첫 명령."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/shchon11/F1tenth_E2E/docs/pm/app-drive-diag-2026-11-29/scripts")
import analyze as AN

R = "/data/pm-app-drive-diag-2026-11-29/runs/"
DT = 0.025
NW = 64
F = np.fft.rfftfreq(NW, DT)
BANDS = {"0.6": (0.6, 0.7), "1-3": (1.2, 3.2), "3-8": (3.7, 8.2), "10": (9.9, 10.1), "20": (19.9, 20.1)}


def lateral(x, y):
    tr, xy, q, L = AN.track(False)
    p = np.stack([x, y], 1)
    tang = np.roll(xy, -1, 0) - xy
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    out = np.empty(len(p))
    for i0 in range(0, len(p), 4096):
        d = ((p[i0:i0 + 4096, None, :] - xy[None]) ** 2).sum(-1)
        j = d.argmin(1)
        r = p[i0:i0 + 4096] - xy[j]
        out[i0:i0 + 4096] = tang[j, 0] * r[:, 1] - tang[j, 1] * r[:, 0]
    return out


def band_rms(sig_windows):
    """mean PSD over windows -> {band: RMS}"""
    if not sig_windows:
        return {b: np.nan for b in BANDS}, None
    w = np.hanning(NW)
    P = []
    tt = np.arange(NW, dtype=float)
    for s in sig_windows:
        s = s - np.polyval(np.polyfit(tt, s, 2), tt)              # quadratic detrend: the corner itself is not a wobble
        X = np.fft.rfft(s * w)
        P.append((np.abs(X) ** 2) / (w ** 2).sum() * DT * 2)        # one-sided PSD [unit^2/Hz]
    P = np.mean(P, 0)
    df = F[1] - F[0]
    out = {}
    for b, (lo, hi) in BANDS.items():
        m = (F >= lo) & (F < hi)
        out[b] = float(np.sqrt(P[m].sum() * df))
    return out, P


def analyse(name, max_cars=None):
    D = dict(np.load(R + name + ".npz"))
    B, T = D["t"].shape
    if max_cars:
        B = min(B, max_cars)
    dec = D.get("dec")
    res = {"jump_dec": [], "jump_in": [], "jump_dec_gentle": [], "jump_in_gentle": []}
    SIGS = ("cmd", "st", "wz", "lat", "head", "cmd_sw", "cmd_in")
    wins = {k: [] for k in SIGS}
    wins_g = {k: [] for k in SIGS}
    for i in range(B):
        t = D["t"][i]
        vx, vy = D["vx"][i], D["vy"][i]
        sp = np.hypot(vx, vy)
        beta = np.degrees(np.arctan2(vy, np.maximum(np.abs(vx), 0.3)))
        on = D["on_wall"][i] > 0
        near = np.convolve(on.astype(float), np.ones(41), "same") > 0
        ok = (t > 3) & (sp > 2) & (np.abs(beta) < 20) & ~near
        kap = D["wz"][i] / np.maximum(sp, 0.5)
        kap_s = np.convolve(kap, np.ones(40) / 40, "same")
        gentle = ok & (np.abs(kap_s) < 0.15)
        cmd = np.degrees(D["cmd_steer"][i]); st = np.degrees(D["steer"][i]); wz = np.degrees(D["wz"][i])
        # sideways wobble about the car's own mean path: position minus its centred 0.8 s moving average, along the normal
        xs, ys = D["x"][i], D["y"][i]
        ker = np.ones(33) / 33
        mx, my = np.convolve(xs, ker, "same"), np.convolve(ys, ker, "same")
        hx, hy = np.gradient(mx), np.gradient(my)
        hn = np.hypot(hx, hy) + 1e-9
        lat = ((xs - mx) * (-hy / hn) + (ys - my) * (hx / hn)) * 100.0       # cm
        head = np.degrees(np.unwrap(D["yaw"][i]))
        d = np.zeros(T, bool)
        if dec is not None and dec[i].sum() > 0:
            d = dec[i] > 0.5
        else:
            d[0::4] = True
        dcmd = np.diff(cmd, prepend=cmd[0])
        jump = np.abs(dcmd)
        cmd_sw = np.cumsum(np.where(d, dcmd, 0.0))                   # the command built from the switch steps only
        cmd_in = np.cumsum(np.where(d, 0.0, dcmd))                   # ... and from the changes within a plan
        both = ok & np.roll(ok, 1)
        res["jump_dec"] += jump[d & both].tolist(); res["jump_in"] += jump[~d & both].tolist()
        bg = gentle & np.roll(gentle, 1)
        res["jump_dec_gentle"] += jump[d & bg].tolist(); res["jump_in_gentle"] += jump[~d & bg].tolist()
        for mask, store in ((ok, wins), (gentle, wins_g)):
            k = 0
            while k + NW <= T:
                if mask[k:k + NW].all():
                    store["cmd"].append(cmd[k:k + NW]); store["st"].append(st[k:k + NW]); store["wz"].append(wz[k:k + NW])
                    store["lat"].append(lat[k:k + NW]); store["head"].append(head[k:k + NW])
                    store["cmd_sw"].append(cmd_sw[k:k + NW]); store["cmd_in"].append(cmd_in[k:k + NW])
                    k += NW // 2
                else:
                    k += 8
    out = {"name": name, "n_win": len(wins["cmd"]), "n_win_gentle": len(wins_g["cmd"])}
    for k in ("jump_dec", "jump_in", "jump_dec_gentle", "jump_in_gentle"):
        a = np.array(res[k])
        out[k] = {"med": float(np.median(a)), "p90": float(np.percentile(a, 90)), "p99": float(np.percentile(a, 99)),
                  "mean": float(a.mean()), "rms": float(np.sqrt((a ** 2).mean())), "n": int(len(a))} if len(a) else None
    for tag, W in (("all", wins), ("gentle", wins_g)):
        for sig in SIGS:
            b, P = band_rms(W[sig])
            out[f"{tag}_{sig}"] = b
            if P is not None:
                m = (F >= 0.45) & (F <= 15)
                out[f"{tag}_{sig}_peak_hz"] = float(F[m][np.argmax(P[m])])
                out[f"{tag}_{sig}_psd"] = P.tolist()
    return out


if __name__ == "__main__" and not os.environ.get("INTENT"):
    path = "/data/pm-app-drive-diag-2026-11-29/switch.json"
    allr = json.load(open(path)) if os.path.exists(path) else {}
    print(f"{'run':30s} {'jump@switch med/p90/p99 [deg]':>30s} {'jump within':>22s} | gentle cmd 1-3/10/20 Hz RMS | steer 1-3/10 | wz 1-3/10 [deg/s] | lat 1-3 [cm] | peak cmd/wz Hz")
    for nm in sys.argv[1:]:
        if not os.path.exists(R + nm + ".npz"):
            continue
        o = analyse(nm)
        allr[nm] = o
        jd, ji = o["jump_dec"], o["jump_in"]
        g = lambda s, b: o[f"gentle_{s}"][b]
        print(f"{nm:30s} {jd['med']:6.2f}/{jd['p90']:5.2f}/{jd['p99']:5.2f} (n{jd['n']:5d}) {ji['med']:5.2f}/{ji['p90']:5.2f}/{ji['p99']:5.2f} | "
              f"{g('cmd', '1-3'):5.2f}/{g('cmd', '10'):4.2f}/{g('cmd', '20'):4.2f} | {g('st', '1-3'):5.2f}/{g('st', '10'):4.2f} | "
              f"{g('wz', '1-3'):5.1f}/{g('wz', '10'):4.2f} | {g('lat', '1-3'):5.2f} | {o.get('gentle_cmd_peak_hz', np.nan):4.2f}/{o.get('gentle_wz_peak_hz', np.nan):4.2f} "
              f"(win {o['n_win_gentle']}) | jump rms sw/in {jd['rms']:.2f}/{ji['rms']:.2f} | cmd 1-3 from switch/within {g('cmd_sw', '1-3'):.2f}/{g('cmd_in', '1-3'):.2f}", flush=True)
    json.dump(allr, open(path, "w"))


def intent(name):
    """연속 계획의 의도 차이: 결정 n의 계획이 t_n + 0.5 s에 둔 자리 vs 결정 n-1의 계획이 같은 시각(자기 0.6 s)에 둔 자리 [cm],
    그리고 전환 시점의 '다시 묶기' 거리 = 직전 계획이 지금(자기 0.1 s)에 둔 자리와 실제 차 자리의 차 [cm]. 원래 정책 계획 기준."""
    sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
    import torch
    from f1sim import plan_tw
    Z = np.load(R + name + ".npz")
    if "plan" not in Z:
        return None
    P = Z["plan"]                                           # (B, n_dec, 24): pose 3, kappa 10, v 10, t
    B, n, _ = P.shape
    kk = torch.tensor(P[..., 3:13].reshape(-1, 10), dtype=torch.float64)
    vv = torch.tensor(P[..., 13:23].reshape(-1, 10), dtype=torch.float64)
    Dn = plan_tw.dense(kk, vv, 4).numpy().reshape(B, n, 41, 5)
    pose = P[..., :3]
    c, s = np.cos(pose[..., 2])[..., None], np.sin(pose[..., 2])[..., None]
    wx = pose[..., 0:1] + Dn[..., 0] * c - Dn[..., 1] * s
    wy = pose[..., 1:2] + Dn[..., 0] * s + Dn[..., 1] * c
    d05 = np.hypot(wx[:, 1:, 20] - wx[:, :-1, 24], wy[:, 1:, 20] - wy[:, :-1, 24]) * 100
    re = np.hypot(wx[:, :-1, 4] - pose[:, 1:, 0], wy[:, :-1, 4] - pose[:, 1:, 1]) * 100
    sp = np.abs(vv.numpy().reshape(B, n, 10)[:, 1:, 0])
    m = sp > 2.0
    q = lambda a: {"med": float(np.median(a[m])), "p90": float(np.percentile(a[m], 90)), "p99": float(np.percentile(a[m], 99)),
                   "gt18": float((a[m] > 18).mean())}
    return {"intent_05": q(d05), "reanchor": q(re)}


if __name__ == "__main__" and os.environ.get("INTENT"):
    allr = json.load(open("/data/pm-app-drive-diag-2026-11-29/switch.json"))
    for nm in sys.argv[1:]:
        o = intent(nm)
        if o is None:
            continue
        allr.setdefault(nm, {})["intent"] = o
        print(f"{nm:30s} 의도 차이(0.5 s) 중앙 {o['intent_05']['med']:.1f} p90 {o['intent_05']['p90']:.1f} p99 {o['intent_05']['p99']:.1f} cm, >18 cm {100 * o['intent_05']['gt18']:.1f} % | "
              f"다시 묶기 거리 중앙 {o['reanchor']['med']:.1f} p90 {o['reanchor']['p90']:.1f} cm")
    json.dump(allr, open("/data/pm-app-drive-diag-2026-11-29/switch.json", "w"))
