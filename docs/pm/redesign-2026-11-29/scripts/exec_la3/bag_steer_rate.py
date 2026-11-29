"""하중 상태(주행 중) 조향 회전 속도의 아래 한계를 대회 bag에서: 명령 조향(/ackermann_cmd)이 크고 빠르게 바뀐 사건(0.15 s 안에
0.15 rad 넘게)마다, 요레이트(/sensors/imu/raw 자이로 z, rad/s)와 바퀴 속도(/sensors/core ERPM / 4204)로 운동학 등가 조향
delta_eff = atan(r L / v)를 만들고(v > 1.5 m/s), 사건 뒤 0.4 s 안 delta_eff 기울기의 최댓값(20 ms 차분과 40 ms 차분)을 잼.
delta_eff는 시뮬의 조향 단위(요레이트 식별 등가각)와 같은 뜻. 타이어·요 지연을 거친 값이라 서보 회전 속도의 아래 한계.
인자: 출력 json 캐시.npz ..."""
import json, sys
import numpy as np

L = 0.3302
out = {"events": []}
for fn in sys.argv[2:]:
    z = np.load(fn, allow_pickle=True)
    ack, imu, core = z["ack"], z["imu"], z["core"]
    if len(ack) < 10 or len(imu) < 10:
        continue
    t_i = imu[:, 0]; r = imu[:, 7]
    v = np.interp(t_i, core[:, 0], np.abs(core[:, 2]) / 4204.0)
    d_eff = np.arctan(r * L / np.maximum(v, 0.1))
    ok = v > 1.5
    tc, dc = ack[:, 0], ack[:, 2]
    # events: command change > 0.15 rad within 0.15 s
    last = -1.0
    for k in range(len(tc)):
        j = np.searchsorted(tc, tc[k] + 0.15)
        if j >= len(tc):
            break
        dd = dc[j] - dc[k]
        if abs(dd) < 0.15 or tc[k] < last + 0.5:
            continue
        last = tc[k]
        m = (t_i >= tc[k]) & (t_i <= tc[k] + 0.4)
        idx = np.flatnonzero(m)
        if len(idx) < 6 or not ok[idx].all():
            continue
        s20 = np.diff(d_eff[idx]) / np.diff(t_i[idx])
        s40 = (d_eff[idx][2:] - d_eff[idx][:-2]) / (t_i[idx][2:] - t_i[idx][:-2])
        cmd_rate = np.max(np.abs(np.diff(dc[k:j + 1]) / np.maximum(np.diff(tc[k:j + 1]), 1e-3))) if j > k else 0.0
        # robust: the d_eff change toward the command's direction, smoothed over 3 samples; the mean slope between 20 % and 80 %
        de = np.convolve(d_eff[idx], np.ones(3) / 3, mode="same") * np.sign(dd)
        de = de - de[:2].mean()
        D = de[1:-1].max()
        slope2080 = float("nan")
        if D > 0.08:
            tt = t_i[idx]
            k20 = np.argmax(de >= 0.2 * D); k80 = np.argmax(de >= 0.8 * D)
            if k80 > k20:
                t20 = np.interp(0.2 * D, [de[k20 - 1], de[k20]], [tt[k20 - 1], tt[k20]]) if k20 > 0 else tt[k20]
                t80 = np.interp(0.8 * D, [de[k80 - 1], de[k80]], [tt[k80 - 1], tt[k80]])
                slope2080 = float(0.6 * D / max(t80 - t20, 1e-3))
        out["events"].append(dict(bag=fn.split("/")[-1], t=float(tc[k]), cmd_change=float(dd), speed=float(v[idx].mean()),
                                  slope_20_80=slope2080, d_eff_rise=float(D),
                                  max_rate_20ms=float(np.max(np.abs(s20))), max_rate_40ms=float(np.max(np.abs(s40))),
                                  cmd_rate=float(cmd_rate), d_eff_change=float(d_eff[idx].max() - d_eff[idx].min())))
E = out["events"]
if E:
    r20 = np.array([e["max_rate_20ms"] for e in E]); r40 = np.array([e["max_rate_40ms"] for e in E])
    out["summary"] = dict(n=len(E), max_rate_20ms_p50_p90_max=[float(np.median(r20)), float(np.percentile(r20, 90)), float(r20.max())],
                          max_rate_40ms_p50_p90_max=[float(np.median(r40)), float(np.percentile(r40, 90)), float(r40.max())],
                          cmd_change_median=float(np.median(np.abs([e["cmd_change"] for e in E]))),
                          speed_median=float(np.median([e["speed"] for e in E])))
    sl = np.array([e["slope_20_80"] for e in E if np.isfinite(e["slope_20_80"])])
    big = np.array([e["slope_20_80"] for e in E if np.isfinite(e["slope_20_80"]) and abs(e["cmd_change"]) > 0.25])
    out["summary"]["slope_20_80_n_p50_p75_p90_p95"] = [int(len(sl))] + [float(np.percentile(sl, q)) for q in (50, 75, 90, 95)] if len(sl) else None
    out["summary"]["slope_20_80_cmd_over_0.25_n_p50_p90"] = [int(len(big))] + [float(np.percentile(big, q)) for q in (50, 90)] if len(big) else None
    out["summary"]["share_slope_over_3.2"] = float((sl > 3.2).mean()) if len(sl) else None
print(json.dumps(out.get("summary"), indent=1))
json.dump(out, open(sys.argv[1], "w"), indent=1)
