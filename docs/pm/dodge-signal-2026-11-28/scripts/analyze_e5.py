"""실험 5 분석 (탐색 도달 범위, 학습 없음): clone_lab.py CL_MODE=explore 기록. 묶음마다 결정 1에 모든 행을 원본과 같게 만든 뒤
세션 끝까지 원본(src) = 정책 평균, N = 학습 잡음(첫 단계 조향 0.3·속도 0.4, 상자 1.5-4 m 앞 조향 AR(1) 0.9), O<h>s<cm> = 정책 계획의 0.3 s 점을
옆으로 o(t)만큼 옮겨 그쪽으로 조향(정책 자신의 조향에 더하는 변화; o는 h 결정마다 N(0, cm^2)에서 새 마디, 마디 사이 직선).
- 옆 폭: 각 행의 자리에서 같은 묶음 원본의 길(세션 전체 점)까지 최단 거리, 2 s 이후. 중앙·p90·p99·0.5 m 넘는 비율.
- 서 있음: 3 s 이후 결정 가운데 속도 < 0.3 m/s 비율; 2 s 동안 1 m 못 간 구간 수.
- 벽: 분당 벽 접촉(약한 것 포함)과 세게. 상자: 분당 상자 접촉·세게.
- 상자 통과 여유: 상자 묶음에서 (상자 칸, 그 상자를 몇 번째 지남)으로 원본 통과와 짝지어 여유 차의 표준편차.
- O 갈래: 목표 o 대 실제 옆 위치(원본 길 기준 부호 있는 옆 거리)의 기울기 = 정책이 목표를 얼마나 따르나.
인자: 출력접두 기록.npz ..."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dlib import boot  # noqa: E402

OUT = sys.argv[1]
LOG = open(OUT + ".txt", "w")


def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)


def nearest(P, Q, hq):
    """for points P (n,2): distance to the nearest of Q (m,2) and the signed lateral offset (left +) in that point's heading hq"""
    out_d = np.empty(len(P)); out_s = np.empty(len(P))
    for i0 in range(0, len(P), 512):
        p = P[i0:i0 + 512]
        d2 = ((p[:, None, :] - Q[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(1)
        dv = p - Q[j]
        out_d[i0:i0 + 512] = np.sqrt(d2[np.arange(len(p)), j])
        out_s[i0:i0 + 512] = -dv[:, 0] * np.sin(hq[j]) + dv[:, 1] * np.cos(hq[j])
    return out_d, out_s


def passes(clra, slota, thr=0.8):
    """[(slot, n-th pass of that slot, min clearance)] from a per-decision nearest-box clearance trace"""
    out = []; cnt = {}
    k = 0; T = len(clra)
    while k < T:
        if np.isfinite(clra[k]) and clra[k] < thr and slota[k] >= 0:
            s = int(slota[k]); k1 = k
            while k1 < T and slota[k1] == s and np.isfinite(clra[k1]) and clra[k1] < thr:
                k1 += 1
            cnt[s] = cnt.get(s, 0) + 1
            out.append((s, cnt[s], float(np.min(clra[k:k1]))))
            k = k1
        else:
            k += 1
    return out


for fn in sys.argv[2:]:
    D = dict(np.load(fn, allow_pickle=True))
    arms = [str(a) for a in D["arms"]]
    name = os.path.basename(os.path.dirname(str(D["name"])))
    E, K, H = D["r"].shape
    x, y, yaw, v = (D[k].astype(float) for k in ("x", "y", "yaw", "v"))
    on = np.nan_to_num(D["onset"]); hk = np.nan_to_num(D["hardk"])
    clra, slota, ofs = D["clra"].astype(float), D["slota"].astype(float), D["ofs"].astype(float)
    boxg = np.array([np.isfinite(clra[e, 0]).any() for e in range(E)])
    mins = H / 600.0
    say(f"\n==== {name}: 세션 {E}개(상자 {int(boxg.sum())} / 빈 트랙 {int((~boxg).sum())}), {H / 10:.0f} s, 갈래 {arms} ====")
    kinds = {}
    for i, a in enumerate(arms):
        kinds.setdefault(a, []).append(i)
    src = arms.index("src")
    res = {}
    for a, ix in kinds.items():
        lat_d, lat_s, tgt = [], [], []
        for e in range(E):
            Q = np.stack([x[e, src], y[e, src]], 1); hq = yaw[e, src]
            ok = np.isfinite(Q).all(1); Q, hq = Q[ok], hq[ok]
            for i in ix:
                P = np.stack([x[e, i, 20:], y[e, i, 20:]], 1); okp = np.isfinite(P).all(1)
                d_, s_ = nearest(P[okp], Q, hq)
                lat_d.append(d_); lat_s.append(s_)
                if a.startswith("O"):
                    tgt.append(ofs[e, i, 20:][okp[:len(ofs[e, i, 20:])]][:len(s_)])
        ld = np.concatenate(lat_d); ls = np.concatenate(lat_s)
        vv = v[:, ix, 30:].reshape(-1); vv = vv[np.isfinite(vv)]
        stand = np.mean(vv < 0.3)
        wall_on = on[:, ix, :, 0].sum() / (len(ix) * E * mins); wall_h = hk[:, ix, :, 0].sum() / (len(ix) * E * mins)
        box_on = on[boxg][:, ix, :, 1].sum() / (len(ix) * max(1, boxg.sum()) * mins); box_h = hk[boxg][:, ix, :, 1].sum() / (len(ix) * max(1, boxg.sum()) * mins)
        prog = np.nansum(D["prog"][:, ix], 2).mean() / (H / 10)
        # stalls: 2 s windows with < 1 m along-track progress (after 3 s)
        pr = np.nan_to_num(D["prog"][:, ix, 30:]); c = np.cumsum(pr, 2)
        st_n = np.mean([(c[e, j, 20:] - c[e, j, :-20] < 1.0).any() for e in range(E) for j in range(len(ix))])
        gain = np.nan
        if a.startswith("O"):                               # target o (0.3 s earlier) vs realized signed offset, moving cars (v > 2)
            oo_, ss_ = [], []
            for e in range(E):
                Q = np.stack([x[e, src], y[e, src]], 1); ok = np.isfinite(Q).all(1)
                for i in ix:
                    P = np.stack([x[e, i, 20:-1], y[e, i, 20:-1]], 1); o_ = ofs[e, i, 20:]; vv_ = v[e, i, 20:-1]
                    m_ = np.isfinite(P).all(1) & np.isfinite(o_)
                    s2 = np.full(len(P), np.nan); s2[m_] = nearest(P[m_], Q[ok], yaw[e, src][ok])[1]
                    k_ = np.isfinite(s2[3:]) & np.isfinite(o_[:-3]) & (vv_[3:] > 2.0)
                    oo_.append(o_[:-3][k_]); ss_.append(s2[3:][k_])
            oo_, ss_ = np.concatenate(oo_), np.concatenate(ss_)
            gain = np.polyfit(oo_, ss_, 1)[0] if np.std(oo_) > 0 else np.nan
        res[a] = dict(ld=ld, stand=stand, wall_on=wall_on, wall_h=wall_h, box_on=box_on, box_h=box_h, prog=prog, stall=st_n, gain=gain)
    say("| 갈래 | 행 | 옆 폭 중앙 / p90 / p99 m | 0.5 m 넘는 비율 | 서 있음 (v<0.3) | 2 s 1 m 못 간 세션-행 | 벽 접촉/분 (세게) | 상자 접촉/분 (세게, 상자 세션) | 평균 진행 m/s | 목표 o 따라감(0.3 s 뒤, 달리는 차) |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for a in kinds:
        r = res[a]
        say(f"| {a} | {len(kinds[a])} | {np.median(r['ld']):.3f} / {np.percentile(r['ld'], 90):.3f} / {np.percentile(r['ld'], 99):.3f} | "
            f"{np.mean(r['ld'] > 0.5) * 100:.1f} % | {r['stand'] * 100:.2f} % | {r['stall'] * 100:.1f} % | {r['wall_on']:.2f} ({r['wall_h']:.3f}) | "
            f"{r['box_on']:.2f} ({r['box_h']:.3f}) | {r['prog']:.2f} | {'' if np.isnan(r['gain']) else format(r['gain'], '.2f')} |")
    # box pass margins: matched to the source's pass of the same box slot, same pass number
    say("\n상자 통과 여유 (상자 세션, 원본 통과와 짝): 원본 여유 중앙, 짝 차이의 표준편차, 10 cm 안 통과 비율, 세게 닿은 통과")
    for a, ix in kinds.items():
        diffs, own, n10 = [], [], 0
        for e in np.nonzero(boxg)[0]:
            ps = {(s, n): m for s, n, m in passes(clra[e, src], slota[e, src])}
            for i in ix:
                for s, n, m in passes(clra[e, i], slota[e, i]):
                    own.append(m)
                    if (s, n) in ps:
                        diffs.append(m - ps[(s, n)])
        own = np.array(own); diffs = np.array(diffs)
        if len(own):
            say(f"  {a}: 통과 {len(own)}번, 여유 중앙 {np.median(own) * 100:.1f} cm, 10 cm 안 {np.mean(own < 0.10) * 100:.0f} %, "
                f"0 이하(닿음) {np.mean(own <= 0) * 100:.1f} % | 원본과 짝 {len(diffs)}개: 차이 sd {np.std(diffs) * 100:.1f} cm, |차이| p90 {np.percentile(np.abs(diffs), 90) * 100:.1f} cm")
