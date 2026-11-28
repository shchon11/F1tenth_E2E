"""P2 반증 5단계: 느리게 달리기로 무너질 위험.
(a) 실험 3(상자 앞 10 m에서 5.5 m/s 상한, 시드 20261112, 같은 배치)을 세션 점수로 바로 채점: 기준(같은 시드) 대 상한, 세션 짝지음,
    배치 군집 bootstrap. 점수 = 연속(약 포함/세게), 최고 무충돌 랩, S + w x 최고 랩.  기준 기록의 시드 흔들림(시드 4개)도 같이.
(b) 정책끼리(compbench score.json, ideal/real/stress): 바퀴 수 N, 연속 S, 접촉으로 잃은 몫 N - S, 최고 랩.
    '아주 느리게'의 상한: 모든 접촉을 없애도 얻는 것은 N - S 바퀴 -> 그만큼 이상 느려지면(바퀴 수가 그만큼 줄면) 손해.
(c) 죽은 상태: 남은 시간 안에 지금 연속이 세션 최고를 넘을 수 없는 시간의 몫(S 보상에서 어떤 행동도 값이 같음).
출력 p2_speed.txt"""
import os
import glob
import json
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
DATA = "/data/pm-p2-check-2026-11-29"          # 중간 자료(큰 배열)는 저장소 밖에
RNG = np.random.default_rng(31)
LOG = open(os.path.join(OUT, "p2_speed.txt"), "w")
S = np.load(os.path.join(DATA, "p2_sessions.npy"), allow_pickle=True).item()
SESS = 120.0
W_LIST = (0.5, 2.0, 5.0)


def say(*a):
    print(*a, flush=True); print(*a, file=LOG, flush=True)


def sess_scores(key):
    D = S[key]; dt = D["dt"]; out = []
    for row in D["rows"]:
        ends, lt = np.asarray(row["lap_end"]), np.asarray(row["lap_t"])
        on = row["on"].astype(int)
        k = np.nonzero(on[:, :2].sum(1) > 0)[0]; ct = (k + 0.5) * dt; ch = on[k, 3:5].sum(1) > 0
        res = dict(b=row["b"], layout=row["layout"], N=len(lt), dist=float(row["prog"][:600].sum()))
        if not len(lt):
            res.update(S_any=0, S_hard=0, B_any=np.nan, B_hard=np.nan, dead_any=1.0, dead_hard=1.0); out.append(res); continue
        st = np.concatenate([[row["t_first"]], ends[:-1]])
        Tm = np.median(lt)
        for kn, m in (("any", np.ones(len(ct), bool)), ("hard", ch)):
            t = ct[m]; dirty = np.zeros(len(ends), bool)
            if len(t):
                i = np.searchsorted(ends, t, side="left"); g = i < len(ends)
                g[g] &= t[g] > st[i[g]]; dirty[i[g]] = True
            best = cur = 0; dead_t = 0.0
            for j, d in enumerate(dirty):
                cur = 0 if d else cur + 1
                best = max(best, cur)
                # after lap j: laps still possible = floor((SESS - ends[j]) / Tm); dead if cur + possible <= best and best > 0
                poss = np.floor((SESS - ends[j]) / Tm)
                nxt = ends[j + 1] if j + 1 < len(ends) else SESS
                if best > 0 and cur + poss <= best and cur < best:
                    dead_t += nxt - ends[j]
            cl = lt[~dirty]
            res[f"S_{kn}"] = best; res[f"B_{kn}"] = cl.min() if len(cl) else np.nan
            res[f"dead_{kn}"] = dead_t / (SESS - row["t_first"])
        out.append(res)
    return out


def paired(a, b, key, lay, n=2000):
    """mean(b - a) over sessions paired by index, layout-cluster bootstrap"""
    x = np.array([r[key] for r in b], float) - np.array([r[key] for r in a], float)
    x = np.nan_to_num(x)
    ul = np.unique(lay)
    bs = []
    for _ in range(n):
        ls = RNG.choice(ul, len(ul)); ii = np.concatenate([np.nonzero(lay == l_)[0] for l_ in ls])
        bs.append(x[ii].mean())
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


say("==== (a) 실험 3: 상자 앞 상한 5.5 m/s (10 m 안) -- 세션 점수로 (상한 - 기준), 세션 짝지음, 배치 군집 bootstrap 95 % ====")
for pol in ("hs43b", "scan31b"):
    base = sess_scores((pol, "ideal", 20261112))
    lay = np.array([r["layout"] for r in base])
    seeds = [sess_scores(k) for k in S if k[0] == pol and k[1] == "ideal"]
    say(f"\n-- {pol}: 기준(시드 20261112) 평균 N {np.mean([r['N'] for r in base]):.2f}, S_any {np.mean([r['S_any'] for r in base]):.2f}, "
        f"S_hard {np.mean([r['S_hard'] for r in base]):.2f}, 최고 무충돌 랩 {np.nanmean([r['B_hard'] for r in base]):.3f} s")
    say("   기준 시드 4개의 S_any / S_hard 평균: " + ", ".join(f"{np.mean([r['S_any'] for r in s_]):.2f}/{np.mean([r['S_hard'] for r in s_]):.2f}" for s_ in seeds))
    for cap in ("capall", "capknown"):
        c = sess_scores((pol, cap, 20261112))
        f = lambda k: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*paired(base, c, k, lay))
        s = f"   {cap}: N {f('N')} | S_any {f('S_any')} | S_hard {f('S_hard')} | 최고 랩 any {f('B_any')} s | 0-60 s 진행 {f('dist')} m"
        for w in W_LIST:
            for kn in ("any", "hard"):
                xb = np.array([r[f"S_{kn}"] - w * np.nan_to_num(r[f"B_{kn}"], nan=30) for r in base])
                xc = np.array([r[f"S_{kn}"] - w * np.nan_to_num(r[f"B_{kn}"], nan=30) for r in c])
                d = xc - xb
                bs = []
                ul = np.unique(lay)
                for _ in range(1000):
                    ls = RNG.choice(ul, len(ul)); ii = np.concatenate([np.nonzero(lay == l_)[0] for l_ in ls]); bs.append(d[ii].mean())
                s += f" | S+B{w}_{kn} {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
        say(s)

say("\n==== (b) 정책끼리 (compbench score.json, 지도 k26scan, 시드 20261112): N - S = 접촉으로 잃은 바퀴 = '모든 접촉을 없애면 얻을 수 있는 최대' ====")
say("  조건 | 정책 | 바퀴 N | 최고 랩 s | S_hard | S_any | N-S_hard (N 대비 %) | N-S_any (%) | 깨끗한 세션")
for f in sorted(glob.glob("/data/compbench/raw/dev-1.0.0/qual/*/*/k26scan_s20261112.score.json")):
    cond, drv = f.split("/")[-3], f.split("/")[-2]
    if not any(x in drv for x in ("hs43b", "scan31b", "oct", "race33b", "rc42a", "qual26r", "exam4ref", "forzaeth_at", "ftg")):
        continue
    ss = json.load(open(f))["sessions"]
    g = lambda k: np.nanmean([s[k] for s in ss])
    N, Sh, Sa = g("n_laps"), g("streak_hard"), g("streak_any")
    say(f"  {cond} | {drv} | {N:.2f} | {g('best'):.3f} | {Sh:.2f} | {Sa:.2f} | {N - Sh:.2f} ({(N - Sh) / N * 100:.0f} %) | "
        f"{N - Sa:.2f} ({(N - Sa) / N * 100:.0f} %) | {g('clean') * 100:.0f} %")

say("\n==== (c) 죽은 상태 (S 보상: 남은 시간에 지금 연속이 최고를 넘을 수 없음 -> 모든 행동의 값이 0) — 세션 시간 중 몫 ====")
for key in S:
    if key[1] not in ("ideal", "real", "stress"):
        continue
    sc = sess_scores(key)
    say(f"  {key}: 약 포함 {np.mean([r['dead_any'] for r in sc]) * 100:.1f} %, 세게 {np.mean([r['dead_hard'] for r in sc]) * 100:.1f} % "
        f"(그런 시간이 있는 세션 {np.mean([r['dead_hard'] > 0 for r in sc]) * 100:.0f} %)")
