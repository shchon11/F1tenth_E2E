"""4번 질문: '한 번 닿은 상자를 다음부터 안 닿는' 가상 정책이 지금 보상과 P2 보상(연속 무접촉 바퀴 기록)에서 얻는 추가 return.

다시 닿음(re-contact) = 같은 세션에서 앞 만남 중 한 번이라도 닿은 상자의 만남에서 또 닿음. 가상 정책 두 가지:
  상한: 다시 닿음이 전혀 없음.  현실: 다시 닿을 확률을 '앞 만남이 깨끗했던 만남'의 접촉률로 낮춤(기억이 '박았던 상자'를 '안 박았던 상자'처럼 만듦).
지금 보상(바퀴 단위): 세게 한 번의 값 = 비키기 신호 보고서의 복제 측정(scan31b 0.61, hs43b 2.66바퀴; 시간 손실·끊김 포함),
  약한 접촉 = 접촉 비용 0.82 x (0.5 + 1 x 충돌 수직 속도)/7.5 -> 0.055..0.16, 대표 0.1바퀴.
P2: 바퀴를 마칠 때 '세션 최고 연속 기록이 늘어난 만큼' 보상, 접촉하면 지금 연속 0 (두 판: 모든 접촉 / 세게 닿음만). 세션 점수 = 최고 연속 바퀴.
  가상 정책: 다시 닿음에 속한 상자 접촉 시작을 지우고 최고 연속을 다시 셈(지운 접촉이 만든 시간 손실은 되돌리지 않음 -> 보수적).
  할인 값: 다시 닿음 사건 시각에서 γ = 0.995/결정으로 할인한 P2 return의 차 = 완벽한 critic이 그 결정에서 볼 advantage의 크기.
인자: out_prefix enc.json[,enc2.json] 묶음이름=라벨1,라벨2:V_hard ...  (각 라벨의 기록 파일은 json에)"""
import sys, json
import numpy as np
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/docs/research/plan-output-2026-11-01/tools")
from rec_lib import Rec, along_track  # noqa: E402

GAM = 0.995
V_SOFT = 0.10
rng = np.random.default_rng(5)


def streak_series(lap_end_t, contact_t):
    """lap_end_t: sorted decisions where a lap ends; contact_t: sorted onset decisions -> list of (t_end, max_streak_after)"""
    out = []
    cur = best = 0
    prev = -1
    ci = np.asarray(contact_t)
    for te in lap_end_t:
        clean = not np.any((ci > prev) & (ci <= te))
        cur = cur + 1 if clean else 0
        best = max(best, cur)
        out.append((te, best))
        prev = te
    return out


def p2_return(series, t0):
    """discounted sum from decision t0 of the increments of the best streak"""
    r = 0.0; last = None
    for te, best in series:
        if last is None:
            last = best if te <= t0 else 0
            if te <= t0:
                continue
        inc = best - last
        if te > t0 and inc > 0:
            r += (GAM ** (te - t0)) * inc
        last = best
    return r


def main():
    pref = sys.argv[1]
    E = {}
    for fn in sys.argv[2].split(","):
        E.update(json.load(open(fn)))
    L = []
    res = {}
    for spec in sys.argv[3:]:
        gname, rest = spec.split("=")
        labs, vh = rest.split(":")
        V_HARD = float(vh)
        labs = labs.split(",")
        rows = []          # per session
        ev_disc = {"any": [], "hard": []}
        n_after_c = n_after_n = c_after_c = c_after_n = 0
        h_after_c = h_after_n = 0
        for lab in labs:
            R = Rec(E[lab]["file"])
            s, lapi, Lap = along_track(R.z, R.T)
            rm_k = E[lab]["rm_k"]
            enc = E[lab]["enc"]
            by = {}
            for e in enc:
                by.setdefault((e["b"], e["j"]), []).append(e)
            re_enc = {}     # (b) -> list of re-contact encounters
            for (b, j), Lst in by.items():
                Lst.sort(key=lambda e: e["t0"])
                ever = False
                for e in Lst:
                    c = (e["any"] > 0) or (e["hard"] > 0)
                    if ever:
                        n_after_c += 1; c_after_c += c; h_after_c += e["hard"] > 0
                        if c:
                            re_enc.setdefault(b, []).append(e)
                    else:
                        if e["n"] > 0:
                            n_after_n += 1; c_after_n += c; h_after_n += e["hard"] > 0
                    ever = ever or c
            for b in range(R.B):
                if not (R.sid[0, b] >= 0).any():
                    continue
                le = np.nonzero(np.diff(lapi[:, b]) > 0)[0] + 1
                on_any = np.nonzero(R.d[:, b, :3].sum(1) > 0)[0]
                on_hard = np.nonzero(R.d[:, b, 3:6].sum(1) > 0)[0]
                box_any = np.nonzero(R.d[:, b, 1] > 0)[0]; box_hard = np.nonzero(R.d[:, b, 4] > 0)[0]
                rem_any = set(); rem_hard = set()
                for e in re_enc.get(b, []):
                    for t in box_any:
                        if e["t0"] - 1 <= t <= e["t1"] + 1:
                            rem_any.add(int(t))
                    for t in box_hard:
                        if e["t0"] - 1 <= t <= e["t1"] + 1:
                            rem_hard.add(int(t))
                on_any2 = np.array(sorted(set(on_any.tolist()) - rem_any))
                on_hard2 = np.array(sorted(set(on_hard.tolist()) - rem_hard))
                S_any, S_any2 = streak_series(le, on_any), streak_series(le, on_any2)
                S_h, S_h2 = streak_series(le, on_hard), streak_series(le, on_hard2)
                mx = lambda S: S[-1][1] if S else 0
                n_re_hard = sum(e["hard"] > 0 for e in re_enc.get(b, []))
                n_re_soft = sum((e["hard"] == 0) for e in re_enc.get(b, []))
                n_first_hard = sum(1 for (bb, j), Lst in by.items() if bb == b for e in Lst if e["hard"] > 0) - n_re_hard
                rows.append(dict(lab=lab, b=b, laps=len(le), re_hard=n_re_hard, re_soft=n_re_soft, first_hard=n_first_hard,
                                 m_any=mx(S_any), m_any2=mx(S_any2), m_h=mx(S_h), m_h2=mx(S_h2)))
                for e in re_enc.get(b, []):
                    ta = e.get("k_app", e["t0"])
                    ev_disc["any"].append(p2_return(S_any2, ta) - p2_return(S_any, ta))
                    if e["hard"] > 0:
                        ev_disc["hard"].append(p2_return(S_h2, ta) - p2_return(S_h, ta))
        n = len(rows)
        re_h = np.array([r["re_hard"] for r in rows]); re_s = np.array([r["re_soft"] for r in rows])
        fh = np.array([r["first_hard"] for r in rows])
        cur_up = re_h * V_HARD + re_s * V_SOFT
        p_c = c_after_c / max(n_after_c, 1); p_n = c_after_n / max(n_after_n, 1)
        frac_real = max(0.0, (p_c - p_n) / max(p_c, 1e-9))
        cur_real = cur_up * frac_real
        d_any = np.array([r["m_any2"] - r["m_any"] for r in rows]); d_h = np.array([r["m_h2"] - r["m_h"] for r in rows])
        m_any = np.array([r["m_any"] for r in rows]); m_h = np.array([r["m_h"] for r in rows])
        laps = np.array([r["laps"] for r in rows])

        def bci(x):
            bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
            return f"{x.mean():.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"
        G = dict(n=n, laps=float(laps.mean()), re_hard=float(re_h.mean()), re_soft=float(re_s.mean()), first_hard=float(fh.mean()),
                 p_c=p_c, p_n=p_n, cur_up=float(cur_up.mean()), cur_real=float(cur_real.mean()),
                 p2_any_up=float(d_any.mean()), p2_hard_up=float(d_h.mean()), m_any=float(m_any.mean()), m_h=float(m_h.mean()),
                 p2_any_share_sessions=float((d_any > 0).mean()), p2_hard_share_sessions=float((d_h > 0).mean()),
                 ev_any=np.array(ev_disc["any"]).tolist(), ev_hard=np.array(ev_disc["hard"]).tolist())
        res[gname] = G
        L.append(f"\n## {gname} (세션 {n}, 120 s, 세션당 바퀴 {laps.mean():.1f})")
        L.append(f"- 세션당 다시 닿음: 세게 {bci(re_h)} · 약하게만 {bci(re_s)} | 처음 닿은 상자의 세게(기억으로 못 막는 몫) {bci(fh)}")
        L.append(f"- 앞에 닿은 상자 만남의 접촉률 {100 * p_c:.1f} % (n {n_after_c}), 앞이 깨끗한 둘째 이후 만남 {100 * p_n:.2f} % (n {n_after_n}) -> 현실 가상 정책은 다시 닿음의 {100 * frac_real:.0f} %를 없앰")
        L.append(f"- 지금 보상의 추가 return [바퀴/세션]: 상한 {bci(cur_up)} · 현실 {cur_real.mean():.3f} (세게 1번 = {V_HARD} 바퀴, 약한 접촉 {V_SOFT} 바퀴)")
        L.append(f"- P2(모든 접촉이 연속을 끊음): 세션 점수(최고 연속 바퀴) 지금 {m_any.mean():.2f} -> 다시 닿음 없으면 +{bci(d_any)} (점수가 오르는 세션 {100 * (d_any > 0).mean():.1f} %)")
        L.append(f"- P2(세게만 끊음): 지금 {m_h.mean():.2f} -> +{bci(d_h)} (오르는 세션 {100 * (d_h > 0).mean():.1f} %)")
        ea = np.array(ev_disc["any"]); eh = np.array(ev_disc["hard"])
        if len(ea):
            L.append(f"- P2 할인 advantage(다시 닿음 사건의 접근 시점에서, γ 0.995): 모든 접촉판 중앙 {np.median(ea):.2f} 평균 {ea.mean():.2f} (n {len(ea)}, 0인 몫 {100 * (ea <= 1e-9).mean():.0f} %)"
                     + (f"; 세게판 중앙 {np.median(eh):.2f} 평균 {eh.mean():.2f} (n {len(eh)})" if len(eh) else ""))
    txt = "\n".join(L)
    print(txt)
    open(pref + ".md", "w").write(txt)
    json.dump(res, open(pref + ".json", "w"), default=float)


if __name__ == "__main__":
    main()
