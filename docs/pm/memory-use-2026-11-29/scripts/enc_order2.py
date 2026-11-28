"""1번 질문 보강: 순번별 접촉률의 감소가 '기억'인지 '탈락·한 번 상태'인지 가름.

(a) 고른 패널: 그 상자를 7번 이상 지난 (세션, 상자)만 -> 순번 1..7 접촉률. (끼여서 바퀴를 못 채운 세션이 뒤 순번에서 빠지는 효과 제거)
(b) 첫 접촉 위험률: 앞에서 한 번도 안 닿은 상자의 순번별 접촉률(기억할 것이 없는 쪽).
(c) 첫 접촉 뒤 m번째 만남의 접촉률 (m = 1, 2, 3, 4+): 기억을 쓰면 m=1부터 낮아야 하고, 기억이 없고 같은 접근이 되풀이되면 높게 남음.
(d) 1차 마르코프 대조: 직전 만남 결과만으로 정한 전이 확률(이 묶음에서 추정)로 같은 첫 결과에서 시작해 순번별 접촉률을 굴려 봄.
    관측 감소가 이 대조와 같으면 '한 바퀴 전 결과에 따른 학습'이 아니라 '되풀이 + 가끔 벗어남'으로 설명됨.
(e) 두 번 연속: 직전 두 만남이 모두 닿음 vs 직전만 닿음 -> 이번 접촉률.
인자: out_prefix enc*.json; GROUPS 환경 변수는 enc_order.py와 같음."""
import os, sys, json
import numpy as np

rng = np.random.default_rng(1)


def boot(rows_sess, y, nb=2000):
    us, inv = np.unique(rows_sess, return_inverse=True)
    num = np.bincount(inv, weights=y, minlength=len(us)); den = np.bincount(inv, minlength=len(us)).astype(float)
    idx = rng.integers(0, len(us), (nb, len(us)))
    bp = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    return float(y.mean()) if len(y) else np.nan, float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5))


def f(p):
    return f"{100 * p[0]:.1f} [{100 * p[1]:.1f}–{100 * p[2]:.1f}]" if np.isfinite(p[0]) else "–"


def main():
    pref = sys.argv[1]
    E = {}
    for fn in sys.argv[2:]:
        E.update(json.load(open(fn)))
    groups = {}
    for g in os.environ["GROUPS"].split(";"):
        nm, labs = g.split("=")
        groups[nm] = labs.split(",")
    L = []
    res = {}
    for gname, labs in groups.items():
        chains = {}
        for lab in labs:
            for e in E[lab]["enc"]:
                c = (e["any"] > 0) or (e["hard"] > 0)
                chains.setdefault((f"{lab}:{e['b']}", e["j"]), []).append((e["t0"], c, e["hard"] > 0))
        for k in chains:
            chains[k].sort()
        L.append(f"\n## {gname}")
        R = {}
        # (a) balanced panel
        bal = {k: v for k, v in chains.items() if len(v) >= 7}
        row = []
        for n in range(7):
            s = np.array([k[0] for k in bal]); y = np.array([float(v[n][1]) for v in bal.values()])
            row.append(boot(s, y))
        R["balanced"] = row
        L.append(f"(a) 7번 이상 지난 (세션, 상자) {len(bal)}/{len(chains)}개만, 순번 1..7 닿음 %: " + " · ".join(f(p) for p in row))
        # (b) hazard of first contact
        row = []
        for n in range(7):
            ss, yy = [], []
            for k, v in chains.items():
                if len(v) > n and not any(x[1] for x in v[:n]):
                    ss.append(k[0]); yy.append(float(v[n][1]))
            row.append(boot(np.array(ss), np.array(yy)) + (len(yy),))
        R["hazard"] = row
        L.append("(b) 그때까지 한 번도 안 닿은 상자의 순번 1..7 닿음 %: " + " · ".join(f(p) for p in row))
        # (c) after the first contact
        row = []
        for m in (1, 2, 3, 4):
            ss, yy = [], []
            for k, v in chains.items():
                fc = next((i for i, x in enumerate(v) if x[1]), None)
                if fc is None:
                    continue
                idx = range(fc + m, len(v)) if m == 4 else [fc + m]
                for i in idx:
                    if i < len(v):
                        ss.append(k[0]); yy.append(float(v[i][1]))
            row.append(boot(np.array(ss), np.array(yy)) + (len(yy),) if yy else (np.nan, np.nan, np.nan, 0))
        R["after_first"] = row
        L.append("(c) 첫 접촉 뒤 1·2·3·4+번째 만남의 닿음 %: " + " · ".join(f"{f(p)} (n {p[3]})" for p in row))
        # (d) first-order Markov control
        n01 = n00 = n11 = n10 = 0
        for v in chains.values():
            for a, b in zip(v[:-1], v[1:]):
                if a[1]:
                    n11 += b[1]; n10 += (not b[1])
                else:
                    n01 += b[1]; n00 += (not b[1])
        p_cc = n11 / max(n11 + n10, 1); p_nc = n01 / max(n01 + n00, 1)
        p1 = np.mean([v[0][1] for v in chains.values()])
        sim = [p1]
        for n in range(1, 7):
            sim.append(sim[-1] * p_cc + (1 - sim[-1]) * p_nc)
        R["markov"] = dict(p_cc=p_cc, p_nc=p_nc, sim=sim)
        L.append(f"(d) 1차 마르코프 대조 P(닿음|직전 닿음) {100 * p_cc:.1f} %, P(닿음|직전 안 닿음) {100 * p_nc:.2f} % -> 순번 1..7 예측 닿음 %: "
                 + " · ".join(f"{100 * x:.1f}" for x in sim))
        # (e) two in a row
        ss2, y2, ss1, y1 = [], [], [], []
        for k, v in chains.items():
            for i in range(2, len(v)):
                if v[i - 1][1] and v[i - 2][1]:
                    ss2.append(k[0]); y2.append(float(v[i][1]))
                elif v[i - 1][1] and not v[i - 2][1]:
                    ss1.append(k[0]); y1.append(float(v[i][1]))
        if y2 and y1:
            a2 = boot(np.array(ss2), np.array(y2)); a1 = boot(np.array(ss1), np.array(y1))
            R["two_in_row"] = (a2, len(y2), a1, len(y1))
            L.append(f"(e) 직전 두 만남 모두 닿음 -> 이번 닿음 {f(a2)} (n {len(y2)}) / 직전만 닿음(그 앞은 안 닿음) -> {f(a1)} (n {len(y1)})")
        res[gname] = R
    txt = "\n".join(L)
    print(txt)
    open(pref + ".md", "w").write(txt)
    json.dump(res, open(pref + ".json", "w"), default=float)


if __name__ == "__main__":
    main()
