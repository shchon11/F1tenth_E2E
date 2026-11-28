"""7번 질문: 이 문제의 진전을 재는 지표의 지금 값과, 세션 128개 시험 한 번으로 두 정책(또는 두 checkpoint)을 비교할 때 구별 가능한 크기.

지표 (같은 상자의 연속 두 만남, 상자 치우기 전 60 s):
  M1 재접촉률 = P(이번 닿음 | 직전 만남에서 닿음)
  M2 재접촉 비 = M1 / P(이번 닿음 | 직전 만남 깨끗, 둘째 이후 만남)          (1이면 '박았던 상자'가 '안 박았던 상자'만큼만 위험)
  M3 세션당 다시 세게 닿음 = 그 세션에서 이미 닿은 적 있는 상자에 세게 닿은 횟수 / 세션
  M4 첫 접촉 뒤 학습 기울기 = 첫 접촉 뒤 1..4번째 만남의 접촉률 직선 기울기 [%p/만남] (기억을 쓰면 음수)
세션 128개에서의 표준오차: 세션을 128개씩 다시 뽑는 부트스트랩(2000번). 구별 가능 크기(두 독립 시험, 양측 5 %, 검정력 80 %) = 2.8 x √2 x SE.
인자: out.md enc.json[,enc2.json] 묶음이름=라벨,... ..."""
import sys, json
import numpy as np

rng = np.random.default_rng(11)


def per_session(E, labs):
    S = {}
    for lab in labs:
        by = {}
        for e in E[lab]["enc"]:
            by.setdefault((e["b"], e["j"]), []).append(e)
        for (b, j), L in by.items():
            L.sort(key=lambda e: e["t0"])
            key = f"{lab}:{b}"
            d = S.setdefault(key, dict(nc=0, cc=0, nn=0, cn=0, rehard=0, m=np.zeros((4, 2))))
            ever = False; fc = None
            for i, e in enumerate(L):
                c = (e["any"] > 0) or (e["hard"] > 0)
                if i > 0:
                    pc = (L[i - 1]["any"] > 0) or (L[i - 1]["hard"] > 0)
                    if pc:
                        d["nc"] += 1; d["cc"] += c
                    else:
                        d["nn"] += 1; d["cn"] += c
                if ever and e["hard"] > 0:
                    d["rehard"] += 1
                if fc is not None:
                    mm = min(i - fc, 4) - 1
                    d["m"][mm, 0] += 1; d["m"][mm, 1] += c
                if c and fc is None:
                    fc = i
                ever = ever or c
    return list(S.values())


def stats(sess):
    nc = sum(s["nc"] for s in sess); cc = sum(s["cc"] for s in sess); nn = sum(s["nn"] for s in sess); cn = sum(s["cn"] for s in sess)
    m1 = cc / nc if nc else np.nan
    m2 = m1 / (cn / nn) if nn and cn else np.nan
    m3 = np.mean([s["rehard"] for s in sess])
    M = sum(s["m"] for s in sess)
    r = M[:, 1] / np.maximum(M[:, 0], 1)
    m4 = np.polyfit(np.arange(1, 5), r, 1)[0] * 100 if (M[:, 0] > 0).all() else np.nan
    return np.array([m1 * 100, m2, m3, m4])


def main():
    out = sys.argv[1]
    E = {}
    for fn in sys.argv[2].split(","):
        E.update(json.load(open(fn)))
    L = ["| 묶음 | 세션 | M1 재접촉률 % | M2 재접촉 비 | M3 세션당 다시 세게 | M4 첫 접촉 뒤 기울기 %p/만남 |", "|---|---|---|---|---|---|"]
    L2 = ["| 묶음 | M1 SE@128 / 구별 가능 | M2 (log) SE@128 / 구별 가능 배율 | M3 SE@128 / 구별 가능 | M4 SE@128 / 구별 가능 |", "|---|---|---|---|---|"]
    for spec in sys.argv[3:]:
        g, labs = spec.split("=")
        sess = per_session(E, labs.split(","))
        v = stats(sess)
        bs = []
        for _ in range(2000):
            pick = [sess[i] for i in rng.integers(0, len(sess), 128)]
            bs.append(stats(pick))
        bs = np.array(bs)
        se = np.nanstd(bs, 0)
        se_log2 = np.nanstd(np.log(np.where(bs[:, 1] > 0, bs[:, 1], np.nan)))
        L.append(f"| {g} | {len(sess)} | {v[0]:.1f} | {v[1]:.1f} | {v[2]:.3f} | {v[3]:+.1f} |")
        k = 2.8 * np.sqrt(2)
        L2.append(f"| {g} | {se[0]:.1f} / {k * se[0]:.0f} %p | {se_log2:.2f} / x{np.exp(k * se_log2):.1f} | {se[2]:.3f} / {k * se[2]:.2f} | {se[3]:.1f} / {k * se[3]:.0f} %p |")
    txt = "\n".join(L + [""] + L2)
    print(txt)
    open(out, "w").write(txt)


if __name__ == "__main__":
    main()
