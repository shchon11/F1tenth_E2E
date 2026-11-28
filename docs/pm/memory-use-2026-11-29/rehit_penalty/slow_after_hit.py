"""지름길이 이미 있나: 박은 뒤 한 바퀴(9 s) 안에 '다른' 상자에 다가갈 때의 속도(4 m 앞) - 같은 세션 같은 상자의 다른 바퀴(최근 9 s 안 박음 없음) 접근 속도.
'박은 그 상자'의 다음 접근도 같은 방식으로. 출력 slow_after_hit.txt"""
import os, json
import numpy as np
D = "/data/pm-memory-use-2026-11-29"; OUT = os.path.dirname(os.path.abspath(__file__))
E = {}
for fn in ("enc_ideal.json", "enc_map.json"):
    E.update(json.load(open(f"{D}/{fn}")))
G = {"hs43b 이상": ["hs43b_s1112", "hs43b_s1", "hs43b_s1128", "hs43b_s1201"], "scan31b 이상": ["scan31b_s1112", "scan31b_s1", "scan31b_s1128", "scan31b_s1201"],
     "hs43b MAP": ["hs43b_map"], "scan31b MAP": ["scan31b_map"]}
L = []
rng = np.random.default_rng(0)
for g, labs in G.items():
    d_other, d_same = [], []
    for lab in labs:
        by = {}
        for e in E[lab]["enc"]:
            by.setdefault(e["b"], []).append(e)
        for b, es in by.items():
            hits = [e["tmin"] for e in es if e["any"] > 0 or e["hard"] > 0]
            for e in es:
                if "v_app" not in e:
                    continue
                recent = [h for h in hits if 0 < e["k_app"] - h <= 90]
                ref = [x["v_app"] for x in es if x["j"] == e["j"] and x is not e and "v_app" in x and x["n"] > 0
                       and not [h for h in hits if 0 < x["k_app"] - h <= 90]]
                if not recent or not ref:
                    continue
                hit_j = [x for x in es if (x["any"] > 0 or x["hard"] > 0) and abs(x["tmin"] - recent[-1]) < 1e-6]
                same = bool(hit_j) and hit_j[0]["j"] == e["j"]
                (d_same if same else d_other).append(e["v_app"] - np.median(ref))
    for nm, x in (("다른 상자", d_other), ("박은 그 상자", d_same)):
        x = np.array(x)
        if len(x) < 3:
            continue
        bs = [np.mean(x[rng.integers(0, len(x), len(x))]) for _ in range(2000)]
        L.append(f"{g}: 박은 뒤 9 s 안 {nm} 접근 속도 - 같은 상자 평소: 평균 {x.mean():+.2f} m/s [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}], 중앙 {np.median(x):+.2f} (n {len(x)})")
open(os.path.join(OUT, "slow_after_hit.txt"), "w").write("\n".join(L)); print("\n".join(L))
