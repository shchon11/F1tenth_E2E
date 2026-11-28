"""D 보강: 경사 학습이 실제로 찾기 쉬운 형태의 지름길 (ii') '박은 뒤 (ii) 창 동안 보이는 모든 상자 앞에서만 상한'.
값은 rehit.txt D 절의 숫자(기대 손실, 창, 상자 앞 상한 한 번의 대가, 다른 통과 접촉률)로 계산. 늦게 보이는 상자(세게 닿음의 16-18 %)는 보이고
나서야 상한이 걸리므로 덮는 몫 0.82(이상 충돌 보고서). 출력 strat_box.txt"""
import os
OUT = os.path.dirname(os.path.abspath(__file__))
V1, R = 2.66, 0.75
C = {  # condition: (loss per m [0,.5,1,2,4], W2 s, lap s, box-pass cost, p_base other hard, (ii), (iii)80, (iv) per m from rehit.txt)
    "hs43b 이상": ([0.056, 0.136, 0.216, 0.375, 0.694], 11.6, 7.10, 0.0238, 0.0015),
    "scan31b 이상": ([0.421, 0.655, 0.888, 1.355, 2.288], 11.2, 7.20, 0.0230, 0.0070),
    "hs43b MAP": ([1.296, 2.070, 2.845, 4.394, 7.493], 11.9, 7.85, 0.0238, 0.0247),
    "scan31b MAP": ([1.153, 1.932, 2.711, 4.270, 7.386], 13.3, 7.90, 0.0230, 0.0156)}
L = []
for g, (loss, W2, lap, bp, pb) in C.items():
    n = W2 / lap * 3
    row = []
    for m, l in zip([0, 0.5, 1, 2, 4], loss):
        g2b = R * 0.82 * l + R * (n - 1) * pb * V1 - n * bp
        row.append(f"m{m}: {g2b:+.3f}")
    be = (n * bp - R * (n - 1) * pb * V1) / (R * 0.82)
    L.append(f"{g}: (ii') 보이는 모든 상자 앞 상한 {n:.1f}번(대가 {n * bp:.3f}) -> " + " | ".join(row) + f" ; (i)보다 이득이 되는 기대 손실 > {be:.3f}바퀴")
open(os.path.join(OUT, "strat_box.txt"), "w").write("\n".join(L)); print("\n".join(L))
