"""조향 서보 2차 모형을 120 fps 영상의 작은(7°)·큰(21.8°) 계단에 함께 맞춤 (실차 분석 폴더의 series_hs / stepfit 재사용, 읽기만).
모형 = 영상 시각(서보 모터 시작) 기준 지연 d + 2차(wn, zeta) + 속도 제한 R[바퀴 deg/s] -- stepfit M2와 같은 식, 두 계단 크기에 한 벌.
출력 json: 함께 맞춘 값 + 붓스트랩(60) 표준편차, 계단별 맞춤 값(참고)"""
import json, sys
import numpy as np
sys.path.insert(0, "/data/tenth/external/servo_video/analysis")
import series_hs as SH  # noqa: E402
import stepfit as SF  # noqa: E402

ST = SH.steps()
sel = lambda k, a: [s for s in ST if s["kind"] == k and abs(abs(s["to"] - s["frm"]) - a) < 1e-3]
S_small, S_big = sel("small", 0.06), sel("big", 0.2)
Sj = S_small + S_big
p, rms = SF.fit("M2", Sj)
rng = np.random.default_rng(1)
B = []
for _ in range(60):
    pick = [S_small[i] for i in rng.integers(0, len(S_small), len(S_small))] + [S_big[i] for i in rng.integers(0, len(S_big), len(S_big))]
    B.append(SF.fit("M2", pick, p0=list(p))[0])
B = np.array(B)
amp_s = float(np.median([abs(s["y1"] - s["y0"]) for s in S_small])); amp_b = float(np.median([abs(s["y1"] - s["y0"]) for s in S_big]))
out = dict(n_small=len(S_small), n_big=len(S_big), joint_M2=dict(d=p[0], wn=p[1], zeta=p[2], R_deg_s=p[3], rms_norm=rms,
           sd=list(map(float, B.std(0))), p5=list(map(float, np.percentile(B, 5, 0))), p95=list(map(float, np.percentile(B, 95, 0))),
           metrics_small=SF.metrics("M2", p, amp_s), metrics_big=SF.metrics("M2", p, amp_b)),
           amp_small_deg=amp_s, amp_big_deg=amp_b)
print(json.dumps(out, indent=1, default=float))
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
