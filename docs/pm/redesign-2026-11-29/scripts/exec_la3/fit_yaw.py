"""la3: 조향 순수 지연(명령 -> 서보 모터 시작 17 ± 8 ms 안에서)과 요 지연(yaw_tau)을 다시 맞춤 -- 새 서보(2차 + 유격)로 명령 -> 요레이트 10/50/90 %가 bag 값(45~50 / 75~85 / 120~130 ms)에
들도록. 정의는 p1_step.py(지연 예산 보고서 simstep.py)와 같음: PWM 위상 20개 평균, 요레이트 = v cos(beta) tan / L, 최종값 = 1.0~1.5 s 평균.
조건: 속도 2 / 4 / 6 m/s x 계단 0.05 / 0.15 rad, nominal 값. 인자: 설정 json 출력 json"""
import copy, json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import p1_step as ST  # noqa: E402
from f1sim.exec_response import load_config  # noqa: E402

torch.set_grad_enabled(False)
base = load_config(sys.argv[1])
TARGET = np.array([47.5, 80.0, 125.0])
res = {}
sim = ST.make_sim(20)
GRID = [(d, ty) for d in (0.022, 0.026, 0.030) for ty in (0.035, 0.040, 0.045, 0.050)]
for d_s, ty in GRID:
    c = copy.deepcopy(base); c["steer"]["yaw_tau"] = {"nominal": ty, "range": [ty, ty]}
    c["steer"]["cmd_delay"]["nominal"] = d_s
    rows = {}
    for v0 in (2.0, 4.0, 6.0):
        for dd in (0.05, 0.15):
            rows[f"{v0:g}_{dd:g}"] = [round(x, 1) for x in ST.steer_resp(sim, c, v0, dd)]
    m = np.nanmean(np.array(list(rows.values())), 0)
    key = f"d{d_s:g}_ty{ty:g}"
    res[key] = dict(cmd_delay=d_s, yaw_tau=ty, rows=rows, mean=[round(float(x), 1) for x in m],
                    err=round(float(np.sqrt(np.mean((m - TARGET) ** 2))), 2))
    print(key, res[key]["mean"], "rms err vs (47.5, 80, 125):", res[key]["err"], flush=True)
best = min(res, key=lambda k: res[k]["err"])
print("best", best, res[best]["mean"])
json.dump(dict(target=list(TARGET), grid=res, best=best), open(sys.argv[2], "w"), indent=1)
