"""la3(정정 뒤): 서보·요 나눔의 두 끝(lambda 0 = 지금 서보 tau 30 ms·3.2 rad/s, lambda 1 = 무부하 영상 tau 7.5 ms·13.5 rad/s 바퀴
= 11.6 시뮬 단위)마다 요 지연을 맞춤 -- 명령 -> 요레이트 10/50/90 %가 주행 bag 값(45~50 / 75~85 / 120~130 ms)에 들도록.
순수 지연 0.027 s(명령 -> 바퀴 움직임 시작, PWM 대기 제외), 유격 nominal 0.017 rad. 정의는 p1_step.steer_resp(PWM 위상 20개 평균),
속도 2/4/6 m/s x 계단 0.05/0.15 rad 평균. 인자: 설정 json 출력 json"""
import copy, json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import p1_step as ST  # noqa: E402
from f1sim.exec_response import load_config  # noqa: E402

torch.set_grad_enabled(False)
base = load_config(sys.argv[1])
TARGET = np.array([47.5, 80.0, 125.0])
sim = ST.make_sim(20)
res = {}


def resp(cfg):
    rows = {}
    for v0 in (2.0, 4.0, 6.0):
        for dd in (0.05, 0.15):
            rows[f"{v0:g}_{dd:g}"] = [round(x, 1) for x in ST.steer_resp(sim, cfg, v0, dd)]
    m = np.nanmean(np.array(list(rows.values())), 0)
    return rows, m


for lam, grid in ((0.0, (0.010, 0.015, 0.020, 0.025)), (1.0, (0.030, 0.035, 0.040, 0.045, 0.050))):
    for ty in grid:
        c = copy.deepcopy(base)
        c["steer"]["servo_span"]["lambda"]["nominal"] = lam
        ys = list(c["steer"]["servo_span"]["yaw_tau"]); ys[int(lam)] = ty; c["steer"]["servo_span"]["yaw_tau"] = ys
        rows, m = resp(c)
        key = f"lam{lam:g}_ty{ty:g}"
        res[key] = dict(rows=rows, mean=[round(float(x), 1) for x in m], err=round(float(np.sqrt(np.mean((m - TARGET) ** 2))), 2))
        print(key, res[key]["mean"], res[key]["err"], flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=1)
