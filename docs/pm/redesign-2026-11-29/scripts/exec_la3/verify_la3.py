"""la3 검증: 새 차의 응답(exec_response_la3_curr.json) 대 지금(la2) 대 실측. CPU. 출력 폴더에 그림 3장 + json.
 1. 서보 계단(작은 7° / 큰 21.8° 바퀴 = 시뮬 단위 x 1.035/1.20): 영상 실측(계단 9개 평균, 정규화; 시각 = 영상 시각 + 명령 -> 서보 모터
    시작 평균 25 ms) 대 모형(PWM 위상 20개 평균, nominal)
 2. 명령 -> 요레이트(4 m/s, 0.05 / 0.15 rad): bag 띠(10/50/90 % = 45~50 / 75~85 / 120~130 ms)
 3. 속도 계단: 무부하(띄운 상태, 기울기 5.44 대칭으로 바꿔) 0->1, 0->2, 2->4, 4->2 의 순수 지연·10/50/90 % 대 실측 표;
    지상(설정 값 그대로) 정지 출발 0->1.6; 사인 2 ± 0.5 m/s 이득(0.5/1/2/4 Hz) 대 무부하 실측
인자: 출력 폴더"""
import copy, json, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, "/data/tenth/external/servo_video/analysis")
import p1_step as ST  # noqa: E402
from f1sim.exec_response import load_config, CarResponse  # noqa: E402

for _f in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if any(_f == x.name for x in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = _f
        break
torch.set_grad_enabled(False)
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
CFG = os.path.join(HERE, "..", "..", "..", "..", "..", "f1sim", "f1sim", "learn", "configs")
NEW = load_config(os.path.join(CFG, "exec_response_la3_curr.json"))
OLD = load_config(os.path.join(CFG, "exec_response_la2_curr.json"))
NEW0 = copy.deepcopy(NEW); NEW0["steer"]["servo_span"]["lambda"]["nominal"] = 0.0
NEW1 = copy.deepcopy(NEW); NEW1["steer"]["servo_span"]["lambda"]["nominal"] = 1.0
SO2 = copy.deepcopy(NEW); SO2["steer"].pop("servo_span")           # the second-order option at the unloaded video fit
SO2["steer"].update(servo_model="second_order", servo_wn={"nominal": 69.4, "range": [69.4, 69.4]},
                    servo_zeta={"nominal": 0.30, "range": [0.30, 0.30]}, servo_rate={"nominal": 10.3, "range": [10.3, 10.3]},
                    cmd_delay={"nominal": 0.030, "range": [0.030, 0.030]}, yaw_tau={"nominal": 0.045, "range": [0.045, 0.045]})
VARS = (("la3 lambda 0 (하중, 지금 서보)", NEW0, "#1971c2"), ("la3 lambda 1 (무부하 끝)", NEW1, "#2f9e44"),
        ("옵션: 2차 서보(무부하 영상 맞춤)", SO2, "#ae3ec9"), ("지금 la2", OLD, "#e8590c"))
K = 1.035 / 1.20                                    # wheel angle -> the simulator's (effective) steering angle
CMD2MOTOR = 0.025                                   # command -> servo motor start, mean (PWM wait included), SERVO_VIDEO.md
res = {}


def norm_cross(t, y, fr=(0.1, 0.5, 0.9)):
    out = []
    for p in fr:
        k = np.where(y >= p)[0]
        out.append(float(1e3 * t[k[0]]) if len(k) else float("nan"))
    return out


# ---------------- 1. servo steps
import series_hs as SH  # noqa: E402
STP = SH.steps()
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
res["servo"] = {}
for ax, (kind, amp_cmd, wheel_deg) in zip(axs, (("small", 0.06, 6.99), ("big", 0.2, 21.79))):
    Sk = [s for s in STP if s["kind"] == kind and abs(abs(s["to"] - s["frm"]) - amp_cmd) < 1e-3]
    tg = np.arange(-0.02, 0.30, 0.001)
    Y = []
    for s in Sk:
        a = s["y1"] - s["y0"]
        Y.append(np.interp(tg, s["tau"], (s["y"] - s["y0"]) / a, left=np.nan, right=np.nan))
    ym = np.nanmean(np.array(Y), 0)
    tm = tg + CMD2MOTOR
    ax.plot(1e3 * tm, ym, "k-", lw=2.2, label="실측(영상, 무부하, 계단 9개 평균)")
    res["servo"][kind] = {"measured_cmd_ref_10_50_90_ms": norm_cross(tm[tm > 0.02], ym[tm > 0.02])}
    dd = np.radians(wheel_deg) * K
    for lab, cfg, col in VARS:
        sim = ST.make_sim(20)
        d, v, te = ST.run(sim, cfg, 0.0, steer_step=dd, hor=0.35)
        y = d.mean(1) / dd
        t = (np.arange(len(y)) + 1) * 0.001
        ax.plot(1e3 * t, y, "-", color=col, lw=1.6, label=lab)
        res["servo"][kind][lab] = {"10_50_90_ms": norm_cross(t, y), "overshoot": round(float(y.max() - 1), 3),
                                   "peak_rate_rad_s_sim_units": round(float(np.abs(np.diff(d.mean(1))).max() / 0.001), 2)}
    ax.axhline(1, color="gray", lw=0.6); ax.set_xlim(0, 300); ax.grid(alpha=0.3)
    ax.set_title(f"서보 {'작은' if kind == 'small' else '큰'} 계단 ({wheel_deg:.1f}° 바퀴) — 명령 시각 기준", fontsize=10)
    ax.set_xlabel("ms"); ax.set_ylabel("정규화 각")
axs[0].legend(fontsize=8)
fig.savefig(os.path.join(OUT, "la3_servo_steps.png"), dpi=110, bbox_inches="tight"); plt.close(fig)

# ---------------- 2. yaw rate
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
res["yaw"] = {}
for ax, dd in zip(axs, (0.05, 0.15)):
    for lab, cfg, col in VARS:
        sim = ST.make_sim(20)
        d, v, te = ST.run(sim, cfg, 4.0, steer_step=dd)
        P = sim.P
        L = float(P["lf"][0] + P["lr"][0]); lr = float(P["lr"][0])
        b = np.arctan(lr / L * te); r = (v * np.cos(b) * te / L).mean(1)
        t = (np.arange(len(r)) + 1) * 0.001
        fin = r[(t >= 1.0) & (t <= 1.5)].mean()
        ax.plot(1e3 * t, r / fin, "-", color=col, lw=1.6, label=lab)
        res["yaw"][f"{lab}_{dd}"] = [round(x, 1) for x in ST.times(r)]
    for (lo, hi), fr in (((45, 50), 0.1), ((75, 85), 0.5), ((120, 130), 0.9)):
        ax.fill_between([lo, hi], fr - 0.03, fr + 0.03, color="k", alpha=0.25)
    ax.set_xlim(0, 300); ax.grid(alpha=0.3); ax.axhline(1, color="gray", lw=0.6)
    ax.set_title(f"명령 -> 요레이트, 4 m/s, 조향 계단 {dd} rad (회색 = bag 10/50/90 % 띠)", fontsize=10)
    ax.set_xlabel("ms")
axs[0].legend(fontsize=8)
fig.savefig(os.path.join(OUT, "la3_yaw_response.png"), dpi=110, bbox_inches="tight"); plt.close(fig)

# ---------------- 3. speed
MEAS = {"0->1": (77, [102, 182, 237]), "0->2": (88, [132, 252, 425]), "2->4": (70, [117, 244, 417]), "4->2": (54, [111, 242, 414])}
res["speed_unloaded"] = {}
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
unl = copy.deepcopy(NEW)
for k_ in ("ramp_up", "ramp_down"):
    unl["speed"][k_] = {"nominal": 5.44, "range": [5.44, 5.44]}
for name, (v0, v1) in (("0->1", (0.0, 1.0)), ("0->2", (0.0, 2.0)), ("2->4", (2.0, 4.0)), ("4->2", (4.0, 2.0))):
    sim = ST.make_sim(4)
    d, v, te = ST.run(sim, unl, v0, speed_step=v1, hor=1.5, phases=False)
    y = (v.mean(1) - v0) / (v1 - v0)
    t = (np.arange(len(y)) + 1) * 0.001
    dead = float(1e3 * t[np.argmax(y > 0.01)])
    res["speed_unloaded"][name] = dict(model_dead_ms=round(dead, 1), model_10_50_90_ms=[round(x, 1) for x in norm_cross(t, y)],
                                       measured_dead_ms=MEAS[name][0], measured_10_50_90_ms=MEAS[name][1])
    axs[0].plot(1e3 * t, y, lw=1.4, label=f"모형 {name}")
    axs[0].plot(MEAS[name][1], [0.1, 0.5, 0.9], "o", ms=5, color=axs[0].lines[-1].get_color())
axs[0].set_xlim(0, 700); axs[0].grid(alpha=0.3); axs[0].legend(fontsize=8)
axs[0].set_title("무부하 속도 계단(기울기 5.44로 바꾼 모형, 점 = 실측 10/50/90 %)", fontsize=10); axs[0].set_xlabel("ms")
# ground standing start with the config itself (ramps 3.4 / 3.3)
sim = ST.make_sim(4)
d, v, te = ST.run(sim, NEW, 0.0, speed_step=1.6, hor=1.5, phases=False)
y = v.mean(1) / 1.6; t = (np.arange(len(y)) + 1) * 0.001
res["speed_ground_start_0_1.6"] = dict(model_10_50_90_ms=[round(x, 1) for x in norm_cross(t, y)], measured_bag=[235, 802, 920],
                                       measured_vesc_step_earlier=[220, 458, 694])
axs[1].plot(1e3 * t, y, "b-", lw=1.4, label="모형(설정 값: 기울기 3.4)")
axs[1].plot([235, 802, 920], [0.1, 0.5, 0.9], "ko", label="지상 bag 정지 출발(1회, 부하로 늦음)")
axs[1].plot([220, 458, 694], [0.1, 0.5, 0.9], "s", color="gray", label="이전 VESC 계단(0->1.6)")
axs[1].set_xlim(0, 1200); axs[1].grid(alpha=0.3); axs[1].legend(fontsize=8)
axs[1].set_title("정지 출발 0 -> 1.6 m/s", fontsize=10); axs[1].set_xlabel("ms")
fig.savefig(os.path.join(OUT, "la3_speed_steps.png"), dpi=110, bbox_inches="tight"); plt.close(fig)

# sine gain (unloaded ramps), 2 +- 0.5 m/s
res["speed_sine_gain_unloaded"] = {}
for f_hz, meas in ((0.5, 1.01), (1.0, 1.09), (2.0, 1.35), (4.0, 0.23)):
    sim = ST.make_sim(1)
    rcfg = copy.deepcopy(unl)
    resp = CarResponse(rcfg, 1, "cpu", sim.dt, sim.control_dt, seed=0, nominal=True)
    sim.set_ideal_response(resp)
    poses = torch.zeros(1, 3); poses[:, 0] = 60.0; poses[:, 2] = np.pi / 2
    sim.reset(torch.arange(1), poses=poses, speed=torch.full((1,), 2.0))
    vs = []
    T = int(round((4.0 / f_hz + 2.0) / sim.control_dt))
    for k in range(T):
        tt = k * sim.control_dt
        c = torch.tensor([[0.0, 2.0 + 0.5 * float(np.sin(2 * np.pi * f_hz * tt))]], dtype=torch.float32)
        sim.step(c)
        vs.append(float(sim.state[0, 3]))
    vs = np.array(vs[int(2.0 / sim.control_dt):])
    gain = (vs.max() - vs.min()) / 2 / 0.5
    res["speed_sine_gain_unloaded"][f"{f_hz:g}Hz"] = dict(model=round(float(gain), 2), measured=meas)
json.dump(res, open(os.path.join(OUT, "la3_verify.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
