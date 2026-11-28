"""표현 검사 결과 표·그림 (probe/*.json -> probe_table.md, figs/)"""
import json, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/data/pm-arch-review-2026-11-29/probe"
FIG = "/home/shchon11/F1tenth_E2E/docs/pm/arch-review-2026-11-29/figs"
os.makedirs(FIG, exist_ok=True)
R = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(f"{D}/*.json"))}
NAME = {"frozen_lin": "지금 인코더(고정) + 선형", "frozen_mlp": "지금 인코더(고정) + MLP", "frozen_mem": "지금 인코더 + GRU 상태(고정) + MLP",
        "frozen_hs": "hs43b 인코더(고정) + MLP", "same": "같은 구조, 처음부터 지도학습", "deep": "깊은 1D CNN", "tf": "빔 묶음 트랜스포머",
        "bev": "차 기준 격자 2D CNN(참 자세 보정)", "mid": "보폭만 줄인 1D CNN(30 MFLOP)", "lite": "가벼운 잔차 1D CNN(190 MFLOP)"}
L = []
cm = lambda v: "-" if v is None else f"{100 * v:.1f}"
solo = [k for k in R if k.startswith("solo_")]
if solo:
    L.append("## 단독(상자·벽) — 따로 둔 세션, 오차 중앙값 [cm] (곡률은 [1/m]×100)\n")
    L.append("| 모형 | 학습 매개변수 | 상자 옆 끝 2/4/6/8 m | 상자 가까운 면 2/4/6/8 m | 상자 있음 AUC 2/4/6/8 m | 옆 벽 여유 | 앞 벽 거리 | 4 m 지점 폭 | 4 m 곡률 | 8 m 곡률 | 최소 폭 | 학습-시험 차(상자 8 m 옆) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in solo:
        r = R[k]; t = r["test"]; tr = r["train"]
        yl = lambda d: 0.5 * ((t[f"box{d}_yl"]["med"] or 0) + (t[f"box{d}_yr"]["med"] or 0))
        ylt = lambda d: 0.5 * ((tr[f"box{d}_yl"]["med"] or 0) + (tr[f"box{d}_yr"]["med"] or 0))
        L.append(f"| {NAME.get(r['model'], r['model'])} | {r['params_trainable'] / 1e6:.2f} M | " + " / ".join(cm(yl(d)) for d in (2, 4, 6, 8))
                 + " | " + " / ".join(cm(t[f"box{d}_xn"]["med"]) for d in (2, 4, 6, 8))
                 + " | " + " / ".join(f"{t[f'box{d}_on']['auc']:.3f}" for d in (2, 4, 6, 8))
                 + f" | {cm(0.5 * (t['wall_l0']['med'] + t['wall_r0']['med']))} | {cm(t['wall_fwd']['med'])} | {cm(t['path_w4']['med'])} | {cm(t['path_k4']['med'])} | {cm(t['path_k8']['med'])} | {cm(t['path_wmin']['med'])} | {cm(ylt(8))} -> {cm(yl(8))} |")
    base = R[solo[0]]["test"]
    L.append("\n평균만 답할 때(정보 없음 기준): 상자 옆 끝 8 m " + cm(0.5 * (base["box8_yl"]["base_med"] + base["box8_yr"]["base_med"])) + " cm, 4 m 곡률 " + cm(base["path_k4"]["base_med"]) + ", 앞 벽 " + cm(base["wall_fwd"]["base_med"]) + "\n")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k in solo:
        r = R[k]; t = r["test"]
        ax[0].plot([2, 4, 6, 8], [100 * 0.5 * (t[f"box{d}_yl"]["med"] + t[f"box{d}_yr"]["med"]) for d in (2, 4, 6, 8)], "o-", label=r["model"])
        ax[1].plot([2, 4, 6, 8], [100 * t[f"box{d}_xn"]["med"] for d in (2, 4, 6, 8)], "o-", label=r["model"])
    ax[0].set_title("box lateral edge, median error [cm]"); ax[1].set_title("box near face distance, median error [cm]")
    for a in ax:
        a.set_xlabel("box distance ahead [m]"); a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{FIG}/probe_solo_box.png", dpi=120); plt.close(fig)
race = [k for k in R if k.startswith("racex_")] or [k for k in R if k.startswith("race_")]   # the larger 1v1 set (320 sessions, other car within 12 m) when there
if race:
    L.append("## 1대1(상대 차) — 따로 둔 세션, 오차 중앙값 (거리 칸 1-3 / 3-5 / 5-7 / 7-10 m)\n")
    L.append("| 모형 | 스캔 장수(시간 폭) | 지금 위치 옆 [cm] | 상대 속도 크기 [m/s] | 0.5 s 뒤 위치 [cm] | 있음 AUC | 학습-시험 차(0.5 s 뒤, 3-5 m) |")
    L.append("|---|---|---|---|---|---|---|")
    for k in sorted(race, key=lambda k: (R[k]["model"], R[k]["N"])):
        r = R[k]; t = r["test"]; tr = r["train"]
        bins = ("1-3m", "3-5m", "5-7m", "7-10m")
        L.append(f"| {NAME.get(r['model'], r['model'])} | {r['N']} ({0.1 * (r['N'] - 1):.1f} s) | " + " / ".join(cm(t[f"opp_y@{b}"]["med"]) for b in bins)
                 + " | " + " / ".join("-" if t[f"opp_v_norm@{b}"]["med"] is None else f"{t[f'opp_v_norm@{b}']['med']:.2f}" for b in bins)
                 + " | " + " / ".join(cm(t[f"opp_f5_dist@{b}"]["med"]) for b in bins) + f" | {t['opp_on']['auc']:.3f} | "
                 + f"{cm(tr['opp_f5_dist@3-5m']['med'])} -> {cm(t['opp_f5_dist@3-5m']['med'])} |")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for mdl in ("deep", "bev"):
        ks = sorted([k for k in race if R[k]["model"] == mdl], key=lambda k: R[k]["N"])
        if ks:
            ax[0].plot([R[k]["N"] for k in ks], [R[k]["test"]["opp_v_norm@3-5m"]["med"] for k in ks], "o-", label=mdl)
            ax[1].plot([R[k]["N"] for k in ks], [100 * R[k]["test"]["opp_f5_dist@3-5m"]["med"] for k in ks], "o-", label=mdl)
    for mdl in ("frozen_mlp", "frozen_mem"):
        ks = [k for k in race if R[k]["model"] == mdl]
        if ks:
            ax[0].axhline(R[ks[0]]["test"]["opp_v_norm@3-5m"]["med"], ls="--", lw=1, label=mdl, color="gray" if mdl == "frozen_mlp" else "k")
            ax[1].axhline(100 * R[ks[0]]["test"]["opp_f5_dist@3-5m"]["med"], ls="--", lw=1, label=mdl, color="gray" if mdl == "frozen_mlp" else "k")
    ax[0].set_title("opponent relative velocity error [m/s], 3-5 m"); ax[1].set_title("opponent position +0.5 s error [cm], 3-5 m")
    for a in ax:
        a.set_xlabel("scans stacked (0.1 s apart)"); a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{FIG}/probe_race_nscan.png", dpi=120); plt.close(fig)
open("/data/pm-arch-review-2026-11-29/probe_table.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
