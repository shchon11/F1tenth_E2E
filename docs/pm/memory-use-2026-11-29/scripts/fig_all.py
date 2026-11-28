"""보고서 그림 3장. 인자: 원자료 폴더 그림 폴더
 fig1_order.png  만남 순번: (a) 그때까지 안 닿은 상자의 순번별 접촉률, (b) 첫 접촉 뒤 m번째 만남의 접촉률, (c) 직전 결과별 다음 접촉률
 fig2_jacobian.png  기울기 통로: (a) ‖∂h_t*/∂h_(t*-k)‖, (b) ‖∂μ_t*/∂f_(t*-k)‖ / k=0, (c) 기억 바꿔치기의 행동 변화 / 탐색 표준편차
 fig3_probe.png  기억 읽어내기 AUC (A, B, B2, B3)"""
import sys, json
import numpy as np
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/docs/research/plan-output-2026-11-01/tools")
import rec_lib  # noqa: F401,E402  (Korean font)
import matplotlib.pyplot as plt  # noqa: E402

D, OUT = sys.argv[1], sys.argv[2]
O2 = json.load(open(f"{D}/order2.json")); O = json.load(open(f"{D}/order_all.json"))
groups = [("scan31b 이상(시드4)", "scan31b 이상 실행", "#1f77b4", "-"), ("hs43b 이상(시드4)", "hs43b 이상 실행", "#ff7f0e", "-"),
          ("scan31b MAP", "scan31b MAP", "#1f77b4", "--"), ("hs43b MAP", "hs43b MAP", "#ff7f0e", "--"),
          ("10월 정책 MAP", "10월 정책 MAP", "#2ca02c", "--"), ("ForzaETH 모듈형 MAP", "ForzaETH 모듈형 MAP", "#7f7f7f", ":")]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for g, lab, c, ls in groups:
    hz = O2[g]["hazard"]
    ax[0].plot(range(1, 8), [100 * x[0] for x in hz], ls, color=c, marker="o", label=lab)
    af = O2[g]["after_first"]
    ax[1].errorbar(np.arange(1, 5) + 0.03 * groups.index((g, lab, c, ls)), [100 * x[0] for x in af],
                   yerr=[[100 * (x[0] - x[1]) for x in af], [100 * (x[2] - x[0]) for x in af]], fmt=ls, color=c, marker="o", capsize=2, label=lab)
    tr = O[g]["trans"]
    xs = np.arange(4) + 0.13 * (groups.index((g, lab, c, ls)) - 2.5)
    ys = [100 * tr[k]["any"][0] if k in tr else np.nan for k in ("W", "N", "S", "H")]
    ax[2].bar(xs, ys, width=0.13, color=c, alpha=0.9 if ls != ":" else 0.5, hatch="//" if ls == "--" else None, label=lab)
ax[0].set_title("(a) 그때까지 한 번도 안 닿은 상자: 순번별 접촉률"); ax[0].set_xlabel("그 상자를 몇 번째 지나는가"); ax[0].set_ylabel("닿음 %")
ax[1].set_title("(b) 첫 접촉 뒤 m번째 만남의 접촉률 (95 % 구간)"); ax[1].set_xlabel("첫 접촉 뒤 m번째 만남 (4 = 4번째 이후)"); ax[1].set_ylabel("닿음 %")
ax[1].set_xticks([1, 2, 3, 4]); ax[1].set_xticklabels(["1", "2", "3", "4+"])
ax[2].set_title("(c) 직전 만남 결과별 이번 접촉률"); ax[2].set_xticks(range(4))
ax[2].set_xticklabels(["안 닿음\n여유≥10 cm", "안 닿음\n<10 cm", "스침", "세게"]); ax[2].set_ylabel("이번 닿음 %")
ax[1].legend(fontsize=8)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_order.png", dpi=120); plt.close(fig)

# ---------------------------------------------------------------- fig2
jacs = [(f"{D}/jac_scan31b_ideal.npz", "scan31b", "#1f77b4"), (f"{D}/jac_hs43b_ideal.npz", "hs43b", "#ff7f0e")]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
k = np.arange(151)
for fn, lab, c in jacs:
    try:
        J = np.load(fn)
    except FileNotFoundError:
        continue
    for nm, ls, tl in (("trained", "-", "학습된"), ("fresh_default", ":", "새 GRU 기본 초기화"), ("fresh_keep30", "--", "새 GRU 오래 유지 초기화")):
        if lab == "hs43b" and nm != "trained":
            continue
        if nm == "trained":
            ax[0].semilogy(k, np.median(J[f"{nm}_spec"], 0), "-", color=c, label=f"{lab} 학습된: 가장 큰 방향")
            ax[0].semilogy(k, np.median(J[f"{nm}_frob"], 0), "-.", color=c, label=f"{lab} 학습된: 평균 방향")
        else:
            ax[0].semilogy(k, np.median(J[f"{nm}_frob"], 0), ls, color="k", label=f"{tl}: 평균 방향")
    for a_, ls in ((0, "-"), (10, "--")):
        g = J[f"trained_g{a_}"]; rel = g / g[:, :1]
        ax[1].semilogy(k, np.median(rel, 0), ls, color=c, label=f"{lab} 행동 #{a_} ({'조향' if a_ == 0 else '속도'})")
        ax[1].fill_between(k, np.percentile(rel, 10, 0), np.percentile(rel, 90, 0), color=c, alpha=0.08)
    ks = [1, 5, 10, 20, 40, 73, 100, 150]
    ax[2].plot(ks, [np.median(J[f"sw_place_{q}_dmu0"]) for q in ks], "-o", color=c, label=f"{lab} 조향: 같은 자리 남의 기억")
    ax[2].plot(ks, [np.median(J[f"sw_zero_{q}_dmu0"]) for q in ks], ":o", color=c, label=f"{lab} 조향: 0으로")
    ax[2].plot(ks, [np.median(J[f"sw_place_{q}_dmu10"]) for q in ks], "--s", color=c, label=f"{lab} 속도: 같은 자리 남의 기억")
for a in ax:
    a.axvspan(73, 83, color="g", alpha=0.12)
    a.axvline(90, color="r", lw=1, ls="--")
    a.grid(alpha=0.3); a.set_xlabel("거슬러 간 결정 수 k (0.1 s)")
ax[0].set_title("(a) 기억→기억 야코비안 크기 ∂h(t*)/∂h(t*-k), 중앙"); ax[0].legend(fontsize=8)
ax[1].set_title("(b) 입력(t*-k)→행동(t*) 기울기 ÷ 지금 입력의 것"); ax[1].legend(fontsize=8)
ax[2].set_title("(c) t*-k의 기억을 바꿨을 때 행동 변화 ÷ 탐색 표준편차"); ax[2].legend(fontsize=7)
ax[0].text(74, 1e-17, "한 바퀴\n73–83결정", color="g", fontsize=8); ax[0].text(91, 1e-19, "닿음→다음 접근\n중앙 90", color="r", fontsize=8)
ax[2].axhline(1.0, color="k", lw=0.8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_jacobian.png", dpi=120); plt.close(fig)

# ---------------------------------------------------------------- fig3
probes = [(f"{D}/probe_scan31b_ideal.json", "scan31b 이상"), (f"{D}/probe_hs43b_ideal.json", "hs43b 이상"),
          (f"{D}/probe_scan31b_map.json", "scan31b MAP"), (f"{D}/probe_hs43b_map.json", "hs43b MAP")]
tasks = [("A_5", "A 닿은 뒤 0.5 s"), ("A_20", "A 2 s"), ("A_50", "A 5 s"), ("B_8m", "B 다음 접근\n(8 m 앞)"),
         ("B_pre_view", "B 다시 보이기\n바로 전"), ("B2", "B2 다른 상자\n최근 닿음"), ("B3", "B3 다가가는 상자가\n그 닿은 상자인가")]
fig, axs = plt.subplots(1, len(probes), figsize=(5 * len(probes), 4.6), sharey=True)
for a, (fn, lab) in zip(np.atleast_1d(axs), probes):
    try:
        P = json.load(open(fn))
    except FileNotFoundError:
        continue
    x = np.arange(len(tasks))
    for i, (key, nm, c) in enumerate((("h_mlp", "기억 (MLP)", "#d62728"), ("h_lin", "기억 (선형)", "#ff9896"), ("s_mlp", "스캔+IMU (MLP)", "#1f77b4"),
                                      ("f_mlp", "지금 입력 전체 (MLP)", "#aec7e8"), ("p_mlp", "자리 (MLP)", "#7f7f7f"))):
        a.bar(x + 0.16 * (i - 2), [P.get(t, {}).get(key, np.nan) for t, _ in tasks], width=0.16, color=c, label=nm)
    a.errorbar(x, [P.get(t, {}).get("null_mean", np.nan) for t, _ in tasks], yerr=[2 * P.get(t, {}).get("null_sd", np.nan) for t, _ in tasks],
               fmt="k_", ms=14, label="섞은 라벨 ±2sd")
    a.set_xticks(x); a.set_xticklabels([n for _, n in tasks], fontsize=7)
    a.axhline(0.5, color="k", lw=0.8); a.set_ylim(0.2, 1.02); a.set_title(lab); a.grid(alpha=0.3, axis="y")
np.atleast_1d(axs)[0].set_ylabel("AUC (배치 단위 교차 검증)"); np.atleast_1d(axs)[0].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_probe.png", dpi=120); plt.close(fig)
print("ok")
