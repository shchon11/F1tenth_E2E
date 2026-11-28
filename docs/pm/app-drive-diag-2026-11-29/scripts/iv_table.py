"""개입 실험 표: 주행 결과(summary.json) + 전환 계단·흔들림(switch.json) + 의도 차이. python iv_table.py"""
import json

S = json.load(open("/data/pm-app-drive-diag-2026-11-29/summary.json"))
W = json.load(open("/data/pm-app-drive-diag-2026-11-29/switch.json"))
ROWS = [("I_scan31b_base", "앱 기본(MAP, 조향표 계단 있음)"), ("I_scan31b_hold2", "  a. 계획 0.2 s 유지"), ("I_scan31b_hold3", "  a. 계획 0.3 s 유지"),
        ("I_scan31b_blend2", "  b. 섞기 0.5:0.5(2개)"), ("I_scan31b_blend3g", "  b. 섞기 1:0.5:0.25(3개)"), ("I_scan31b_blend3e", "  b. 섞기 1:1:1(3개)"),
        ("I_scan31b_splice", "  c. 이전 계획 위 점에 이어 붙이기"), ("I_scan31b_dcomp", "  d. 지연 보상(자세 0.073 s, 속도 0.24 s)"),
        ("I_scan31b_dcompst", "  d'. 지연 보상(자세만 0.073 s)"),
        ("T_scan31b_calib", "조향표 계단 고침(calib)"), ("C_scan31b_hold2", "  a. 0.2 s 유지"), ("C_scan31b_hold3", "  a. 0.3 s 유지"),
        ("C_scan31b_blend3g", "  b. 섞기 1:0.5:0.25"), ("C_scan31b_splice", "  c. 이어 붙이기"), ("C_scan31b_dcomp", "  d. 지연 보상"),
        ("M_scan31b_legacy_real", "참고: 옛 물리 + MAP"),
        ("I_scan31b_ideal_base", "이상 실행"), ("I_scan31b_ideal_hold2", "  a. 0.2 s 유지"), ("I_scan31b_ideal_hold3", "  a. 0.3 s 유지")]
print("| 조건 | 벽 세게/120 s | 무접촉 세션 | 멈춤/120 s | 스핀/120 s | 최고 랩 | 전환 계단 중앙/p90/p99 ° | 계획 안 변화 p90 ° | 조향 명령 1–3 Hz / 10 Hz RMS ° | 실제 조향 1–3 / 10 Hz ° | 요레이트 1–3 Hz °/s | 횡 흔들림 1–3 Hz cm | 의도 차이 0.5 s 중앙/p90 cm |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for nm, lab in ROWS:
    if nm not in S:
        continue
    s = S[nm]["summary"]; w = W.get(nm, {})
    g = lambda sig, b: w.get(f"gentle_{sig}", {}).get(b, float("nan"))
    jd, ji = w.get("jump_dec_gentle") or {}, w.get("jump_in_gentle") or {}
    it = (w.get("intent") or {}).get("intent_05") or {}
    bl = f"{s['best_lap_med']:.2f}" if s.get("best_lap_med") else "-"
    print(f"| {lab} | {s['hard_per_120']:.2f} | {100 * s['contact_free']:.0f} % | {s['stops_per_120']:.2f} | {s['spins_per_120']:.2f} | {bl} | "
          f"{jd.get('med', float('nan')):.2f}/{jd.get('p90', float('nan')):.1f}/{jd.get('p99', float('nan')):.1f} | {ji.get('p90', float('nan')):.1f} | "
          f"{g('cmd', '1-3'):.1f} / {g('cmd', '10'):.2f} | {g('st', '1-3'):.1f} / {g('st', '10'):.2f} | {g('wz', '1-3'):.0f} | {g('lat', '1-3'):.1f} | "
          f"{it.get('med', float('nan')):.1f}/{it.get('p90', float('nan')):.1f} |")
