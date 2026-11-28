"""summary.json / switch.json -> 보고서용 마크다운 표. python tables.py"""
import json

S = json.load(open("/data/pm-app-drive-diag-2026-11-29/summary.json"))
W = json.load(open("/data/pm-app-drive-diag-2026-11-29/switch.json"))
ROWS = [
    ("M_{d}_default_real", "앱 기본: 새 기본 프로필 + MAP"),
    ("M_{d}_legacy_real", "물리만 옛 기본값(params.py)"),
    ("M_{d}_venue_real", "대회장 프로필(map08x23, μ 1.35)"),
    ("M_{d}_default_ideal", "새 프로필, 이상 실행"),
    ("R_{d}_tableold", "MAP 조향표·계획 한계만 옛 차 것(물리는 새것)"),
    ("T_{d}_calib", "조향표를 서보 보정 없이 만듦(물리는 새것)"),
    ("R_{d}_tire", "타이어 전체 옛 값"),
    ("R_{d}_gripbal", "앞/뒤 최대 마찰비만 옛 값(1.04→0.92)"),
    ("R_{d}_mu", "μ만 옛 값(1.0→1.049)"),
    ("R_{d}_speedloop", "속도 루프 옛 값(모터 지연 0.144→0, τ 0.053→0.2)"),
    ("R_{d}_motordelay", "모터 지연만 0"),
    ("R_{d}_cmddelay", "명령 지연 0.043→0.030"),
    ("R_{d}_servo", "서보 τ 0.030→0.040"),
    ("R_{d}_steercal", "조향 이득·트림 옛 값(1.035/-0.023→1/0)"),
    ("R_{d}_accel", "가속 한계 5.6→5.0"),
    ("R_{d}_brake48", "제동 한계 5.0→4.8(bag 중앙값)"),
    ("R_{d}_h", "무게중심 높이 0→0.074(하중 이동 켬)"),
    ("R_{d}_grid", "벽: 격자 지도(매끄러운 판 대신)"),
]


def fmt(nm):
    if nm not in S:
        return None
    s = S[nm]["summary"]
    w = W.get(nm, {})
    wob = w.get("gentle_cmd", {}).get("1-3") if w else None
    wz = w.get("gentle_wz", {}).get("1-3") if w else None
    bl = f"{s['best_lap_med']:.2f}" if s.get("best_lap_med") else "-"
    return (f"{s['hard_per_120']:.2f} [{s['hard_ci'][0]:.1f}–{s['hard_ci'][1]:.1f}] | {100 * s['contact_free']:.0f} % | {s['stops_per_120']:.2f} | "
            f"{s['spins_per_120']:.2f} | {s['cars_reversed']}/16 | {bl} | {s['clean_laps_mean']:.1f} | "
            + (f"{wob:.1f}° / {wz:.0f}" if wob is not None and wz is not None else "-"))


for d in ("scan31b", "hs43b"):
    print(f"\n#### {d}\n")
    print("| 조건 | 벽 세게/120 s [95 %] | 무접촉 세션 | 멈춤(화면 < 0.5)/120 s | 스핀/120 s | 역주행 세션 | 최고 랩 중앙 s | 무접촉 바퀴/세션 | 흔들림: 조향 명령 / 요레이트 1–3 Hz RMS |")
    print("|---|---|---|---|---|---|---|---|---|")
    for key, lab in ROWS:
        r = fmt(key.format(d=d))
        if r:
            print(f"| {lab} | {r} |")
for nm in ("M_ftg_default", "M_ftg_legacy"):
    r = fmt(nm)
    if r:
        print(f"| {nm} | {r} |")
