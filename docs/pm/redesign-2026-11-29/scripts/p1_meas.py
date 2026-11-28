"""반복 충돌 대책 검증 (a)(c): 측정 실행(hs43b u900, 학습률 0, 학습 잡음 그대로)의 진행 기록에서
 - update당 "직전 만남에서 닿은(스침·세게) 상자를 다시 만난" 사건 수와 그런 상자에 다가가는 결정의 몫 -> 학습 차 1536대, 그 실행의
   평균 rollout 길이로 환산
 - 학습 중 재접촉 비(같은 상자 연속 두 만남: 직전 닿음 뒤 닿을 확률 / 직전 깨끗 뒤)
 - 다시 만남 장면이 다음 접근까지 간 몫, 끼임 장면에서 5 m 넘게 움직인 몫
첫 update는 버림(장면 저장이 차기 전). 인자: 라벨=progress.jsonl ..."""
import json
import sys

for it in sys.argv[1:]:
    lab, fn = it.split("=", 1)
    rows = [json.loads(l) for l in open(fn) if l.strip()][1:]
    if not rows:
        print(lab, "기록 없음"); continue
    bh = [r["box_hist"] for r in rows]
    dec = sum(b["decisions"] for b in bh)
    n_hit = sum(b["reenc_after_hit"] for b in bh)
    n_cl = sum(b["reenc_after_clean"] for b in bh)
    hh = sum(b["p_hit_after_hit"] * b["reenc_after_hit"] for b in bh if b["reenc_after_hit"] > 0)
    ch = sum(b["p_hit_after_clean"] * b["reenc_after_clean"] for b in bh if b["reenc_after_clean"] > 0)
    appr = sum(b["approach_share"] * b["decisions"] for b in bh) / dec
    T = sum(r["horizon"] for r in rows) / len(rows)
    per_upd_1536 = n_hit / dec * 1536 * T
    rr = (hh / n_hit) / (ch / n_cl) if (n_hit and n_cl and ch) else float("nan")
    re = {}
    for r in rows:
        for k, v in (r.get("reenc") or {}).items():
            re[k] = re.get(k, 0) + v
    car_h = dec * 0.1 / 3600
    print(f"{lab}: update {len(rows)}개, 결정 {dec:.0f} ({car_h:.1f} 차-시간), rollout 평균 {T:.0f}결정 | 닿은 상자 다시 만남 {n_hit:.0f}번 "
          f"(차-시간당 {n_hit / car_h:.1f}) -> 1536대 update당 {per_upd_1536:.0f}번 | 그런 상자에 다가가는 결정 {appr * 100:.2f} % | "
          f"깨끗한 뒤 다시 만남 {n_cl:.0f}번 | 학습 중 재접촉 비 {rr:.1f} (닿은 뒤 다시 닿음 {hh:.0f}/{n_hit:.0f}, 깨끗한 뒤 {ch:.0f}/{n_cl:.0f})"
          + (f" | 장면: 다시 만남 장면 끝 {re.get('ended_reenc', 0)}개 중 다음 접근 도달 {re.get('reached_next', 0)}, 끼임 장면 끝 "
             f"{re.get('ended_stuck', 0)}개 중 5 m 넘게 움직임 {re.get('moved_stuck', 0)}; 장면 저장: 한 바퀴 전 {re.get('taken_lap', 0)}, "
             f"첫 바퀴 대체 {re.get('taken_first_lap', 0)}, 끼임 {re.get('taken_stuck', 0)}" if re else ""))
