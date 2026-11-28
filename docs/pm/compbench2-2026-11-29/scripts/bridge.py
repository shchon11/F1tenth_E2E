"""Bridge to the 11-28 tables (IFAC 2026, k26scan):
  1. reproduction: the old 'real' records (dev suite, old physics, seed 20261112, made 11-28 on the 4070) against this run's
     'legacy' condition (the same physics and seed, today's code, ACE A6000), same sessions paired
  2. what the new physics changes: 'real' (new car) against 'legacy' (old car), seed 20261129, same layouts / session numbers
Usage: python bridge.py [DATA]"""
import os
import sys
import json

import numpy as np

sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
from f1sim.compbench.score import score_record, paired, boot  # noqa: E402

DATA = sys.argv[1] if len(sys.argv) > 1 else "/data/compbench2"
OLD = "/data/compbench/raw/dev-1.0.0/qual/real"
NEW = os.path.join(DATA, "raw", "realmaps-2.0.0", "qual")
DRV = ["oct", "scan31b_u475", "hs43b_u900", "rc42a_u950", "ftg_at_k26comp"]
KEYS = (("best", "최고 랩 s", "median"), ("streak_hard", "무충돌 연속 바퀴", "mean"), ("clean", "무충돌 세션", "mean"),
        ("dnf", "완주 실패", "mean"), ("wall_hard", "벽 세게/세션", "mean"), ("box_hard", "상자 세게/세션", "mean"),
        ("spins", "스핀/세션", "mean"))


def rows_of(R):
    return [dict(r, map_id=R["map_id"], seed=R["seed"]) for r in R["sessions"]]


def sc(path):
    sj = path[:-4] + ".score.json"
    if os.path.exists(sj) and "spins" in json.load(open(sj))["sessions"][0]:
        return json.load(open(sj))
    return score_record(path)


def table(title, pairs):
    out = [f"\n### {title}\n", "| 드라이버 | " + " | ".join(n for _, n, _ in KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    for d, A, B in pairs:
        cells = []
        for k, _, st in KEYS:
            a = np.array([r[k] for r in A], float); b = np.array([r[k] for r in B], float)
            p = paired(A, B, k, st)
            ma = np.nanmedian(a) if st == "median" else np.nanmean(a)
            mb = np.nanmedian(b) if st == "median" else np.nanmean(b)
            cells.append(f"{ma:.2f} → {mb:.2f} ({p['est']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]{'' if p['same'] else ' *'})")
        out.append(f"| {d} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    pairs = []
    for d in DRV:
        o = os.path.join(OLD, d, "k26scan_s20261112.npz")
        n = os.path.join(NEW, "legacy", d, "k26scan_s20261112.npz")
        if os.path.exists(o) and os.path.exists(n):
            Ro, Rn = score_record(o), sc(n)
            pairs.append((d, rows_of(Ro), rows_of(Rn)))
    print(table("재현: 11-28 기록(옛 물리, 4070) → 오늘 코드의 legacy 조건(같은 물리·시드, ACE), 같은 세션끼리 짝", pairs))
    pairs = []
    for d in DRV:
        a = os.path.join(NEW, "legacy", d, "k26scan_s20261129.npz")
        b = os.path.join(NEW, "real", d, "k26scan_s20261129.npz")
        if os.path.exists(a) and os.path.exists(b):
            pairs.append((d, rows_of(sc(a)), rows_of(sc(b))))
    print(table("새 물리의 효과: legacy(옛 차) → real(새 차), 시드 20261129, 같은 배치·세션 번호끼리 짝", pairs))
    print("\n(값: 앞 → 뒤 (짝지은 차이 [95 % 구간]); * = 구간이 0을 포함하지 않음)")


if __name__ == "__main__":
    main()
