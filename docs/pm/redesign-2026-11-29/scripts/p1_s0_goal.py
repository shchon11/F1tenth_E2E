"""실행 계획서 준비 S0-3: 대회 지도 13개의 보상 거리장(벽 기준 최단 거리, `plan_reward.GoalField`)이 한 바퀴를 제대로 재는가.
지도마다 따로 만들어(메모리) 한 바퀴 길이를 트랙 중심선 길이와 비교, NaN 몫, 거리 비례 바퀴 보상의 배율(L / 41.817818).
통과: 비 0.8~1.25, 출발 자세에서 유한. 인자: 출력.json"""
import json
import sys

import torch

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..", "..", "..", "f1sim"))
from f1sim import maps as MP  # noqa: E402
from f1sim.track import TrackTensors  # noqa: E402
from f1sim.learn.plan_reward import GoalField  # noqa: E402

REF = 41.817818
MAPS = {"IFAC 2026 (모의 A)": "real:korea26_scan+duct+smooth", "ICRA 2026 Classic (모의 B)": "real:icra2026_classic+smooth",
        "ICCAS 2025 (처음 보는)": "real:korea_2025_iccas+duct+smooth",
        "ICRA 2022": "real:icra2022+duct+smooth", "IV 2026": "real:iv2026+smooth", "ICRA 2025": "real:icra2025+smooth",
        "PNU 2025": "real:pnu2025+smooth", "ICCAS 2024": "real:iccas2024+smooth", "IV 2024": "real:iv2024+smooth",
        "CDC 2024": "real:cdc2024+smooth", "ICRA 2023 긴": "real:icra2023_long+smooth", "ICRA 2023 짧은": "real:icra2023_short+smooth",
        "German Open 2022": "real:german_open2022+smooth"}
out = {}
for lab, name in MAPS.items():
    try:
        tr = MP.load(name)
        tt = TrackTensors([tr], "cpu")
        g = GoalField(tt, "cpu")
        L = float(g.lap[0])
        cl = float(tt.length[0]) if getattr(tt, "length", None) is not None else float("nan")
        xy0, _ = tt.pose_at_s(torch.zeros(1), torch.zeros(1, dtype=torch.long))
        d0 = float(g.remaining(xy0, torch.zeros(1, dtype=torch.long))[0])
        ok = (0.8 <= L / cl <= 1.25) and d0 == d0
        out[lab] = dict(track=name, lap_m=L, centerline_m=cl, ratio=L / cl, start_finite=d0 == d0, lap_reward=L / REF, ok=bool(ok))
    except Exception as e:                                  # noqa: BLE001
        out[lab] = dict(track=name, error=f"{type(e).__name__}: {e}"[:300], ok=False)
    print(lab, json.dumps(out[lab], ensure_ascii=False), flush=True)
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
