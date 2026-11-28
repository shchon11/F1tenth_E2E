"""학습 진행 기록(progress.jsonl)을 한 update 한 줄의 표로: 감시 지표(다시 만남, 박은 뒤 일반 조심, 빈 구간 속도)와 기본 지표.
인자: progress.jsonl out.tsv"""
import json
import sys

COLS = [("update", lambda r: r["update"]), ("min", lambda r: round(r["min"], 1)),
        ("laps_per_min", lambda r: round(r["laps_per_min"], 3)), ("speed", lambda r: round(r["speed"], 3)),
        ("wall_per_min", lambda r: round(r["contacts_wall_per_min"], 3)), ("box_per_min", lambda r: round(r["contacts_prop_per_min"], 3)),
        ("reenc_after_hit", lambda r: (r.get("box_hist") or {}).get("reenc_after_hit")),
        ("rehit_train", lambda r: (r.get("box_hist") or {}).get("rehit_ratio")),
        ("approach_share", lambda r: (r.get("box_hist") or {}).get("approach_share")),
        ("v_empty", lambda r: (r.get("monitor") or {}).get("speed_empty")),
        ("lap_empty_s", lambda r: (r.get("monitor") or {}).get("empty_lap_s")),
        ("after_hit_elsewhere_dv", lambda r: (r.get("monitor") or {}).get("after_hit_elsewhere_dv")),
        ("lap_box_over_empty", lambda r: (r.get("monitor") or {}).get("lap_box_over_empty")),
        ("reenc_scene_reached", lambda r: (lambda e: f"{e.get('reached_next', 0)}/{e.get('ended_reenc', 0)}")(r.get("reenc") or {})),
        ("stuck_moved", lambda r: (lambda e: f"{e.get('moved_stuck', 0)}/{e.get('ended_stuck', 0)}")(r.get("reenc") or {})),
        ("obs_delay_ms", lambda r: (r.get("resp") or {}).get("obs_delay_ms_mean")),
        ("std_eff_steer_speed", lambda r: (lambda s: f"{s[0]}/{s[10]}" if s else None)(r.get("std_eff"))),
        ("kl", lambda r: round(r["kl"], 4)), ("vloss", lambda r: round(r["vloss"], 4)),
        ("t_roll", lambda r: round(r["t_roll"], 1)), ("t_upd", lambda r: round(r["t_upd"], 1))]


def fmt(x):
    if isinstance(x, float):
        return f"{x:.4g}"
    return "" if x is None else str(x)


rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
with open(sys.argv[2], "w") as f:
    f.write("\t".join(c for c, _ in COLS) + "\n")
    for r in rows:
        vals = []
        for _, fn in COLS:
            try:
                vals.append(fmt(fn(r)))
            except Exception:
                vals.append("")
        f.write("\t".join(vals) + "\n")
