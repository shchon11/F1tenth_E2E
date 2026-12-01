"""어느 지도에서 학습한 checkpoint인지 (11-14, 사용자: "이런 실험들을 맵만 싹 바꿔서 할 수 있게"). 평가·시험·영상 도구가
plan_rl.WORLD(Korea 2025) 대신 checkpoint가 학습한 세계 json을 읽게 함. 옛 checkpoint(인자에 world 없음)는 WORLD 그대로.
시험 상자 bank: Korea 2025는 지금까지의 prop_banks_exam1 그대로(기록이 바뀌지 않게), 다른 지도는 prop_banks_exam1_<지도>."""
import os
import json

EXAM_BANKS = "/home/shchon11/f1sim_runs/prop_banks_exam1"


def world_path(ck) -> str:
    """The checkpoint's own world json. Never another map in its place (11-17: on the lab PC the path recorded here,
    /home/shchon11/F1tenth_E2E/f1sim/..., did not exist, and four Korea 2026 checkpoints were silently examined on
    Korea 2025): the recorded path, else the same file in this code's configs, else an error."""
    from f1sim.learn.plan_rl import WORLD
    w = (ck.get("args") or {}).get("world")
    if not w:
        return WORLD                                       # an old checkpoint, trained before worlds were recorded
    if os.path.exists(w):
        return w
    base = os.path.basename(w)
    if base.endswith("_ace.json") or base.endswith("_d1.json"):
        # (11-27) a run trained on the lab server ACE names a copy of the world whose bank paths point at ACE's NAS
        # (configs/<world>_ace.json); off ACE the same world with this machine's bank paths is <world>.json
        base = base[:-len("_ace.json" if base.endswith("_ace.json") else "_d1.json")] + ".json"
    here = os.path.join(os.path.dirname(WORLD), base)
    if os.path.exists(here) and (base == os.path.basename(w) or not os.path.exists(w)):
        return here
    raise FileNotFoundError(f"checkpoint world {w} not found (nor {here}); refusing to substitute another map")


def venues(world: str) -> list:
    """(2026-12-01) the world's base maps (its `tracks`; hose / warp / size variants of one are the same venue)"""
    return [t.strip() for t in str(json.load(open(world)).get("tracks", "") or "").split(",") if t.strip()]


def rules_world(world: str, candidates) -> str:
    """(2026-12-01) the world the rules exam (rules_ifac2026: Q1 / Q2 with 2 boxes / Q3) of a checkpoint trained in `world` runs
    on: that world itself when it is a single venue whose exam bank is on this machine -- the run's own venue (an IFAC 2026
    run: IFAC, as before; recipe p3_a's second venue: its own) -- else the first of `candidates` (the IFAC 2026 qualifier
    worlds) whose exam bank is here: a world of several venues (p1b / p2) is examined on IFAC as before (f042bd9d). '' = none"""
    if len(venues(world)) == 1 and os.path.isdir(exam_bank(world)):
        return world
    ok = [c for c in candidates if os.path.isfile(c) and os.path.isdir(exam_bank(c))]
    return ok[0] if ok else ""


def map_name(world: str) -> str:
    """'real:korea_2025_iccas' -> 'korea_2025_iccas' (the world's first track)"""
    t = str(json.load(open(world)).get("tracks", ""))
    return t.split(",")[0].split(":")[-1]


def exam_bank(world: str) -> str:
    """세계 json 의 "exam_bank" (11-15부터 new_map.sh / map_setup 이 씀), 없으면 예전 규칙(지도 이름)."""
    eb = json.load(open(world)).get("exam_bank")
    if eb:
        return os.path.expanduser(str(eb))
    m = map_name(world)
    return EXAM_BANKS if m == "korea_2025_iccas" else f"{EXAM_BANKS}_{m}"
