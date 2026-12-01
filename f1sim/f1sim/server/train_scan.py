"""학습 실행 폴더 읽기(M5 훈련 화면). 표준 라이브러리만 쓴다: 이 PC에서는 모듈로, 원격(ACE)에서는 이 파일을 ssh 표준 입력으로
보내 `python3 - <명령> <인자>`로 돌린다(원격에 이 저장소 사본이 없어도 됨). 읽기만 한다.

한 실행 = `<runs>/<이름>/progress.jsonl`(update마다 한 줄), `plan_u<번호>.pt`(체크포인트), `<runs>/<이름>.log`(첫 줄 = 질문),
`<runs>/<이름>/scores.tsv`(대회 형식 채점), `<runs>/<이름>/args.json`(인자; updates = 계획한 update 수).

  python3 - list <runs>                 -> {"runs": [요약...], "gpus": [...], "now": t}
  python3 - run <runs> <이름>           -> {"run": 자세히}
  python3 - details <runs> <이름>...    -> {"runs": {이름: 자세히}} (훈련 허브가 바뀐 실행만 한 번에 읽음, `hub.py`)
  python3 - trend <runs> <이름>         -> {"trend": 추이 열만} (훈련 목록의 추이 그래프, TREND_KEYS)
"""
import glob
import json
import os
import re
import subprocess
import sys
import time

#: 진행 곡선에 싣는 값(progress.jsonl 키). LAP_KEYS는 progress의 "lap_reward" 묶음 안(랩 시간 보상 실행만, 11-30 recipe
#: reward.lap_value "laptime"): 상자에 닿지 않은 랩의 몫, 그 깨끗한 랩 시간의 중앙값 [s]. 없거나 NaN이면 None
LAP_KEYS = ("lap_clean_share", "lap_clean_time_med")
SERIES_KEYS = ("speed", "laps_per_min", "stopped", "contacts_wall_per_min", "contacts_prop_per_min", "contacts_car_per_min") + LAP_KEYS
#: (12-01) 훈련 목록의 추이 그래프가 쓰는 열(업데이트마다): 분당 바퀴, 평균 속도, 분당 접촉(벽 + 상자), 멈춤 몫, 깨끗한 랩
#: 몫·시간(랩 시간 보상 실행만)
TREND_KEYS = ("laps_per_min", "speed", "contacts_per_min", "stopped") + LAP_KEYS
#: 최근 progress가 이보다 오래되면 멈춘 것으로 봄(초)
STALE_S = 15 * 60
CK_RE = re.compile(r"^plan_u(\d+)\.pt$")
#: (4차 설계 §2) 이어 받은 체크포인트 경로 -> 부모 실행·지점, 실행 기록 둘째 줄의 GPU 번호
INIT_RE = re.compile(r"([^/]+)/plan_u(\d+)\.pt$")
GPU_RE = re.compile(r"\bgpus?:\s*([0-9]+)")
#: 목록·추이·비교가 쓰는 채점 열(채점 표 전체는 실행 자세히에)
SCORE_KEYS = ("update", "map", "condition", "clean_streak_laps", "no_hard_session_share", "rehit_ratio", "best_lap_s", "sessions")
#: (IFAC 2026 규칙 시험) 원격 규칙 채점기가 쓰는 표(`<실행>/rules.tsv`, 한 번 돌린 판은 `rq_<실행>/rules.tsv`; 기준선은 update 칸이
#: 이름인 줄): update sessions full_autonomy_pct q1_pass_pct q1_time_med_s q2_pass_pct q2_time_med_s
#: q2_box_contacts_per_session q3_best_lap_med_s q3_best_lap_min_s stages_3/2/1/0_pct unfinished. 값의 "93 [87-98]"은 앞 수만
RULES_TSV = "rules.tsv"
#: 재접촉 판정(1,024세션 = 씨앗 8 x 128세션 합산): `<실행>.rehit/<update>.json` = rehit_rate.py --json의 마지막 줄
#: {rate, lo, hi, pairs, rehits, sessions, clean_rate, ratio}
REHIT_DIR = ".rehit"
#: 120 s 채점의 덧붙임(가벼운 것 포함 상자 접촉, 5초 넘게 멈춘 세션): `<실행>/scores_extra.tsv`
#: update map box_contacts_per_session stall5_session_pct
EXTRA_TSV = "scores_extra.tsv"
#: (12-01) 대회 차 물리로 잰 규칙 시험(시험 도구 F1SIM_EXAM_CAR=<프로필>): 결과 폴더 이름 끝에 _<프로필>이 붙는다 --
#: rq_<실행>_<프로필>/rules.tsv, <실행>_<프로필>/rules.tsv, 또는 실행 폴더의 rules_<프로필>.tsv. 그 줄은 car = <프로필>,
#: 기본 차(프로필 없음)로 잰 줄은 car = ""
CAR_TAG = re.compile(r"^comp_car[0-9A-Za-z_]*$")
CAR_SPLIT = re.compile(r"^(.+?)_(comp_car[0-9A-Za-z_]*)$")
#: (12-01) 운영 스크립트(ace_rules_lead.sh)의 대회 차 규칙 시험 폴더 `rules_lead<예견 s>_<프로필>/`: 기록(<이름>.npz)마다 끝나면 한 줄짜리
#: rules.tsv(있으면, 자동 채점기와 같은 열), 셋이 다 끝나면 score.md(rules_score.py의 "규칙 그대로의 시험" 표). 이름 칸 첫 낱말
#: `<실행>_u<번호>`: 그 실행 폴더가 있으면 그 실행의 점수(car = <프로필>), 없으면 기준선(scan31b_u475 ...). 예견은 시험 기본만
LEAD_DIR = re.compile(r"^rules_lead([0-9.]+)_(comp_car[0-9A-Za-z_]*)$")
EXAM_LEAD = "0.141"
LABEL_RE = re.compile(r"^(.+)_u(\d+)$")


def _tail_line(path, max_bytes=65536):
    """파일 마지막 한 줄(큰 파일도 끝만 읽음)."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            n = f.tell()
            f.seek(max(0, n - max_bytes))
            lines = f.read().decode("utf-8", "replace").strip().splitlines()
        return lines[-1] if lines else ""
    except OSError:
        return ""


def _tail_lines(path, n, max_bytes=262144):
    """파일 마지막 n줄(끝만 읽음)."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            lines = f.read().decode("utf-8", "replace").strip().splitlines()
        return lines[-n:]
    except OSError:
        return []


def _mean(rows, key, n):
    vals = [float(r[key]) for r in rows[-n:] if isinstance(r.get(key), (int, float))]
    return sum(vals) / len(vals) if vals else None


def recent(prog):
    """(4차 설계 §2) 최근 update로 낸 값: 분당 바퀴·속도 = 최근 5 update 평균, update당 시간 = 최근 20 update의
    (굴리기 + 갱신) 평균."""
    rows = []
    for ln in _tail_lines(prog, 20):
        try:
            rows.append(json.loads(ln))
        except ValueError:
            continue
    per = [float(r["t_roll"]) + float(r["t_upd"]) for r in rows
           if isinstance(r.get("t_roll"), (int, float)) and isinstance(r.get("t_upd"), (int, float))]
    return {"laps_per_min_5": _mean(rows, "laps_per_min", 5), "speed_5": _mean(rows, "speed", 5),
            "sec_per_update": (sum(per) / len(per)) if per else None}


def _first_line(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.readline().strip()
    except OSError:
        return ""


def _pid_alive(root, name):
    try:
        pid = int(open(os.path.join(root, name + ".pid")).read().split()[0])
    except (OSError, ValueError, IndexError):
        return None
    return os.path.exists(f"/proc/{pid}")


def _args(d):
    try:
        a = json.load(open(os.path.join(d, "args.json")))
        return a.get("args", a) if isinstance(a, dict) else {}
    except (OSError, ValueError):
        return {}


def _world_tracks(world):
    try:
        w = json.load(open(world))
        t = w.get("tracks", "")
        return [x for x in (t if isinstance(t, list) else str(t).split(",")) if x]
    except (OSError, ValueError, TypeError):
        return []


def checkpoints(d):
    out = []
    for p in glob.glob(os.path.join(d, "plan_u*.pt")):
        m = CK_RE.match(os.path.basename(p))
        if m:
            st = os.stat(p)
            out.append({"update": int(m.group(1)), "path": p, "bytes": st.st_size, "mtime": st.st_mtime})
    return sorted(out, key=lambda c: c["update"])


def scores(d):
    p = os.path.join(d, "scores.tsv")
    try:
        rows = [ln.rstrip("\n").split("\t") for ln in open(p, encoding="utf-8") if ln.strip()]
    except OSError:
        return {"columns": [], "rows": []}
    if not rows:
        return {"columns": [], "rows": []}
    head = rows[0]
    out = []
    for r in rows[1:]:
        e = {}
        for k, v in zip(head, r):
            try:
                e[k] = float(v) if k not in ("condition", "map") else v
            except ValueError:
                e[k] = v
        out.append(e)
    return {"columns": head, "rows": out}


def _lead_float(v):
    """'93 [87-98]' -> 93.0, '7.72' -> 7.72, 빈 값·'-'·글 -> None"""
    try:
        return float(str(v).strip().split()[0])
    except (ValueError, IndexError):
        return None


def _tsv(path):
    try:
        rows = [ln.rstrip("\n").split("\t") for ln in open(path, encoding="utf-8") if ln.strip()]
    except OSError:
        return []
    if not rows:
        return []
    head = rows[0]
    return [dict(zip(head, r)) for r in rows[1:]]


#: (12-01) 시험 기록 로그 머리의 조건 줄(exam_record가 찍음): 대회 차 프로필, 고친 저속 조향의 속도. 표 폴더 이름에 차 표시가 없는
#: 대회 차 판(예 ACE rq_comp_lowk)과 저속 조향 판을 이것으로 가린다(폴더 이름은 그대로)
LOG_CAR = re.compile(r"^\[car\] (comp_car[0-9A-Za-z_]*):", re.M)
LOG_LOWV = re.compile(r"^MAP 저속 조향: \|v\| <= ([0-9.]+) m/s", re.M)
#: (12-01) 계획 추종기로 잰 판(exam_record 제어기 track의 머리 줄)
LOG_TRACK = re.compile(r"^\[follower\] 계획 추종", re.M)
LOG_HEAD = 8192


def _log_cond(path):
    """시험 기록 로그 머리에서 (대회 차 프로필 또는 "", 고친 저속 조향 속도 글 또는 "", 계획 추종기로 잰 판인가). 로그가 없으면
    None"""
    try:
        with open(path, "rb") as f:
            t = f.read(LOG_HEAD).decode("utf-8", "replace")
    except OSError:
        return None
    m, lv = LOG_CAR.search(t), LOG_LOWV.search(t)
    return (m.group(1) if m else "", lv.group(1) if lv else "", bool(LOG_TRACK.search(t)))


def car_tag(name_tag, log_path):
    """그 줄의 차 표시: 폴더·파일 이름의 표시(name_tag)를 그 판의 기록 로그로 채움 -- 이름에 표시가 없는 대회 차 판은 로그의
    프로필로, 고친 저속 조향으로 잰 판은 끝에 _lowv<속도의 숫자>(0.5 m/s -> comp_car_map08x23_lowv05), 계획 추종기로 잰 판은 끝에
    _track(12-01 시험 기본 -> comp_car_map08x23_track). 로그가 없으면 이름의 표시 그대로. 기본 차(프로필 없음)는 ""(기본 차 줄)"""
    c = _log_cond(log_path) if log_path else None
    if c is None:
        return name_tag
    prof, lowv, track = c
    tag = name_tag or prof
    if tag and track and "_track" not in tag:
        tag += "_track"
    elif tag and lowv and "_lowv" not in tag:
        tag += "_lowv" + re.sub(r"[^0-9]", "", lowv)
    return tag


def _rec_dir(tsv_path):
    """그 표를 쓴 채점기의 기록 폴더(판마다 <이름>.log): <폴더>/rules.tsv -> <폴더>.rules (ace_rules_scorer.sh),
    <실행>/rules_<차>.tsv -> <실행>.rules_<차> (remote/rules_scorer.sh), rules_lead 폴더의 표 -> 그 폴더"""
    d, b = os.path.split(tsv_path)
    if LEAD_DIR.match(os.path.basename(d)):
        return d
    if b == RULES_TSV:
        return d + ".rules"
    return d + "." + b[:-len(".tsv")]


def _label(r):
    return str(r.get("update", "") or "").split()[0] if str(r.get("update", "") or "").split() else ""


def _rules_files(root, name):
    """[(car, rules.tsv 경로)] 차례: 한 번 돌린 판(rq_) -> 실행 폴더(같은 차·update는 뒤의 것), 차마다"""
    out = [("", os.path.join(root, "rq_" + name, RULES_TSV)), ("", os.path.join(root, name, RULES_TSV))]
    for pre in ("rq_" + name, name):
        for d in sorted(glob.glob(os.path.join(root, glob.escape(pre) + "_*"))):
            tag = os.path.basename(d)[len(pre) + 1:]
            if CAR_TAG.match(tag):
                out.append((tag, os.path.join(d, RULES_TSV)))
    for p in sorted(glob.glob(os.path.join(root, glob.escape(name), "rules_*.tsv"))):
        tag = os.path.basename(p)[len("rules_"):-len(".tsv")]
        if CAR_TAG.match(tag):
            out.append((tag, p))
    return out


def _md_rules(path):
    """score.md의 '규칙 그대로의 시험' 표(머리 '| 정책 | ... 완전 자율 ...') -> rules.tsv 열 이름의 줄들(update = 이름 칸 첫 낱말)"""
    rows, head = [], None
    try:
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        return rows
    for ln in lines:
        t = ln.strip()
        if not t.startswith("|"):
            head = None if t else head
            continue
        cells = [c.strip() for c in t.strip("|").split("|")]
        if cells and cells[0] == "정책":
            head = cells if any("완전 자율" in c for c in cells) else None
            continue
        if head is None or not set(t) - set("|-: "):
            continue
        d = dict(zip(head, cells))

        def col(key):
            return next((v for k, v in d.items() if k.startswith(key)), "")
        label = (d.get("정책") or "").split()
        if not label:
            continue
        rows.append({"update": label[0], "sessions": col("세션"), "full_autonomy_pct": col("완전 자율"),
                     "q2_pass_pct": col("Q2 통과"), "q2_box_contacts_per_session": col("Q2 상자 접촉"),
                     "q3_best_lap_med_s": col("Q3 최고 랩 중앙"), "q3_best_lap_min_s": col("가장 좋은 값")})
    return rows


def lead_rows(root):
    """대회 차 규칙 시험 폴더들(rules_lead<시험 기본 예견>_<프로필>)의 줄: [(car, 줄)]. 같은 이름은 rules.tsv가 score.md를 이김"""
    out = []
    for d in sorted(glob.glob(os.path.join(root, "rules_lead*"))):
        m = LEAD_DIR.match(os.path.basename(d))
        if not m or m.group(1) != EXAM_LEAD or not os.path.isdir(d):
            continue
        got = {}
        for r in _md_rules(os.path.join(d, "score.md")) + _tsv(os.path.join(d, RULES_TSV)):
            if r.get("update"):
                got[str(r["update"]).split()[0]] = r
        out += [(car_tag(m.group(2), os.path.join(d, k + ".log")), r) for k, r in got.items()]
    return out


def rq_label_rows(root):
    """(12-01) 한 번 돌린 판(rq_*/rules.tsv)의 이름 줄(update 칸 = <실행>_u<번호>) 가운데 그 실행 폴더가 이 실행 폴더에 있는 것:
    [(car, 줄)] -- rules_lead 폴더와 같은 규칙으로 그 실행의 점수에 붙고 기준선에서는 빠진다(예 ACE rq_comp_lowk의 p1n1_u300).
    차 표시 = 폴더 이름의 표시, 없거나 모자라면 그 판의 기록 로그(car_tag)"""
    out = []
    for p in sorted(glob.glob(os.path.join(root, "rq_*", RULES_TSV))):
        m0 = CAR_SPLIT.match(os.path.basename(os.path.dirname(p))[3:])
        rec = _rec_dir(p)
        for r in _tsv(p):
            m = LABEL_RE.match(_label(r))
            if m and os.path.isfile(os.path.join(root, m.group(1), "progress.jsonl")):
                out.append((car_tag(m0.group(2) if m0 else "", os.path.join(rec, _label(r) + ".log")), r))
    return out


def _rules_sources(root, name, leads=None, rqs=None):
    """[(car, rules.tsv 줄)] 차례: 한 번 돌린 판(rq_) -> 실행 폴더 -> 대회 차 판(이름 끝 _<프로필>) -> 대회 차 시험 폴더(rules_lead)
    -> 다른 rq_ 폴더의 그 실행 이름 줄(rq_label_rows). 차 표시는 이름의 표시를 기록 로그로 채움(car_tag)"""
    for car, p in _rules_files(root, name):
        rec = _rec_dir(p)
        for r in _tsv(p):
            yield car_tag(car, os.path.join(rec, _label(r) + ".log") if _label(r) else ""), r
    for car, r in (lead_rows(root) if leads is None else leads):
        m = LABEL_RE.match(_label(r))
        if m and m.group(1) == name:
            yield car, dict(r, update=m.group(2))
    for car, r in (rq_label_rows(root) if rqs is None else rqs):
        m = LABEL_RE.match(_label(r))
        if m and m.group(1) == name:
            yield car, dict(r, update=m.group(2))


def rules_rows(root, name, leads=None, rqs=None):
    """규칙 시험 표(그 실행 폴더 + 한 번 돌린 rq_<실행>, 대회 차 판은 이름 끝 _<프로필>과 rules_lead 폴더, 다른 rq_ 폴더의 그 실행
    이름 줄): [{update(수 또는 이름), car, sessions, autonomy_pct, q2_pass_pct, q2_box_contacts, q3_best_lap_med_s,
    q3_best_lap_min_s}]. car = 차 표시(기본 차 "", 고친 저속 조향 MAP 판은 끝 _lowv.., 계획 추종 판은 끝 _track). 같은 차·update는
    뒤의 것. 실패 줄은 뺌"""
    out = {}
    for car, r in _rules_sources(root, name, leads, rqs):
        u = r.get("update", "")
        if str(r.get("sessions", "")).startswith("FAILED"):
            continue
        uu = _lead_float(u)
        out[(car, u)] = {"update": uu if uu is not None else u, "car": car, "sessions": _lead_float(r.get("sessions")),
                         "autonomy_pct": _lead_float(r.get("full_autonomy_pct")),
                         "q2_pass_pct": _lead_float(r.get("q2_pass_pct")),
                         "q2_box_contacts": _lead_float(r.get("q2_box_contacts_per_session")),
                         "q3_best_lap_med_s": _lead_float(r.get("q3_best_lap_med_s")),
                         "q3_best_lap_min_s": _lead_float(r.get("q3_best_lap_min_s"))}
    return list(out.values())


def rules_baselines(root):
    """기준선 줄(update 칸이 이름: scan31b_u475 ...): rq_*/rules.tsv(rq_<이름>_<대회 차 프로필> 포함)의 이름 줄 + 대회 차 시험 폴더의
    줄 가운데 실행 폴더가 없는 이름(있는 이름은 그 실행의 점수: rules_rows). 차 표시는 기록 로그로 채움(car_tag)"""
    out, seen = [], set()
    for p in sorted(glob.glob(os.path.join(root, "rq_*", RULES_TSV))):
        base = os.path.basename(os.path.dirname(p))[3:]
        m = CAR_SPLIT.match(base)
        name = m.group(1) if m else base
        if name in seen:
            continue
        seen.add(name)
        for r in rules_rows(root, name, leads=[], rqs=[]):
            if isinstance(r["update"], str):
                ml = LABEL_RE.match(r["update"])
                if ml and os.path.isfile(os.path.join(root, ml.group(1), "progress.jsonl")):
                    continue                              # 실행의 점수(rq_label_rows)
                out.append(r)
    for car, r in lead_rows(root):
        label = str(r.get("update", "")).split()[0]
        m = LABEL_RE.match(label)
        if m and os.path.isfile(os.path.join(root, m.group(1), "progress.jsonl")):
            continue                                  # 실행의 점수(rules_rows가 읽음)
        out.append({"update": label, "car": car, "sessions": _lead_float(r.get("sessions")),
                    "autonomy_pct": _lead_float(r.get("full_autonomy_pct")), "q2_pass_pct": _lead_float(r.get("q2_pass_pct")),
                    "q2_box_contacts": _lead_float(r.get("q2_box_contacts_per_session")),
                    "q3_best_lap_med_s": _lead_float(r.get("q3_best_lap_med_s")),
                    "q3_best_lap_min_s": _lead_float(r.get("q3_best_lap_min_s"))})
    return out


def rehits(root, name):
    """{update: rehit_rate.py --json 줄} -- 1,024세션 합산 판(<실행>.rehit/<update>.json). 대회 차 물리로 잰 판
    (<실행>.rehit_<프로필>/<update>.json)은 열쇠 "<프로필>:<update>" """
    out = {}
    dirs = [("", os.path.join(root, name + REHIT_DIR))]
    for d in sorted(glob.glob(os.path.join(root, glob.escape(name + REHIT_DIR) + "_*"))):
        tag = os.path.basename(d)[len(name + REHIT_DIR) + 1:]
        if CAR_TAG.match(tag):
            dirs.append((tag, d))
    for car, d0 in dirs:
        for p in glob.glob(os.path.join(d0, "*.json")):
            u = os.path.splitext(os.path.basename(p))[0]
            if not u.isdigit():
                continue
            try:
                d = json.load(open(p))
            except (OSError, ValueError):
                continue
            if isinstance(d, dict):
                out[(car + ":" if car else "") + u] = {k: d.get(k) for k in ("rate", "lo", "hi", "pairs", "rehits", "sessions")}
    return out


def extra_rows(root, name):
    """120 s 채점의 덧붙임 표: [{update, map, box_contacts, stall5_pct}]"""
    out = []
    for r in _tsv(os.path.join(root, name, EXTRA_TSV)):
        out.append({"update": _lead_float(r.get("update")), "map": r.get("map", ""),
                    "box_contacts": _lead_float(r.get("box_contacts_per_session")),
                    "stall5_pct": _lead_float(r.get("stall5_session_pct"))})
    return out


def lpm_trend(prog, n_avg=5, max_pts=60):
    """분당 바퀴의 추이(목록의 작은 그림): n_avg 업데이트 평균을 많아야 max_pts 점으로 [[update, 값], ...]"""
    ups, vals = [], []
    try:
        with open(prog, encoding="utf-8", errors="replace") as f:
            for ln in f:
                try:
                    e = json.loads(ln)
                except ValueError:
                    continue
                v = e.get("laps_per_min")
                if isinstance(v, (int, float)):
                    ups.append(int(e.get("update", 0) or 0))
                    vals.append(float(v))
    except OSError:
        return []
    out = []
    step = max(1, -(-len(ups) // max_pts))
    for i in range(0, len(ups), step):
        w = vals[max(0, i - n_avg + 1):i + 1]
        out.append([ups[i], round(sum(w) / len(w), 3)])
    if ups and (not out or out[-1][0] != ups[-1]):
        w = vals[-n_avg:]
        out.append([ups[-1], round(sum(w) / len(w), 3)])
    return out


def summary(root, name, now=None, leads=None, rqs=None):
    now = time.time() if now is None else now
    d = os.path.join(root, name)
    prog = os.path.join(d, "progress.jsonl")
    last = {}
    ln = _tail_line(prog)
    if ln:
        try:
            last = json.loads(ln)
        except ValueError:
            last = {}
    a = _args(d)
    planned = int(a.get("updates") or 0)
    upd = int(last.get("update", 0) or 0)
    mt = os.path.getmtime(prog) if os.path.isfile(prog) else 0.0
    alive = _pid_alive(root, name)
    if planned and upd >= planned - 1:
        status = "finished"
    elif alive or (alive is None and now - mt < STALE_S):
        status = "running"
    else:
        status = "stopped"
    cks = checkpoints(d)
    sc = scores(d)
    contacts = sum(float(last.get(k) or 0.0) for k in ("contacts_wall_per_min", "contacts_prop_per_min", "contacts_car_per_min"))
    rc = recent(prog)
    init = str(a.get("init") or "")
    pm = INIT_RE.search(init)
    gpu = None
    try:
        with open(os.path.join(root, name + ".log"), encoding="utf-8", errors="replace") as f:
            for _ in range(5):
                gm = GPU_RE.search(f.readline())
                if gm:
                    gpu = int(gm.group(1))
                    break
    except OSError:
        pass
    eta = None
    if status == "running" and planned and rc["sec_per_update"]:
        eta = max(0, planned - upd) * rc["sec_per_update"]
    return {"name": name, "root": root, "status": status, "update": upd, "updates": planned, "updated_at": mt,
            "question": _first_line(os.path.join(root, name + ".log")),
            "laps_per_min_5": rc["laps_per_min_5"], "speed_5": rc["speed_5"], "sec_per_update": rc["sec_per_update"],
            "eta_s": eta, "gpu": gpu, "parent": {"name": pm.group(1), "update": int(pm.group(2))} if pm else None,
            "score_rows": [{k: r[k] for k in SCORE_KEYS if k in r} for r in sc["rows"]],
            "rules_rows": rules_rows(root, name, leads, rqs), "rehit": rehits(root, name), "extra_rows": extra_rows(root, name),
            "lpm_trend": lpm_trend(prog),
            "recipe": a.get("recipe", ""), "world": a.get("world", ""), "tracks": _world_tracks(a.get("world", "")),
            "init": a.get("init", ""), "envs": a.get("envs"), "save_every": a.get("save_every"),
            "minutes": last.get("min"),
            "speed": last.get("speed"), "stopped": last.get("stopped"), "laps_per_min": last.get("laps_per_min"),
            "contacts_per_min": contacts,
            "checkpoints": [c["update"] for c in cks], "last_score": sc["rows"][-1] if sc["rows"] else None}


def order(rs):
    """목록 차례(M7-B): 도는 실행 먼저, 그 안과 나머지는 최근에 고친 것부터(progress 수정 시각)."""
    return sorted(rs, key=lambda r: (r.get("status") != "running", -float(r.get("updated_at") or 0.0)))


def runs(root):
    """실행 폴더의 실행 요약. 없는 폴더는 빈 목록, 읽는 사이 지워진 실행 하나는 빼고 나머지를 냄."""
    out = []
    if not root or not os.path.isdir(root):
        return out
    leads, rqs = lead_rows(root), rq_label_rows(root)
    for prog in glob.glob(os.path.join(root, "*", "progress.jsonl")):
        name = os.path.basename(os.path.dirname(prog))
        try:
            out.append(summary(root, name, leads=leads, rqs=rqs))
        except OSError:
            continue
    return order(out)


def _finite(v):
    """수(유한)면 float, 아니면(없음·글·NaN·무한) None"""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def series(prog):
    """progress.jsonl -> {update: [...], SERIES_KEYS: [...]} (업데이트마다 한 칸, 없는 값은 None)"""
    ser = {k: [] for k in ("update",) + SERIES_KEYS}
    try:
        with open(prog, encoding="utf-8", errors="replace") as f:
            for ln in f:
                try:
                    e = json.loads(ln)
                except ValueError:
                    continue
                if not isinstance(e, dict):
                    continue
                lr = e.get("lap_reward") if isinstance(e.get("lap_reward"), dict) else {}
                ser["update"].append(int(e.get("update", 0) or 0))
                for k in SERIES_KEYS:
                    ser[k].append(_finite(lr.get(k) if k in LAP_KEYS else e.get(k)))
    except OSError:
        pass
    return ser


def _r4(v):
    return None if v is None else float(f"{v:.4g}")


def trend_of(ser):
    """진행 곡선(series) -> 추이 그래프 열만(TREND_KEYS, 유효 숫자 넷). 분당 접촉 = 벽 + 상자(차끼리 접촉은 뺌; 둘 중 하나라도
    없으면 None). 깨끗한 랩 열은 값이 하나라도 있을 때만(랩 시간 보상 실행) -- 없으면 열이 없다"""
    ser = ser or {}
    ups = [int(u) for u in ser.get("update") or []]
    n = len(ups)

    def col(k):
        c = list(ser.get(k) or [])
        return (c + [None] * n)[:n]
    wall, prop = col("contacts_wall_per_min"), col("contacts_prop_per_min")
    out = {"update": ups, "laps_per_min": [_r4(v) for v in col("laps_per_min")], "speed": [_r4(v) for v in col("speed")],
           "contacts_per_min": [_r4(a + b) if a is not None and b is not None else None for a, b in zip(wall, prop)],
           "stopped": [_r4(v) for v in col("stopped")]}
    for k in LAP_KEYS:
        c = col(k)
        if any(v is not None for v in c):
            out[k] = [_r4(v) for v in c]
    return out


def trend(root, name):
    """그 실행의 추이 열만(이 PC 실행 폴더): progress.jsonl을 바로 읽음"""
    return trend_of(series(os.path.join(root, name, "progress.jsonl")))


def detail(root, name):
    s = summary(root, name)
    d = os.path.join(root, name)
    s["series"] = series(os.path.join(d, "progress.jsonl"))
    s["scores"] = scores(d)
    s["checkpoint_files"] = checkpoints(d)
    return s


def gpus():
    """[{index, name, used_mb, total_mb}] (nvidia-smi 번호 = PCI 순서). 없으면 []."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=8).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    res = []
    for ln in out.strip().splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) == 4:
            try:
                res.append({"index": int(p[0]), "name": p[1], "used_mb": int(float(p[2])), "total_mb": int(float(p[3]))})
            except ValueError:
                pass
    return res


def main(argv):
    if len(argv) >= 2 and argv[0] == "list":
        print(json.dumps({"runs": runs(argv[1]), "gpus": gpus(), "rules_baselines": rules_baselines(argv[1]), "now": time.time()},
                         ensure_ascii=False))
    elif len(argv) >= 3 and argv[0] == "run":
        print(json.dumps({"run": detail(argv[1], argv[2]), "now": time.time()}, ensure_ascii=False))
    elif len(argv) >= 3 and argv[0] == "trend":
        print(json.dumps({"trend": trend(argv[1], argv[2]), "now": time.time()}, ensure_ascii=False))
    elif len(argv) >= 2 and argv[0] == "details":
        out = {}
        for name in argv[2:]:
            if os.path.isfile(os.path.join(argv[1], name, "progress.jsonl")):
                try:
                    out[name] = detail(argv[1], name)
                except OSError:
                    continue
        print(json.dumps({"runs": out, "now": time.time()}, ensure_ascii=False))
    else:
        print(json.dumps({"error": "usage: list <runs> | run <runs> <name> | details <runs> <name>... | trend <runs> <name>"}))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
