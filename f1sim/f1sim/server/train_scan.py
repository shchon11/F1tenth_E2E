"""학습 실행 폴더 읽기(M5 훈련 화면). 표준 라이브러리만 쓴다: 이 PC에서는 모듈로, 원격(ACE)에서는 이 파일을 ssh 표준 입력으로
보내 `python3 - <명령> <인자>`로 돌린다(원격에 이 저장소 사본이 없어도 됨). 읽기만 한다.

한 실행 = `<runs>/<이름>/progress.jsonl`(update마다 한 줄), `plan_u<번호>.pt`(체크포인트), `<runs>/<이름>.log`(첫 줄 = 질문),
`<runs>/<이름>/scores.tsv`(대회 형식 채점), `<runs>/<이름>/args.json`(인자; updates = 계획한 update 수).

  python3 - list <runs>                 -> {"runs": [요약...], "gpus": [...], "now": t}
  python3 - run <runs> <이름>           -> {"run": 자세히}
"""
import glob
import json
import os
import re
import subprocess
import sys
import time

#: 진행 곡선에 싣는 값(progress.jsonl 키)
SERIES_KEYS = ("speed", "laps_per_min", "stopped", "contacts_wall_per_min", "contacts_prop_per_min", "contacts_car_per_min")
#: 최근 progress가 이보다 오래되면 멈춘 것으로 봄(초)
STALE_S = 15 * 60
CK_RE = re.compile(r"^plan_u(\d+)\.pt$")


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


def summary(root, name, now=None):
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
    return {"name": name, "root": root, "status": status, "update": upd, "updates": planned, "updated_at": mt,
            "question": _first_line(os.path.join(root, name + ".log")),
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
    for prog in glob.glob(os.path.join(root, "*", "progress.jsonl")):
        name = os.path.basename(os.path.dirname(prog))
        try:
            out.append(summary(root, name))
        except OSError:
            continue
    return order(out)


def detail(root, name):
    s = summary(root, name)
    d = os.path.join(root, name)
    ser = {k: [] for k in ("update",) + SERIES_KEYS}
    try:
        with open(os.path.join(d, "progress.jsonl"), encoding="utf-8", errors="replace") as f:
            for ln in f:
                try:
                    e = json.loads(ln)
                except ValueError:
                    continue
                ser["update"].append(int(e.get("update", 0) or 0))
                for k in SERIES_KEYS:
                    v = e.get(k)
                    ser[k].append(float(v) if isinstance(v, (int, float)) else None)
    except OSError:
        pass
    s["series"] = ser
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
        print(json.dumps({"runs": runs(argv[1]), "gpus": gpus(), "now": time.time()}, ensure_ascii=False))
    elif len(argv) >= 3 and argv[0] == "run":
        print(json.dumps({"run": detail(argv[1], argv[2]), "now": time.time()}, ensure_ascii=False))
    else:
        print(json.dumps({"error": "usage: list <runs> | run <runs> <name>"}))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
