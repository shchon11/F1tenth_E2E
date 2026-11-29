#!/usr/bin/env python3
"""훈련 화면의 접근 경로를 사용자 설정으로 옮긴다(설치 때 한 번, 다시 돌려도 같음).

  python3 migrate_training.py <예전 설치본의 library/training.yaml> <~/.config/tenth/training.yaml>

예전 library/training.yaml에는 이 PC의 실행 폴더(local), 원격의 ssh 경유·실행 폴더·환경·띄우기 스크립트(remote), 원격 세계 파일
(worlds)이 들어 있었다. 지금 저장소의 library/training.yaml은 그것들을 비우고 사용자 설정이 준다. 설치본을 바꾸기 전에 예전 값을
사용자 설정으로 옮겨 두면 이 PC와 연구실 PC가 그대로 돈다.
  - remote: 이름이 같은 항목은 사용자 설정의 키가 이긴다(연구실 PC의 hops: ["ACE"] 그대로). 사용자 설정에 없는 원격은 덧붙임.
  - local, worlds: 사용자 설정에 없을 때만 예전 값.
  - 예전 파일에 옮길 값이 없거나(이미 옮김) 결과가 같으면 쓰지 않는다. 쓰기 전에 사용자 설정을 <파일>.bak-<시각>으로 남긴다.
표준 라이브러리 + PyYAML(서버 venv)만 쓴다.
"""
import os
import sys
import time

import yaml

KEYS = ("local", "remote", "worlds")


def _read(p):
    try:
        with open(os.path.expanduser(p), encoding="utf-8") as f:
            d = yaml.safe_load(f) or {}
    except OSError:
        return {}
    return d if isinstance(d, dict) else {}


def _has_access(old):
    """옮길 값이 있나: 비지 않은 local·remote, 또는 절대 경로가 든 worlds"""
    if any(isinstance(x, dict) and str(x.get("path") or "").strip() for x in old.get("local") or []):
        return True
    if any(isinstance(r, dict) and str(r.get("runs") or "").strip() for r in old.get("remote") or []):
        return True
    for w in old.get("worlds") or []:
        for k in ("local", "remote"):
            if isinstance(w, dict) and os.path.isabs(str(w.get(k) or "")):
                return True
    return False


def merge(old, user):
    out = dict(user)
    if not _has_access(old):
        return out
    rem_u = [dict(r) for r in (user.get("remote") or []) if isinstance(r, dict)]
    names = [r.get("name") for r in rem_u]
    rem = []
    for r in old.get("remote") or []:
        if not isinstance(r, dict) or not r.get("name"):
            continue
        m = dict(r)
        if r["name"] in names:
            u = rem_u[names.index(r["name"])]
            if u.get("drop"):
                continue
            m.update(u)
        rem.append(m)
    rem += [u for u in rem_u if u.get("name") not in [r.get("name") for r in rem]]
    if rem:
        out["remote"] = rem
    for k in ("local", "worlds"):
        if k not in user and old.get(k):
            out[k] = old[k]
    out.setdefault("schema", "tenth.training.pc/1")
    return out


def main(argv):
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    old, user_p = _read(argv[0]), os.path.expanduser(argv[1])
    user = _read(user_p)
    new = merge(old, user)
    if new == user:
        print(f"훈련 설정: 옮길 것 없음({user_p})")
        return 0
    os.makedirs(os.path.dirname(user_p), exist_ok=True)
    if os.path.isfile(user_p):
        bak = f"{user_p}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
        os.replace(user_p, bak)
        print(f"훈련 설정: 예전 사용자 설정을 남김 {bak}")
    head = ("# 훈련 화면의 접근 경로(사용자 설정). packaging/tenth/migrate_training.py가 예전 설치본의 library/training.yaml에서 옮김.\n"
            "# 형식: library/training.example.yaml. library/training.yaml 위에 덮어쓴다.\n")
    tmp = user_p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(head + yaml.safe_dump(new, allow_unicode=True, sort_keys=False, width=120))
    os.replace(tmp, user_p)
    print(f"훈련 설정: 옮김 -> {user_p} (원격 {', '.join(r.get('name', '') for r in new.get('remote') or [])})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
