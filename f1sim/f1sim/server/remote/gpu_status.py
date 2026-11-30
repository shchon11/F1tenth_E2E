"""GPU 상태 한 번(새 훈련의 '실행 위치' 줄, 12-01): 그 PC에서 돈다(원격은 표준 입력으로 보냄, 이 PC는 그대로 import).
python - <우리 폴더> <실행 폴더> -> JSON 한 줄:
  {"gpus": [{index, name, used_mib, total_mib, users: [이름]}], "mem": [{name, recipe, envs, max_mib, live}]}
users: 그 GPU를 쓰는 프로세스마다 -- 우리 학습(작업 폴더·명령이 우리 폴더 안)이면 실행 이름(--name), 아니면 그 프로세스의 사용자 이름
(공유 계정이면 프로그램 이름), 보이지 않는 프로세스(다른 컨테이너)는 "?".
mem: 실행 폴더의 <이름>.gpu_mem.json(launch_run.sh의 기록기가 남긴 최대값) + 지금 도는 우리 학습의 사용량(live).
읽기만 한다."""
import glob
import json
import os
import pwd
import subprocess
import sys


def _q(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=8).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _arg(argv, key):
    return argv[argv.index(key) + 1] if key in argv and argv.index(key) + 1 < len(argv) else ""


def status(ours: str, runs: str) -> dict:
    gpus, by_uuid = [], {}
    for ln in _q(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total",
                  "--format=csv,noheader,nounits"]).strip().splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) != 5:
            continue
        try:
            g = {"index": int(p[0]), "name": p[2], "used_mib": int(float(p[3])), "total_mib": int(float(p[4])), "users": []}
        except ValueError:
            continue
        gpus.append(g)
        by_uuid[p[1]] = g
    me = pwd.getpwuid(os.getuid()).pw_name
    mem = []
    for ln in _q(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader,nounits"]).strip().splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) != 3 or p[1] not in by_uuid:
            continue
        pid = p[0]
        who = "?"
        try:
            uid = os.stat(f"/proc/{pid}").st_uid                 # 다른 사용자의 프로세스도 주인은 보임(작업 폴더는 못 읽을 수 있음)
            try:
                user = pwd.getpwuid(uid).pw_name
            except KeyError:
                user = str(uid)
            try:
                argv = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
                argv = [a.decode("utf-8", "replace") for a in argv if a]
            except OSError:
                argv = []
            try:
                cwd = os.readlink(f"/proc/{pid}/cwd")
            except OSError:
                cwd = ""
            mine = bool(ours) and ((cwd and cwd.startswith(ours)) or any(a.startswith(ours) for a in argv))
            if mine and "f1sim.learn.plan_rl" in argv:
                who = _arg(argv, "--name") or "?"
                try:
                    mem.append({"name": who, "recipe": _arg(argv, "--recipe"), "envs": int(_arg(argv, "--envs") or 0),
                                "max_mib": int(float(p[2])), "live": True})
                except ValueError:
                    pass
            elif mine:
                who = os.path.basename(argv[0]) if argv else "?"
            else:
                who = user if user != me else (os.path.basename(argv[0]) if argv else user)
        except (OSError, KeyError, ValueError):
            pass
        g = by_uuid[p[1]]
        if who not in g["users"]:
            g["users"].append(who)
    for f in sorted(glob.glob(os.path.join(runs, "*.gpu_mem.json"))) if runs else []:
        try:
            d = json.load(open(f))
            mem.append({"name": str(d.get("name", "")), "recipe": str(d.get("recipe", "")), "envs": int(d.get("envs", 0)),
                        "max_mib": int(d.get("max_mib", 0)), "live": False})
        except (OSError, ValueError):
            pass
    return {"gpus": gpus, "mem": mem}


if __name__ == "__main__":
    print(json.dumps(status(sys.argv[1] if len(sys.argv) > 1 else "", sys.argv[2] if len(sys.argv) > 2 else ""),
                     ensure_ascii=False))
