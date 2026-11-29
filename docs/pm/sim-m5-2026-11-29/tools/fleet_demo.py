"""M5-D 시연 자료: 이미 배운 정책(기본 hs43b u900)을 그 정책이 배운 학습 환경 그대로(체크포인트에 저장된 학습 인자 전부 +
같은 세계 설정, 탐색 잡음 켠 채로, 차마다 다른 상자 배치) plan_rl로 돌리되 가중치는 바꾸지 않는다(--dump-rollout = 업데이트 없음).
학습 인자는 체크포인트의 args를 plan_rl의 인자 해석기에 그대로 넣고(그 뒤에 생긴 옵션은 기본값), 아래만 바꾼다:
  이름·폴더, 세계 파일(같은 내용의 이 PC 경로판), 차 수, 장치, 시드, --init(+critic), --update-offset = 체크포인트의 업데이트
  (탐색 잡음·보상 램프가 그 시점 그대로), --updates = offset + N, 저장 안 함, 대시보드 탭 끔.
  python fleet_demo.py <checkpoint> <runs_dir> <name> [--envs 128] [--updates 3] [--device cpu] [--seed 1] [--world W]
"""
import argparse, json, os, sys

REPO = "/home/shchon11/F1tenth_E2E"
sys.path.insert(0, os.path.join(REPO, "f1sim"))

p = argparse.ArgumentParser()
p.add_argument("ckpt"); p.add_argument("runs"); p.add_argument("name")
p.add_argument("--envs", type=int, default=128); p.add_argument("--updates", type=int, default=3)
p.add_argument("--device", default="cpu"); p.add_argument("--seed", type=int, default=1)
p.add_argument("--check", action="store_true", help="plan_rl --check-args만(아무것도 안 만듦)")
p.add_argument("--world", default=os.path.join(REPO, "f1sim/f1sim/learn/configs/plan_world_korea26scan_qual.json"))
a = p.parse_args()

import torch
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
ca, cw, upd = dict(ck["args"]), dict(ck["world"]), int(ck.get("update", 0))
wl = json.load(open(a.world))
diff = sorted(k for k in set(cw) | set(wl) if k not in ("prop_bank", "exam_bank", "envs", "name", "seed", "device", "save_every",
                                                       "updates", "init") and cw.get(k) != wl.get(k))
print("[fleet_demo] 체크포인트의 세계와 다른 키:", diff or "없음", flush=True)
del ck

over = {"name": a.name, "runs": a.runs, "world": a.world, "envs": a.envs, "device": a.device, "seed": a.seed,
        "init": a.ckpt, "init_critic": True, "update_offset": upd, "updates": upd + a.updates, "save_every": 100000,
        "dump_rollout": os.path.join(a.runs, a.name, "dump"), "dist_world": 1, "dist_rank": 0, "live_tap": -1,
        "lr_warmup": 0, "check_args": a.check,
        "compile_leaves": False}                 # 실행 방식만(커널 묶기): CPU에서 컴파일 일꾼이 메모리 0.6 GB+를 씀
vals = dict(ca, **over)

_orig = argparse.ArgumentParser.parse_args
_done = [False]


def _parse(self, args=None, namespace=None):
    if _done[0]:
        return _orig(self, args, namespace)
    _done[0] = True
    argv, skipped = [], []
    for act in self._actions:
        if not act.option_strings or act.dest in ("help",):
            continue
        if act.dest not in vals:
            continue
        v = vals[act.dest]
        long_ = max((o for o in act.option_strings if not o.startswith("--no-")), key=len)
        if isinstance(act, argparse.BooleanOptionalAction):
            argv.append(long_ if v else "--no-" + long_[2:])
        elif act.nargs == 0:                                    # store_true / store_false
            if bool(v) != bool(act.default):
                argv.append(long_)
        elif v is None:
            continue
        elif isinstance(v, (list, tuple)):
            argv += [long_] + [str(x) for x in v]
        else:
            argv += [long_, str(v)]
    known = {act.dest for act in self._actions}
    skipped = sorted(k for k in ca if k not in known)
    print("[fleet_demo] 지금 plan_rl에 없는 체크포인트 인자(버림):", skipped or "없음", flush=True)
    print("[fleet_demo] argv:", " ".join(argv), flush=True)
    return _orig(self, argv, namespace)


argparse.ArgumentParser.parse_args = _parse
from f1sim.learn import plan_rl  # noqa: E402
plan_rl.main([])
