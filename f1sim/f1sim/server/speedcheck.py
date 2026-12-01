"""세션 배속 측정과 결과 대조(11-30): 서버의 빠른 길(`fast.py`)이 차의 궤적·랩·접촉을 바꾸지 않았는지 확인하는 도구.

  # 배속(화면 없이, 세션 step만 / 서버 tick까지): 같은 세션을 reps번, 가장 좋은 값과 중앙값
  python -m f1sim.server.speedcheck bench --driver scan31b-u475 --exec real [--follower track|map] [--race --driver-b ftg] [--loop server] --reps 3
  # 기록: 제어 주기마다 차 상태(시뮬 상태 전체 비트) + 스캔 합 + 사건 + 결과 요약 -> npz
  python -m f1sim.server.speedcheck record --driver scan31b-u475 --exec real --out a.npz
  # 대조: 두 기록이 비트 단위로 같은가, 아니면 처음 갈라진 주기와 차이의 크기
  python -m f1sim.server.speedcheck compare a.npz b.npz

빠른 길은 TENTH_FAST=0으로 끈다(같은 코드로 전후 비교). 수정 전 코드와의 대조는 수정 전 트리를 PYTHONPATH로 골라 record한다:
  git archive bcf2104e f1sim library | tar -x -C /tmp/base && cp f1sim/f1sim/server/speedcheck.py /tmp/base/f1sim/f1sim/server/
  PYTHONPATH=/tmp/base/f1sim python -m f1sim.server.speedcheck record --out base.npz [같은 인자]
  PYTHONPATH=f1sim python -m f1sim.server.speedcheck record --out new.npz [같은 인자]
  python -m f1sim.server.speedcheck compare base.npz new.npz
11-30에 비트 단위로 같았던 조건(30 s, IFAC 2026, 무작위 상자 #3 3개, 15 s에 치움): 예선 scan31b-u475 real / ideal / response,
Follow-the-Gap, HYU_WS; 1대1 scan31b/scan31b, scan31b/FTG, FTG/scan31b. 수정 전 코드끼리도 두 번 돌려 같음을 먼저 확인했다
(본선은 세션 id가 지연 난수 씨앗이라 record가 id를 고정한다).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np


def make_spec(a) -> dict:
    from .library import Library
    lib = Library()
    spec = {"course": a.course, "driver": a.driver, "exec": a.exec, "follower": a.follower, "duration_s": float(a.duration),
            "boxes": ({"source": "random", "count": int(a.boxes), "seed": int(a.seed)} if a.boxes > 0 else {"source": "none"}),
            "remove_at_s": float(a.duration) / 2.0}
    if a.race:
        spec.update(rules="kr-event-h2h", driver_b=a.driver_b or a.driver, laps=int(a.laps))
    else:
        spec["rules"] = lib.default("rules")["id"]
    return spec


def build(a):
    from .library import Library
    lib = Library()
    spec = make_spec(a)
    if a.race:
        from .race import RaceSession as S
    else:
        from .quali import QualiSession as S
    return S(lib, spec, a.device)


class _NullTr:
    clients: list = []

    def send_reliable(self, b, cid=None):
        pass

    def send_state(self, b):
        pass

    def joined(self):
        return []

    def poll(self):
        return []

    def dropped(self):
        return 0


def cmd_bench(a) -> int:
    import torch
    xs = []
    srv = None
    if a.loop == "server":
        from .server import RaceServer
        srv = RaceServer(_NullTr(), a.device, record_dir=a.rec_dir, record=True)
        # 결과 파일을 쓰지 않는다(측정이 사용자의 결과 폴더를 채우지 않게): 끝 처리 = 상태만
        srv.finish = lambda: setattr(srv, "status", "finished")
        srv.start_session(make_spec(a), False)
        q = srv.sess
    else:
        q = build(a)
    for r in range(a.reps):
        if r > 0:
            q.restart()
        for _ in range(a.warmup):
            q.step()
        if srv is not None:
            srv.status = "ready"
            srv.speed = 0.0                      # 0 = 한 tick에 한 주기씩, 기다리지 않고(서버가 낼 수 있는 최대)
            srv.run()
        t0 = time.perf_counter()
        ts0 = q.t
        if srv is None:
            while not q.done:
                q.step()
        else:
            while not q.done:
                srv.tick()
        w = time.perf_counter() - t0
        xs.append((q.t - ts0) / w)
    gpu = torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "cpu"
    try:
        from . import fast as _fast
    except ImportError:                      # 수정 전 트리(빠른 길 없음)
        _fast = None
    line = {"gpu": gpu, "driver": a.driver, "driver_b": (a.driver_b or a.driver) if a.race else None, "exec": a.exec,
            "follower": getattr(q.engine, "follower", None),
            "race": bool(a.race), "loop": a.loop, "fast": getattr(q.engine, "fast_info", None),
            "best": round(max(xs), 3), "median": round(statistics.median(xs), 3), "all": [round(x, 3) for x in xs],
            "fast_stats": _fast.stats(q.engine) if _fast is not None else None}
    print("SPEEDCHECK " + json.dumps(line, ensure_ascii=False), flush=True)
    dt = float(q.engine.sim.control_dt)
    print(f"SPEEDLINE {a.driver}{'/' + line['driver_b'] if a.race else ''} exec={a.exec} follower={line['follower']} loop={a.loop} "
          f"fast={'on' if (line['fast'] or {}).get('on') else 'off'}: best x{line['best']:.2f} median x{line['median']:.2f} "
          f"(한 주기 {1e3 * dt / line['median']:.1f} ms) all {line['all']}", flush=True)
    return 0


def cmd_record(a) -> int:
    # 세션 id(= 시각)가 본선의 관측 지연 난수 씨앗이 된다(`RaceSession`: sum(ord(id))): 기록끼리 같게 고정
    import time as _time
    from unittest import mock
    with mock.patch.object(_time, "strftime", lambda fmt, *x: "20261130-000000"):
        q = build(a)
    eng = q.engine
    sim = eng.sim
    states, scans, cmds = [], [], []
    while not q.done:
        q.step()
        r = eng.env.last_result
        states.append(sim.state.detach().cpu().numpy().copy())
        scans.append(r.scan.detach().double().sum(1).cpu().numpy())
        cmds.append(eng.env.last_cmd.detach().cpu().numpy().copy())
    res = q.result({})
    # 결과 전체(실행마다 바뀌는 것 -- 세션 id, 짓는 시간, 장치 기록 -- 은 뺌)와 사건 목록
    from .quali import _json_default
    res = {k: v for k, v in res.items() if k not in VOLATILE}
    summary = {"result": json.loads(json.dumps(res, default=_json_default)),
               "events": json.loads(json.dumps(q.events, default=_json_default))}
    log = {k: np.asarray(v) for k, v in q.log.items() if k != "d"}
    np.savez_compressed(a.out, state=np.stack(states), scan_sum=np.stack(scans), cmd=np.stack(cmds),
                        summary=np.array(json.dumps(summary, default=str)), **{"log_" + k: v for k, v in log.items()})
    try:
        from . import fast as _fast
        st = _fast.stats(eng)
    except ImportError:
        st = None
    print(f"기록 {a.out}: {len(states)} 주기, 사건 {len(q.events)}, 빠른 길 {getattr(eng, 'fast_info', None)}, 재생 {st}",
          flush=True)
    return 0


#: 결과 중 실행마다 바뀌는 것(세션 id = 시각, 짓는 시간이 든 사실, 측정값)
VOLATILE = ("id", "measured", "facts", "files", "detail", "labels", "physics_check")


def cmd_compare(a) -> int:
    A, B = np.load(a.a, allow_pickle=False), np.load(a.b, allow_pickle=False)
    same = True
    for k in ("state", "cmd", "scan_sum"):
        x, y = A[k], B[k]
        if x.shape != y.shape:
            print(f"{k}: 모양이 다름 {x.shape} {y.shape}")
            same = False
            n = min(len(x), len(y))
            x, y = x[:n], y[:n]
        eq = np.array_equal(x.view(np.uint8) if x.dtype.kind == "f" else x, y.view(np.uint8) if y.dtype.kind == "f" else y)
        if eq:
            print(f"{k}: 비트 단위로 같음 ({len(x)} 주기)")
            continue
        same = False
        d = np.abs(x.astype(np.float64) - y.astype(np.float64)).reshape(len(x), -1)
        bad = np.nonzero(d.max(1) > 0)[0]
        print(f"{k}: 다름 -- 처음 갈라진 주기 {bad[0]} (t = {bad[0] * 0.025:.3f} s), 그 주기 최대 차 {d[bad[0]].max():.3g}, "
              f"전체 최대 차 {d.max():.3g}")
    sa, sb = json.loads(str(A["summary"])), json.loads(str(B["summary"]))
    ra, rb = sa["result"], sb["result"]
    diff = sorted(k for k in set(ra) | set(rb) if ra.get(k) != rb.get(k))
    if diff:
        same = False
    print(f"결과(랩·접촉·점수·달린 선 ...): {'같음' if not diff else '다른 항목 ' + ', '.join(diff)}")
    for k in ("score", "n_laps", "contacts_counted", "best_lap"):
        if k in ra or k in rb:
            print(f"  {k}: {ra.get(k)}  |  {rb.get(k)}")
    if sa["events"] != sb["events"]:
        same = False
    print(f"사건 목록(랩·구간·접촉·상자, 시각 포함): {'같음' if sa['events'] == sb['events'] else '다름'} "
          f"({len(sa['events'])} / {len(sb['events'])})")
    print("결론: " + ("비트 단위로 같음" if same else "다름"))
    return 0 if same else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m f1sim.server.speedcheck")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("bench", "record"):
        p = sub.add_parser(name)
        p.add_argument("--course", default="kr26-hall")
        p.add_argument("--driver", default="scan31b-u475")
        p.add_argument("--driver-b", default="")
        p.add_argument("--race", action="store_true")
        p.add_argument("--laps", type=int, default=99)
        p.add_argument("--exec", default="real", choices=("real", "ideal", "response"))
        p.add_argument("--follower", default="track", choices=("track", "map"))      # (12-01) 실차 방식의 추종기
        p.add_argument("--duration", type=float, default=30.0)
        p.add_argument("--boxes", type=int, default=3)
        p.add_argument("--seed", type=int, default=3)
        p.add_argument("--device", default="cuda")
        if name == "bench":
            p.add_argument("--loop", default="step", choices=("step", "server"))
            p.add_argument("--reps", type=int, default=3)
            p.add_argument("--warmup", type=int, default=200)
            p.add_argument("--rec-dir", default=os.path.join("/tmp", "tenth_speedcheck_rec"))
        else:
            p.add_argument("--out", required=True)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    a = ap.parse_args(argv)
    return {"bench": cmd_bench, "record": cmd_record, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
