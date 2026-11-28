"""관측 쪽 지연(추론 시간)의 주행 영향(M3): 같은 차(기본 차)에서 추론 시간만 0 / 30 / 60 ms(한 값, 스캔 수신 0)로 바꾼 차를
임시 폴더에 만들어 세션 N개씩. 아래는 lutfix_eval.py와 같은 측정.

(원래 설명) 조향표 수정 전후 비교(2026-11-29, PM 지시): 서버의 세션 생성(QualiSession -> Engine)을 그대로 쓰고, 세션 구성의
steer_table(neutral = 고친 표, car = 고치기 전)과 plan_limits(car | trained)만 바꾼다. 저장소 코드, 기존 파일 수정 없음.

세션 묶음: SessionConfig.races = N (PM 진단 run_app.py와 같은 방법: 서로 닿지 않는 경주 N개, 같은 출발, 차마다 LiDAR 잡음 난수가
달라 갈라짐 = 세션 N개). 측정은 진단의 analyze.car_metrics(벽 세게 닿음 = 접촉 세기 ≥ 1.0, 스핀 = 미끄럼각 > 45°·속력 > 1 m/s,
1 s 넘게 끊겨야 새 사건)를 그대로 부른다.

python lutfix_eval.py --driver scan31b-u475 --steer-table neutral --plan-limits car --n 8 --dur 120 --out <npz>
"""
import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--driver", default="scan31b-u475")
ap.add_argument("--steer-table", default="neutral")
ap.add_argument("--plan-limits", default="trained")     # 11-29 PM: 학습된 드라이버의 기본
ap.add_argument("--inference-ms", type=float, default=0.0)
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--dur", type=float, default=120.0)
ap.add_argument("--out", required=True)
A = ap.parse_args()

REPO = "/home/shchon11/F1tenth_E2E"
sys.path.insert(0, os.path.join(REPO, "f1sim"))
sys.path.insert(0, os.path.join(REPO, "docs/pm/app-drive-diag-2026-11-29/scripts"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["F1SIM_RACELINE_CACHE_ONLY"] = "1"
os.environ["TENTH_DATA"] = "/data/tenth/m3_eval"
os.environ.setdefault("F1SIM_EXTERNAL", os.path.join(REPO, "external"))

import numpy as np
import torch

from f1sim.server.library import Library
import tempfile
from f1sim.server import cars as CARS
CARS.CARS_ROOT = tempfile.mkdtemp(prefix="delay_eval_cars_")
CARS.ensure_default()
_car = CARS.save(CARS.default(), {"compute.inference": A.inference_ms / 1000.0, "compute.scan_rx": [0.0, 0.0]},
                 f"추론 {A.inference_ms:g} ms", as_new=True)
from f1sim.server.quali import QualiSession
from f1sim.viewer.console import protocol as CP

_SC = CP.SessionConfig
CP.SessionConfig = lambda **kw: _SC(**dict(kw, races=int(A.n)))

spec = {"course": "kr26-hall", "driver": A.driver, "exec": "real", "duration_s": A.dur, "rules": "kr-event-quali",
        "boxes": {"source": "none", "count": 0}, "steer_table": A.steer_table, "plan_limits": A.plan_limits,
        "car": _car["id"]}
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
qs = QualiSession(Library(), spec, dev, stage=lambda a, b: None)
eng = qs.engine
env, sim = eng.env, eng.sim
B = int(sim.B)
print(f"[eval] built {time.time() - t0:.1f}s B={B} facts steer_table={eng.facts()['steer_table']} plan_limits={eng.facts()['plan_limits']}",
      flush=True)
lim = getattr(getattr(qs.engine.session.get("act_fn"), "lim", None), "k_tyre", None)
rec = {k: [] for k in ("t", "x", "y", "vx", "vy", "on_wall", "c_sev", "c_x", "c_y", "c_kind", "steer")}
prev = None
steps = int(round(A.dur / float(sim.control_dt)))
ts = time.time()
with torch.no_grad():
    for k in range(steps):
        qs.step()
        r = env.last_result
        st = r.state[:, :7].float()
        cf = sim.contact_frame().float()
        pk = torch.cat([st, cf], 1).cpu().numpy()
        counts = pk[:, 7 + 9:7 + 15]
        new = np.zeros_like(counts) if prev is None else np.clip(counts - prev, 0, None)
        prev = counts.copy()
        rec["t"].append(np.full(B, (k + 1) * float(sim.control_dt)))
        for j, c in enumerate(("x", "y", "_yaw", "vx", "vy", "_wz", "steer")):
            if not c.startswith("_"):
                rec[c].append(pk[:, j])
        c = pk[:, 7:]
        rec["on_wall"].append(new[:, 0])
        rec["c_sev"].append(np.maximum(c[:, 3], c[:, 8]))
        rec["c_x"].append(c[:, 1]); rec["c_y"].append(c[:, 2]); rec["c_kind"].append(c[:, 0])
        if k % 800 == 799:
            print(f"[eval] t={(k + 1) * float(sim.control_dt):.0f}s wall {time.time() - ts:.0f}s", flush=True)
D = {k: np.stack(v, 1).astype(np.float32) for k, v in rec.items()}
import analyze as AN
gates = [{"c": g.c.tolist(), "t": g.t.tolist(), "wl": g.wl, "wr": g.wr} for g in qs.gates]
cars = [AN.car_metrics(D, i, gates) for i in range(B)]
T = float(D["t"][0, -1])
f = lambda key: np.array([c_[key] for c_ in cars], float)
best = np.array([c_["best"] if c_["best"] is not None else np.nan for c_ in cars])
summary = {"args": vars(A), "B": B, "T": T, "facts": eng.facts(), "delay": qs.delay_info(), "car_check": qs.car_check,
           "hard_per_120": float(f("hard").mean() * 120 / T), "hard_ci": AN.boot(f("hard") * 120 / T),
           "wall_per_120": float(f("wall").mean() * 120 / T),
           "spins_per_120": float(f("n_spin").mean() * 120 / T), "spin_ci": AN.boot(f("n_spin") * 120 / T),
           "laps_mean": float(f("laps").mean()), "best_lap_med": float(np.nanmedian(best)) if np.isfinite(best).any() else None,
           "cars_reversed": int((f("rev_frac") > 0.2).sum()), "speed_mean": float(f("dist_m").mean() / T),
           "per_car": [{k_: c_[k_] for k_ in ("hard", "wall", "n_spin", "laps", "best", "rev_frac")} for c_ in cars],
           "app_car0": {"spins": len(qs.spins), "contacts": qs.scorer.result().get("contacts_counted")},
           "wall_s": time.time() - ts}
os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
np.savez_compressed(A.out, **D)
with open(A.out[:-4] + ".json", "w") as fo:
    json.dump(summary, fo, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print("[eval] done " + json.dumps({k: summary[k] for k in ("hard_per_120", "hard_ci", "spins_per_120", "spin_ci", "laps_mean",
                                                         "best_lap_med", "cars_reversed", "app_car0")}, ensure_ascii=False), flush=True)
qs.close()
