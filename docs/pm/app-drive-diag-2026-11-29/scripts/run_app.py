"""앱(TENTH) 서버 경로를 화면 없이 돌리는 진단 실행기 (2026-11-29).

앱 설치본의 서버 코드 사본(~/Applications/TENTH/server/f1sim, commit 0a043a1 = 연구실 PC 설치본과 같은 커밋)을 그대로 import 하고,
`f1sim.server.quali.QualiSession`(앱이 세션 하나를 만드는 바로 그 클래스)으로 세션을 만든다. 기존 파일은 고치지 않는다.
진단용 변경은 모두 이 스크립트 안의 바꿔 끼우기(monkeypatch)이고, 인자로 켤 때만 들어간다.

세션 묶음: --n N 이면 SessionConfig.races = N (콘솔 실행기가 원래 지원하는 '경주 N개', 서로 닿지 않음). 모든 차가 같은 출발 자세,
같은 물리(무작위화 꺼짐: 앱과 같음)에서 출발하고, 차마다 LiDAR 잡음 난수가 달라 궤적이 갈라진다 = 서로 다른 세션 N개.
car 0 은 QualiSession.step()(앱 채점 그대로)으로도 채점한다.

인자
  --driver   scan31b-u475 | hs43b-u900 | ftg
  --physics  default-car-pre-place | legacy-venue-fit | venue(comp_car_map08x23) | 프로필 YAML 경로
  --revert   새 기본 프로필에서 옛 값(params.py)으로 되돌릴 항목 묶음, 쉼표: accel, brake48, cmddelay, speedloop, motordelay,
             servo, steercal, tire, gripbal, mu, h  (아래 REVERT 참고)
  --exec     real | ideal
  --walls    smooth | grid  (grid = maps.smooth_name 을 끄고 원래 지도 격자 벽)
  --table    own | old      (old = MAP 조향표와 계획 한계를 params.py 기본 차의 것으로: 물리는 그대로)
  --seed     시뮬 난수 시드(make_env seed). 앱은 0.
  --snapshot 매 주기 engine.snapshot() 호출(서버처럼). 기본 끔.
출력: --out 의 npz (차마다 제어 주기 기록) + 같은 이름 .json (요약)
"""
import argparse
import json
import math
import os
import sys
import time

APP_SERVER = os.path.expanduser("~/Applications/TENTH/server")
DATA = "/data/pm-app-drive-diag-2026-11-29"

ap = argparse.ArgumentParser()
ap.add_argument("--driver", default="scan31b-u475")
ap.add_argument("--physics", default="default-car-pre-place")
ap.add_argument("--revert", default="")
ap.add_argument("--set", default="", help="JSON {group.key: value} 프로필 값 직접 지정(진단용)")
ap.add_argument("--exec", default="real")
ap.add_argument("--walls", default="smooth")
ap.add_argument("--table", default="own")
ap.add_argument("--n", type=int, default=1)
ap.add_argument("--dur", type=float, default=120.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--snapshot", action="store_true")
ap.add_argument("--plan", action="store_true", help="결정마다 car 0..n-1 의 계획(tw_plan)을 기록")
ap.add_argument("--repo", action="store_true", help="설치본 대신 저장소 f1sim 사용")
ap.add_argument("--iv", default="", help="계획 전환 개입: hold2 hold3 blend2 blend3g blend3e splice (iv.py)")
ap.add_argument("--mapover", default="", help="MAP 매개변수 JSON (F1SIM_MAP_OVERRIDE), 예: 지연 보상")
ap.add_argument("--boxes", type=int, default=-1, help="exam3 저장 배치 번호(상자 3개, 치우지 않음). -1 = 상자 없음")
ap.add_argument("--out", required=True)
A = ap.parse_args()

# ---------------------------------------------------------------- 설치본 코드만 쓰기(tenth_boot 와 같은 방법)
if not A.repo:
    def _editable(obj):
        return "__editable__" in (getattr(obj, "__module__", "") or "") or "__editable__" in type(obj).__module__
    sys.meta_path[:] = [f for f in sys.meta_path if not _editable(f)]
    sys.path_hooks[:] = [h for h in sys.path_hooks if not _editable(h)]
    sys.path[:] = [p for p in sys.path if "__editable__" not in p]
    sys.path.insert(0, APP_SERVER)
    sys.path_importer_cache.clear()
    os.environ.setdefault("TENTH_LIBRARY", os.path.expanduser("~/Applications/TENTH/library"))
else:
    sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["F1SIM_RACELINE_CACHE_ONLY"] = "1"
os.environ["TENTH_DATA"] = os.path.join(DATA, "tenth_data")
os.environ.setdefault("F1SIM_EXTERNAL", "/home/shchon11/F1tenth_E2E/external")
if A.mapover:
    os.environ["F1SIM_MAP_OVERRIDE"] = A.mapover

import numpy as np
import torch
import yaml
import f1sim
print("[diag] f1sim from", f1sim.__file__, "torch", torch.__version__, flush=True)

from f1sim import maps as _maps
from f1sim import map_controller as M
from f1sim.learn import common as C
from f1sim.params import Config
from f1sim.profiles import loader as PL
from f1sim.server.library import Library
from f1sim.server.quali import QualiSession
from f1sim.viewer.console import protocol as CP

# ---------------------------------------------------------------- 물리 프로필 변형
# 새 기본 프로필 항목 -> 묶음. 되돌리기 = 그 항목을 프로필에서 빼서(apply: false) params.py 기본값이 남게 함
REVERT = {
    "accel": ["vehicle.a_max"],                                           # 5.60 -> 5.0
    "cmddelay": ["actuator.cmd_delay"],                                    # 0.043 -> 0.030
    "speedloop": ["actuator.motor_delay", "actuator.motor_tau"],          # 0.144 지연 + 0.053 -> 지연 0 + 0.2
    "motordelay": ["actuator.motor_delay"],                               # 0.144 -> 0 (tau 0.053 유지)
    "servo": ["actuator.servo_tau"],                                       # 0.030 -> 0.040
    "steercal": ["actuator.steer_gain", "actuator.steer_bias"],           # 1.035/-0.023 -> 1.0/0
    "tire": ["vehicle.mu", "vehicle.mu_ref", "vehicle.mu_f_scale", "vehicle.B_f", "vehicle.B_r", "vehicle.C_f", "vehicle.C_r",
             "vehicle.E_f", "vehicle.E_r"],
    "gripbal": ["vehicle.mu_f_scale"],                                     # 앞/뒤 최대 마찰 비 1.04 -> 0.92
    "mu": ["vehicle.mu", "vehicle.mu_ref"],                                # 1.0 -> 1.0489
    "h": ["vehicle.h", "vehicle.contact_z_end", "vehicle.contact_z_side"],  # 0 -> 0.074 (종방향 하중 이동 켬)
    "lidar": ["lidar.noise_std", "lidar.mount_z"],
}
lib = Library()
phys_id = A.physics
if A.physics == "venue" or A.physics.endswith(".yaml") or A.revert or A.set:
    base = {"venue": "comp_car_map08x23"}.get(A.physics, A.physics)
    if base in ("default-car-pre-place",):
        base = "default_comp_car_pre_place"
    prof = PL.load_profile(base)
    prof = {k: v for k, v in prof.items() if k != "_path"}
    gone = []
    for grp_name in [g for g in A.revert.split(",") if g]:
        if grp_name == "brake48":           # 제동 한계를 bag 중앙값 4.85(-> 4.8)로 (프로필은 5.0 = 옛 값과 같음)
            prof["vehicle"]["a_brake"]["value"] = 4.8
            gone.append("vehicle.a_brake=4.8")
            continue
        for key in REVERT[grp_name]:
            g, k = key.split(".")
            if k in (prof.get(g) or {}):
                prof[g][k]["apply"] = False
                gone.append(key)
    if A.set:
        for key, v in json.loads(A.set).items():
            g, k = key.split(".")
            prof[g][k]["value"] = v
            prof[g][k].pop("apply", None)
            gone.append(f"{key}={v}")
    tag = f"diag_{os.getpid()}"
    path = os.path.join(DATA, "profiles", tag + ".yaml")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(prof, f, allow_unicode=True, sort_keys=False)
    lib.physics.append({"id": tag, "name": f"{base} - {A.revert}", "profile": path, "_file": path})
    phys_id = tag
    print(f"[diag] profile {base} with reverted/set: {gone}", flush=True)

# ---------------------------------------------------------------- 세션 묶음, 시드, 벽, 조향표
_SC = CP.SessionConfig


def SessionConfigN(**kw):
    kw["races"] = int(A.n)
    return _SC(**kw)


CP.SessionConfig = SessionConfigN
_mk = C.make_env


def make_env(*a, **k):
    k["seed"] = int(A.seed)
    return _mk(*a, **k)


C.make_env = make_env
if A.walls == "grid":
    _maps.smooth_name = lambda legacy: legacy
    print("[diag] walls: map grid (smooth_name off)", flush=True)
if A.table == "calib":
    # MAP 조향표를 서보 보정(steer_gain, steer_bias)이 없는 차로 만든다. env 가 추종기 출력을 그 차의 서보 보정으로 이미 되돌리므로
    # (gym_env._calibrate_tracker: cmd = (raw - bias)/gain), MAP 이 보는 조향은 '보정이 없는 서보'다. 차의 물리는 그대로.
    def nominal_lut_calib(sim_, device=None):
        nominal = dict(sim_.params.nominal); nominal["steer_bias"] = 0.0; nominal["steer_gain"] = 1.0
        P_row = {k: torch.tensor([float(v)]) for k, v in nominal.items()}
        mu_nom = float(nominal["mu"])
        print("[diag] MAP table built without the servo calibration (gain 1, trim 0)", flush=True)
        return M.lut_for(P_row, [mu_nom * g for g in M.GRIP_LEVELS], wheel=bool(sim_.wheel_model), dt=float(sim_.dt),
                         s_max=float(nominal["s_max"]), device=device if device is not None else sim_.state.device)
    M.nominal_lut = nominal_lut_calib
if A.table == "old":
    _old = {}
    _init = M.MAPPlanTracker.__init__

    def init_old(self, inner, lut, params, nominal):
        if "lut" not in _old:
            l_, n_ = M.config_lut(Config(), device=inner.device)
            _old["lut"], _old["nom"] = l_, n_
        print("[diag] MAP table + plan limits from params.py default car (physics unchanged)", flush=True)
        _init(self, inner, _old["lut"], params, _old["nom"])
    M.MAPPlanTracker.__init__ = init_old

IVO = None
if A.iv:
    import iv as IVM
    IVO = IVM.IV(A.iv)
    IVO.install_map(); IVO.install_ideal()
    print(f"[diag] intervention {A.iv} installed", flush=True)

# ---------------------------------------------------------------- 세션
spec = {"course": "kr26-hall", "driver": A.driver, "physics": phys_id, "exec": A.exec, "duration_s": A.dur,
        "rules": "kr-event-quali", "boxes": {"count": 0}}
if A.boxes >= 0:
    spec["boxes"] = {"source": "saved", "count": 3, "index": int(A.boxes)}
    spec["remove_at_s"] = 99999.0
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
qs = QualiSession(lib, spec, dev, stage=lambda a, b: None)
eng = qs.engine
env, sim = eng.env, eng.sim
B = int(sim.B)
print(f"[diag] session built in {time.time() - t0:.1f}s: B={B} facts={json.dumps(eng.facts(), ensure_ascii=False)[:400]}", flush=True)
print(f"[diag] physics_check {json.dumps(qs.check, ensure_ascii=False)[:300]}", flush=True)
P = sim.P
pkeys = ("mu", "mu_f_scale", "mu_r_scale", "B_f", "B_r", "C_f", "C_r", "h", "a_max", "a_brake", "cmd_delay", "servo_tau", "motor_tau",
         "motor_delay", "steer_gain", "steer_bias", "mount_x", "s_max", "sv_max", "speed_gain", "drive_split_r", "m", "Iz", "lf", "lr")
pvals = {k: float(P[k][0]) for k in pkeys if k in P}
print("[diag] sim.P car0:", {k: round(v, 4) for k, v in pvals.items()}, flush=True)
nom = getattr(getattr(env, "tracker", None), "nominal", None)
if nom is not None:
    print("[diag] tracker nominal mu/a_max/B_r:", nom.get("mu"), nom.get("a_max"), nom.get("B_r"), flush=True)

# gates (QualiSession 과 같은 계시선), 차마다 바퀴 상태
gates = qs.gates
nsec = len(qs.sector_s)
lap_t0 = [None] * B
sec_pass = [0] * B
laps = [[] for _ in range(B)]
prev_xy = None
cols = ("x", "y", "yaw", "vx", "vy", "wz", "steer", "omega")
rec = {k: [] for k in cols + ("cmd_steer", "cmd_v", "ax", "ay", "c_kind", "c_sev", "c_x", "c_y", "on_wall", "on_hard_wall",
                              "lat_acc", "l1", "a_cmd_plan", "t", "dec", "scan_sum", "on_prop")}
plan_rec = []
prev_counts = None
steps = int(round(A.dur / float(sim.control_dt)))
ts = time.time()
with torch.no_grad():
    for k in range(steps):
        t_now = (k + 1) * float(sim.control_dt)
        pre_pose = sim.state[:, :3].clone() if A.plan else None
        qs.step()                                   # car 0: the app's own scoring (and engine.step for all cars)
        if A.snapshot:
            eng.snapshot()
        r = env.last_result
        st = r.state[:, :8].float()
        cf = sim.contact_frame().float()           # (B, 15)
        cmd = env.last_cmd[:, :2].float()
        pack = torch.cat([st, cmd, sim.ax[:, None].float(), sim.ay[:, None].float(), cf], 1).cpu().numpy()
        tr = getattr(env, "tracker", None)
        last = getattr(getattr(tr, "map", None), "last", None) if tr is not None else None
        if last is not None and last.get("lat_acc") is not None and last["lat_acc"].shape[0] == B:
            la = last["lat_acc"].float().cpu().numpy(); l1 = last["l1"].float().cpu().numpy()
        else:
            la = np.full(B, np.nan); l1 = np.full(B, np.nan)
        if A.plan and getattr(env, "ext_plan_kv", None) is not None and bool(((env._dec_cnt[:1] - 1) % 4 == 0).item()):
            kk_, vv_ = env.ext_plan_kv          # the policy's raw plan of this decision (curvature, speed per 0.1 s), issue pose
            plan_rec.append(np.concatenate([pre_pose.float().cpu().numpy(), kk_[:B].float().cpu().numpy(),
                                            vv_[:B].float().cpu().numpy(), np.full((B, 1), t_now - float(sim.control_dt))], 1))
        for j, c in enumerate(cols):
            rec[c].append(pack[:, j])
        rec["cmd_steer"].append(pack[:, 8]); rec["cmd_v"].append(pack[:, 9])
        rec["ax"].append(pack[:, 10]); rec["ay"].append(pack[:, 11])
        c = pack[:, 12:]
        counts = c[:, 9:15]
        new = np.zeros_like(counts) if prev_counts is None else np.clip(counts - prev_counts, 0, None)
        prev_counts = counts.copy()
        sev = np.maximum(c[:, 3], c[:, 8])
        rec["c_kind"].append(c[:, 0]); rec["c_sev"].append(sev); rec["c_x"].append(c[:, 1]); rec["c_y"].append(c[:, 2])
        rec["on_wall"].append(new[:, 0]); rec["on_hard_wall"].append(new[:, 3])
        rec["on_prop"].append(new[:, 1])
        rec["lat_acc"].append(la); rec["l1"].append(l1); rec["a_cmd_plan"].append(np.zeros(B))
        rec["t"].append(np.full(B, t_now))
        rec["dec"].append(((env._dec_cnt[:B] - 1) % 4 == 0).float().cpu().numpy() if hasattr(env, "_dec_cnt") else np.zeros(B))
        rec["scan_sum"].append(torch.nan_to_num(r.scan.double(), posinf=0.0, nan=0.0).sum(1).cpu().numpy())
        xy = pack[:, :2]
        if prev_xy is not None:
            for i in range(B):
                for gk, g in enumerate(gates):
                    cr = g.cross(prev_xy[i], xy[i])
                    if cr is None or cr[0] <= 0:
                        continue
                    tc = t_now - float(sim.control_dt) * (1 - cr[1])
                    if gk == 0:
                        if lap_t0[i] is None:
                            lap_t0[i] = tc; sec_pass[i] = 0
                        elif sec_pass[i] >= nsec:
                            laps[i].append(tc - lap_t0[i]); lap_t0[i] = tc; sec_pass[i] = 0
                    elif lap_t0[i] is not None and gk == sec_pass[i] + 1:
                        sec_pass[i] = gk
        prev_xy = xy.copy()
        if k % 800 == 799:
            print(f"[diag] t={t_now:.0f}s wall {time.time() - ts:.0f}s laps0={len(laps[0])}", flush=True)
D = {k: np.stack(v, 1).astype(np.float64 if k == "scan_sum" else np.float32) for k, v in rec.items()}       # (B, T)
res0 = qs.result()
summary = {"args": vars(A), "B": B, "pvals": pvals, "facts": eng.facts(), "check": qs.check,
           "laps": laps, "car0_app": {k: res0.get(k) for k in ("score", "n_laps", "contacts_counted", "contacts_hard")},
           "car0_app_contacts": res0.get("contacts"), "wall_s": time.time() - ts, "start_s": qs.start_s, "L": qs.L,
           "dt": float(sim.control_dt), "layout": qs.layout.get("label"), "boxes": qs.boxes,
           "gates": [{"c": g.c.tolist(), "t": g.t.tolist(), "wl": g.wl, "wr": g.wr} for g in gates]}
if IVO is not None:
    import iv as IVM
    summary["iv_stats"] = dict(IVM.STATS)
    print("[diag] iv stats", IVM.STATS, flush=True)
os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
extra = {}
if plan_rec:
    extra["plan"] = np.stack(plan_rec, 1)
np.savez_compressed(A.out, **D, **extra, laps=np.array(json.dumps(laps)))
with open(A.out[:-4] + ".json", "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(f"[diag] done {A.out}: car0 app {summary['car0_app']}, laps/car {[len(l) for l in laps]}, wall {summary['wall_s']:.0f}s", flush=True)
qs.close()
