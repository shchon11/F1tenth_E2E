"""P1 검증 2: 기존 정책을 새 실행 조건('이상 실행 + 차의 응답')에서 굴린다. 이전 개발자의 exam_record.py를 고치지 않고(runpy) 감싼다
-- 실행 격차 분석의 stage_run.py와 같은 방식이라 같은 세션(exam3 줄 위 상자 배치 64개, 120 s, 60 s에 치움, 같은 시드)이 된다.

  - exam_record mode "ideal"로 돌리되 `GymEnv.enable_ideal`에 차의 응답(`exec_response`, 기본 설정 파일)을 넣는다.
  - 결정마다 정책의 계획을 `CarResponse.new_plan`에 넘긴다(관측 지연 시간표). 정책의 계획 출발 규칙은 그 체크포인트가 배운 그대로
    (scan31b·hs43b: 속도 짐작 + 마지막 조향 명령).
  - 추가 기록(`출력_p1.npz`): 결정마다 계획이 말한 0.1 s 뒤 자세와 실제로 0.1 s 뒤의 자세(차 기준 옆·앞 어긋남, 방향 차) --
    직전 계획 입력을 '지금 자세로 옮길 때' 참값이 얼마나 필요한지의 크기; 뽑힌 응답 값(차마다); 관측 지연 통계.
환경 변수: P1_RESP = 설정 json 경로(없으면 기본), P1_NOMINAL=1 = 모든 차 nominal 값.
인자: exam_record.py와 같음 (ckpt out.npz n_env count secs rm_t); mode는 ideal로 고정."""
import os
import runpy
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
TOOLS = os.environ.get("P1_TOOLS", os.path.join(_REPO, "docs", "research", "plan-output-2026-11-01", "tools"))
SRC = os.environ.get("F1SIM_SRC", os.path.join(_REPO, "f1sim"))
os.environ["F1SIM_SRC"] = SRC                     # exam_record.py reads the same tree
sys.path.insert(0, TOOLS)
sys.path.insert(0, SRC)
import numpy as np
import torch

import f1sim.gym_env as GE
import f1sim.learn.plan_policy as PP
from f1sim import dynamics as dyn
from f1sim import plan_steps as PS

RESP = os.environ.get("P1_RESP", "") or None
NOMINAL = os.environ.get("P1_NOMINAL", "") == "1"
ENV = {}
_en = GE.GymEnv.enable_ideal if hasattr(GE, "GymEnv") else None


def _patch_enable(cls):
    orig = cls.enable_ideal

    def enable_ideal(self, lag=False, turn=None, learner=True, resp=None, resp_nominal=False, resp_seed=None):
        orig(self, lag=lag, turn=turn, learner=learner, resp=(RESP or True), resp_nominal=NOMINAL, resp_seed=resp_seed)
        ENV["env"] = self
        print(f"[P1] 이상 실행 + 차의 응답: {self.sim.ideal_resp.describe()}", flush=True)
    cls.enable_ideal = enable_ideal


for _name in dir(GE):
    _c = getattr(GE, _name)
    if isinstance(_c, type) and "enable_ideal" in _c.__dict__:
        _patch_enable(_c)

REC = {"plan1": [], "real1": [], "pose0": []}
_pv2 = PP.plan_v2


def plan_v2(actor, obs, lim, *a, **k):
    out = _pv2(actor, obs, lim, *a, **k)
    env = ENV["env"]; lid = env.learner_ids
    p = out[4]
    env.sim.ideal_resp.new_plan(lid, p["cmd_d"], p["cmd_v"])
    st = env.sim.state[lid].float()
    if REC["pose0"]:
        # the previous decision's plan said where the car would be now; where it is
        REC["real1"].append(st[:, :3].cpu())
    REC["pose0"].append(st[:, :3].cpu())
    i1 = PS.SUB
    REC["plan1"].append(torch.stack([p["x"][:, i1], p["y"][:, i1], p["psi"][:, i1]], 1).float().cpu())
    return out


PP.plan_v2 = plan_v2
ck, out = sys.argv[1], sys.argv[2]
sys.argv = [os.path.join(TOOLS, "exam_record.py"), ck, out, "ideal"] + sys.argv[3:]
print(f"[P1] exam_record mode ideal + response (config {RESP or 'default'}, nominal {NOMINAL})", flush=True)
runpy.run_path(os.path.join(TOOLS, "exam_record.py"), run_name="__main__")

env = ENV["env"]; lid = env.learner_ids; r = env.sim.ideal_resp
n = min(len(REC["real1"]), len(REC["plan1"]) - 1)
P0 = torch.stack(REC["pose0"][:n]).numpy(); P1 = torch.stack(REC["plan1"][:n]).numpy(); R1 = torch.stack(REC["real1"][:n]).numpy()
# the plan's 0.1 s pose in the world, and the car's real pose then, in the plan pose's frame
c, s = np.cos(P0[..., 2]), np.sin(P0[..., 2])
wx = P0[..., 0] + P1[..., 0] * c - P1[..., 1] * s
wy = P0[..., 1] + P1[..., 0] * s + P1[..., 1] * c
wp = P0[..., 2] + P1[..., 2]
dx, dy = R1[..., 0] - wx, R1[..., 1] - wy
cp, sp = np.cos(wp), np.sin(wp)
D = {"along": (dx * cp + dy * sp).astype(np.float32), "lat": (-dx * sp + dy * cp).astype(np.float32),
     "dpsi": (np.angle(np.exp(1j * (R1[..., 2] - wp)))).astype(np.float32)}
for k_ in ("d_s", "tau_s", "tau_y", "d_v", "r_up", "r_dn", "tau_v", "d_inf"):
    D["P_" + k_] = getattr(r, k_)[lid].float().cpu().numpy()
st = r.obs_stats()
D["obs_delay_ms_mean"] = np.array(st["obs_delay_ms_mean"]); D["obs_steps_mean"] = np.array(st["obs_steps_mean"])
D["nominal"] = np.array(NOMINAL); D["resp_cfg"] = np.array(str(RESP or "default"))
np.savez_compressed(out[:-4] + "_p1.npz", **D)
lat = np.abs(D["lat"]); al = np.abs(D["along"])
print(f"[P1] 계획의 0.1 s 자세 대비 실제: 옆 |중앙| {np.median(lat) * 100:.1f} cm p90 {np.percentile(lat, 90) * 100:.1f}, 앞 |중앙| "
      f"{np.median(al) * 100:.1f} cm p90 {np.percentile(al, 90) * 100:.1f}, 방향 |중앙| {np.degrees(np.median(np.abs(D['dpsi']))):.2f} deg; "
      f"관측 지연 평균 {st['obs_delay_ms_mean']:.1f} ms (제어 주기 {st['obs_steps_mean']:.2f}개)", flush=True)
