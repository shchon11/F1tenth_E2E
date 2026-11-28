"""실험 3: 상자 앞 속도 상한 (학습 없음). exam_record.py를 수정 없이 runpy로 부르고 plan_v2만 감쌈.
상자가 트랙을 따라 앞 D m 안에 있으면 계획의 모든 속도에 상한 C m/s (plan_steps.roll cap, 제동은 한 단계 a_brake 이내).
CK_MODE=all   : 모든 상자를 앎(오라클 — exam_record F1SIM_EXAM_CAP와 같은 판정)
CK_MODE=known : 이번 세션에 이미 한 번 지나간 상자만(완벽한 '지난 바퀴 기억'이 감속으로 쓰였을 때의 상한)
CK_CAP="C,D" (기본 5.5,10). 결정마다 상한이 걸린 비율을 끝에 출력. 인자는 exam_record.py 그대로."""
import os, sys, runpy, atexit
ROOT = os.environ.get("F1SIM_ROOT", "/home/shchon11/F1tenth_E2E")
TOOLS = os.path.join(ROOT, "docs/research/plan-output-2026-11-01/tools")
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(ROOT, "f1sim"))
import torch
import f1sim.learn.plan_policy as PP

CAPV, CAPD = (float(x) for x in os.environ.get("CK_CAP", "5.5,10").split(","))
MODE = os.environ.get("CK_MODE", "known")
assert MODE in ("all", "known"), MODE
_orig = PP.plan_v2
_S = {"n": 0.0, "on": 0.0}


def plan_v2(actor, obs, lim, sample=False, eps=None, cap=None, intent_fix=None):
    from f1sim.learn.plan_rl import box_along
    from f1sim.learn.plan_reward import GoalField
    env, lid = obs.env, obs.lid
    if "goal" not in _S:
        _S["goal"] = GoalField(env.sim.track, env.device)
    if env.procedural is not None:
        ds, live, pos = box_along(env, _S["goal"], lid)
        if "seen" not in _S or _S["seen"].shape != live.shape:
            _S["seen"] = torch.zeros_like(live); _S["prev"] = torch.full_like(ds, float("nan")); _S["pos"] = pos.clone()
        moved = ((pos - _S["pos"]).abs().sum(-1) > 0.05) | ~live
        passed = live & ~moved & (_S["prev"] > 0.0) & (_S["prev"] <= 3.0) & (ds <= 0.0) & (ds > -3.0)
        _S["seen"] = (_S["seen"] & ~moved) | passed
        _S["prev"] = torch.where(live, ds, torch.full_like(ds, float("nan"))); _S["pos"] = pos
        ahead = live & torch.isfinite(ds) & (ds > 0.0) & (ds < CAPD)
        if MODE == "known":
            ahead = ahead & _S["seen"]
        on = ahead.any(1)
        c = torch.where(on, torch.full_like(ds[:, 0], CAPV), torch.full_like(ds[:, 0], float("inf")))
        cap = c if cap is None else torch.minimum(cap, c)
        _S["n"] += float(on.numel()); _S["on"] += float(on.sum())
    return _orig(actor, obs, lim, sample, eps, cap, intent_fix)


PP.plan_v2 = plan_v2


@atexit.register
def _say():
    print(f"[cap_exam] mode {MODE}, cap {CAPV:g} m/s within {CAPD:g} m: capped decisions {100.0 * _S['on'] / max(1.0, _S['n']):.1f} %", flush=True)


sys.argv = [os.path.join(TOOLS, "exam_record.py")] + sys.argv[1:]
runpy.run_path(os.path.join(TOOLS, "exam_record.py"), run_name="__main__")
