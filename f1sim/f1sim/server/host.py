"""기준선 드라이버(Follow-the-Gap, HYU_WS)의 바탕 저장 파일(새로 받은 저장소에서도 달리게, 4차 정리 '새 저장소').

실행기(`viewer/sim_worker`)는 어떤 드라이버든 학습된 정책의 저장 파일 하나를 바탕으로 세션을 만든다: 그 파일의 계약(빔 수·스캔
장수·결정 주기·추종기 설정·LiDAR 장착 자리)으로 시뮬과 관측을 짓는다. 기준선은 정책을 돌리지 않고(`policy_idle`) 자기 명령으로
달리므로 가중치는 쓰지 않는다. 지금까지는 바탕으로 scan31b u475 저장 파일(`host_checkpoint`)이 있어야 했다 -> 새 저장소에서는
기준선도 달리지 못했다.

여기서는 그 파일이 없으면 `library/baselines/host_contract.json`(그 저장 파일의 format·beams·priv_dim·args·world, 가중치 없음)으로
같은 계약의 바탕 파일을 만든다: 정책 모양은 그 계약으로 짓고 가중치는 고정 씨앗의 무작위 값. `<DATA>/cache/host/`에 한 번 만들어 둔다.
원래 파일이 있으면 그것을 그대로 쓴다(이 PC의 결과는 바뀌지 않음).
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Optional

from .library import DATA_ROOT, LIBRARY

CONTRACT = os.path.join(LIBRARY, "baselines", "host_contract.json")
CACHE = os.path.join(DATA_ROOT, "cache", "host")


def _expand(x):
    """계약 안의 '~/' 경로를 이 PC의 홈으로(원래 파일과 같은 값이 되게)."""
    if isinstance(x, str) and x.startswith("~/"):
        return os.path.expanduser(x)
    if isinstance(x, dict):
        return {k: _expand(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_expand(v) for v in x]
    return x


def resolve(path: Optional[str], contract: str = CONTRACT, cache: str = CACHE) -> str:
    """기준선의 바탕 저장 파일: 드라이버 파일의 host_checkpoint가 있으면 그것, 없으면 계약으로 만든 파일."""
    p = os.path.expanduser(path or "")
    if p and os.path.isfile(p):
        return p
    return synthesize(contract, cache)


def synthesize(contract: str = CONTRACT, cache: str = CACHE) -> str:
    with open(contract, encoding="utf-8") as f:
        c = json.load(f)
    key = hashlib.sha1(json.dumps({k: c[k] for k in ("format", "beams", "priv_dim", "args", "world")},
                                  sort_keys=True).encode()).hexdigest()[:12]
    out = os.path.join(cache, f"plan_host_{key}.pt")
    if os.path.isfile(out):
        return out
    import torch
    from ..learn import plan_policy as PP
    ck = {"format": c["format"], "beams": int(c["beams"]), "priv_dim": int(c["priv_dim"]), "args": _expand(c["args"]),
          "world": _expand(c["world"]), "update": 0, "host": True, "actor": {}}
    # 정책 모양 = 저장 파일을 읽는 함수(load_actor2)가 이 계약으로 짓는 것 그대로(가중치만 고정 씨앗의 무작위)
    orig = PP.Actor2.load_state_dict
    rng = torch.random.get_rng_state()
    try:
        torch.manual_seed(0)
        PP.Actor2.load_state_dict = lambda self, sd, strict=True, assign=False: None
        actor = PP.load_actor2(ck, "cpu", check_mount=False)
    finally:
        PP.Actor2.load_state_dict = orig
        torch.random.set_rng_state(rng)
    ck["actor"] = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    PP.load_actor2(ck, "cpu", check_mount=False)           # 실행기와 같은 길로 다시 읽힘(엄격한 가중치 맞춤)
    os.makedirs(cache, exist_ok=True)
    tmp = f"{out}.{os.getpid()}.tmp"
    torch.save(ck, tmp)
    os.replace(tmp, out)
    print(f"TENTH_HOST_CHECKPOINT {out}", flush=True)
    return out
