"""무효 LiDAR 빔 처리 -- 탑재 노드(실차)와 학습 환경이 **같은 함수**를 쓰도록 한 곳에 둔 순수 함수 (2026-11-30).

무효 = 값이 유한하지 않음, `range_min`보다 가까움, `invalid_above`(30 m)보다 멂. 실차의 urg_node(UST-10LX)는 응답이 없는 빔을
65.533으로 내보낸다. (11-30 정정: '차체·마운트에 가린 빔 58개가 늘 무효'는 정지 측정 장소의 장면이었다 -- 주행 bag에서는 그 구간도
0.6~3.8 %만 무효. 주행 중 무효는 대부분 먼 곳 무반사)

채우는 방식 (`mode`):
  "max"     무효 빔 = `range_max`. **지금까지 정책 입력이 무효값을 다룬 방식과 같다**: 입력은 거리 / range_max 를 [0, 1]로 자르므로
            65.533 이 1.0(= 최대 거리)이 되었다. 학습한 정책들은 모두 이 입력을 보고 배웠다. 주행 중 무효는 대부분 먼 곳
            무반사라 '최대 거리'가 그 뜻에도 맞다. 기본값.
  "interp"  빔 번호를 따라 양쪽 가장 가까운 유효 빔 사이 선형 보간(끝은 가까운 쪽 값, 유효 빔이 하나도 없으면 range_max).
            빔 하나짜리 누락에는 실제 벽에 가깝지만, 15° 넘는 가림 구간에서는 두 벽 점을 잇는 없는 벽을 만든다(모퉁이) -- 선택만 둠.
numpy 배열과 torch 텐서를 모두 받는다 (마지막 축 = 빔)."""
from __future__ import annotations

#: [m] 이보다 먼 값은 응답 없음 (urg_node 65.533, 일부 드라이버 inf)
INVALID_ABOVE = 30.0


def _is_torch(x) -> bool:
    return type(x).__module__.startswith("torch")


def invalid_mask(r, range_min: float = 0.02, invalid_above: float = INVALID_ABOVE):
    """무효 빔 (r와 같은 모양의 bool)"""
    if _is_torch(r):
        import torch
        return ~torch.isfinite(r) | (r < range_min) | (r > invalid_above)
    import numpy as np
    r = np.asarray(r)
    with np.errstate(invalid="ignore"):
        return ~np.isfinite(r) | (r < range_min) | (r > invalid_above)


def fill_invalid(r, invalid=None, range_max: float = 10.0, mode: str = "max", range_min: float = 0.02):
    """무효 빔을 채운 새 배열/텐서 (r는 바꾸지 않음). `invalid` 없으면 `invalid_mask(r)`"""
    if invalid is None:
        invalid = invalid_mask(r, range_min)
    if mode not in ("max", "interp"):
        raise ValueError(f"fill mode {mode!r}: 'max' or 'interp'")
    if _is_torch(r):
        import torch
        if mode == "max":
            return torch.where(invalid, torch.full_like(r, float(range_max)), r)
        n = r.shape[-1]
        idx = torch.arange(n, device=r.device).expand_as(r)
        valid = ~invalid
        prev = torch.where(valid, idx, torch.full_like(idx, -1)).cummax(-1).values
        nxt = torch.where(valid, idx, torch.full_like(idx, n)).flip(-1).cummin(-1).values.flip(-1)
        has_p, has_n = prev >= 0, nxt < n
        rp = torch.gather(r, -1, prev.clamp(0, n - 1)); rn = torch.gather(r, -1, nxt.clamp(0, n - 1))
        w = (idx - prev).to(r.dtype) / (nxt - prev).clamp_min(1).to(r.dtype)
        mid = rp + (rn - rp) * w
        fill = torch.where(has_p & has_n, mid, torch.where(has_p, rp, torch.where(has_n, rn, torch.full_like(r, float(range_max)))))
        return torch.where(valid, r, fill)
    import numpy as np
    r = np.asarray(r, dtype=float)
    invalid = np.asarray(invalid, dtype=bool)
    if mode == "max":
        return np.where(invalid, float(range_max), r)
    out = r.copy()
    for row in np.ndindex(r.shape[:-1]):
        v = ~invalid[row]
        if not v.any():
            out[row] = float(range_max)
            continue
        k = np.arange(r.shape[-1])
        out[row][~v] = np.interp(k[~v], k[v], r[row][v])
    return out
