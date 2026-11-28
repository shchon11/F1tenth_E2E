"""같은 정책·같은 갈래의 clone_lab 기록 여러 개(시드만 다름)를 사건 축으로 이어 붙임. 인자: 출력.npz 입력.npz ..."""
import sys
import numpy as np

out, ins = sys.argv[1], sys.argv[2:]
Ds = [dict(np.load(f, allow_pickle=True)) for f in ins]
assert all(list(d["arms"]) == list(Ds[0]["arms"]) for d in Ds), "arms differ"
P = dict(Ds[0])
for k, v in Ds[0].items():
    if isinstance(v, np.ndarray) and v.ndim >= 1 and k not in ("arms", "lapL", "car", "meta_cols") and v.shape[0] == Ds[0]["meta"].shape[0]:
        P[k] = np.concatenate([d[k] for d in Ds], 0)
P["pooled_from"] = np.array(ins)
np.savez_compressed(out, **P)
print(f"pooled {[d['meta'].shape[0] for d in Ds]} -> {P['meta'].shape[0]} events: {out}")
