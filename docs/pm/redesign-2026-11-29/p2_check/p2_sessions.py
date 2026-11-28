"""P2 반증 2단계: 대회 형식 세션 기록(exam_record.py npz)을 세션 단위 사건표로 줄인다.

세션마다: 날아가는 바퀴(첫 출발선 통과부터)의 끝 시각과 바퀴 시간, 결정마다 새 접촉(벽/상자, 약하게 포함·세게),
접촉 세기(held severity, m/s), 상자 통과 시각(차 중심이 상자 중심 2 m 안에 든 구간의 가장 가까운 결정; 60 s 전, 상자가 살아 있을 때 --
ideal-collisions events.py의 '만남'과 같은 정의, 상자 중심은 그 보고서의 사건표 events_ideal.json에서 배치별로).
출력: p2_sessions.npz(dict of object arrays). 읽기만, CPU만."""
import os
import sys
import json
import numpy as np

sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
from f1sim.compbench.score import new_counts, progress, first_crossing, laps_from_progress  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
DATA = "/data/pm-p2-check-2026-11-29"          # 중간 자료(큰 배열)는 저장소 밖에
C = "/data/pm-audit-2026-11-28/C_rec"
ACE = "/data/pm-dodge-signal-2026-11-28/ace"
DS = "/data/pm-dodge-signal-2026-11-28"
CB = "/data/compbench/raw/dev-1.0.0/qual"
RECS = {
    # (정책, 조건, 시드) -> 파일
    ("hs43b", "ideal", 20261112): f"{C}/solo_hs43b900_ideal.npz",
    ("hs43b", "ideal", 20261128): f"{ACE}/seed_hs43b_u900_20261128.npz",
    ("hs43b", "ideal", 20261201): f"{ACE}/seed_hs43b_u900_20261201.npz",
    ("hs43b", "ideal", 1): f"{ACE}/seed_hs43b_u900_1.npz",
    ("scan31b", "ideal", 20261112): f"{C}/solo_scan31b475_ideal.npz",
    ("scan31b", "ideal", 20261128): f"{ACE}/seed_scan31b_u475_20261128.npz",
    ("scan31b", "ideal", 20261201): f"{ACE}/seed_scan31b_u475_20261201.npz",
    ("scan31b", "ideal", 1): f"{ACE}/seed_scan31b_u475_1.npz",
    ("hs43b", "capall", 20261112): f"{DS}/e3_hs43b_u900_capall.npz",
    ("hs43b", "capknown", 20261112): f"{DS}/e3_hs43b_u900_capknown.npz",
    ("scan31b", "capall", 20261112): f"{DS}/e3_scan31b_u475_capall.npz",
    ("scan31b", "capknown", 20261112): f"{DS}/e3_scan31b_u475_capknown.npz",
    ("hs43b", "real", 20261112): f"{CB}/real/hs43b_u900/k26scan_s20261112.npz",
    ("scan31b", "real", 20261112): f"{CB}/real/scan31b_u475/k26scan_s20261112.npz",
    ("scan31b", "real", 20261113): f"{CB}/real/scan31b_u475/k26scan_s20261113.npz",
    ("scan31b", "real", 20261114): f"{CB}/real/scan31b_u475/k26scan_s20261114.npz",
    ("oct", "real", 20261112): f"{CB}/real/oct/k26scan_s20261112.npz",
    ("oct", "stress", 20261112): f"{CB}/stress/oct/k26scan_s20261112.npz",
    ("hs43b", "stress", 20261112): f"{CB}/stress/hs43b_u900/k26scan_s20261112.npz",
    ("scan31b", "stress", 20261112): f"{CB}/stress/scan31b_u475/k26scan_s20261112.npz",
}
EVJ = json.load(open("/data/pm-ideal-collisions-2026-11-28/events_ideal.json"))
# box centres per (layout = b % 64, slot j) from the encounter table (both policies' C records, same bank)
CEN = {}
for lab in ("hs43b", "scan31b"):
    for e in EVJ[lab]["enc"]:
        CEN.setdefault((e["b"] % 64, e["j"]), (e["cx"], e["cy"]))
NEAR = 2.0


def passes(st, b, rm_k, live):
    """box pass decisions of session b before rm_k: runs of car-centre within NEAR of a box centre -> argmin"""
    out = []
    for (lay, j), (cx, cy) in CEN.items():
        if lay != b % 64 or not live[j]:
            continue
        d = np.hypot(st[:rm_k, b, 0] - cx, st[:rm_k, b, 1] - cy)
        idx = np.nonzero(d < NEAR)[0]
        if not len(idx):
            continue
        for r in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1):
            out.append((int(r[np.argmin(d[r])]), j))
    return sorted(out)


S = {}
for key, fn in RECS.items():
    if not os.path.exists(fn):
        print("없음", key, fn); continue
    z = np.load(fn, allow_pickle=False)
    dt = float(z["dt"]); rs = z["rs"].astype(bool); T, B = rs.shape
    rm_k = int(round(float(z["rm_t"]) / dt))
    tid = z["tid"][0].astype(int); L = z["lapL"][tid].astype(float)
    st = z["st"].astype(np.float32)
    d = new_counts(z["cnt"].astype(np.float32), rs)               # (T, B, 6)
    held = z["held"][:T, :, 3].astype(np.float32) if "held" in z.files else np.zeros((T, B), np.float32)
    P = progress(z["rem"], L)
    sid = z["sid"]                                                  # (T+1?, B, slots)
    rows = []
    for b in range(B):
        k0 = first_crossing(z["rem"][:, b], L[b])
        laps, lt = laps_from_progress(k0, P[:, b], L[b], dt)
        # lap end times [s] (interpolated), from the marks: start k0*dt then cumulative lap times
        ends = (k0 * dt + np.cumsum(lt)) if lt else np.zeros(0)
        live = (sid[0, b] >= 0) if sid.ndim == 3 else np.ones(8, bool)
        ps = passes(st, b, rm_k, live)
        rows.append(dict(
            b=b, layout=b % 64, L=float(L[b]), t_first=(k0 * dt) if k0 is not None else np.nan,
            lap_end=np.asarray(ends, float), lap_t=np.asarray(lt, float),
            on=d[:, b, :].astype(np.int8), sev=held[:, b], prog=np.diff(P[:, b]).astype(np.float32),
            v=np.abs(st[:T, b, 3]).astype(np.float32),
            pass_k=np.array([p[0] for p in ps], int), pass_j=np.array([p[1] for p in ps], int),
            rs=bool(rs[:, b].any())))
    S[key] = dict(rows=rows, dt=dt, rm_k=rm_k, T=T, name=str(z["name"]), file=fn)
    nl = np.array([len(r["lap_t"]) for r in rows]); npss = np.array([len(r["pass_k"]) for r in rows])
    hb = sum(int(r["on"][:, 4].sum()) for r in rows); ab = sum(int(r["on"][:, 1].sum()) for r in rows)
    hw = sum(int(r["on"][:, 3].sum()) for r in rows); aw = sum(int(r["on"][:, 0].sum()) for r in rows)
    print(f"{key}: 세션 {B}, 바퀴 중앙 {np.median(nl):.0f}, 바퀴 시간 중앙 {np.median(np.concatenate([r['lap_t'] for r in rows])):.2f} s, "
          f"통과/세션 {npss.mean():.1f}, 상자 접촉 약포함 {ab} 세게 {hb}, 벽 약포함 {aw} 세게 {hw}, 다시출발 {int(rs.any(0).sum())}", flush=True)
np.save(os.path.join(DATA, "p2_sessions.npy"), S, allow_pickle=True)
print("저장 p2_sessions.npy")
