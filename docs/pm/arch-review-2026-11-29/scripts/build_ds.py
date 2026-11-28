"""기록 하나 -> 진단용 지도학습의 정답표 (구조 심사 2026-11-29). 학습 없음, CPU.
인자: 기록 이름 (예: solo_ideal_s) [kind solo|race]
읽음: /data/pm-arch-review-2026-11-29/<이름>.npz, _scan.npz
씀:   /data/pm-arch-review-2026-11-29/lab_<이름>.npz  (모두 (T, B, ...) ; 차 기준 틀 = 결정 시각의 무게중심, x 앞 y 왼쪽)
  상자 (solo): 거리 칸 d = 2/4/6/8 m (중심 x가 d-1..d+1, |y| <= 2.5, 그 상자에 맞은 빔 >= 2) 의 가장 가까운 상자 하나:
    box_on[d], box_xn[d] 가까운 면 x, box_yl[d] 왼쪽 끝 y, box_yr[d] 오른쪽 끝 y, box_nb[d] 맞은 빔 수
  벽 (벽만, 상자 제외 거리장): wall_l0 / wall_r0 지금 자리 옆 여유, wall_fwd 앞으로 벽까지(LiDAR에서, 10 m에서 자름),
    실제로 달린 길을 따라 s = 2/4/6/8 m 지점: path_w[s] 폭(왼+오른 여유), path_k[s] 곡률(s-1..s+1 m의 방향 변화 / 2 m),
    path_wmin 0..8 m 의 최소 폭, path_ok[s]
  상대 차 (race): opp_on (10 m 안 + 차에 맞은 빔 >= 2), opp_xy 지금 상대 위치, opp_v 상대 속도(우리 틀), opp_f5 0.5 s 뒤 상대 위치(지금 틀),
    opp_ok5, opp_nb"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geo import Field, to_frame, box_corners, fp_table

torch.set_num_threads(int(os.environ.get("NT", "4")))
D = "/data/pm-arch-review-2026-11-29"
name = sys.argv[1]
kind = sys.argv[2] if len(sys.argv) > 2 else ("race" if name.startswith("race") else "solo")
z = np.load(f"{D}/{name}.npz", allow_pickle=True)
zs = np.load(f"{D}/{name}_scan.npz")
t0 = time.time()
F = Field(z)
st = torch.tensor(z["st"]).float()                      # (T+1, B, 4) x y yaw vx
T, B = z["rs"].shape
scan = torch.tensor(zs["scan"]).float() * float(zs["range_max"])   # (T, B, n) [m]
typ = torch.tensor(zs["typ"])
ang = torch.tensor(zs["angles"]).float()
mount = torch.tensor(zs["mount"]).float()               # (B, 3)
ego = torch.tensor(zs["ego"]).float()                   # (T, B, 3) vx vy r
rs = torch.tensor(z["rs"])
print(name, kind, "T", T, "B", B, "beams", ang.numel(), flush=True)
out = {}

# restarts: a decision is usable if no restart in the 12 decisions before it (the scan stack, the memory)
rs_cum = torch.cumsum(rs.float(), 0)
okhist = torch.ones(T, B, dtype=torch.bool)
okhist[12:] = (rs_cum[12:] - rs_cum[:-12]) == 0
okhist[:12] = False
out["ok"] = okhist.numpy()

pose = st[:T, :, :3]
# --- walls: clearances to the side at the car, forward free distance from the scanner
c, s_ = torch.cos(pose[..., 2]), torch.sin(pose[..., 2])
left = torch.stack([-s_, c], -1); fwd = torch.stack([c, s_], -1)
out["wall_l0"] = F.ray(pose[..., :2], left, 4.0).numpy()
out["wall_r0"] = F.ray(pose[..., :2], -left, 4.0).numpy()
sens = pose[..., :2] + mount[None, :, 0:1] * fwd + mount[None, :, 1:2] * left
out["wall_fwd"] = F.ray(sens, fwd, 10.0).numpy()
print("walls now", f"{time.time() - t0:.0f} s", flush=True)

# --- the driven path ahead: arc length along st (positions every decision), up to 30 decisions (3 s)
K = 30
P = st[:, :, :2]
seg = (P[1:] - P[:-1]).norm(dim=-1)                     # (T, B) metres covered during decision t
seg = torch.where(rs.bool(), torch.zeros_like(seg), seg)
S_CHK = [2.0, 4.0, 6.0, 8.0]
pw = np.full((len(S_CHK), T, B), np.nan, np.float32); pk = np.full((len(S_CHK), T, B), np.nan, np.float32)
wmin = np.full((T, B), np.nan, np.float32)
segp = torch.cat([seg, torch.zeros(K, B)], 0)
rsp = torch.cat([rs.float(), torch.ones(K, B)], 0)
cum = torch.zeros(T, B, K + 1)
bad = torch.zeros(T, B, K + 1, dtype=torch.bool)
for k in range(1, K + 1):
    cum[:, :, k] = cum[:, :, k - 1] + segp[k - 1:k - 1 + T]
    bad[:, :, k] = bad[:, :, k - 1] | (rsp[k - 1:k - 1 + T] > 0)
stp = torch.cat([st, st[-1:].expand(K, -1, -1)], 0)


def pose_at(sq):
    """the driven path's pose at arc length sq (T, B) ahead: (T, B, 3) world, ok"""
    idx = torch.searchsorted(cum.contiguous(), sq[..., None].contiguous())[..., 0].clamp(1, K)     # first k with cum >= sq
    c1 = cum.gather(2, idx[..., None])[..., 0]; c0 = cum.gather(2, (idx - 1)[..., None])[..., 0]
    w = ((sq - c0) / (c1 - c0).clamp_min(1e-6)).clamp(0, 1)
    tt = torch.arange(T)[:, None].expand(T, B)
    bb = torch.arange(B)[None, :].expand(T, B)
    p0 = stp[tt + idx - 1, bb, :3]; p1 = stp[tt + idx, bb, :3]
    dyaw = torch.atan2(torch.sin(p1[..., 2] - p0[..., 2]), torch.cos(p1[..., 2] - p0[..., 2]))
    p = torch.stack([p0[..., 0] + w * (p1[..., 0] - p0[..., 0]), p0[..., 1] + w * (p1[..., 1] - p0[..., 1]), p0[..., 2] + w * dyaw], -1)
    ok = (cum[..., K] >= sq) & ~bad.gather(2, idx[..., None])[..., 0] & (tt + idx < T)
    return p, ok


def width_at(p):
    c, s_ = torch.cos(p[..., 2]), torch.sin(p[..., 2]); lf = torch.stack([-s_, c], -1)
    return F.ray(p[..., :2], lf, 4.0) + F.ray(p[..., :2], -lf, 4.0)


wl = []
okall = torch.ones(T, B, dtype=torch.bool)
for sq in np.arange(0.0, 8.01, 1.0):
    p, ok = pose_at(torch.full((T, B), float(sq)))
    wl.append(width_at(p)); okall &= ok
wmin = torch.stack(wl, 0).min(0)[0]
out["path_wmin"] = torch.where(okall, wmin, torch.full_like(wmin, float("nan"))).numpy()
for i, sq in enumerate(S_CHK):
    p, ok = pose_at(torch.full((T, B), sq))
    pa, oka = pose_at(torch.full((T, B), sq - 1.0)); pb, okb = pose_at(torch.full((T, B), sq + 1.0))
    w = width_at(p)
    dpsi = torch.atan2(torch.sin(pb[..., 2] - pa[..., 2]), torch.cos(pb[..., 2] - pa[..., 2])) / 2.0
    okk = ok & oka & okb
    pw[i] = torch.where(ok, w, torch.full_like(w, float("nan"))).numpy()
    pk[i] = torch.where(okk, dpsi, torch.full_like(dpsi, float("nan"))).numpy()
out["path_w"] = pw; out["path_k"] = pk
print("path", f"{time.time() - t0:.0f} s", flush=True)

# beam end points in the world (T, B, n, 2)
yaw_b = pose[..., 2:3] + mount[None, :, 2:3] + ang[None, None, :]
ret = scan < float(zs["range_max"]) - 0.01
ex = sens[..., 0:1] + scan * torch.cos(yaw_b); ey = sens[..., 1:2] + scan * torch.sin(yaw_b)

if kind == "solo":
    fpt = fp_table(z)
    sid = torch.tensor(z["sid"][:T]).long(); bp = torch.tensor(z["pose"][:T]).float()     # (T, B, S), (T, B, S, 3)
    keep = (sid >= 0).any(0).any(0)                                    # only the slots that ever hold a box
    sid, bp = sid[..., keep], bp[:, :, keep]
    S = sid.shape[2]
    live = sid >= 0
    print("box slots used", S, flush=True)
    fp = fpt[sid.clamp_min(0)]                                         # (T, B, S, 4, 2)
    hl = fp[..., 0].abs().amax(-1); hw = fp[..., 1].abs().amax(-1)       # half sizes
    cw = box_corners(bp, fp)                                           # (T, B, S, 4, 2)
    cc = to_frame(cw, pose[:, :, None, None, :].expand(-1, -1, S, 4, -1))
    ctr = to_frame(bp[..., :2], pose[:, :, None, :].expand(-1, -1, S, -1))
    nb = torch.zeros(T, B, S)
    TOL = 0.06
    for t in range(0, T, 25):
        sl = slice(t, t + 25)
        bx = bp[sl][:, :, :, None, :]                                  # (t, B, S, 1, 3)
        dx = ex[sl][:, :, None, :] - bx[..., 0]; dy = ey[sl][:, :, None, :] - bx[..., 1]
        cb, sb = torch.cos(bx[..., 2]), torch.sin(bx[..., 2])
        lx = dx * cb + dy * sb; ly = -dx * sb + dy * cb
        inside = (lx.abs() <= hl[sl][..., None] + TOL) & (ly.abs() <= hw[sl][..., None] + TOL) & ret[sl][:, :, None, :] & live[sl][..., None]
        nb[sl] = inside.float().sum(-1)
    out["box_nb_all"] = nb.numpy().astype(np.int16); out["box_ctr"] = ctr.numpy(); out["box_live"] = live.numpy()
    for d in (2, 4, 6, 8):
        cand = live & (ctr[..., 0] >= d - 1) & (ctr[..., 0] < d + 1) & (ctr[..., 1].abs() <= 2.5) & (nb >= 2)
        key = torch.where(cand, ctr[..., 0], torch.full_like(ctr[..., 0], 1e9))
        j = key.argmin(-1)
        on = cand.any(-1)
        g = lambda a: a.gather(2, j[..., None])[..., 0]
        out[f"box_on{d}"] = on.numpy()
        out[f"box_xn{d}"] = g(cc[..., 0].amin(-1)).numpy(); out[f"box_yl{d}"] = g(cc[..., 1].amax(-1)).numpy()
        out[f"box_yr{d}"] = g(cc[..., 1].amin(-1)).numpy(); out[f"box_nb{d}"] = g(nb).numpy()
        out[f"box_j{d}"] = j.numpy().astype(np.int8)
        print(f"box bin {d} m: present {on.float().mean():.3f}, beams median {float(g(nb)[on].median()) if on.any() else 0}", flush=True)
else:
    op = torch.tensor(z["op"]).float()                         # (T+1, B, 4) x y yaw v
    on = torch.tensor(z["on"])
    ors = torch.tensor(z["ors"]) if "ors" in z.files else torch.zeros(T, B, dtype=torch.bool)
    nbc = (typ == 4).sum(-1)
    rel = to_frame(op[:T, :, :2], pose)
    dist = rel.norm(dim=-1)
    out["opp_on"] = (on[:T] & (dist <= 10.0) & (nbc >= 2)).numpy()
    out["opp_nb"] = nbc.numpy().astype(np.int16)
    out["opp_near"] = (on[:T] & (dist <= 12.0)).numpy()
    out["opp_xy"] = rel.numpy()
    vo = torch.stack([op[:T, :, 3] * torch.cos(op[:T, :, 2]), op[:T, :, 3] * torch.sin(op[:T, :, 2])], -1)
    ce, se = torch.cos(pose[..., 2]), torch.sin(pose[..., 2])
    ve = torch.stack([ego[..., 0] * ce - ego[..., 1] * se, ego[..., 0] * se + ego[..., 1] * ce], -1)
    dv = vo - ve
    out["opp_v"] = torch.stack([dv[..., 0] * ce + dv[..., 1] * se, -dv[..., 0] * se + dv[..., 1] * ce], -1).numpy()
    out["opp_dyaw"] = torch.atan2(torch.sin(op[:T, :, 2] - pose[..., 2]), torch.cos(op[:T, :, 2] - pose[..., 2])).numpy()
    f5 = torch.cat([op[5:], op[-1:].expand(4, -1, -1)], 0)[:T]
    out["opp_f5"] = to_frame(f5[..., :2], pose).numpy()
    orsp = torch.cat([ors.float(), torch.ones(5, B)], 0); rsp5 = torch.cat([rs.float(), torch.ones(5, B)], 0)
    bad5 = torch.zeros(T, B, dtype=torch.bool)
    for k in range(5):
        bad5 |= (orsp[k:k + T] > 0) | (rsp5[k:k + T] > 0)
    out["opp_ok5"] = (~bad5 & torch.cat([on[5:T + 1], torch.zeros(4, B, dtype=torch.bool)], 0)[:T]).numpy()
    print(f"opp present {out['opp_on'].mean():.3f}", flush=True)
np.savez_compressed(f"{D}/lab_{name}.npz", **out)
print("saved", f"{D}/lab_{name}.npz", f"{time.time() - t0:.0f} s", flush=True)
