"""작은 상자가 지금 스캔 인코더에서 몇 빔·몇 특징에 걸리나 (구조 심사 2026-11-29, 학습 없음).
기록 solo_ideal_s / solo_map에서 상자 중심이 5 m(4.5-5.5) / 8 m(7.5-8.5) 앞, 옆 2 m 안, 맞은 빔 >= 2인 결정을 골라,
그 상자에 맞은 빔만 '상자가 없었다면' 거리(벽만 거리장에서 같은 빔 방향으로 광선)로 바꾼 스캔 3장을 만들고 hs43b u900 인코더에 넣어 비교:
  빔 수(가장 새 스캔), 층마다 바뀐 위치 수(채널 중 최대 |차| > 1e-3), 256 특징 중 |차| > 0.1 x 그 특징의 표준편차인 수,
  ||차|| / (같은 자리 차의 0.1 s 사이 특징 변화 ||f_t - f_t-1|| 중앙값)
결과: /data/pm-arch-review-2026-11-29/box_feat.json"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geo import Field, fp_table
from probe_models import ScanEncoderSame

D = "/data/pm-arch-review-2026-11-29"
dev = torch.device("cuda")
ck = torch.load("/home/shchon11/f1sim_runs/pick_hs43b_u900/state_latest.pt", map_location="cpu", weights_only=False)
enc = ScanEncoderSame(3).to(dev)
enc.load_state_dict({k[4:]: v for k, v in ck["actor"].items() if k.startswith("enc.")}); enc.eval()
RF = []
rf, js = 1, 1
for m in enc.conv:
    if isinstance(m, torch.nn.Conv1d):
        rf = rf + (m.kernel_size[0] - 1) * js; js *= m.stride[0]; RF.append((rf, js))
res = {"receptive_field_beams_and_stride_per_layer": RF}
out = {5: [], 8: []}
for r in ("solo_ideal_s", "solo_map"):
    z = np.load(f"{D}/{r}.npz", allow_pickle=True); zs = np.load(f"{D}/{r}_scan.npz"); L = np.load(f"{D}/lab_{r}.npz")
    F = Field(z, device=dev)
    sc = torch.tensor(zs["scan"], device=dev).float()
    ang = torch.tensor(zs["angles"], device=dev).float(); mount = torch.tensor(zs["mount"], device=dev).float()
    st = torch.tensor(z["st"], device=dev).float()
    sid = torch.tensor(z["sid"], device=dev).long(); bp = torch.tensor(z["pose"], device=dev).float()
    keep = (sid >= 0).any(0).any(0); sid, bp = sid[..., keep], bp[:, :, keep]
    fpt = fp_table(z).to(dev)
    ctr = L["box_ctr"]; nball = L["box_nb_all"]; ok = L["ok"]
    T, B = ok.shape
    rng = np.random.default_rng(0)
    for dist in (5, 8):
        sel = (ctr[..., 0] >= dist - 0.5) & (ctr[..., 0] < dist + 0.5) & (np.abs(ctr[..., 1]) <= 2.0) & (nball >= 2) & ok[..., None]
        tt, bb, jj = np.nonzero(sel)
        pick = rng.choice(len(tt), min(400, len(tt)), replace=False)
        for i in pick:
            t, b, j = int(tt[i]), int(bb[i]), int(jj[i])
            x0 = torch.stack([sc[t - k, b] for k in range(3)], 0)           # (3, n) /10
            x1 = x0.clone()
            nb_new = 0
            for k in range(3):
                P = st[t - k, b]; yaw = P[2] + mount[b, 2] + ang
                sx = P[0] + mount[b, 0] * torch.cos(P[2]) - mount[b, 1] * torch.sin(P[2])
                sy = P[1] + mount[b, 0] * torch.sin(P[2]) + mount[b, 1] * torch.cos(P[2])
                rr = x0[k] * 10.0
                ex, ey = sx + rr * torch.cos(yaw), sy + rr * torch.sin(yaw)
                bx = bp[t - k, b, j]; fp = fpt[sid[t - k, b, j].clamp_min(0)]
                hl, hw = fp[:, 0].abs().max(), fp[:, 1].abs().max()
                dx, dy = ex - bx[0], ey - bx[1]
                lx = dx * torch.cos(bx[2]) + dy * torch.sin(bx[2]); ly = -dx * torch.sin(bx[2]) + dy * torch.cos(bx[2])
                on = (lx.abs() <= hl + 0.06) & (ly.abs() <= hw + 0.06) & (rr < 9.99)
                if k == 0:
                    nb_new = int(on.sum())
                if on.any():
                    p0 = torch.stack([sx.expand(int(on.sum())), sy.expand(int(on.sum()))], -1)
                    u = torch.stack([torch.cos(yaw[on]), torch.sin(yaw[on])], -1)
                    x1[k, on] = (F.ray(p0, u, 10.0) / 10.0).clamp(max=1.0)
            prev = torch.stack([sc[t - 1 - k, b] for k in range(3)], 0)
            with torch.no_grad():
                acts0, acts1, h0, h1 = [], [], x0[None], x1[None]
                for m in enc.conv:
                    h0, h1 = m(h0), m(h1)
                    if isinstance(m, torch.nn.ReLU):
                        acts0.append(h0); acts1.append(h1)
                f0, f1 = enc.fc(h0), enc.fc(h1); fp_ = enc(prev[None])
            pos = [int(((a0 - a1).abs().amax(1) > 1e-3).sum()) for a0, a1 in zip(acts0, acts1)]
            out[dist].append(dict(nb=nb_new, pos=pos, df=(f0 - f1)[0].cpu().numpy(), dstep=float((f0 - fp_).norm()), rec=r))
# feature std over the records' features
fstd = np.concatenate([np.load(f"{D}/{r}_mem.npz")["feat"][::10, :, :256].reshape(-1, 256).astype(np.float32) for r in ("solo_ideal_s", "solo_map")]).std(0) + 1e-6
for dist in (5, 8):
    o = out[dist]
    nb = np.array([x["nb"] for x in o]); pos = np.array([x["pos"] for x in o]); df = np.stack([x["df"] for x in o])
    dstep = np.array([x["dstep"] for x in o])
    nfeat = (np.abs(df) > 0.1 * fstd).sum(1); nfeat3 = (np.abs(df) > 0.3 * fstd).sum(1)
    ratio = np.linalg.norm(df, axis=1) / np.median(dstep)
    res[f"{dist}m"] = {"n": len(o), "beams_med": float(np.median(nb)), "beams_p10_p90": [float(np.percentile(nb, 10)), float(np.percentile(nb, 90))],
                       "changed_positions_per_layer_med": [float(np.median(pos[:, i])) for i in range(pos.shape[1])],
                       "layer_lengths": [int(a.shape[-1]) for a in acts0],
                       "features_changed_gt_0.1sd_med": float(np.median(nfeat)), "features_changed_gt_0.3sd_med": float(np.median(nfeat3)),
                       "dnorm_over_step_med": float(np.median(ratio)), "dnorm_over_step_p10_p90": [float(np.percentile(ratio, 10)), float(np.percentile(ratio, 90))]}
    print(dist, json.dumps(res[f"{dist}m"]), flush=True)
json.dump(res, open(f"{D}/box_feat.json", "w"), indent=1)
print("RF", RF)
