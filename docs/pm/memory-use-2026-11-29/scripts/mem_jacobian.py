"""3번 질문: 학습된 GRU에서 기울기가 한 바퀴를 거슬러 가는가 (학습 없음, 기록된 입력 열 위에서 선형화).

접근 순간 t* = 같은 상자의 다음 만남에서 상자가 트랙 따라 8 m 앞이 된 첫 결정(mem_probe.py B와 같음). 그 앞 K=150결정의 기록된 GRU 입력
f_s(스캔 부호 + 정규화 상태 292)와 기록된 기억 h_s를 써서:
  A_s = ∂h_s/∂h_{s-1} (128x128), B_s = ∂h_s/∂f_s (128x292)  (기록된 점에서의 야코비안, GRU 식을 그대로 다시 씀 -- actor.gru와 일치 확인)
  P_k = ∂h_t*/∂h_{t*-k} = A_t* ... A_{t*-k+1}:  최대 특잇값 ‖P_k‖₂, 평균 크기 ‖P_k‖_F/√128
  c = ∂μ_t*/∂h_t* (μ = 계획 출력의 tanh 전 평균; #0 첫 단계 조향, #10 첫 단계 속도 = 강화학습이 확률을 매기는 두 행동)
  g_k = ‖∂μ_t*/∂f_{t*-k}‖ = ‖c P_k B_{t*-k}‖ (k=0은 trunk로 바로 가는 길 포함)
비선형 바꿔치기: t*-k의 기억을 (a) 0으로, (b) 다른 세션이 같은 자리(트랙 따라 ±0.3 m)에 있을 때의 기억으로 바꾸고 기록된 입력으로 t*까지
다시 돌려 μ_t*가 얼마나 바뀌나 -> 탐색 표준편차(조향 0.3, 속도 0.4; tanh 전)와 비교.
기준(학습 시작 시점): 같은 크기의 새 GRU(PyTorch 기본 초기화) / 오래 유지 초기화(keep 0.1..30 s, 로그 고르게)를 같은 입력에.
인자: out_prefix ckpt rec.npz enc.json enc라벨 [N_SAMPLES=256]"""
import os, sys, json, math
import numpy as np
import torch
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/f1sim")
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/docs/research/plan-output-2026-11-01/tools")
from f1sim.learn.plan_policy import load_actor2  # noqa: E402
from rec_lib import along_track  # noqa: E402
from torch.func import jacrev, vmap  # noqa: E402

dev = torch.device(os.environ.get("DEV", "cpu"))
torch.set_num_threads(int(os.environ.get("NTH", "6")))
K = 150
SIG = {0: 0.3, 10: 0.4}
rng = np.random.default_rng(3)


def gru_fn(W):
    Wih, Whh, bih, bhh = W
    H = Whh.shape[1]

    def cell(h, f):
        gi = Wih @ f + bih; gh = Whh @ h + bhh
        r = torch.sigmoid(gi[:H] + gh[:H]); z = torch.sigmoid(gi[H:2 * H] + gh[H:2 * H])
        n = torch.tanh(gi[2 * H:] + r * gh[2 * H:])
        return (1 - z) * n + z * h
    return cell


def main():
    pref, ckp, recp, encp, encl = sys.argv[1:6]
    NS = int(sys.argv[6]) if len(sys.argv) > 6 else 256
    ck = torch.load(ckp, map_location=dev, weights_only=False)
    actor = load_actor2(ck, dev, check_mount=False).float()
    for p in actor.parameters():
        p.requires_grad_(False)
    W = [actor.gru.weight_ih, actor.gru.weight_hh, actor.gru.bias_ih, actor.gru.bias_hh]
    cell = gru_fn(W)
    z = np.load(recp); m = np.load(recp[:-4] + "_mem.npz"); bv = np.load(recp[:-4] + "_boxvis.npz")
    feat, mem = m["feat"], m["mem"]
    T, B = mem.shape[:2]
    s_al, lap, Lap = along_track(z, T)
    E = json.load(open(encp))[encl]["enc"]
    sid, rs, ds = z["sid"], z["rs"], bv["ds"].astype(np.float32)
    # ------------------------------------------------ approach samples (8 m before the next encounter of the same box)
    by = {}
    for e in E:
        by.setdefault((e["b"], e["j"]), []).append(e)
    samp = []
    for (b, j), L in by.items():
        L.sort(key=lambda e: e["t0"])
        sl = np.nonzero(sid[0, b] >= 0)[0]
        for pv, cu in zip(L[:-1], L[1:]):
            lo, hi = pv["t1"] + 1, cu["t0"]
            if hi - lo < 5:
                continue
            c = np.nonzero((ds[lo:hi, b, sl[j]] > 0) & (ds[lo:hi, b, sl[j]] <= 8.0))[0]
            if len(c) == 0:
                continue
            t = lo + int(c[0])
            if t < K + 2 or rs[t - K - 1:t + 1, b].any():
                continue
            samp.append(dict(b=b, t=t, prev_hit=int(pv["any"] > 0 or pv["hard"] > 0), k_prev=int(t - np.floor(pv["tmin"]))))
    hits = [x for x in samp if x["prev_hit"]]
    rest = [x for x in samp if not x["prev_hit"]]
    pick = hits + [rest[i] for i in rng.permutation(len(rest))[:max(0, NS - len(hits))]]
    print(f"samples {len(pick)} (previous encounter contacted {len(hits)}); k_prev median {np.median([x['k_prev'] for x in pick]):.0f}", flush=True)
    N = len(pick)
    bb = np.array([x["b"] for x in pick]); tt = np.array([x["t"] for x in pick])
    # inputs (N, K+1, F) for s = t*-K .. t*, states h_{s-1}
    F_ = torch.tensor(np.stack([feat[t - K:t + 1, b] for b, t in zip(bb, tt)]), dtype=torch.float32, device=dev)
    Hm = torch.tensor(np.stack([mem[t - K - 1:t + 1, b] for b, t in zip(bb, tt)]), dtype=torch.float32, device=dev)  # h_{t*-K-1}..h_t*
    # replay check
    with torch.no_grad():
        h = Hm[:, 0]
        for i in range(K + 1):
            h = actor.gru(F_[:, i], h)
        rep_err = float((h - Hm[:, -1]).abs().max()); rep_rel = float((h - Hm[:, -1]).norm(dim=1).mean() / Hm[:, -1].norm(dim=1).mean())
        h1 = vmap(cell)(Hm[:, 0], F_[:, 0]); cell_err = float((h1 - actor.gru(F_[:, 0], Hm[:, 0])).abs().max())
    print(f"replay from recorded h_(t*-K-1): max |diff| {rep_err:.4f}, rel {rep_rel:.4f}; manual cell vs GRUCell {cell_err:.2e}", flush=True)

    def mu_of(f_t, h_t):
        x = torch.cat([f_t, h_t], 1)
        return actor.pi(actor.run_trunk(x))

    out = {}
    for name, cellfn, Hrec in (("trained", cell, Hm), ("fresh_default", None, None), ("fresh_keep30", None, None)):
        if cellfn is None:
            torch.manual_seed(0)
            g_ = torch.nn.GRUCell(292, 128).to(dev)
            if name == "fresh_keep30":
                n_, t_max = 128, 30.0 / 0.1
                with torch.no_grad():
                    tk = torch.exp(torch.empty(n_).uniform_(0.0, math.log(t_max))).clamp_min(1.0 + 1e-3)
                    g_.bias_ih[n_:2 * n_] = torch.log(tk - 1.0).to(g_.bias_ih); g_.bias_hh[n_:2 * n_] = 0.0
            for p in g_.parameters():
                p.requires_grad_(False)
            cellfn = gru_fn([g_.weight_ih, g_.weight_hh, g_.bias_ih, g_.bias_hh])
            with torch.no_grad():
                hs = [torch.zeros(N, 128, device=dev)]
                for i in range(K + 1):
                    hs.append(g_(F_[:, i], hs[-1]))
                Hrec = torch.stack(hs, 1)          # h_{t*-K-1}=0 .. h_t*
        JA = vmap(jacrev(cellfn, argnums=0)); JB = vmap(jacrev(cellfn, argnums=1))
        parts = []
        for ch in torch.arange(N).split(32):
            Fc, Hc, n_ = F_[ch], Hrec[ch], len(ch)
            res = dict(spec=[], frob=[], cP0=[], cP10=[], g0=[], g10=[])
            # c = dmu/dh_t* and the direct dmu/df_t*
            if name == "trained":
                hT = Hc[:, -1].clone().requires_grad_(True); fT = Fc[:, -1].clone().requires_grad_(True)
                with torch.enable_grad():
                    mu = mu_of(fT, hT)
                    cs, ds_ = {}, {}
                    for a in (0, 10):
                        gh, gf = torch.autograd.grad(mu[:, a].sum(), [hT, fT], retain_graph=True)
                        cs[a], ds_[a] = gh.detach(), gf.detach()
            else:
                cs = {0: torch.ones(n_, 128, device=dev) / math.sqrt(128), 10: torch.ones(n_, 128, device=dev) / math.sqrt(128)}
                ds_ = {0: torch.zeros(n_, 292, device=dev), 10: torch.zeros(n_, 292, device=dev)}
            P = torch.eye(128, device=dev).expand(n_, 128, 128).clone()
            Bt = JB(Hc[:, K], Fc[:, K])                          # dh_t*/df_t*
            for a in (0, 10):
                g = (cs[a][:, None, :] @ Bt)[:, 0] + ds_[a]
                res[f"g{a}"].append(g.norm(dim=1).cpu().numpy())
                res[f"cP{a}"].append(cs[a].norm(dim=1).cpu().numpy())
            res["spec"].append(np.ones(n_)); res["frob"].append(np.ones(n_))
            for k in range(1, K + 1):
                s_idx = K - k + 1                                # position of s = t*-k+1 in F_ (F_[:, K] is t*)
                with torch.no_grad():
                    A = JA(Hc[:, s_idx], Fc[:, s_idx])           # dh_s/dh_{s-1}, h_{s-1} = Hrec[:, s_idx] (Hrec[:, 0] = h_{t*-K-1})
                    P = P @ A
                    Bk = JB(Hc[:, s_idx - 1], Fc[:, s_idx - 1])  # dh_{t*-k}/df_{t*-k}
                    res["spec"].append(torch.linalg.matrix_norm(P, ord=2).cpu().numpy())
                    res["frob"].append((torch.linalg.matrix_norm(P) / math.sqrt(128)).cpu().numpy())
                    for a in (0, 10):
                        cP = (cs[a][:, None, :] @ P)[:, 0]
                        res[f"cP{a}"].append(cP.norm(dim=1).cpu().numpy())
                        res[f"g{a}"].append((cP[:, None, :] @ Bk)[:, 0].norm(dim=1).cpu().numpy())
                del A, Bk
            parts.append({k_: np.stack(v_, 1) for k_, v_ in res.items()})
        out[name] = {k_: np.concatenate([p_[k_] for p_ in parts], 0) for k_ in parts[0]}     # (N, K+1)
        sp = out[name]["spec"]
        msg = " · ".join(f"k={k_}: {np.median(sp[:, k_]):.3g} [{np.percentile(sp[:, k_], 10):.2g}, {np.percentile(sp[:, k_], 90):.2g}]"
                         for k_ in (1, 10, 20, 40, 73, 100, 150))
        print(f"[{name}] ‖∂h_t*/∂h_(t*-k)‖₂ median [p10, p90]: {msg}", flush=True)
        fr = out[name]["frob"]
        print(f"[{name}] ‖∂h_t*/∂h_(t*-k)‖_F/√128 median: " + " · ".join(f"k={k_}: {np.median(fr[:, k_]):.3g}" for k_ in (1, 10, 20, 40, 73, 100, 150)), flush=True)
        if name == "trained":
            for a in (0, 10):
                cp = out[name][f"cP{a}"]; rel = cp / cp[:, :1]
                print(f"[trained] ‖∂μ{a}_t*/∂h_(t*-k)‖ / k=0, median [p90]: " + " · ".join(
                    f"k={k_}: {np.median(rel[:, k_]):.2g} [{np.percentile(rel[:, k_], 90):.2g}]" for k_ in (1, 10, 20, 40, 73, 100, 150)), flush=True)
        if name == "trained":
            for a in (0, 10):
                gg = out[name][f"g{a}"]
                rel = gg / gg[:, :1]
                msg = " · ".join(f"k={k_}: {np.median(rel[:, k_]):.2g} [{np.percentile(rel[:, k_], 90):.2g}]" for k_ in (1, 5, 10, 20, 40, 73, 100, 150))
                print(f"[trained] ‖∂μ{a}_t*/∂f_(t*-k)‖ / k=0, median [p90]: {msg}", flush=True)
    # ------------------------------------------------ nonlinear swaps
    sw = {}
    with torch.no_grad():
        mu0 = mu_of(F_[:, -1], Hm[:, -1])
        # place lookup for (b, t): other sessions at the same along-track place
        S_ = s_al
        for k in (1, 5, 10, 20, 40, 73, 100, 150):
            for kind in ("zero", "place"):
                h = torch.zeros(N, 128, device=dev)
                if kind == "place":
                    alt = []
                    for b, t in zip(bb, tt):
                        sc = S_[t - k, b]
                        bo = rng.integers(0, B, 64)
                        cand = None
                        for b2 in bo:
                            if b2 == b:
                                continue
                            d_ = np.abs(((S_[150:600, b2] - sc + Lap / 2) % Lap) - Lap / 2)
                            i_ = np.nonzero(d_ < 0.3)[0]
                            if len(i_):
                                cand = mem[150 + i_[rng.integers(0, len(i_))], b2]; break
                        alt.append(cand if cand is not None else mem[t - k, b])
                    h = torch.tensor(np.stack(alt), dtype=torch.float32, device=dev)
                for i in range(K - k + 1, K + 1):            # replay s = t*-k+1 .. t*
                    h = actor.gru(F_[:, i], h)
                mu1 = mu_of(F_[:, -1], h)
                dh = (h - Hm[:, -1]).norm(dim=1) / Hm[:, -1].norm(dim=1)
                sw[f"{kind}_{k}"] = dict(dmu0=(mu1[:, 0] - mu0[:, 0]).abs().cpu().numpy() / SIG[0],
                                         dmu10=(mu1[:, 10] - mu0[:, 10]).abs().cpu().numpy() / SIG[10],
                                         dh=dh.cpu().numpy())
        msg = []
        for k in (1, 5, 10, 20, 40, 73, 100, 150):
            a, b_ = sw[f"zero_{k}"], sw[f"place_{k}"]
            msg.append(f"k={k}: 0으로 Δh {np.median(a['dh']):.3f} |Δμ0|/σ {np.median(a['dmu0']):.3f} (p90 {np.percentile(a['dmu0'], 90):.3f}) |Δμ10|/σ {np.median(a['dmu10']):.3f}"
                       f" | 같은 자리 남의 기억 Δh {np.median(b_['dh']):.3f} |Δμ0|/σ {np.median(b_['dmu0']):.3f} (p90 {np.percentile(b_['dmu0'], 90):.3f}) |Δμ10|/σ {np.median(b_['dmu10']):.3f}")
        print("[swap] " + "\n[swap] ".join(msg), flush=True)
    np.savez_compressed(pref + ".npz", **{f"{n}_{k}": v for n, d in out.items() for k, v in d.items()},
                        **{f"sw_{k}_{q}": v[q] for k, v in sw.items() for q in v},
                        k_prev=np.array([x["k_prev"] for x in pick]), prev_hit=np.array([x["prev_hit"] for x in pick]),
                        rep_err=rep_err, rep_rel=rep_rel)
    print("saved", pref + ".npz")


if __name__ == "__main__":
    main()
