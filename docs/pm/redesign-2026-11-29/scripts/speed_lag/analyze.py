"""speed_lag 측정 분석: plan_rl --dump-rollout 기록(학습과 같은 롤아웃, 학습 없음) 여러 개를 표로.
기록마다:
  속도 추종  직전 결정의 계획이 말한 속도(0.1 / 0.3 / 0.5 s 뒤)와 실제 속도의 차 -- 계획이 가속(0.5 s에 +0.3 m/s 넘게)·정속·
             감속(-0.3 넘게) 구간별 평균(치우침)과 RMS; 세게 닿기 전후 1 s와 0.5 m/s 아래는 뺌
  흔들림     속도 - 1 s 이동평균의 표준편차 [m/s], 가속도 부호 바뀜 / 초(|a| > 1 m/s^2만)
  주행       평균 속도, 차-분당 바퀴(바퀴 보상 합), 세게 닿기 / 차-분, 위치(0.5 m 구간)마다 속도의 퍼짐(같은 자리를 지날 때의 표준편차)
  value      return = adv + V: 설명분산, 평균 치우침(return - V); 실행된 속도 잡음(표준화)과 advantage의 상관, 빠른 표본(+0.5σ 넘게)·
             느린 표본(-0.5σ 아래)의 advantage 평균
  저울       세게 닿기 직전 결정의 V 평균(= 끊김으로 잃는 값), 세게 닿기 한 번의 접촉 비용 평균, 위치마다 속도 z와 1 s 안의 세게
             닿기 확률의 기울기 -> "10 % 빠름"의 return 차이 추정
인자: 출력.json 기록폴더 [기록폴더 ...]"""
import glob
import json
import os
import sys

import numpy as np


def load(d):
    fs = sorted(glob.glob(os.path.join(d, "u*.npz")), key=lambda f: int(os.path.basename(f)[1:-4]))
    Z = [np.load(f) for f in fs]
    cat = lambda k: np.concatenate([z[k] for z in Z], 0) if k in Z[0].files else None
    return {k: cat(k) for k in Z[0].files if Z[0][k].ndim >= 2}, Z[0]


def along(pose, L_bins=None):
    """a position index per decision from the car's xy: nearest of a 0.5 m grid of visited points (the track is one map)"""
    xy = pose[..., :2].reshape(-1, 2)
    g = np.round(xy / 0.5).astype(np.int64)
    key = g[:, 0] * 100000 + g[:, 1]
    _, inv = np.unique(key, return_inverse=True)
    return inv.reshape(pose.shape[:2])


def analyse(d):
    A, z0 = load(d)
    pose = A["pose"]; vx = pose[..., 3]; T, B = vx.shape
    pv = A["plan_v"]; hard = A["hard"].sum(-1); rs = A["restarted"] > 0
    out = {"decisions": int(T * B)}
    # windows free of hard contacts and restarts
    bad = (hard > 0) | rs
    badw = np.zeros_like(bad)
    for s in range(-10, 11):
        badw |= np.roll(bad, s, axis=0)
    # tracking: plan made at t-1 (pv[t]); its point k (k+1 decisions after t-1) vs vx[t+k]
    res = {}
    v_prev = np.roll(vx, 1, axis=0)
    dv = pv[:, :, 4] - v_prev
    phase = np.where(dv > 0.3, "accel", np.where(dv < -0.3, "decel", "cruise"))
    for k, lab in ((0, "0.1s"), (2, "0.3s"), (4, "0.5s")):
        e = np.full((T, B), np.nan)
        e[1:T - k] = vx[1 + k:T] - pv[1:T - k, :, k]
        ok = np.isfinite(e) & ~badw & (v_prev > 0.5)
        ok[:2] = False
        for ph in ("accel", "cruise", "decel"):
            m = ok & (phase == ph)
            res[f"{ph}_{lab}"] = [round(float(np.mean(e[m])), 3), round(float(np.sqrt(np.mean(e[m] ** 2))), 3), int(m.sum())]
    out["track_err_bias_rms_n"] = res
    out["phase_share"] = {ph: round(float(np.mean(phase[2:] == ph)), 3) for ph in ("accel", "cruise", "decel")}
    # wobble
    k = 10
    cs = np.cumsum(np.pad(vx, ((k, 0), (0, 0)), mode="edge"), axis=0)
    ma = (cs[k:] - cs[:-k]) / k
    w = (vx - ma)[~badw & (vx > 0.5)]
    out["speed_wobble_std"] = round(float(np.std(w)), 3)
    a = np.diff(vx, axis=0) / 0.1
    sgn = np.sign(a) * (np.abs(a) > 1.0)
    flips = ((sgn[1:] * sgn[:-1]) < 0) & ~badw[2:]
    out["accel_sign_flips_per_s"] = round(float(flips.sum() / (np.sum(~badw[2:]) * 0.1)), 3)
    # driving
    mins = T * B * 0.1 / 60.0
    out["speed_mean"] = round(float(vx.mean()), 3)
    out["laps_per_car_min"] = round(float(A["lap"].sum() / mins), 3)
    out["hard_per_car_min"] = round(float(hard.sum() / mins), 3)
    pos = along(pose)
    ok = ~badw & (vx > 0.3)
    sp = []
    for p in np.unique(pos[ok]):
        vv = vx[ok & (pos == p)]
        if vv.size >= 20:
            sp.append(np.std(vv))
    out["speed_spread_same_place"] = round(float(np.median(sp)), 3) if sp else None
    # value
    if "adv" in A and A["adv"] is not None:
        adv, V = A["adv"], A["v"]
        if adv.shape == vx.shape:
            ret = adv + V
            out["value_explained_var"] = round(float(1 - np.var(ret - V) / max(np.var(ret), 1e-12)), 3)
            out["value_bias_ret_minus_v"] = round(float(np.mean(ret - V)), 4)
            u, mean, std = A["u"], A["mean"], A["std"]
            sdim = u.shape[-1] - 1                               # the executed dims: steering then speed
            es = (u[..., sdim] - mean[..., sdim]) / np.maximum(std[..., sdim], 1e-6)
            out["speed_noise_sigma_used"] = round(float(np.mean(std[..., sdim])), 3)
            out["corr_speed_noise_adv"] = round(float(np.corrcoef(es.reshape(-1), adv.reshape(-1))[0, 1]), 4)
            out["adv_fast_slow_samples"] = [round(float(adv[es > 0.5].mean()), 5), round(float(adv[es < -0.5].mean()), 5)]
            hit = np.argwhere(hard > 0)
            out["V_before_hard"] = round(float(np.mean([V[t - 1, b] for t, b in hit if t > 0])), 3) if len(hit) else None
            out["V_mean"] = round(float(V.mean()), 3)
            out["contact_cost_per_hard"] = round(float(A["contact"][hard > 0].mean()), 4) if (hard > 0).any() else None
            out["lap_reward_per_decision"] = round(float(A["lap"].mean()), 5)
    # scale: P(hard within 1 s) against the speed's z at its place
    zs, hs = [], []
    hw = np.zeros_like(hard, dtype=bool)
    for s in range(0, 10):
        hw |= np.roll(hard > 0, -s, axis=0)
    okz = ~rs & (vx > 0.5)
    for p in np.unique(pos[okz]):
        m = okz & (pos == p)
        vv = vx[m]
        if vv.size >= 30 and vv.std() > 1e-3:
            zs.append((vv - vv.mean()) / vv.mean()); hs.append(hw[m])
    if zs:
        zs = np.concatenate(zs); hs = np.concatenate(hs).astype(float)
        X = np.stack([np.ones_like(zs), zs], 1)
        coef = np.linalg.lstsq(X, hs, rcond=None)[0]
        out["p_hard_1s_base_and_per_relspeed"] = [round(float(coef[0]), 5), round(float(coef[1]), 5)]
        for q, lab in ((zs > 0.1, "faster_10pc"), (np.abs(zs) <= 0.05, "at_place_mean"), (zs < -0.1, "slower_10pc")):
            out[f"p_hard_1s_{lab}"] = round(float(hs[q].mean()), 5) if q.any() else None
    return out


def main():
    res = {}
    for d in sys.argv[2:]:
        name = os.path.basename(d.rstrip("/")).replace(".dump", "")
        res[name] = analyse(d)
        print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
