import numpy as np, glob, sys, json, os
D = sys.argv[1]
fs = sorted(glob.glob(os.path.join(D, "u*.npz")), key=lambda f: int(os.path.basename(f)[1:-4]))
Z = [np.load(f) for f in fs]
cat = lambda k: np.concatenate([z[k] for z in Z], 0)
pose = cat("pose"); vx = pose[..., 3]
vs, vm, cv, vf, wd, vst = cat("v_samp"), cat("v_mean"), cat("cmd_v"), cat("resp_vf"), cat("wall_d"), cat("v_start")
touch, hard, rs = cat("touch"), cat("hard"), cat("restarted")
T, B = vx.shape
print("decisions", T, "x", B, "files", len(fs))
stop = np.abs(vx) < 0.3
tch = touch.sum(-1) > 0
near = (wd < 0.35) | tch
r = {}
r["stopped_share"] = stop.mean()
r["stopped_touching_or_wall<0.35"] = (stop & near).sum() / stop.sum()
r["stopped_free(wall>=0.5,no touch)"] = (stop & ~tch & (wd >= 0.5)).sum() / stop.sum()
r["stopped_mean_cmd_first_step>0.5"] = (stop & (vm > 0.5)).sum() / stop.sum()
r["stopped_mean_cmd_|v|<0.3"] = (stop & (np.abs(vm) < 0.3)).sum() / stop.sum()
r["stopped_mean_cmd<-0.3(reverse)"] = (stop & (vm < -0.3)).sum() / stop.sum()
r["stopped_cmd_in_effect>0.5"] = (stop & (cv > 0.5)).sum() / stop.sum()
r["stopped_plan_start>0.5"] = (stop & (vst > 0.5)).sum() / stop.sum()
r["stopped_loop_vf>0.5"] = (stop & (vf > 0.5)).sum() / stop.sum()
r["stopped_touching_with_cmd>0.5(pushing)"] = (stop & tch & (cv > 0.5)).sum() / stop.sum()
r["moving_mean_cmd_first_step_median"] = float(np.median(vm[~stop]))
qs = np.percentile(vm[stop], [10, 25, 50, 75, 90]); r["stopped_vmean_p10_25_50_75_90"] = [round(float(q), 2) for q in qs]
qs = np.percentile(cv[stop], [10, 25, 50, 75, 90]); r["stopped_cmd_in_effect_p10..90"] = [round(float(q), 2) for q in qs]
r["hard_per_car_min"] = hard.sum() / (B * T * 0.1 / 60)
# hard contacts: what follows (next 5 s = 50 decisions)
ev = np.argwhere(hard.sum(-1) > 0)
after_stop, again, still_near_30s = [], [], []
for t, b in ev:
    if t + 50 >= T: continue
    w = slice(t + 1, t + 51)
    after_stop.append(stop[w, b].mean())
    again.append(hard[w, b].sum() > 0)
    if t + 300 < T:
        still_near_30s.append(np.abs(pose[t + 300, b, :2] - pose[t, b, :2]).sum() < 1.0)
r["hard_events"] = len(ev)
r["after_hard_next5s_stopped_share"] = float(np.mean(after_stop)) if after_stop else None
r["after_hard_another_hard_within5s"] = float(np.mean(again)) if again else None
r["after_hard_within1m_30s_later"] = float(np.mean(still_near_30s)) if still_near_30s else None
r["restarts_per_car"] = rs.sum() / B
# stuck runs: stopped & near for >= 1 s
run = np.zeros(B, int); stuck = np.zeros_like(stop)
for t in range(T):
    run = np.where(stop[t] & near[t], run + 1, 0)
    stuck[t] = run >= 10
r["stuck_share_of_all_decisions(stopped+near>=1s)"] = stuck.mean()
# cars that never move after 20 s
r["cars_moved_<2m_in_last_60s"] = float(np.mean(np.linalg.norm(pose[-1, :, :2] - pose[-600, :, :2], axis=-1) < 2.0)) if T > 600 else None
# time profile: stopped share per 10 s
r["stopped_share_by_10s"] = [round(float(stop[i:i + 100].mean()), 2) for i in range(0, T, 100)]
r["touch_share_by_10s"] = [round(float(tch[i:i + 100].mean()), 2) for i in range(0, T, 100)]
r["hard_per_min_by_10s"] = [round(float(hard[i:i + 100].sum() / (B * 100 * 0.1 / 60)), 2) for i in range(0, T, 100)]
r["vmean_mean_by_10s"] = [round(float(vm[i:i + 100].mean()), 2) for i in range(0, T, 100)]
print(json.dumps({k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}, indent=1))
