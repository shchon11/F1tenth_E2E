import numpy as np, glob, sys, os, json
D = sys.argv[1]
fs = sorted(glob.glob(os.path.join(D, "u*.npz")), key=lambda f: int(os.path.basename(f)[1:-4]))
Z = [np.load(f) for f in fs]
cat = lambda k: np.concatenate([z[k] for z in Z], 0)
pose = cat("pose"); vx = pose[..., 3]; hard = cat("hard").sum(-1); rs = cat("restarted"); wd = cat("wall_d")
T, B = vx.shape
stop = np.abs(vx) < 0.3
first_hard = np.array([np.argmax(hard[:, b] > 0) if (hard[:, b] > 0).any() else T for b in range(B)])
before = np.zeros_like(stop)
for b in range(B): before[:first_hard[b], b] = True
r = {}
r["cars_with_a_hard_contact"] = float((first_hard < T).mean())
r["first_hard_median_s"] = float(np.median(first_hard[first_hard < T]) * 0.1)
r["stopped_decisions_before_any_hard_share"] = float((stop & before).sum() / stop.sum())
# distance driven along before standing: path length over the first 10 s
dist10 = np.linalg.norm(np.diff(pose[:100, :, :2], axis=0), axis=-1).sum(0)
r["path_first_10s_m_p25_50_75"] = [round(float(q), 2) for q in np.percentile(dist10, [25, 50, 75])]
dist_all = np.linalg.norm(np.diff(pose[:, :, :2], axis=0), axis=-1)
dist_all = np.where(dist_all > 1.0, 0, dist_all).sum(0)
r["path_whole_m_p25_50_75"] = [round(float(q), 2) for q in np.percentile(dist_all, [25, 50, 75])]
r["seconds"] = T * 0.1
r["stopped_wall_d_p25_50_75"] = [round(float(q), 2) for q in np.percentile(wd[stop], [25, 50, 75])]
r["moving_wall_d_p25_50_75"] = [round(float(q), 2) for q in np.percentile(wd[~stop], [25, 50, 75])]
print(json.dumps(r))
