"""추격 시점 확인: burst.json(0.1 s마다)의 차 화면 좌표(1920×1200 기준)와 지연 각 -> 표준편차·최대 이동·지연 각 중앙·최대.
python3 chase_stats.py <burst 폴더> [이름]"""
import json, math, os, sys
d = sys.argv[1]
rows = json.load(open(os.path.join(d, "burst.json")))
px = [r["car_px"] for r in rows if "car_px" in r]
lag = [abs(r["lag_deg"]) for r in rows if "lag_deg" in r]
sp = [r.get("wheel", {}).get("speed", 0) for r in rows]
import statistics as st
xs, ys = [p[0] for p in px], [p[1] for p in px]
steps = [math.hypot(px[i + 1][0] - px[i][0], px[i + 1][1] - px[i][1]) for i in range(len(px) - 1)]
dev = [math.hypot(x - st.mean(xs), y - st.mean(ys)) for x, y in px]
out = {"name": sys.argv[2] if len(sys.argv) > 2 else d, "n": len(px), "x_mean": round(st.mean(xs)), "y_mean": round(st.mean(ys)),
       "x_sd_px": round(st.pstdev(xs), 1), "y_sd_px": round(st.pstdev(ys), 1), "max_from_mean_px": round(max(dev), 1),
       "max_step_px_per_0.1s": round(max(steps), 1), "lag_deg_median": round(st.median(lag), 1) if lag else None,
       "lag_deg_max": round(max(lag), 1) if lag else None, "speed_mean": round(st.mean(sp), 2)}
print(json.dumps(out, ensure_ascii=False))
json.dump(out, open(os.path.join(d, "stats.json"), "w"), ensure_ascii=False, indent=1)
