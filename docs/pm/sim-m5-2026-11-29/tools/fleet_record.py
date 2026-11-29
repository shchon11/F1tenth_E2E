"""M5-D 개발용: 도는 학습의 내보내기를 켜고(want를 1 s마다 고침) 새로 쓰인 live_fleet.bin을 차례로 모아 둔다.
  python fleet_record.py <run_dir> <out_dir> <seconds> [rep]
"""
import json, os, shutil, sys, time
run, out, secs = sys.argv[1], sys.argv[2], float(sys.argv[3])
rep = int(sys.argv[4]) if len(sys.argv) > 4 else 0
os.makedirs(out, exist_ok=True)
want, binp = os.path.join(run, "live_fleet.want"), os.path.join(run, "live_fleet.bin")
t_end, tw, last, k = time.time() + secs, 0.0, None, 0
while time.time() < t_end:
    if time.time() - tw > 1.0:
        open(want, "w").write(json.dumps({"rep": rep})); tw = time.time()
    try:
        m = os.stat(binp).st_mtime_ns
        if m != last:
            last = m
            shutil.copyfile(binp, os.path.join(out, f"f{k:05d}.bin")); k += 1
    except OSError:
        pass
    time.sleep(0.02)
os.remove(want)
if os.path.exists(os.path.join(run, "live_fleet.json")):
    shutil.copyfile(os.path.join(run, "live_fleet.json"), os.path.join(out, "live_fleet.json"))
print("frames", k)
