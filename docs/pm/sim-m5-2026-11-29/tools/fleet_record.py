"""M5-D 개발용: 도는 학습의 내보내기를 켜고(want를 1 s마다 고침) 새로 쓰인 live_fleet.bin을 차례로 모아 둔다.
  python fleet_record.py <run_dir> <out_dir> <seconds> [rep|auto]
auto: 대표 차를 바탕 지도 위(표시 bit 2)이면서 상자가 있는 차로 찾아 고정(차례로 바꿔 보며; 찾기 전 묶음도 남김).
이미 있는 묶음 뒤에 이어 씀(번호를 이어서).
"""
import glob, json, os, shutil, struct, sys, time
run, out, secs = sys.argv[1], sys.argv[2], float(sys.argv[3])
arg = sys.argv[4] if len(sys.argv) > 4 else "0"
auto = arg == "auto"
rep = 0 if auto else int(arg)
found = not auto
HEAD = struct.Struct("<4sIIdIiI")
os.makedirs(out, exist_ok=True)
os.makedirs(run, exist_ok=True)
want, binp = os.path.join(run, "live_fleet.want"), os.path.join(run, "live_fleet.bin")
k = len(glob.glob(os.path.join(out, "f*.bin")))
t_end, tw, last = time.time() + secs, 0.0, None
while time.time() < t_end:
    if time.time() - tw > 1.0:
        open(want, "w").write(json.dumps({"rep": rep})); tw = time.time()
    try:
        m = os.stat(binp).st_mtime_ns
        if m != last:
            last = m
            dst = os.path.join(out, f"f{k:05d}.bin")
            shutil.copyfile(binp, dst); k += 1
            if not found:
                b = open(dst, "rb").read()
                _, _, _, _, n, r, nb = HEAD.unpack_from(b, 0)
                fl = b[HEAD.size + 17 * n:HEAD.size + 18 * n]
                cand = [i for i in range(n) if fl[i] & 4]          # 바탕 지도 위의 차만 후보(계획·상자를 보낼 수 있는 차)
                if r == rep and rep in cand and nb > 0:
                    found = True
                    print("rep", rep, "boxes", nb, "frame", k - 1, flush=True)
                elif cand and (r == rep or rep not in cand):
                    rep = next((i for i in cand if i > rep), cand[0])
                    open(want, "w").write(json.dumps({"rep": rep})); tw = time.time()
    except OSError:
        pass
    time.sleep(0.02)
os.remove(want)
if os.path.exists(os.path.join(run, "live_fleet.json")):
    shutil.copyfile(os.path.join(run, "live_fleet.json"), os.path.join(out, "live_fleet.json"))
print("frames", k)
