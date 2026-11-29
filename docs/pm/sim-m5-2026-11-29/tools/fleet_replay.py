"""M5-D 개발·캡처용: 모아 둔 묶음(fleet_record.py)을 가짜 실행 폴더의 live_fleet.bin에 정해진 빠르기로 다시 써서 학습처럼 보이게
한다(서버·앱은 진짜 길 그대로).
  rec: 기록 폴더 하나 또는 쉼표로 여럿(같은 세계를 시드만 바꿔 돌린 묶음들) -- 같은 순번의 묶음끼리 차를 이어 붙임(대표 차 = 첫 기록의 것)
  --skip N 또는 N1,N2,..: 앞 N묶음 버림(출발 직후: 모든 차가 한꺼번에 서서 출발; 대표 차를 찾기 전)
  --tile k --shift S: 차를 k배로(같은 기록의 S묶음씩 뒤의 때를 겹쳐: 모두 코스 위). 보이는 구간 = 길이 − (k−1)·S 묶음, --loop면 되풀이
  python fleet_replay.py <rec_dir[,rec_dir...]> <fake_run_dir> --hz 10 [--skip 20] [--tile 6 --shift 20] [--loop]
"""
import argparse, glob, json, os, struct, sys, time
import numpy as np


class LF:                       # live_fleet.py의 파일 형식(torch를 읽지 않으려고 같은 것을 여기에; 메모리 0.5 GB 아낌)
    MAGIC = b"FLT1"
    HEAD = struct.Struct("<4sIIdIiI")

    @staticmethod
    def read(buf):
        magic, seq, upd, t, n, rep, nb = LF.HEAD.unpack_from(buf, 0)
        o = LF.HEAD.size
        f = np.frombuffer(buf, dtype="<f4", count=4 * n, offset=o); o += 16 * n
        base = np.frombuffer(buf, dtype=np.uint8, count=n, offset=o); flags = np.frombuffer(buf, dtype=np.uint8, count=n, offset=o + n)
        o += 2 * n
        rest = np.frombuffer(buf, dtype="<f4", count=20 + 4 * nb, offset=o)
        return {"seq": seq, "update": upd, "n": n, "rep": rep, "x": f[:n], "y": f[n:2 * n], "yaw": f[2 * n:3 * n],
                "v": f[3 * n:], "base": base, "flags": flags, "plan": rest[:20].reshape(10, 2), "boxes": rest[20:].reshape(nb, 4)}

ap = argparse.ArgumentParser()
ap.add_argument("rec"); ap.add_argument("run")
ap.add_argument("--hz", type=float, default=10.0); ap.add_argument("--tile", type=int, default=1)
ap.add_argument("--shift", type=int, default=0); ap.add_argument("--skip", default="0", help="N 또는 기록마다 N1,N2,...")
ap.add_argument("--loop", action="store_true")
a = ap.parse_args()
os.makedirs(a.run, exist_ok=True)
recs = [r for r in a.rec.split(",") if r]
sk = [int(x) for x in str(a.skip).split(",")]
sk = sk + [sk[-1]] * (len(recs) - len(sk))
runs = [[LF.read(open(fn, "rb").read()) for fn in sorted(glob.glob(os.path.join(r, "f*.bin")))][s0:] for r, s0 in zip(recs, sk)]
L = min(len(f) for f in runs)
frames = []
for i in range(L):                    # 같은 순번끼리 이어 붙임
    fs = [r[i] for r in runs]
    f0 = dict(fs[0])
    for k in ("x", "y", "yaw", "v", "base", "flags"):
        f0[k] = np.concatenate([g[k] for g in fs])
    f0["n"] = int(sum(g["n"] for g in fs))
    frames.append(f0)
head = json.load(open(os.path.join(recs[0], "live_fleet.json")))
head["n"] = frames[0]["n"] * a.tile
json.dump(head, open(os.path.join(a.run, "live_fleet.json"), "w"))
open(os.path.join(a.run, "progress.jsonl"), "a").close()
step = a.shift if a.shift > 0 else max(1, len(frames) // max(a.tile, 1))
win = len(frames) - (a.tile - 1) * step if a.shift > 0 else len(frames)
if win < 1:
    sys.exit(f"묶음 {len(frames)}개로는 --tile {a.tile} --shift {step}를 못 함")
print(f"기록 {len(recs)}개, 차 {frames[0]['n']} x {a.tile} = {frames[0]['n'] * a.tile}, 보이는 구간 {win}묶음", flush=True)
seq = 0
while True:
    for i0 in range(win):
        f = frames[i0]
        xs, ys, yaws, vs, bs, fls = [], [], [], [], [], []
        for k in range(a.tile):
            # k번째 겹: 같은 기록의 다른 때(k * step묶음 뒤) -- 차가 모두 코스 위에 남고 서로 다른 자리
            g = frames[(i0 + k * step) % len(frames)]
            if g["n"] != f["n"]:
                g = f
            xs.append(g["x"]); ys.append(g["y"]); yaws.append(g["yaw"]); vs.append(g["v"]); bs.append(g["base"])
            fls.append(g["flags"] if k == 0 else g["flags"] & 3)     # 겹친 차는 대표 차 후보 아님(계획·상자 없음)
        N = f["n"] * a.tile
        seq += 1
        body = LF.HEAD.pack(LF.MAGIC, seq, f["update"], time.time(), N, f["rep"], f["boxes"].shape[0])
        pack = np.concatenate(xs + ys + yaws + vs).astype("<f4")
        buf = body + pack.tobytes() + np.concatenate(bs).astype(np.uint8).tobytes() + np.concatenate(fls).astype(np.uint8).tobytes() \
            + np.concatenate([f["plan"].reshape(-1), f["boxes"].reshape(-1)]).astype("<f4").tobytes()
        tmp = os.path.join(a.run, "live_fleet.bin.tmp")
        open(tmp, "wb").write(buf); os.replace(tmp, os.path.join(a.run, "live_fleet.bin"))
        time.sleep(1.0 / a.hz)
    if not a.loop:
        break
