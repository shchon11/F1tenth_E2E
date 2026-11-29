"""M5-D 개발·캡처용: 모아 둔 묶음(fleet_record.py)을 가짜 실행 폴더의 live_fleet.bin에 정해진 빠르기로 다시 써서 학습처럼 보이게
한다(서버·앱은 진짜 길 그대로). --tile k: 차를 k배로 늘림(같은 기록의 다른 때를 겹쳐: 모두 코스 위; 1536대 그리기 시험용).
  python fleet_replay.py <rec_dir> <fake_run_dir> --hz 10 [--tile 12] [--loop]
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
ap.add_argument("--hz", type=float, default=10.0); ap.add_argument("--tile", type=int, default=1); ap.add_argument("--loop", action="store_true")
a = ap.parse_args()
os.makedirs(a.run, exist_ok=True)
files = sorted(glob.glob(os.path.join(a.rec, "f*.bin")))
head = json.load(open(os.path.join(a.rec, "live_fleet.json")))
head["n"] = head["n"] * a.tile
json.dump(head, open(os.path.join(a.run, "live_fleet.json"), "w"))
open(os.path.join(a.run, "progress.jsonl"), "a").close()
def g_ok(frames, i0, k, step):
    return frames[(i0 + k * step) % len(frames)]["n"] == frames[i0]["n"]


seq = 0
frames = [LF.read(open(fn, "rb").read()) for fn in files]
step = max(1, len(frames) // max(a.tile, 1))
while True:
    for i0 in range(len(frames)):
        f = frames[i0]
        n = f["n"]
        xs, ys, yaws, vs, bs, fls = [], [], [], [], [], []
        for k in range(a.tile):
            # k번째 겹: 같은 기록의 다른 때(묶음 k * step개 앞) -- 차가 모두 코스 위에 남고 서로 다른 자리
            g = frames[(i0 + k * step) % len(frames)] if g_ok(frames, i0, k, step) else f
            xs.append(g["x"]); ys.append(g["y"]); yaws.append(g["yaw"]); vs.append(g["v"]); bs.append(g["base"])
            fls.append(g["flags"] if k == 0 else g["flags"] & 3)
        N = n * a.tile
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
