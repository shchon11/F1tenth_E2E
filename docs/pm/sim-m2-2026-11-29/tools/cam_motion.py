"""연속 캡처(앱 --burst)에서 화면 전체 움직임을 잰다: 이웃 장면 사이 배경 특징(ORB)의 화면상 이동과 회전.

  python3 cam_motion.py <burst 폴더> [--label before] [--json out.json]

- 특징점: HUD 자리(위 34 %, 아래 18 %)와 차가 있는 가운데(가로 34 %, 세로 30 %)를 가린 나머지 = 코스·바닥·호스.
- 장면 쌍마다 RANSAC 닮음 변환(회전 + 크기 + 이동)을 맞춰 회전[°], 이동[px], 일치 특징의 이동 중앙값[px]을 낸다.
  px는 1920 폭 기준으로 환산한다.
- 이동의 급변: 이웃한 두 장면 쌍의 이동 벡터(일치 특징 이동의 중앙값) 차[px]. 일정한 속도로 따라가면 작고, 화면이 휙 돌면 크다.
- 화면 회전(roll)은 원근 화면에서 닮음 변환을 맞춘 값이라, 카메라가 돌지 않아도 0.5~1° 안팎이 나온다(원근 시차). 카메라가
  실제로 도는 양은 아래 카메라 기록의 요 변화가 정확한 값이다.
- 카메라 기록(burst.json의 cam: 위치, 오일러, 시야각)에서 장면 사이 요 변화[°]도 같이 낸다(앱이 그린 그대로의 값).
"""
import argparse
import glob
import json
import math
import os

import cv2
import numpy as np


def mask_for(h, w):
    m = np.full((h, w), 255, np.uint8)
    m[: int(0.34 * h)] = 0
    m[int(0.82 * h):] = 0
    cx0, cx1 = int(0.33 * w), int(0.67 * w)
    cy0, cy1 = int(0.35 * h), int(0.65 * h)
    m[cy0:cy1, cx0:cx1] = 0
    return m


def analyse(folder):
    files = sorted(glob.glob(os.path.join(folder, "b_*.png")))
    log = json.load(open(os.path.join(folder, "burst.json")))
    orb = cv2.ORB_create(1500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    prev = None
    rows = []
    for i, f in enumerate(files):
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        k = 1920.0 / w
        kp, des = orb.detectAndCompute(img, mask_for(h, w))
        if prev is not None and des is not None and prev[1] is not None and len(kp) > 8 and len(prev[0]) > 8:
            m = bf.match(prev[1], des)
            if len(m) >= 8:
                a = np.float32([prev[0][x.queryIdx].pt for x in m])
                b = np.float32([kp[x.trainIdx].pt for x in m])
                M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                if M is not None:
                    inl = inl.ravel().astype(bool)
                    rot = math.degrees(math.atan2(M[1, 0], M[0, 0]))
                    scale = math.hypot(M[0, 0], M[1, 0])
                    dv = (b[inl] - a[inl]) * k
                    disp = np.linalg.norm(dv, axis=1)
                    dmed = np.median(dv, axis=0) if len(dv) else np.array([np.nan, np.nan])
                    rows.append({"i": i, "rot_deg": rot, "scale": scale, "tx": float(M[0, 2] * k), "ty": float(M[1, 2] * k),
                                 "disp_med_px": float(np.median(disp)) if len(disp) else float("nan"),
                                 "dx": float(dmed[0]), "dy": float(dmed[1]),
                                 "inliers": int(inl.sum()), "matches": len(m)})
        prev = (kp, des)
    cam_yaw = []
    for a, b in zip(log[:-1], log[1:]):
        if "cam" in a and "cam" in b:
            d = (b["cam"][4] - a["cam"][4] + math.pi) % (2 * math.pi) - math.pi
            cam_yaw.append(abs(math.degrees(d)))
    # 이동의 급변: 이웃한 두 장면 쌍의 이동 벡터 차(화면이 갑자기 휙 움직이는 정도)
    jerk = []
    for a, b in zip(rows[:-1], rows[1:]):
        if b["i"] == a["i"] + 1:
            jerk.append(math.hypot(b["dx"] - a["dx"], b["dy"] - a["dy"]))
    jerk = np.array(jerk) if jerk else np.zeros(1)
    rot = np.abs([r["rot_deg"] for r in rows]) if rows else np.zeros(1)
    disp = np.array([r["disp_med_px"] for r in rows if not math.isnan(r["disp_med_px"])]) if rows else np.zeros(1)
    dt = np.diff([r["t"] for r in log]) if len(log) > 1 else np.array([0.1])
    out = {"frames": len(files), "pairs": len(rows), "dt_mean_s": float(np.mean(dt)),
           "screen_rot_deg": {"mean": float(rot.mean()), "p95": float(np.percentile(rot, 95)), "max": float(rot.max())},
           "screen_shift_px": {"mean": float(disp.mean()), "p95": float(np.percentile(disp, 95)), "max": float(disp.max())},
           "shift_change_px": {"mean": float(jerk.mean()), "p95": float(np.percentile(jerk, 95)), "max": float(jerk.max())},
           "camera_yaw_change_deg": {"mean": float(np.mean(cam_yaw)) if cam_yaw else None,
                                     "p95": float(np.percentile(cam_yaw, 95)) if cam_yaw else None,
                                     "max": float(np.max(cam_yaw)) if cam_yaw else None,
                                     "sum": float(np.sum(cam_yaw)) if cam_yaw else None},
           "rows": rows}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--label", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    r = analyse(a.folder)
    r["label"] = a.label
    short = {k: v for k, v in r.items() if k != "rows"}
    print(json.dumps(short, ensure_ascii=False, indent=1))
    if a.json:
        json.dump(r, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
