"""지도가 차로 달릴 수 있는 고리인지(FTG와 무관한 기하 확인): 코스 중심선에서 최소 곡률 선을 만들어
그 선의 최대 곡률(차의 한계 tan(최대 조향)/축거 = 1.35 1/m, 최소 회전 반지름 0.74 m)과 벽까지 최소 여유를 잰다.

실행(3 GB scope): PYTHONPATH=f1sim .venv/bin/python drivable.py <course id ...>  -> ../ftg/drivable.jsonl
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "f1sim"))


def curvature(xy):
    d1 = (np.roll(xy, -1, 0) - np.roll(xy, 1, 0)) / 2.0
    d2 = np.roll(xy, -1, 0) - 2 * xy + np.roll(xy, 1, 0)
    ds = np.linalg.norm(d1, axis=1)
    return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(ds ** 3, 1e-12)


def main():
    from f1sim.server.library import Library
    from f1sim.server.courses import Courses
    from f1sim.raceline import min_curvature_raceline
    from f1sim.track import resample_closed
    from scipy import ndimage
    from f1sim.params import Config
    v = Config().vehicle
    kmax_car = math.tan(float(v.s_max)) / float(v.lf + v.lr)
    lib = Library()
    cs = Courses(lib)
    out = []
    for cid in sys.argv[1:]:
        c = lib.get("course", cid)
        tr = cs.track(c)
        cl = resample_closed(np.asarray(tr.centerline, float), 0)  if False else np.asarray(tr.centerline, float)
        L = float(np.linalg.norm(np.diff(np.vstack([cl, cl[:1]]), axis=0), axis=1).sum())
        n = max(200, int(L / 0.10))
        cl = resample_closed(cl, n)
        line = min_curvature_raceline(cl, track=tr, veh_width=float(v.width), margin=0.10, margin_min=0.05,
                                      kappa_max=kmax_car * 0.95, n_points=n, _max_seconds=120)
        line = resample_closed(np.asarray(line, float), n)
        k = np.abs(curvature(line))
        ks = np.sort(k)[::-1]
        res = float(tr.resolution)
        edt = np.asarray(tr.edt, float)
        ii = np.clip(((line[:, 1] - tr.origin[1]) / res).astype(int), 0, edt.shape[0] - 1)
        jj = np.clip(((line[:, 0] - tr.origin[0]) / res).astype(int), 0, edt.shape[1] - 1)
        clr = edt[ii, jj] - float(v.width) / 2
        kcl = np.abs(curvature(cl))
        rec = {"course": cid, "length_m": round(L, 1), "kappa_car": round(kmax_car, 3),
               "line_kappa_max": round(float(ks[2]), 3), "line_r_min_m": round(1.0 / max(float(ks[2]), 1e-6), 2),
               "line_pts_over_car": int((k > kmax_car).sum()), "line_clear_min_m": round(float(clr.min()), 3),
               "centerline_kappa_max": round(float(np.sort(kcl)[::-1][2]), 3)}
        rec["feasible"] = bool(rec["line_kappa_max"] <= kmax_car * 1.02 and rec["line_clear_min_m"] >= 0.0)
        out.append(rec)
        print(json.dumps(rec), flush=True)
        cs.release()
    with open(os.path.join(HERE, "..", "ftg", "drivable.jsonl"), "a") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
