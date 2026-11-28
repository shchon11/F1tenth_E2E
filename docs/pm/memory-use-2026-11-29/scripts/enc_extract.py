"""1단계(CPU): 예선 시험 기록(exam_record.py의 npz)에서 상자 만남 전부를 뽑아 json으로.

만남 = 세션 b의 상자 j에 차 중심이 2.0 m 안으로 들어온 연속 구간(상자를 치우기 전). 정의·여유 계산은 ideal-collisions의
events.py(encounters, attach_contacts)를 그대로 가져다 씀: 부호 있는 최소 여유(차체-상자, 결정당 10칸 보간), 지나간 쪽, 접촉(약한 것 포함 /
세게).
더하는 것: 접근 상태 -- 만남 전에 차 중심이 상자 중심에서 D_APP(4 m)를 처음 넘어 들어온 결정의 (차 틀에서 본 상자 옆 위치 y, 속도 v,
진행 방향 yaw, 그 결정 번호 k_app). 앞 만남의 끝에서부터만 찾음.
인자: out.json rec.npz:라벨 ..."""
import os, sys, json
import numpy as np
sys.path.insert(0, "/home/shchon11/F1tenth_E2E/docs/pm/ideal-collisions-2026-11-28/scripts")
from ev_lib import Rec  # noqa: E402
from events import encounters, attach_contacts  # noqa: E402

D_APP = 4.0


def approach(st, b, e, lo):
    c = np.array([e["cx"], e["cy"]])
    k1 = e["t0"]
    d = np.linalg.norm(st[lo:k1 + 1, b, :2] - c[None], axis=1)
    cc = np.nonzero((d[1:] < D_APP) & (d[:-1] >= D_APP))[0]
    if len(cc) == 0:
        return None
    k = lo + int(cc[-1]) + 1
    x, y, yaw = st[k, b, :3]
    yr = -(c[0] - x) * np.sin(yaw) + (c[1] - y) * np.cos(yaw)
    return dict(k_app=int(k), y_app=float(yr), v_app=float(abs(st[k, b, 3])), yaw_app=float(yaw), x_app=float(x), yy_app=float(y))


def main():
    out = {}
    for arg in sys.argv[2:]:
        fn, lab = arg.split(":", 1)
        R = Rec(fn)
        st = R.st.astype(float)
        rm_k = int(round(float(R.z["rm_t"]) / R.dt))
        E = []
        nbox = 0
        for b in range(R.B):
            if not (R.sid[0, b] >= 0).any():
                continue
            nbox += 1
            enc = encounters(R, b, rm_k)
            attach_contacts(R, b, enc, rm_k)
            for e in enc:
                e.pop("hard_t"); e.pop("any_t")
            by = {}
            for e in enc:
                by.setdefault(e["j"], []).append(e)
            for j, L in by.items():
                L.sort(key=lambda e: e["t0"])
                prev_t1 = 0
                for n, e in enumerate(L):
                    e["n"] = n
                    a = approach(st, b, e, max(prev_t1, e["t0"] - 60))
                    if a:
                        e.update(a)
                    prev_t1 = e["t1"]
                    E.append(e)
        out[lab] = dict(file=fn, enc=E, B=int(R.B), n_box_sessions=nbox, rm_k=rm_k, dt=R.dt)
        print(f"{lab}: box sessions {nbox}/{R.B}, encounters {len(E)}, any {sum(e['any'] > 0 for e in E)}, "
              f"hard {sum(e['hard'] > 0 for e in E)}", flush=True)
    json.dump(out, open(sys.argv[1], "w"))


if __name__ == "__main__":
    main()
