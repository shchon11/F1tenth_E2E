"""Summary rows of the real-vs-sim table from compare.py's JSON.
  python summarize.py cmp_all.json"""
import json
import sys

import numpy as np


def clean3(laps, real=False):
    """stage-3 laps, box-free, all GB_TRACK (real: the stack state fractions say GB_TRACK only)"""
    out = []
    for L in laps:
        if L["stage"] != 3 or L["states"].get("GB_TRACK", 0) < 0.99:
            continue
        if not real and (L.get("boxes_on") or L.get("contacts", 0)):
            continue
        out.append(L)
    return out


def boxed2(laps, real=False):
    """stage-2 laps with the boxes on (sim) / with static avoidance (real), no contact"""
    out = []
    for L in laps:
        if L["stage"] != 2 or L["states"].get("STATIC_AVOIDANCE", 0) < 0.2:
            continue
        if not real and (not L.get("boxes_on") or L.get("contacts", 0)):
            continue
        out.append(L)
    return out


def row(name, laps, true=False):
    if not laps:
        return f"| {name} | – |"
    t = [L["time"] for L in laps]
    f = lambda k: np.mean([L[k] for L in laps])
    s = (f"| {name} | {len(laps)} | {min(t):.2f} / {np.median(t):.2f} / {max(t):.2f} | {f('v_mean'):.2f} | "
         f"{np.mean([L['v_max'] for L in laps]):.2f} | {f('d_mean'):.3f} / {f('d_p95'):.3f} |")
    s += f" {f('true_d_mean'):.3f} / {f('true_d_p95'):.3f} |" if true else " – |"
    return s


def main():
    r = json.load(open(sys.argv[1]))
    real = r["real"]; sim = r["sim"]
    print("상자 없는 3단계 랩 (GB_TRACK만)")
    print("| 주행 | 랩 수 | 랩 s 최소/중앙/최대 | 평균 속도 | 최고 속도 | 스택 |d| 평균/p95 | 참 |d| 평균/p95 |")
    for k, v in real.items():
        print(row("실차 " + k[:15], clean3(v["laps"], True)))
    for k, v in sim.items():
        print(row("시뮬 " + k, clean3(v["laps"]), True))
    print("\n상자 있는 2단계 랩 (정적 회피 20 % 이상)")
    print("| 주행 | 랩 수 | 랩 s 최소/중앙/최대 | 평균 속도 | 최고 속도 | 스택 |d| 평균/p95 | 참 |d| 평균/p95 |")
    for k, v in real.items():
        print(row("실차 " + k[:15], boxed2(v["laps"], True)))
    for k, v in sim.items():
        print(row("시뮬 " + k, boxed2(v["laps"]), True))
    # sector speeds, clean stage-3: sim vs the mean of the real bags
    rs = np.array([L["sector_v"] for v in real.values() for L in clean3(v["laps"], True)])
    print("\n구간 평균 속도(3단계, 상자 없음): 실차 평균 대비 시뮬 차이 [m/s]")
    for k, v in sim.items():
        ss = np.array([L["sector_v"] for L in clean3(v["laps"])])
        if len(ss) and len(rs):
            d = np.nanmean(ss, 0) - np.nanmean(rs, 0)
            print(f"  {k}: 평균 {np.nanmean(d):+.2f}, |차| 평균 {np.nanmean(np.abs(d)):.2f}, 최대 {np.nanmax(np.abs(d)):.2f} "
                  f"(구간 {int(np.nanargmax(np.abs(d)))}); 상대 {100 * np.nanmean(d / np.nanmean(rs, 0)):+.1f} %")
    print("\n실차 구간 속도 평균:", np.round(np.nanmean(rs, 0), 2).tolist() if len(rs) else None)
    for k, v in sim.items():
        ss = np.array([L["sector_v"] for L in clean3(v["laps"])])
        if len(ss):
            print(f"시뮬 {k} 구간 속도:", np.round(np.nanmean(ss, 0), 2).tolist())


if __name__ == "__main__":
    main()
