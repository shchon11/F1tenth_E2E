"""실행 B(p1b) 학습 상자 묶음 합치기: 트랙 하나를 여러 프로세스(시드가 다름)로 나눠 만든 layout_bank.py 조각들을 트랙별로 이어 붙여
한 파일로 (layout_bank_par.merge는 같은 트랙이 두 조각에 있으면 거절하므로 따로). 판정은 5 cm 격자 지도(+smooth 없음: 판정기의 거리
계산이 16배 작음)에서 했고, 학습 지도(+smooth)와 트랙 이름·중심선 길이가 같은지 여기서 확인함(env의 묶음 검사와 같은 0.01 m).
인자: 출력.pt 학습세계.json 조각.pt ..."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "f1sim"))


def main():
    out, world, parts = sys.argv[1], sys.argv[2], sys.argv[3:]
    per, C, judge = {}, None, None
    for f in parts:
        d = torch.load(f, map_location="cpu", weights_only=False)
        if C is not None and d["C"] != C:
            raise SystemExit(f"slots differ: {C} vs {d['C']} ({f})")
        C, judge = d["C"], judge or d["judge"]
        for n, v in d["per_track"].items():
            if n not in per:
                per[n] = dict(sid=[v["sid"]], pose=[v["pose"]], lap=[v["lap"]], length=v["length"])
            else:
                if abs(per[n]["length"] - v["length"]) > 1e-6:
                    raise SystemExit(f"{n}: lengths differ between parts")
                per[n]["sid"].append(v["sid"]); per[n]["pose"].append(v["pose"]); per[n]["lap"].append(v["lap"])
    for n, v in per.items():
        v["sid"], v["pose"], v["lap"] = torch.cat(v["sid"]), torch.cat(v["pose"]), torch.cat(v["lap"])
    # the training env's names and lengths (+smooth walls)
    from f1sim.learn import common
    from f1sim.track import TrackTensors
    names = [t.strip() for t in json.load(open(world))["tracks"].split(",") if t.strip()]
    trs, _ = common.load_tracks(names, racelines=False)
    tt = TrackTensors(trs, torch.device("cpu"))
    want = {tr.name: float(tt.length[i]) for i, tr in enumerate(trs)}
    for n, v in per.items():
        if n not in want:
            raise SystemExit(f"bank track {n} is not in the training world ({sorted(want)})")
        if abs(v["length"] - want[n]) > 0.01:
            raise SystemExit(f"{n}: {v['length']:.3f} m in the bank, {want[n]:.3f} m in the training world")
        print(f"{n}: {v['sid'].shape[0]} layouts, {float((v['sid'] >= 0).sum(1).float().mean()):.2f} boxes a layout, "
              f"pieces {sorted(set(v['sid'][v['sid'] >= 0].tolist()))}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(dict(per_track=per, C=C, judge=dict(judge, grid="5 cm (no +smooth)", parts=len(parts))), out)
    print("missing from the bank (need their own file, e.g. an empty layout):", sorted(set(want) - set(per)))


if __name__ == "__main__":
    main()
