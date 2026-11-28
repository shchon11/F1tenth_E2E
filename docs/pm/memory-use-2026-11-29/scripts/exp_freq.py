"""5번 질문: 학습 중 '직전 만남에서 닿은 상자를 다시 만나는' 사건이 update 하나에 몇 번 들어오고, 그 가운데 몇 %가 원인(지난 만남)과
결과(이번 접근)를 한 BPTT 창에 함께 담는가 -- 학습 기록(progress.jsonl, args.json)과 코드의 학습 설정, 시험 기록의 시간 간격으로 추정.

코드 사실(plan_rl.py): 판 40 s(장면 판 13 s), 상자 판 = 보통 판의 50 %(prop_fraction), 장면 판 = 차의 25 %(scene_share = 결정의 25 %),
rollout T = 64 x K(K 2..4 자동), 기억 학습 = rollout 전체를 한 열로 + 앞 rollout의 마지막 80결정(--mem-prev 80)을 지금 가중치로 다시
돌려 시작 상태를 만듦(그 80결정은 특징을 떼어 냄(detach): 기울기는 GRU 가중치까지만, 스캔 인코더에는 안 감). 판이 바뀌면 기억 0.
가정: rollout 안 결정 위치는 고르게 분포(판과 rollout은 맞물리지 않음). 원인 시각 = 지난 만남(가장 가까운 순간), 결과 시각 = 이번 만남의 접근(4 m 앞).
인자: out.md order_all.json run=progress.jsonl:args.json:그룹이름[:마지막 update 수] ..."""
import sys, json
import numpy as np

PREFIX = 80
REL_DEC = 15          # decisions per approach whose action matters (1.5 s before the box)


def main():
    out = sys.argv[1]
    O = json.load(open(sys.argv[2]))
    L = []
    for spec in sys.argv[3:]:
        run, rest = spec.split("=")
        prog, argp, grp = rest.split(":")[:3]
        last_n = int(rest.split(":")[3]) if len(rest.split(":")) > 3 else 100
        rows = [json.loads(l) for l in open(prog) if l.strip()]
        rows = [r for r in rows if r["update"] > rows[-1]["update"] - last_n]
        a = json.load(open(argp))["args"]
        envs = int(a["envs"]); ep_s = 40.0
        Ts = np.array([r["horizon"] for r in rows])
        cp = np.array([r["contacts_prop_per_min"] for r in rows]); sh = np.array([r.get("scene_share", 0.0) for r in rows])
        sc_box_end = np.array([r["scene_ended_kind"][1] for r in rows if r.get("scene_ended_kind")])
        sc_box_hit = np.array([r["scene_hit_kind"][1] for r in rows if r.get("scene_hit_kind")])
        dts = np.array(O[grp]["dt_hit_next"], float)          # hit encounter start -> next approach (4 m before) [decisions]
        dts = dts[dts > 0]
        dta = np.array(O[grp]["dt_app"], float)               # approach -> next approach of the same box
        T_mean = Ts.mean()
        ord_carmin = (1 - sh.mean()) * envs * T_mean * 0.1 / 60
        n_c = cp.mean() * ord_carmin
        p_same_ep = np.mean(np.clip((ep_s * 10 - dts) / (ep_s * 10), 0, 1))
        p_scene = np.mean(dts <= 110)                              # scene: hit ~2 s in, 13 s long
        ev_ord = n_c * p_same_ep
        ev_sc = sc_box_hit.mean() * p_scene if len(sc_box_hit) else 0.0
        # BPTT coverage over the measured T mix
        cov, cov_enc = [], []
        for T in Ts:
            pos = np.arange(T)
            cov.append(np.mean([(pos >= d - PREFIX).mean() for d in dts]))
            cov_enc.append(np.mean([(pos >= d).mean() for d in dts]))
        cov, cov_enc = float(np.mean(cov)), float(np.mean(cov_enc))
        cov_a = float(np.mean([np.mean([(np.arange(T) >= d - PREFIX).mean() for d in dta]) for T in Ts]))
        dec_all = envs * T_mean
        n_ev = ev_ord + ev_sc
        L.append(f"\n## {run} (마지막 {len(rows)} update; 학습 차 {envs}대, rollout 길이 평균 {T_mean:.0f}결정 = {np.mean(Ts == 256) * 100:.0f} % 256 / {np.mean(Ts == 192) * 100:.0f} % 192 / {np.mean(Ts == 128) * 100:.0f} % 128)")
        L.append(f"- update당 결정 {dec_all / 1e3:.0f}k, 보통 판 차-분 {ord_carmin:.0f} (장면 판 몫 {sh.mean():.2f})")
        L.append(f"- 보통 판 상자 접촉 {cp.mean():.3f}/분 -> update당 약 {n_c:.0f}번; 같은 판 안에서 그 상자를 다시 만날 확률 {p_same_ep:.2f} (닿음 -> 다음 접근 중앙 {np.median(dts):.0f}결정, 판 40 s)")
        L.append(f"- 장면 판(13 s, 닿기 2 s 전에서 시작) 가운데 상자 장면 끝 {sc_box_end.mean():.0f}/update, 그 안에서 상자에 다시 세게 {sc_box_hit.mean():.1f}번 x 13 s 안에 다음 접근 {p_scene:.2f}")
        L.append(f"- => '직전 만남에서 닿은 상자를 다시 만남' 약 {n_ev:.0f}번/update (보통 판 {ev_ord:.0f} + 장면 판 {ev_sc:.0f}); 그 접근의 결정 약 {n_ev * REL_DEC:.0f}개 = update 결정의 {100 * n_ev * REL_DEC / dec_all:.2f} %")
        L.append(f"- BPTT 창(rollout 안 위치 + 앞 80결정)이 원인과 결과를 함께 담는 몫: {100 * cov:.0f} % (스캔 인코더까지 기울기가 닿는 몫 = 원인이 떼어 내지 않은 구간에 있는 몫 {100 * cov_enc:.0f} %); "
                 f"'지난 바퀴에 본 상자 -> 이번 접근'(간격 중앙 {np.median(dta):.0f}결정)은 {100 * cov_a:.0f} %")
    txt = "\n".join(L)
    print(txt)
    open(out, "w").write(txt)


if __name__ == "__main__":
    main()
