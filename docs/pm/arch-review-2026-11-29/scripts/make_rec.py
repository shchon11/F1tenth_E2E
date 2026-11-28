"""구조 심사(2026-11-29) 기록 도구 만들기: 현재 커밋에서 내보낸 exam_record.py를 복사해 세 가지만 더한 rec_arch.py를 씀.
  1) 결정마다 보상 성분(바퀴 out["lap"], 접촉 비용 out["contact"], 종류별 out["contact_kind"]) -> R["r_lap"], R["r_con"], R["r_kind"]
     (접촉 비용은 checkpoint의 contact_scale로: 학습과 같은 값. 시험 도구 기본은 1.0)
  2) 정책 평균 행동(pre-tanh 20개, float16) -> R["umean"], 실제로 몬 행동 -> R["uact"]
  3) 나머지는 원본 그대로 (주행·기록 비트 동일)
기존 파일은 건드리지 않음: 원본은 /data/pm-arch-review-2026-11-29/src 의 내보낸 사본에서 읽고, 결과는 같은 폴더에 새 파일로."""
import sys

SRC = "/data/pm-arch-review-2026-11-29/src/docs/research/plan-output-2026-11-01/tools/exam_record.py"
DST = "/data/pm-arch-review-2026-11-29/src/docs/research/plan-output-2026-11-01/tools/rec_arch.py"
s = open(SRC).read()
a1 = 'pr = PlanReward(env, float(ck["args"].get("gamma", 0.995)), dev)\n'
assert s.count(a1) == 1
s = s.replace(a1, a1 + 'pr.contact_scale = float(ck["args"].get("contact_scale", 1.0) or 1.0)   # (arch review) 학습과 같은 접촉 값\n'
              'print(f"[arch] contact_scale {pr.contact_scale}", flush=True)\n')
a2 = '    out = pr.decision(pts, pc["price"], restarted)\n'
assert s.count(a2) == 1
s = s.replace(a2, a2 + '    R.setdefault("r_lap", []).append(out["lap"].float().cpu()); R.setdefault("r_con", []).append(out["contact"].float().cpu())\n'
              '    R.setdefault("r_kind", []).append(out["contact_kind"].float().cpu())\n'
              '    R.setdefault("umean", []).append(mean.half().cpu()); R.setdefault("uact", []).append(u_.half().cpu())\n')
open(DST, "w").write(s)
print("wrote", DST)
