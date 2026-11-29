"""앞섬의 방향 규칙 수정 확인: p1_accel.py의 제동 시험(3 m/s에서 계획이 최대 제동으로 0까지, 0.1 s마다 실제 속도에서 다시)을
앞섬 0.141 / 0.25 s에서 예전 규칙과 고친 규칙(speed.lookahead_stop_ok)으로. 인자: 출력 json"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import p1_accel as PA  # noqa: E402
import f1sim.exec_response as ER  # noqa: E402

res = {}
_orig = PA.load_config
for stop_ok in (False, True):
    def lc(spec=None, _s=stop_ok):
        c = ER.load_config(spec); c["speed"]["lookahead_stop_ok"] = _s; return c
    PA.load_config = lc
    for T in (0.0, 0.141, 0.25):
        r = PA.run("resp", 0.0, True, T)
        res[f"{'fixed' if stop_ok else 'old'}_T{T:g}"] = r
        print(stop_ok, T, r, flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
