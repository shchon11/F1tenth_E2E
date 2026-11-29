"""측정용 실행 조건 설정·레시피 파일(이 폴더 cfg/): p1a3c의 레시피 p1_a3_core에서 실행 조건만 바꿈. 응답 배율 1(커리큘럼 없음).
  la0    차의 응답, 속도 앞섬 0          la141  앞섬 0.141 s(학습과 같음)      la25  앞섬 0.25 s
  ideal  이상 실행(응답 없음)"""
import copy, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "..", "f1sim", "f1sim", "learn", "configs"))
out = os.path.join(HERE, "cfg"); os.makedirs(out, exist_ok=True)
allr = json.load(open(os.path.join(C, "recipes.json")))
def resolve(n):
    r = dict(allr[n])
    while r.get("extends"):
        b = r.pop("extends"); r = {**allr[b], **{k: v for k, v in r.items() if k != "_doc"}}
    return r
base = resolve("p1_a3_core")
e = json.load(open(os.path.join(C, "exec_response_la.json")))
for tag, la in (("la0", 0.0), ("la141", 0.141), ("la25", 0.25)):
    x = copy.deepcopy(e); x["speed"]["lookahead"] = la; x.pop("curriculum", None)
    fn = os.path.join(out, f"exec_{tag}.json"); json.dump(x, open(fn, "w"), indent=1)
    r = copy.deepcopy(base); r["exec"] = {"mode": "response", "config": fn, "nominal": False}
    json.dump(r, open(os.path.join(out, f"rec_{tag}.json"), "w"), indent=1)
r = copy.deepcopy(base); r.pop("exec", None)
json.dump(r, open(os.path.join(out, "rec_ideal.json"), "w"), indent=1)
print(sorted(os.listdir(out)), list(base))
