"""판정 채점: 판정 에이전트의 답(JSON {"1": "스캔"|"생성", ...})과 답지를 맞춰 정답률. 결과는 gen/blind_<tag>_score.json에 쌓는다.

  python docs/pm/sim-m4-2026-11-29/tools/blind_score.py --tag r1 --rep 1 --answer '{"1": "스캔", ...}'
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "gen")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--answer", required=True)
    ap.add_argument("--answers", default=os.environ.get("TENTH_BLIND_ANSWERS", "/data/tenth/blind_answers"))
    a = ap.parse_args()
    key = json.load(open(os.path.join(a.answers, f"blind_{a.tag}_{a.rep}.json")))
    ans = json.loads(a.answer)
    rows = []
    ok = 0
    for i, k in enumerate(key, 1):
        truth = "스캔" if k.startswith("real:") else "생성"
        said = ans.get(str(i), "?")
        hit = said == truth
        ok += hit
        rows.append({"n": i, "truth": k, "said": said, "ok": hit})
    acc = ok / len(key)
    real_ok = sum(r["ok"] for r in rows if r["truth"].startswith("real:"))
    gen_ok = sum(r["ok"] for r in rows if r["truth"].startswith("gen:"))
    path = os.path.join(OUT, f"blind_{a.tag}_score.json")
    all_ = json.load(open(path)) if os.path.exists(path) else {}
    all_[str(a.rep)] = {"accuracy": round(acc, 3), "real_right": real_ok, "gen_right": gen_ok, "rows": rows}
    accs = [v["accuracy"] for k_, v in all_.items() if k_ != "mean"]
    all_["mean"] = round(sum(accs) / len(accs), 3) if accs else None
    json.dump(all_, open(path, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({"rep": a.rep, "accuracy": round(acc, 3), "real_right": f"{real_ok}/13", "gen_right": f"{gen_ok}/13",
                      "missed_gen": [r["truth"] for r in rows if r["truth"].startswith("gen:") and not r["ok"]]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
