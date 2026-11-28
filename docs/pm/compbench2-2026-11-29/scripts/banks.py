"""Box-layout banks of the realmaps suites: layouts, boxes per layout, generator statistics (info.json of each bank)."""
import os, sys, json, glob
D = sys.argv[1] if len(sys.argv) > 1 else "/data/compbench2/data/banks"
print("| 묶음 | 지도 | 배치 | 상자 3/2/1/0개 배치 수 | 판정 | 실패 | 다시 뽑음 | 옮김 | 떨어뜨림 |\n|---|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(os.path.join(D, "real*_*/info.json"))):
    i = json.load(open(f))
    b = i.get("boxes_per_layout", {})
    st = i.get("stats", {})
    kind = "개발" if "/realmaps_" in f else "확인"
    print(f"| {kind} | {os.path.basename(os.path.dirname(f)).split('_', 1)[1]} | {i.get('n')} | "
          f"{b.get('3', 0)}/{b.get('2', 0)}/{b.get('1', 0)}/{b.get('0', 0)} | {st.get('judged')} | {st.get('failed')} | "
          f"{st.get('redrawn')} | {st.get('moved')} | {st.get('dropped')} |")
