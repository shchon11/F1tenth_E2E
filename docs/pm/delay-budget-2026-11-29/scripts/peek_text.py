"""rosout / diagnostics / tf 의 내용을 훑어보기 (노드 이름, 드라이버 설정, 진단 값)."""
import sys, collections
sys.path.insert(0, '/home/shchon11/F1tenth_E2E/f1sim')
from f1sim.bag_profile.bagio import open_bag, CDR, dec_tf

def dec_log(b):
    r = CDR(b)
    sec = r.i32(); ns = r.u32()
    lvl = r.b[r.o]; r.o += 1
    name = r.string(); msg = r.string(); f = r.string(); fn = r.string(); line = r.u32()
    return sec + ns * 1e-9, lvl, name, msg

def dec_diag(b):
    r = CDR(b)
    st, _ = r.header()
    n = r.u32(); out = []
    for _ in range(n):
        lvl = r.b[r.o]; r.o += 1
        name = r.string(); msg = r.string(); hw = r.string()
        k = r.u32(); kv = []
        for _ in range(k):
            kv.append((r.string(), r.string()))
        out.append((lvl, name, msg, hw, kv))
    return st, out

bag = open_bag(sys.argv[1])
names = collections.Counter(); first = {}
for n, t, b in bag.iter_raw(['/rosout']):
    st, lvl, name, msg = dec_log(b)
    names[name] += 1
    key = (name, msg[:60])
    if key not in first:
        first[key] = (t, msg[:300])
print('ROSOUT nodes', names.most_common())
for (nm, _), (t, m) in sorted(first.items(), key=lambda x: x[1][0])[:150]:
    print('%7.2f %-30s %s' % (t, nm, m))
seen = {}
for n, t, b in bag.iter_raw(['/diagnostics']):
    st, sts = dec_diag(b)
    for lvl, name, msg, hw, kv in sts:
        if name not in seen:
            seen[name] = (t, st, msg, kv)
print('\nDIAG')
for nm, (t, st, msg, kv) in seen.items():
    print(nm, '|', msg, '|', kv[:20])
fr = collections.Counter()
for n, t, b in bag.iter_raw(['/tf', '/tf_static']):
    for e in dec_tf(b):
        fr[(n, e[0], e[1])] += 1
print('\nTF', fr)
