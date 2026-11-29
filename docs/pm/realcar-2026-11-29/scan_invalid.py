import sqlite3, struct, sys, numpy as np
def scans(db, topic='/scan', every=1):
    c = sqlite3.connect(db); tid = [r[0] for r in c.execute("select id from topics where name=?", (topic,))]
    if not tid: print('no topic', topic, [r[0] for r in c.execute('select name from topics')][:30]); return
    n = 0
    for (data,) in c.execute("select data from messages where topic_id=? order by timestamp", (tid[0],)):
        n += 1
        if n % every: continue
        o = 4 + 8
        (ln,) = struct.unpack_from('<I', data, o); o += 4 + ln; o += (-(o - 4)) % 4
        amin, amax, ainc, tinc, st, rmin, rmax = struct.unpack_from('<7f', data, o); o += 28
        (cnt,) = struct.unpack_from('<I', data, o); o += 4
        r = np.frombuffer(data, '<f4', cnt, o)
        yield amin, ainc, rmin, rmax, r
for db in sys.argv[1:]:
    R = []; meta = None
    for amin, ainc, rmin, rmax, r in scans(db, every=4):
        R.append(r.copy()); meta = (amin, ainc, rmin, rmax)
    if not R: continue
    R = np.stack(R); amin, ainc, rmin, rmax = meta
    ang = np.degrees(amin + ainc * np.arange(R.shape[1]))
    inv = ~np.isfinite(R) | (R <= rmin) | (R >= rmax) | (R == 0)
    f = inv.mean(0)
    print('\n==', db.split('/')[-1], 'scans', R.shape[0], 'beams', R.shape[1], 'rmin', rmin, 'rmax', rmax, 'overall invalid %.2f %%' % (100 * inv.mean()))
    al = np.where(f > 0.98)[0]
    def runs(ix):
        out = []; s = None; p = None
        for i in ix:
            if s is None: s = p = i
            elif i == p + 1: p = i
            else: out.append((s, p)); s = p = i
        if s is not None: out.append((s, p))
        return out
    print(' always-invalid (>98 %) beams:', len(al), [('%.1f..%.1f deg' % (ang[a], ang[b]), b - a + 1) for a, b in runs(al)])
    for lo, hi in ((59.7, 74.5), (117.5, 127.7), (-112.5, -112.0)):
        m = (ang >= lo) & (ang <= hi)
        Rm = np.where(inv[:, m], np.nan, R[:, m])
        print('  sector %.1f..%.1f: invalid %.1f %%, median valid range %.2f m, p5 %.2f m' % (lo, hi, 100 * f[m].mean(), np.nanmedian(Rm) if np.isfinite(Rm).any() else float('nan'), np.nanpercentile(Rm, 5) if np.isfinite(Rm).any() else float('nan')))
    near = np.where(np.nanmedian(np.where(inv, np.nan, R), 0) < 0.2)[0]
    print(' beams whose median valid range < 0.2 m:', len(near), [('%.1f..%.1f' % (ang[a], ang[b]), b - a + 1) for a, b in runs(near)])
    top = np.argsort(-f)[:8]
    print(' most-invalid beams:', [('%.1f deg' % ang[i], '%.0f %%' % (100 * f[i])) for i in top])
