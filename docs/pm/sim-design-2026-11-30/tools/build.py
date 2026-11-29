"""TENTH design round 4 (2026-11-30): entry/loading states and the training screens. Static HTML (no script), same grammar and
tokens as round 3 (docs/pm/sim-design-2026-11-28/round3/SPEC.md). Every number on the pages is a real one:
  scores   = ACE scores.tsv rows read by the PM on 2026-11-30 (IFAC 2026, real follower, 128 sessions)
  curves   = /data/p1runs/ace_ckpt/{p1a5,p1a8}_progress.jsonl (copied from ACE 03:21), 5-update moving average
  scenes   = round 3 scene renders and the app's own fleet capture (docs/pm/m7-2026-11-30/flow_b/12_b07_p1a5_full_a.png)
usage: python3 -I tools/build.py   ->  NN_name.html   then  tools/shot.sh out [0-9]*.html"""
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROG = "/data/p1runs/ace_ckpt/%s_progress.jsonl"

# ---- scores: update -> (clean streak laps, share of sessions without a hard hit, re-hit ratio, best lap s)
BASE = {"scan31b u475": (11.09, 0.391, 32.0, 7.785), "hs43b u900": (10.04, 0.414, 14.3, 7.791)}
SC = {
    "p1a5": {50: (5.74, .461, 24.2, 13.009), 100: (9.20, .742, 36.0, 9.963), 150: (9.82, .703, 15.2, 8.939),
             200: (10.24, .680, 24.4, 8.699)},
    "p1a8": {250: (11.00, .844, 26.6, 8.685)},
    "t7_next_full": {150: (9.81, .742, 39.2, 9.376), 200: (10.71, .781, 12.0, 8.656)},
    "p1a3": {50: (6.09, .570, 25.2, 12.611), 100: (8.05, .555, 22.6, 9.817)},
    "p1a4": {50: (0.08, .961, None, 44.954), 100: (5.74, .500, 35.3, 11.907), 150: (8.80, .727, 25.5, 9.767)},
    "p1b4": {100: (2.48, .562, 55.1, 22.800), 200: (8.12, .688, 24.1, 10.892)},
}
PARENT = {"p1a8": ("p1a5", 200), "t7_next_full": ("p1a3", 100)}      # forked from (run, update)


def prog(name):
    rows = [json.loads(l) for l in open(PROG % name)]
    return rows


def ma(v, k=5):
    out = []
    for i in range(len(v)):
        a = v[max(0, i - k + 1):i + 1]
        out.append(sum(a) / len(a))
    return out


P5, P8 = prog("p1a5"), prog("p1a8")
LAST8 = P8[-1]
STEP8 = sum(r["t_roll"] + r["t_upd"] for r in P8[-20:]) / 20.0
LEFT8 = (1000 - LAST8["update"]) * STEP8


def left(s):
    """time left: two units at most, minutes dropped from 10 h up"""
    h, m = int(s // 3600), int(s % 3600 // 60)
    return "%d시간" % round(s / 3600.0) if h >= 10 else ("%d시간 %d분" % (h, m) if h else "%d분" % m)


HM = left
LPM8 = ma([r["laps_per_min"] for r in P8])[-1]          # what the screens show: mean of the last 5 updates
SPD8 = ma([r["speed"] for r in P8])[-1]
LPM5 = ma([r["laps_per_min"] for r in P5])[-1]
print("p1a8 update", LAST8["update"], "laps/min %.2f" % LPM8, "speed %.2f" % SPD8,
      "s/update %.0f" % STEP8, "left", HM(LEFT8))
print("p1a5 update", P5[-1]["update"], "laps/min %.2f" % P5[-1]["laps_per_min"])

HEAD = ('<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>%s</title>'
        '<link rel="stylesheet" href="assets/base.css"><link rel="stylesheet" href="assets/add.css"></head><body>\n')


def page(fn, title, body):
    open(os.path.join(HERE, fn), "w").write(HEAD % title + body + "\n</body></html>\n")
    print("wrote", fn)


def now(pairs):
    return '<dl class="now">' + "".join(f"<div><dt>{a}</dt><dd class=\"num\">{b}</dd></div>" for a, b in pairs) + "</dl>"


def row(label, value, cls="", extra=""):
    return f'<div class="row {cls}"><label>{label}</label><b class="num">{value}</b>{extra}</div>'


# ------------------------------------------------------------------ entry: the session being built
# rows = what the server builds, in the order it sends its stage messages (quali.py / race.py: layout, engine, geometry,
# [lut], drivers)
STEPS = [("상자", "3개"), ("차", "Traxxas Slash 4x4"), ("코스", "IFAC 2026"), ("드라이버", "scan31b u475")]


def prep(elapsed, done, cur_frac, label):
    """top centre: the session line of the HUD, used before the session exists. One equal part per step."""
    n = len(STEPS)
    fill = 100.0 * (done + cur_frac) / n
    ticks = "".join(f'<u style="left:{100.0 * k / n:.1f}%"></u>' for k in range(1, n))
    lab = f'<span style="left:{100.0 * (done + 0.5) / n:.1f}%">{label}</span>' if label else ""
    return (f'<dl class="hud hud-tc"><dt>준비</dt><dd>{elapsed}</dd>'
            f'<div class="line"><i style="width:{fill:.1f}%"></i>{ticks}{lab}</div></dl>')


def steps(done, cur=True, fail=None, driver=None):
    out = []
    for k, (a, b) in enumerate(STEPS):
        if driver and a == "드라이버":
            b = driver
        if fail is not None and k == fail[0]:
            more = '<dl class="more">' + "".join(f"<div><dt>{x}</dt><dd>{y}</dd></div>" for x, y in fail[2]) + "</dl>"
            out.append(row(a, fail[1], "cur", more))
        elif k < done:
            out.append(row(a, b))
        elif k == done and cur:
            out.append(row(a, b, "cur"))
        else:
            out.append(row(a, b, "off"))
    return '<div class="rows">' + "".join(out) + "</div>"


# 01 just after "출발": the column turns into the steps, the camera starts to come down
page("01_entry_start.html", "준비 — 시작",
     '<img class="bg" src="assets/venue.jpg" alt=""><div class="film-l"></div><div class="film-t"></div>'
     + prep("0:01", 0, 0.5, "상자") + '<div class="title">달리기</div><div class="col">' + steps(0)
     + '<div class="sub"><span>그만</span></div></div>')

# 02 in the middle: the camera has come down to the car
page("02_entry_progress.html", "준비 — 진행",
     '<img class="bg" src="assets/hero.jpg" alt=""><div class="film-l"></div><div class="film-t"></div>'
     + prep("0:18", 3, 0.4, "드라이버") + '<div class="title">달리기</div><div class="col">' + steps(3)
     + '<div class="sub"><span>그만</span></div></div>')

# 03 the moment before the start: the HUD is the one of the session, the count sits where alerts go
page("03_entry_count.html", "출발 직전",
     '<img class="bg" src="assets/drive.jpg" alt=""><div class="film-t"></div><div class="film-b"></div>'
     '<dl class="hud hud-tl"><div><dt>무충돌 연속</dt><dd>0</dd></div><div><dt>최고 랩</dt><dd>—</dd></div>'
     '<div><dt>이번 랩</dt><dd>—</dd></div></dl>'
     '<dl class="hud hud-tc"><dt>남은 시간</dt><dd>2:00</dd><div class="line"><i style="width:0%"></i>'
     '<u style="left:50%"></u><span style="left:50%">상자 치움</span></div></dl>'
     '<div class="count">2</div>'
     '<dl class="hud hud-bc"><dd>0.0<small>m/s</small></dd></dl>')

# 04 a step failed: that row opens, the one white button is "다시"
page("04_entry_fail.html", "준비 — 실패",
     '<img class="bg" src="assets/venue.jpg" alt=""><div class="film-l"></div><div class="film-t"></div>'
     + prep("0:14", 3, 0.0, "드라이버") + '<div class="title">달리기</div><div class="col">'
     + steps(3, fail=(3, "불러오지 못함", [("까닭", "파일 없음"), ("파일", "p1a8/plan_u250.pt")]), driver="p1a8 u250")
     + '<div class="go focus">다시</div><div class="sub"><span>뒤로</span></div></div>')


# ------------------------------------------------------------------ charts (svg overlay, no axes, no legend)
def poly(pts, w=3.0, op=1.0):
    return (f'<polyline fill="none" stroke="#f4f4f1" stroke-opacity="{op}" stroke-width="{w}" stroke-linejoin="round" '
            f'stroke-linecap="round" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>')


def dot(x, y, r=6, fill=True, op=1.0):
    if fill:
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="#f4f4f1" fill-opacity="{op}"/>'
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="#0e0f11" stroke="#f4f4f1" stroke-opacity="{op}" stroke-width="2.5"/>'


def text(x, y, s, size=22, w=500, op=0.6, anchor="start"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{w}" fill-opacity="{op}" text-anchor="{anchor}" '
            f'style="font-feature-settings:\'tnum\' 1,\'liga\' 0,\'calt\' 0">{s}</text>')


def hline(x0, x1, y):
    return f'<line x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}" stroke="#f4f4f1" stroke-opacity=".30" stroke-width="2"/>'


class Chart:
    def __init__(self, x0, x1, y0, y1, u0, u1, v0, v1):
        self.x0, self.x1, self.y0, self.y1, self.u0, self.u1, self.v0, self.v1 = x0, x1, y0, y1, u0, u1, v0, v1

    def x(self, u):
        return self.x0 + (self.x1 - self.x0) * (u - self.u0) / float(self.u1 - self.u0)

    def y(self, v):
        v = min(max(v, min(self.v0, self.v1)), max(self.v0, self.v1))
        return self.y1 - (self.y1 - self.y0) * (v - self.v0) / float(self.v1 - self.v0)

    def pts(self, d):
        return [(self.x(u), self.y(v)) for u, v in d]


# ------------------------------------------------------------------ training list
RUNS = [("ACE", None, None), ("p1a8", "%.1f" % SC["p1a8"][250][0], f"{LAST8['update']} / 1000"),
        ("p1a5", "%.1f" % SC["p1a5"][200][0], f"{P5[-1]['update']} / 1000"), ("p1c", "—", "252 / 1000"),
        ("p1b4", "%.1f" % SC["p1b4"][200][0], "253 / 1000"), ("이 PC", None, None), ("p1a3cr", "5.6", "446 / 1000")]


def runs_menu(focus, lost=False):
    out, first = [], True
    for name, score, val in RUNS:
        if val is None:
            head = ('<span class="h"><i>무충돌 연속</i><i>업데이트</i></span>' if first else "")
            tag = ' <b>닿지 않음</b>' if (lost and name == "ACE") else ""
            out.append(f'<div class="grp{"" if first else " gap"}"><span>{name}{tag}</span>{head}</div>')
            first = False
            continue
        cls = "on" if name == focus else ("dim" if (name == "p1a3cr" or lost) else "")
        out.append(f'<div class="menu m w"><div class="{cls}">{name}<span class="cols"><i>{score}</i><i>{val}</i></span></div></div>')
        if name == focus:
            s = SC["p1a8"][250]
            out.append('<dl class="detail">' + "".join(f"<div><dt>{a}</dt><dd>{b}</dd></div>" for a, b in [
                ("분당 바퀴", "%.2f" % LPM8), ("속도", "%.2f m/s" % SPD8),
                ("최고 랩", "%.2f s" % s[3]), ("남은 시간", "—" if lost else HM(LEFT8))]) + "</dl>")
    out.append('<div class="menu m w"><div class="dim">시험 실행</div></div>')
    return "".join(out)


def trend_small():
    """bottom right of the list: the focused run's clean-streak scores against the baseline"""
    X0, X1 = 1180, 1600
    c = Chart(X0, X1, 960, 1090, 0, 1000, 4.0, 12.5)
    par = [(u, SC["p1a5"][u][0]) for u in (50, 100, 150, 200)]
    own = [(200, SC["p1a5"][200][0]), (250, SC["p1a8"][250][0])]
    b = BASE["scan31b u475"][0]
    s = text(X0, 936, "무충돌 연속")
    s += hline(X0, X1, c.y(b))
    s += text(X1 + 16, c.y(b) + 8, "scan31b u475", 22, 500, .6) + text(1824, c.y(b) + 8, "%.1f" % b, 22, 600, .6, "end")
    s += poly(c.pts(par), 3, .45) + poly(c.pts(own), 3.5)
    for u, v in par:
        s += dot(c.x(u), c.y(v), 5, False, .45)
    s += dot(c.x(250), c.y(own[-1][1]), 7)
    s += text(c.x(250) + 16, c.y(own[-1][1]) + 44, "%.1f" % own[-1][1], 30, 700, 1.0)
    s += text(X0, 1126, "u1") + text(X1, 1126, "u1000", anchor="end")
    return s


FLEET = '<img class="abs" src="assets/fleet_crop.jpg" alt="" style="left:%dpx;top:%dpx;width:%dpx">'

page("05_train_list.html", "훈련",
     FLEET % (730, 300, 1170)
     + '<svg class="ov" viewBox="0 0 1920 1200" font-family="Pretendard" fill="#f4f4f1">' + trend_small() + '</svg>'
     + now([("코스", "IFAC 2026"), ("구성", "p1_a8"), ("자리", "ACE GPU 1"), ("차", "1536")])
     + '<div class="title">훈련</div><div class="col" style="top:262px">' + runs_menu("p1a8")
     + '<div class="sub"><span>새 훈련</span><span>비교</span><span>뒤로</span></div></div>')

# 10 ACE out of reach: the rows of the last read stay, dim; no live cars
page("10_train_unreachable.html", "훈련 — ACE 닿지 않음",
     '<img class="bg" src="assets/venue.jpg" alt=""><div class="film-l"></div><div class="film-t"></div><div class="film-b"></div>'
     '<svg class="ov" viewBox="0 0 1920 1200" font-family="Pretendard" fill="#f4f4f1">' + trend_small() + '</svg>'
     + now([("코스", "IFAC 2026"), ("구성", "p1_a8"), ("자리", "ACE GPU 1"), ("읽음", "03:21")])
     + '<div class="title">훈련</div><div class="col" style="top:262px">' + runs_menu("p1a8", lost=True)
     + '<div class="sub"><span>다시 읽기</span><span>새 훈련</span><span>뒤로</span></div></div>')


# ------------------------------------------------------------------ training run
def run_charts(cursor=250):
    X0, X1, U0, U1 = 800, 1740, 1, LAST8["update"]
    s = ""
    cx = Chart(X0, X1, 0, 1, U0, U1, 0, 1).x(cursor)
    s += f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="222" y2="700" stroke="#f4f4f1" stroke-opacity=".45" stroke-width="2"/>'
    s += text(cx, 206, f"u{cursor}", 28, 700, 1.0, "middle")
    rows = [("무충돌 연속", 0, 4.0, 12.5, "%.1f", 250, 340), ("최고 랩", 3, 14.0, 7.2, "%.2f", 436, 526)]
    for label, k, v0, v1, fmt, y0, y1 in rows:
        c = Chart(X0, X1, y0, y1, U0, U1, v0, v1)
        b = BASE["scan31b u475"][k]
        s += text(X0, y0 - 44, label)
        s += hline(X0, X1, c.y(b))
        s += text(X0, c.y(b) - 10, "scan31b u475", 22, 500, .6) + text(X0 + 160, c.y(b) - 10, fmt % b, 22, 600, .6)
        par = [(u, SC["p1a5"][u][k]) for u in (50, 100, 150, 200)]
        own = [(200, SC["p1a5"][200][k]), (250, SC["p1a8"][250][k])]
        s += poly(c.pts(par), 3, .45) + poly(c.pts(own), 3.5)
        for u, v in par:
            s += dot(c.x(u), c.y(v), 6, False, .45)
        s += dot(c.x(250), c.y(own[-1][1]), 9)
        s += text(X1 + 18, c.y(own[-1][1]) + (30 if k == 0 else 10), fmt % own[-1][1], 30, 700, 1.0)
    c = Chart(X0, X1, 600, 690, U0, U1, 0.0, 7.0)                # laps a minute while training; the parent's part is dim
    s += text(X0, 578, "분당 바퀴")
    lp5 = ma([r["laps_per_min"] for r in P5])
    lp8 = ma([r["laps_per_min"] for r in P8])
    par = [(r["update"], v) for r, v in zip(P5, lp5) if r["update"] <= 200]
    own = [(200, par[-1][1])] + [(r["update"], v) for r, v in zip(P8, lp8)]
    s += poly(c.pts(par), 2.5, .45) + poly(c.pts(own), 3)
    s += dot(cx, c.y(dict(own).get(cursor, own[-1][1])), 9)
    s += text(X1 + 18, c.y(own[-1][1]) + 10, "%.2f" % own[-1][1], 30, 700, 1.0)
    s += text(X0, 734, "u1") + text(X1, 734, f"u{LAST8['update']} / 1000", anchor="end")
    return s


S8 = SC["p1a8"][250]


def run_page(fn, title, button):
    page(fn, title,
         FLEET % (830, 770, 960)
         + '<svg class="ov" viewBox="0 0 1920 1200" font-family="Pretendard" fill="#f4f4f1">' + run_charts() + '</svg>'
         + now([("코스", "IFAC 2026"), ("구성", "p1_a8"), ("자리", "ACE GPU 1"), ("업데이트당", "%.0f s" % STEP8),
                ("남은 시간", HM(LEFT8))])
         + '<div class="title">p1a8</div><div class="col"><div class="rows">'
         + row("지점", "u250", "on lr") + row("조건", "실차 방식")
         + row("무충돌 연속", "%.1f" % S8[0], "s") + row("세게 안 닿은 세션", "%.0f %%" % (100 * S8[1]), "s")
         + row("재접촉 비", "%.0f" % S8[2], "s") + row("최고 랩", "%.2f s" % S8[3], "s")
         + '</div>' + button
         + '<div class="sub"><span>차 보기</span><span>비교</span><span>질문</span><span>멈춤</span><span>뒤로</span></div></div>')


run_page("06_train_run.html", "훈련 실행", '<div class="go">달려 보기</div>')
# 09 the checkpoint is being fetched from ACE before the drive (5 132 800 bytes = the real file)
run_page("09_train_fetch.html", "훈련 실행 — 받는 중",
         '<div class="go wait"><span>받는 중</span><em class="num">3.2 / 5.1 MB</em><i style="width:62%"></i></div>')


# ------------------------------------------------------------------ comparison of runs
def cmp_charts(focus="p1a8"):
    X0, X1, U0, U1 = 800, 1540, 1, 300
    on = ["p1a8", "p1a5", "t7_next_full", "p1a4"]
    s = ""
    rows = [("무충돌 연속", 0, 0.0, 12.5, "%.1f", 200, 440), ("세게 안 닿은 세션", 1, 0.2, 1.0, "%.0f %%", 520, 730),
            ("최고 랩", 3, 14.0, 7.2, "%.2f s", 810, 1040)]
    for label, k, v0, v1, fmt, y0, y1 in rows:
        c = Chart(X0, X1, y0, y1, U0, U1, v0, v1)
        f = (lambda v: fmt % (100 * v)) if k == 1 else (lambda v: fmt % v)
        b = BASE["scan31b u475"][k]
        s += text(X0, y0 - 24, label)
        s += hline(X0, X1, c.y(b))
        ends = [(c.y(b), "scan31b u475", f(b), False)]
        for name in on:
            d = sorted((u, v[k]) for u, v in SC[name].items())
            if name in PARENT:
                pn, pu = PARENT[name]
                d = [(pu, SC[pn][pu][k])] + d
            hi = name == focus
            s += poly(c.pts(d), 4 if hi else 2.5, 1.0 if hi else .5)
            for u, v in d[(1 if name in PARENT else 0):]:
                s += dot(c.x(u), c.y(v), 7 if hi else 5, hi, 1.0 if hi else .5)
            ends.append((c.y(d[-1][1]), name, f(d[-1][1]), hi))
        ends.sort()
        ylab = None
        for y, name, val, hi in ends:                         # direct labels in one column, pushed apart
            y = y if ylab is None else max(y, ylab + 30)
            ylab = y
            s += text(X1 + 28, y + 8, name, 22, 600 if hi else 500, 1.0 if hi else .6)
            s += text(1824, y + 8, val, 22, 700 if hi else 500, 1.0 if hi else .6, "end")
    s += text(X0, 1090, "u1") + text(X1, 1090, "u300", anchor="end")
    return s


def cmp_rows():
    out = [row("조건", "실차 방식", "on lr"), row("기준", "scan31b u475")]
    for name, st in [("p1a8", "켬"), ("p1a5", "켬"), ("t7_next_full", "켬"), ("p1a4", "켬"), ("p1c", "끔"), ("p1b4", "끔")]:
        out.append(row(name, st, "s" + ("" if st == "켬" else " off")))
    return '<div class="rows">' + "".join(out) + "</div>"


page("07_train_compare.html", "비교",
     '<svg class="ov" viewBox="0 0 1920 1200" font-family="Pretendard" fill="#f4f4f1">' + cmp_charts() + '</svg>'
     + now([("코스", "IFAC 2026"), ("세션", "128")])
     + '<div class="title">비교</div><div class="col">' + cmp_rows()
     + '<div class="sub"><span>뒤로</span></div></div>')

# ------------------------------------------------------------------ nothing to show: no local run, ACE never read
page("08_train_empty.html", "훈련 — 비어 있음",
     '<img class="bg" src="assets/venue.jpg" alt=""><div class="film-l"></div><div class="film-t"></div>'
     '<div class="title">훈련</div><div class="col"><div class="rows">'
     + row("이 PC", "실행 없음", "off") + row("ACE", "닿지 않음", "off")
     + '</div><div class="go focus">새 훈련</div><div class="sub"><span>다시 읽기</span><span>뒤로</span></div></div>')
