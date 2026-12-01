## 훈련 목록 오른쪽의 추이 그래프(12-01): 고른 실행의 업데이트마다 학습 값(progress.jsonl, 서버 train_trend).
## 그림 넷, 모두 아래가 0(작은 값)이고 위로 커진다(12-01 책임자: 접촉·멈춤만 위가 0이라 헷갈렸다). 단위는 그림 이름에. 선 끝에 값.
##   1 분당 바퀴             (랩 시간 보상 실행: 깨끗한 랩 시간 = 굵은 선 + 분당 바퀴 = 옅은 선, 채점의 최고 랩 = 점(같은 s 축))
##   2 평균 속도 m/s
##   3 분당 접촉(벽 + 상자, 학습 기록 contacts_wall_per_min + contacts_prop_per_min) 로그 눈금 0 ~ 30
##                           (12-01: 0 ~ 2 눈금이라 학습 초반 25/분이 잘려 1.98에서 평평해 보였다)  (랩 시간 보상: + 깨끗한 랩 %)
##   4 멈춤 %(0.3 m/s 아래인 결정의 몫)
## 선 = 최근 SMOOTH 업데이트 평균(업데이트마다 값은 흔들림이 커서). 올려 둔 자리의 값은 그 업데이트의 값 그대로.
## 축은 실행을 바꿔도 같다(12-01 책임자: 실행마다 자기 값 범위로 맞추면 기록이 짧은 실행의 작은 흔들림이 크게 보였다):
##   세로 = 지표마다 고정 눈금(SCALES, 허브의 실행 17개 값 분포로 정함), 눈금 값 셋을 그림 왼쪽에. 넘는 값은 끝에 붙여 그린다.
##   가로 = u1 ~ x_end(목록의 실행들의 목표 update 중 가장 큰 것, 보통 1000): 같은 update는 어느 실행에서나 같은 자리.
##   이어 받은 실행은 부모 구간(u1 ~ 갈라진 지점)을 흐리게 앞에 그린다. 이어 받은 직후의 낮은 값도 그대로 그린다(축은 고정).
## 고른 지점(체크포인트) = 세로선, 지점들 = 아래 짧은 눈금.
## 마우스: 올리기 = 그 업데이트의 값을 보임(아무것도 바뀌지 않음), 한 번 누름 = 가장 가까운 지점을 고름(picked).
## (12-02) 관전 화면의 그래프 판도 이 그림 그대로 쓴다(compact: 폭·높이만 줄임, 글자 크기·눈금·색·선 끝 글은 같음). 관전에서는
## 고를 지점이 없어 누름이 아무것도 하지 않고(pickable = false), 세로선(sel_u) = 학습 차 묶음의 지금 update.
class_name TrendGraphs
extends Control

signal picked(u: int)

const PX0 := 20.0                    # 그림 x 범위(이 컨트롤 안). 훈련 목록의 자리(관전 판은 compact로 바꿈)
const PX1 := 880.0
const GH := 124.0                    # 그림 하나의 선 높이(눈금 값과 다음 그림 이름이 닿지 않게 150 -> 124)
const GTOP := 48.0                   # 그림 이름 아래 선이 시작하는 높이(이름과 맨 위 눈금 값 사이를 띄움)
const NAME_Y := 20.0                 # 그림 이름의 글줄
const GSTEP := 186.0                 # 그림 사이
const SMOOTH := 5
const PARENT_A := 0.35
const SECOND_A := 0.45
const DRAW_IN_S := 0.4
## 지표마다 고정 세로 눈금 [아래, 위, 눈금 값들](배율을 곱한 값: 멈춤·깨끗한 랩은 %). 허브의 실행 17개(2,980 업데이트)에서
## 분당 바퀴 p99 6.9(최대 7.6) · 속도 최대 4.9 m/s · 접촉 중앙 0.39(학습 끝 무렵 0.1~1.6) · 깨끗한 랩 시간 8.4~14.9 s(p1~p99)
## 네 번째 값 "log" = 로그 눈금(log(1 + v)): 학습 초반 수십 /분에서 끝 무렵 0.1 /분까지 한 그림에
const SCALES := {
	"laps_per_min": [0.0, 8.0, [0.0, 4.0, 8.0]],
	"speed": [0.0, 6.0, [0.0, 3.0, 6.0]],
	"contacts_per_min": [0.0, 30.0, [0.0, 1.0, 10.0, 30.0], "log"],
	"stopped": [0.0, 100.0, [0.0, 50.0, 100.0]],
	"lap_clean_time_med": [6.0, 14.0, [6.0, 10.0, 14.0]],
	"lap_clean_share": [80.0, 100.0, []],
}
## 0 ~ 1: 그 지표의 눈금에서 값의 높이(눈금 밖은 끝에 붙임)
static func norm(key: String, v: float) -> float:
	var sc: Array = SCALES[key]
	var lo := float(sc[0])
	var hi := float(sc[1])
	if sc.size() > 3 and String(sc[3]) == "log":
		return clampf(log(1.0 + maxf(v - lo, 0.0)) / log(1.0 + hi - lo), 0.0, 1.0)
	return clampf((v - lo) / maxf(hi - lo, 1e-9), 0.0, 1.0)
## 고정 눈금이 없는 열(앞으로 더해질 값)의 범위에서 뺄 이어 받은 직후 업데이트 수(차를 전부 새로 놓아 낮게 찍힘)
const SKIP_AFTER_FORK := 2

var own: Dictionary = {}             # 추이 열(update + TREND_KEYS)
var parent: Dictionary = {}          # 부모 실행의 추이(갈라진 지점까지 그림)
var parent_u := 0
var scores: Array = []               # [{u, best}] 채점(최고 랩 s): 깨끗한 랩 시간과 같은 축의 점
var cks: Array = []                  # 지점(체크포인트) 업데이트들
var sel_u := -1
var now_u := 0
var total_u := 0
var hover_u := -1
## (12-01) 겹쳐 보는 다른 학습: [{name, trend, color}] 1~3개. 같은 가로축(update), 굵은 선(그림의 주 열)만, 선 끝에 이름.
## 그 열이 없는 학습은 그 그림에서 빠짐
var overlays: Array = []
const OVERLAY_COLORS := [Color(0.42, 0.75, 1.0), Color(1.0, 0.64, 0.28), Color(0.62, 0.90, 0.46)]
var x_end := 0                       # 가로축 끝(목록의 실행들 가운데 가장 큰 목표 update). 0이면 이 실행의 목표·지금
## 그림 자리(이 인스턴스): 기본 = 훈련 목록(위 상수), 관전 판 = compact()
var px0 := PX0
var px1 := PX1
var gh := GH
var gtop := GTOP
var gstep := GSTEP
## 누름 = 가장 가까운 지점을 고름(훈련 목록). false면 누름은 아무것도 하지 않고 손 모양 커서도 없음(관전)
var pickable := true
var _anim_t0 := -10.0
var _font: Font
var _fb: Font


func _ready() -> void:
	mouse_filter = Control.MOUSE_FILTER_STOP
	mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND if pickable else Control.CURSOR_ARROW
	mouse_exited.connect(func():
		hover_u = -1
		queue_redraw())


## 좁고 낮은 자리(관전 판): 그림 폭 w, 그림 하나의 선 높이 p_gh, 그림 사이 p_gstep. 글자 크기·눈금 값·선 끝 글은 그대로
func compact(w: float, p_gh: float, p_gstep: float, p_gtop: float = 44.0) -> void:
	px1 = px0 + w
	gh = p_gh
	gstep = p_gstep
	gtop = p_gtop
	queue_redraw()


## 그림 넷 + 가로 눈금 글까지의 높이
func height() -> float:
	return 4.0 * gstep + 24.0


func _fonts() -> void:
	if _font == null:
		_font = Look.font(500)
		_fb = Look.font(700, true)


## 실행 하나의 값(바뀌면 0.4 s에 왼쪽에서 오른쪽으로 그려짐; 같은 실행의 새 값이면 그대로)
func set_run(p_own: Dictionary, p_parent: Dictionary, p_parent_u: int, p_scores: Array, p_cks: Array, p_sel: int, p_now: int,
		p_total: int, animate: bool) -> void:
	own = p_own
	parent = p_parent
	parent_u = p_parent_u
	scores = p_scores
	cks = p_cks
	sel_u = p_sel
	now_u = p_now
	total_u = p_total
	if animate:
		_anim_t0 = App.elapsed_s()
	queue_redraw()


func set_overlays(list: Array) -> void:
	overlays = list
	queue_redraw()


## 올려 둔 자리를 보일 수 있는 가장 오른쪽 update(그 학습의 값이 있는 끝). 값 밖에서는 세로선·u 글을 숨김
func data_end() -> int:
	var m := -1
	var ou: Array = own.get("update", [])
	if not ou.is_empty():
		m = int(ou[ou.size() - 1])
	if parent_u > 0:
		m = maxi(m, parent_u)
	return m


func lap_run() -> bool:
	return own.has("lap_clean_time_med") or parent.has("lap_clean_time_med")


## 그림 넷: [이름, [[열, 형식, 배율, 뒤집음(작을수록 좋음), 굵은 선인가], ...], 점(채점)을 그 그림의 첫 선 축에]
func specs() -> Array:
	var g1: Array = [Copy.G_LAPS_PER_MIN, [["laps_per_min", "%.2f", 1.0, false, true]], false]
	var g3: Array = [Copy.G_CONTACTS_PER_MIN, [["contacts_per_min", "%.2f", 1.0, false, true]], false]
	if lap_run():
		g1 = [Copy.G_CLEAN_TIME, [["lap_clean_time_med", "%.2f s", 1.0, false, true],
			["laps_per_min", "%.2f", 1.0, false, false]], true]
		g3 = [Copy.G_CONTACTS_CLEAN, [["contacts_per_min", "%.2f", 1.0, false, true],
			["lap_clean_share", "%.0f %%", 100.0, false, false]], false]
	return [g1, [Copy.G_SPEED, [["speed", "%.2f m/s", 1.0, false, true]], false], g3,
		[Copy.G_STOPPED, [["stopped", "%.1f %%", 100.0, false, true]], false]]


## 가로축: 늘 u1부터(이어 받은 실행은 부모 구간이 앞에)
func _xmin() -> float:
	return 1.0


## 가로축 끝: 목록 공통(x_end), 없으면 이 실행의 목표 update. 지금이 넘으면 지금까지
func _xmax() -> float:
	var m := maxf(maxf(float(now_u), float(maxi(x_end, total_u))), 2.0)
	var ou: Array = own.get("update", [])
	if not ou.is_empty():
		m = maxf(m, float(ou[ou.size() - 1]))
	return m


func x_of(u: float) -> float:
	var a := _xmin()
	return px0 + (px1 - px0) * clampf((u - a) / maxf(_xmax() - a, 1.0), 0.0, 1.0)


func u_of(x: float) -> int:
	var a := _xmin()
	return int(round(a + clampf((x - px0) / (px1 - px0), 0.0, 1.0) * maxf(_xmax() - a, 1.0)))


## (업데이트, 값) 쌍: 부모(갈라진 지점까지) / 자기. 값 = 최근 SMOOTH 업데이트 평균(없는 값은 건너뜀, 빈 구간은 끊음)
static func points(tr: Dictionary, key: String, scale: float, upto: int = -1, smooth: int = SMOOTH) -> Array:
	var out: Array = []
	var us: Array = tr.get("update", [])
	var vs: Array = tr.get(key, [])
	var win: Array = []
	for i in mini(us.size(), vs.size()):
		var u := int(us[i])
		if upto >= 0 and u > upto:
			break
		var v = vs[i]
		if v == null:
			win.clear()
			out.append(null)                   # 끊음
			continue
		win.append(float(v) * scale)
		if win.size() > smooth:
			win.pop_front()
		var s := 0.0
		for w in win:
			s += float(w)
		out.append(Vector2(u, s / win.size()))
	return out


## 그 업데이트의 값 그대로(올려 둔 자리): 없으면 null
static func raw_at(tr: Dictionary, key: String, u: int) -> Variant:
	var us: Array = tr.get("update", [])
	var i := us.bsearch(u)
	if i < us.size() and int(us[i]) == u:
		var vs: Array = tr.get(key, [])
		return vs[i] if i < vs.size() else null
	return null


## 세로 범위: 고정 눈금이 있으면 그것, 없으면 값에서(이어 받은 직후 SKIP_AFTER_FORK 업데이트는 빼고)
func _scale_of(key: String, vals: Array) -> Vector2:
	if SCALES.has(key):
		return Vector2(float(SCALES[key][0]), float(SCALES[key][1]))
	return _range(vals)


static func _range(vals: Array) -> Vector2:
	var a := vals.duplicate()
	a.sort()
	var lo: float = a[int(0.02 * (a.size() - 1))]
	var hi: float = a[int(ceil(0.98 * (a.size() - 1)))]
	var pad := maxf((hi - lo) * 0.10, maxf(absf(hi) * 0.02, 1e-3))
	return Vector2(lo - pad, hi + pad)


func _draw() -> void:
	_fonts()
	var frac := clampf((App.elapsed_s() - _anim_t0) / DRAW_IN_S, 0.0, 1.0)
	var xclip := lerpf(px0, px1, frac) if frac < 1.0 else INF
	var xlo := _xmin()
	var any := not (own.get("update", []) as Array).is_empty()
	var sp := specs()
	for gi in sp.size():
		var g: Array = sp[gi]
		var top := gi * gstep
		draw_string(_font, Vector2(px0, top + NAME_Y), String(g[0]), HORIZONTAL_ALIGNMENT_LEFT, -1, 22, Look.DIM)
		if not any:
			continue
		var ends: Array = []              # [y, 글, 색]
		for li in (g[1] as Array).size():
			var ln: Array = g[1][li]
			var key := String(ln[0])
			var scale := float(ln[2])
			var inv := bool(ln[3])
			var main := bool(ln[4])
			var pp := _from(points(parent, key, scale, parent_u), xlo) if parent_u > 0 else []
			var op := points(own, key, scale)
			var ovs: Array = []               # [[점들, 색, 이름]] 겹친 학습(주 열만, 가로축 안)
			if main:
				var xe0 := _xmax()
				for ov in overlays:
					var opv := points((ov as Dictionary).get("trend", {}), key, scale).filter(func(q): return q == null or (q as Vector2).x <= xe0)
					if opv.any(func(q): return q != null):
						ovs.append([opv, ov.color, String(ov.name)])
			var vals: Array = []
			for ov in ovs:
				for q in ov[0]:
					if q != null and not SCALES.has(key):
						vals.append((q as Vector2).y)
			for p in pp + op:
				if p != null and not (parent_u > 0 and (p as Vector2).x > parent_u and (p as Vector2).x <= parent_u + SKIP_AFTER_FORK):
					vals.append((p as Vector2).y)
			var dots: Array = []
			if li == 0 and bool(g[2]):
				for s in scores:
					if s.get("best") != null and float(s.u) >= xlo:
						dots.append(Vector2(float(s.u), float(s.best)))
						vals.append(float(s.best))
			if vals.is_empty():
				continue
			var r := _scale_of(key, vals)
			var y0 := top + gtop
			var yf := func(v: float) -> float:
				var k := TrendGraphs.norm(key, v) if SCALES.has(key) else clampf((v - r.x) / maxf(r.y - r.x, 1e-9), 0.0, 1.0)
				return (y0 + gh * k) if inv else (y0 + gh - gh * k)
			if main:
				_ticks(key, yf, inv)
			var col := Look.WHITE if main else Color(Look.WHITE, SECOND_A)
			var w := 3.0 if main else 2.0
			for ov in ovs:                     # 겹친 학습: 흰 선 아래에 색 선, 끝에 이름(작게)
				_line(ov[0], yf, ov[1], 2.0, xclip)
				var olast: Variant = null
				for q in ov[0]:
					if q != null:
						olast = q
				if olast != null and frac >= 1.0:
					ends.append([yf.call((olast as Vector2).y), String(ov[2]), ov[1], false,
						minf(x_of((olast as Vector2).x) + 12.0, px1 + 18.0), 20])
			_line(pp, yf, Color(col, col.a * PARENT_A), w, xclip)
			_line(op, yf, col, w, xclip)
			for d in dots:
				var dp := Vector2(x_of(d.x), yf.call(d.y))
				if dp.x <= xclip:
					draw_circle(dp, 7.0, Look.INK)
					draw_arc(dp, 7.0, 0, TAU, 20, Look.WHITE, 2.5, true)
			# 선 끝 값(자기 구간의 마지막 값, 없으면 부모의)
			var last: Variant = null
			for p in op:
				if p != null:
					last = p
			if last == null:
				for p in pp:
					if p != null:
						last = p
			# 눈금 위로 넘은 끝 값: 선 끝 위에 작은 ▲(값은 옆 글에 그대로)
			if last != null and frac >= 1.0 and SCALES.has(key) and (last as Vector2).y > float(SCALES[key][1]):
				var ax := x_of((last as Vector2).x)
				draw_colored_polygon(PackedVector2Array([Vector2(ax - 7, y0 - 4), Vector2(ax + 7, y0 - 4), Vector2(ax, y0 - 16)]), col)
			if last != null and frac >= 1.0:
				ends.append([yf.call((last as Vector2).y), String(ln[1]) % (last as Vector2).y, col, main,
					minf(x_of((last as Vector2).x) + 16.0, px1 + 18.0)])      # 선이 끝난 바로 오른쪽(가로축이 고정이라 선이 중간에서 끝남)
			# 올려 둔 자리의 값(그 업데이트 그대로)
			if hover_u >= 1:
				var src: Dictionary = parent if (parent_u > 0 and hover_u <= parent_u) else own
				var hv = raw_at(src, key, hover_u)
				if hv != null:
					var hy: float = yf.call(float(hv) * scale)
					var hx := x_of(hover_u)
					draw_circle(Vector2(hx, hy), 5.0, col)
					var right := hx < px1 - 200
					draw_string(_fb, Vector2(hx + 12 if right else hx - 212, hy - 8), String(ln[1]) % (float(hv) * scale),
						HORIZONTAL_ALIGNMENT_LEFT if right else HORIZONTAL_ALIGNMENT_RIGHT, 200, 22, col)
		ends.sort_custom(func(a, b): return float(a[0]) < float(b[0]))
		# 겹치지 않게 아래로 쌓고, 그림 아래(가로축 글 줄)로 넘치면 쌓은 것을 통째로 올림
		var ys: Array = []
		var yprev := -INF
		for e in ends:
			var fs: int = int(e[5]) if (e as Array).size() > 5 else (28 if bool(e[3]) else 24)
			var y := maxf(float(e[0]), yprev + float(fs) + 2.0)
			yprev = y
			ys.append(y)
		var over: float = (float(ys[ys.size() - 1]) - (top + gtop + gh)) if not ys.is_empty() else 0.0
		var hx0 := x_of(float(hover_u)) if hover_u >= 1 else INF
		for ei in ends.size():
			var e: Array = ends[ei]
			# (12-02) 올려 둔 자리 가까이의 이 학습 선 끝 값은 그리지 않음(올린 자리의 값과 겹쳐 읽히지 않았다). 겹친 학습 이름은 그대로
			if e.size() <= 5 and absf(float(e[4]) - hx0) < 240.0:
				continue
			var fs2: int = int(e[5]) if e.size() > 5 else (28 if bool(e[3]) else 24)
			var y2: float = float(ys[ei]) - maxf(over, 0.0)
			draw_string(_fb if bool(e[3]) else _font, Vector2(float(e[4]), y2 + 10), String(e[1]), HORIZONTAL_ALIGNMENT_LEFT, -1,
				fs2, e[2])
	if not any:
		return
	var yb := sp.size() * gstep - 6.0
	# 지점들(짧은 눈금) + 고른 지점(세로선)
	for c in cks:
		if float(c) < xlo:
			continue
		var cx := x_of(float(c))
		draw_line(Vector2(cx, yb - 14), Vector2(cx, yb - 4), Color(Look.WHITE, 0.35), 2.0)
	if sel_u >= xlo:
		var sx := x_of(float(sel_u))
		draw_line(Vector2(sx, gtop - 6), Vector2(sx, yb - 4), Color(Look.WHITE, 0.45), 2.0)
	if hover_u >= 1:
		var hx := x_of(float(hover_u))
		draw_line(Vector2(hx, gtop - 6), Vector2(hx, yb - 4), Color(Look.WHITE, 0.25), 1.5)
		draw_string(_fb, Vector2(hx - 80, yb + 24), "u%d" % hover_u, HORIZONTAL_ALIGNMENT_CENTER, 160, 22, Look.WHITE)
	# 가로 눈금 값 셋: u1 · 가운데 · 끝(어느 실행에서나 같은 자리). 올려 둔 자리 글과 겹치면 뺌
	var xe := int(_xmax())
	var mid := int(round(float(xe) / 2.0 / 50.0) * 50.0) if xe >= 100 else xe / 2
	var hx2 := x_of(float(hover_u)) if hover_u >= 1 else -INF
	for t in [[int(xlo), HORIZONTAL_ALIGNMENT_LEFT, px0], [mid, HORIZONTAL_ALIGNMENT_CENTER, x_of(float(mid)) - 100.0],
			[xe, HORIZONTAL_ALIGNMENT_RIGHT, px1 - 200.0]]:
		var tx := x_of(float(t[0]))
		if absf(tx - hx2) < 140.0:
			continue
		draw_string(_font, Vector2(float(t[2]), yb + 24), "u%d" % int(t[0]), t[1], 200, 22, Color(Look.WHITE, 0.60))


## 세로 눈금 값(그림 왼쪽 바깥, 오른쪽 맞춤) + 옅은 가로선. 단위는 위쪽 눈금에만. 맨 아래 눈금은 선만(값을 쓰면 다음
## 그림의 이름·맨 위 눈금 값과 붙어 보였다): 값은 위·가운데 둘
func _ticks(key: String, yf: Callable, inv: bool) -> void:
	if not SCALES.has(key):
		return
	var ts: Array = SCALES[key][2]
	if ts.is_empty():
		return
	var top_v: float = float(ts[0]) if inv else float(ts[ts.size() - 1])
	var bottom_v: float = float(ts[ts.size() - 1]) if inv else float(ts[0])
	for v in ts:
		var y: float = yf.call(float(v))
		draw_line(Vector2(px0, y), Vector2(px1, y), Color(Look.WHITE, 0.10), 1.0)
		if is_equal_approx(float(v), bottom_v):
			continue
		var txt := ("%d" % int(v)) if is_equal_approx(float(v), roundf(float(v))) else "%.1f" % float(v)
		draw_string(_font, Vector2(px0 - 132.0, y + 8.0), txt, HORIZONTAL_ALIGNMENT_RIGHT, 120, 22, Color(Look.WHITE, 0.60))


## 가로축 시작 앞의 점은 뺌(끊음 표시는 남김)
static func _from(pts: Array, xlo: float) -> Array:
	return pts.filter(func(p): return p == null or (p as Vector2).x >= xlo)


## 끊긴 구간(null)은 따로, xclip 오른쪽은 그리지 않음(들어올 때 0.4 s)
func _line(pts: Array, yf: Callable, col: Color, w: float, xclip: float) -> void:
	var seg := PackedVector2Array()
	for p in pts + [null]:
		if p == null:
			if seg.size() >= 2:
				draw_polyline(seg, col, w, true)
			elif seg.size() == 1:
				draw_circle(seg[0], w, col)
			seg = PackedVector2Array()
			continue
		var v := Vector2(x_of((p as Vector2).x), yf.call((p as Vector2).y))
		if v.x > xclip:
			continue
		seg.append(v)


func _gui_input(ev: InputEvent) -> void:
	if ev is InputEventMouseMotion:
		var u := u_of((ev as InputEventMouseMotion).position.x)
		if u > data_end():
			u = -1                             # 값이 없는 자리(학습이 아직 닿지 않은 오른쪽): 세로선·u 글 없음
		if u != hover_u:
			hover_u = u
			queue_redraw()
	elif ev is InputEventMouseButton and (ev as InputEventMouseButton).pressed \
			and (ev as InputEventMouseButton).button_index == MOUSE_BUTTON_LEFT:
		var u2 := u_of((ev as InputEventMouseButton).position.x)
		if pickable and not cks.is_empty():
			var best: int = int(cks[0])
			for c in cks:
				if absi(int(c) - u2) < absi(best - u2):
					best = int(c)
			picked.emit(best)
		accept_event()


func _process(_dt: float) -> void:
	if App.elapsed_s() - _anim_t0 < DRAW_IN_S + 0.05:
		queue_redraw()
