## 관전 화면의 학습 추이(12-01 책임자 "이 화면에서 이것들도 보고 싶어"): 훈련 목록의 추이 넷(분당 바퀴 · 평균 속도 m/s ·
## 분당 접촉 · 멈춤 %)을 화면 아래(속도 위)에 작게 한 줄로. 막 없이 글자와 선만. 눈금은 목록과 같다(TrendGraphs.SCALES · norm,
## 아래가 0). 가로 = u1 ~ 지금의 1.1배. 지금 update(학습 차 묶음의 update)에 세로선 -- 새 update가 오면 선이 바로 옮겨 가고,
## 값은 허브가 모으는 대로(30 s마다) 이어 그린다. 이어 받은 실행은 부모 구간을 흐리게 앞에.
class_name TrendStrip
extends Control

const KEYS := [["laps_per_min", Copy.WATCH_G_LAPS_PER_MIN, "%.2f", 1.0], ["speed", Copy.WATCH_G_SPEED, "%.2f", 1.0],
	["contacts_per_min", Copy.WATCH_G_CONTACTS_PER_MIN, "%.2f", 1.0], ["stopped", Copy.WATCH_G_STOPPED, "%.1f", 100.0]]
const W := 360.0                     # 그림 하나의 폭
const GAP := 40.0
const TOP := 34.0                    # 이름 줄 아래 선이 시작하는 높이
const H := 64.0                      # 선 높이

var own: Dictionary = {}
var parent: Dictionary = {}
var parent_u := 0
var now_u := 0
var total_u := 0
var _font: Font
var _fb: Font


func _ready() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	size = Vector2(4 * W + 3 * GAP, TOP + H + 8)


func set_run(p_own: Dictionary, p_parent: Dictionary, p_parent_u: int, p_now: int, p_total: int) -> void:
	own = p_own
	parent = p_parent
	parent_u = p_parent_u
	now_u = maxi(now_u, p_now) if p_now > 0 else now_u
	total_u = p_total
	queue_redraw()


## 학습 차 묶음의 update(관전 중 바로): 세로선만 옮김
func set_now(u: int) -> void:
	if u != now_u:
		now_u = u
		queue_redraw()


## 가로 끝 = 지금까지(지금 update와 마지막 값 가운데 큰 것)의 1.1배: 작은 그림이라 목표(보통 u1000)까지 펴면 학습 초반이 한 줄로
## 뭉쳤다. 지금 세로선은 오른쪽 끝 가까이에 선다
func _xmax() -> float:
	var m := maxf(float(now_u), 2.0)
	var ou: Array = own.get("update", [])
	if not ou.is_empty():
		m = maxf(m, float(ou[ou.size() - 1]))
	return maxf(m * 1.1, 20.0)


func _x(x0: float, u: float) -> float:
	return x0 + W * clampf((u - 1.0) / maxf(_xmax() - 1.0, 1.0), 0.0, 1.0)


func _draw() -> void:
	if _font == null:
		_font = Look.font(500)
		_fb = Look.font(700, true)
	for i in KEYS.size():
		var key := String(KEYS[i][0])
		var sc := float(KEYS[i][3])
		var x0 := i * (W + GAP)
		draw_string(_font, Vector2(x0, 22), String(KEYS[i][1]), HORIZONTAL_ALIGNMENT_LEFT, W - 110, 22, Look.DIM)
		draw_line(Vector2(x0, TOP + H), Vector2(x0 + W, TOP + H), Color(Look.WHITE, 0.14), 1.0)
		var yf := func(v: float) -> float: return TOP + H - H * TrendGraphs.norm(key, v)
		var pp := TrendGraphs.points(parent, key, sc, parent_u) if parent_u > 0 else []
		var op := TrendGraphs.points(own, key, sc)
		for seg in [[pp, Color(Look.WHITE, 0.35)], [op, Look.WHITE]]:
			var pts := PackedVector2Array()
			for p in seg[0]:
				if p == null:
					if pts.size() >= 2:
						draw_polyline(pts, seg[1], 2.0, true)
					pts = PackedVector2Array()
					continue
				pts.append(Vector2(_x(x0, (p as Vector2).x), yf.call((p as Vector2).y)))
			if pts.size() >= 2:
				draw_polyline(pts, seg[1], 2.0, true)
		var last: Variant = null
		for p in op:
			if p != null:
				last = p
		if last != null:
			draw_string(_fb, Vector2(x0 + W - 108, 22), String(KEYS[i][2]) % (last as Vector2).y, HORIZONTAL_ALIGNMENT_RIGHT, 108, 22,
				Look.WHITE)
		if now_u >= 1:
			var nx := _x(x0, float(now_u))
			draw_line(Vector2(nx, TOP - 4), Vector2(nx, TOP + H), Color(Look.WHITE, 0.45), 1.5)
