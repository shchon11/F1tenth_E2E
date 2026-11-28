## 결과(round3 08)와 그 안쪽 바퀴 기록(09).
## 결과: 채점 두 항목(무충돌 연속 · 최고 랩)만 크게. 다시 달리기(주 버튼) / 바퀴 기록 · 다시 보기 · 나가기.
##       오른쪽 위 코스 · 드라이버.
## 바퀴 기록: 바퀴마다 시간(세션 최고만 흰색)과 접촉 수. 고른 줄만 펼쳐 상자 · 벽 · 세게. 장면 = 위에서 본 코스 +
##       고른 바퀴의 달린 선 + 접촉 자리(채운 점 = 세게, 빈 점 = 약하게·스침). 오른쪽 위 "세게만 셌을 때" 무충돌 연속.
extends Control

signal again_pressed
signal change_pressed
signal laps_opened(open: bool)
signal replay_pressed

var result: Dictionary = {}
var _page := "result"
var _score: Control
var _laps: Control
var _streak: Label
var _best: Label
var _course_l: Dictionary = {}
var _again: Button
var _words: MarginContainer
var _rows: VBoxContainer
var _row_btns: Array = []
var _sel_lap := 0
var _laps_vals := {}
var _overlay: Control
var _title: Label


var _built := false


func _ready() -> void:
	_build()


## 부품 만들기(시험이 트리 밖에서 불러도 되게 한 번만)
func _build() -> void:
	if _built:
		return
	_built = true
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	_score = Control.new()
	_score.set_anchors_preset(Control.PRESET_FULL_RECT)
	_score.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_score)
	Kit.veil(_score, 0.62, 1.1)
	Kit.band(_score, true, 520, 1.0)
	_title = Kit.title(_score, "결과")
	var h := HBoxContainer.new()
	h.position = Vector2(96, 290)
	h.add_theme_constant_override("separation", 90)
	h.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_score.add_child(h)
	var s1 := _big("무충돌 연속", "바퀴")
	var s2 := _big("최고 랩", "초")
	h.add_child(s1[0])
	h.add_child(s2[0])
	_streak = s1[1]
	_best = s2[1]
	var col := Kit.column(_score, 545, 0)
	_again = Kit.primary("다시 달리기")
	_again.mouse_entered.connect(func(): _again.grab_focus())
	_again.pressed.connect(func(): again_pressed.emit())
	col.add_child(_again)
	col.add_child(Kit.gap(42))
	_words = Kit.words(["바퀴 기록", "다시 보기", "나가기"])
	col.add_child(_words)
	Kit.word_button(_words, "바퀴 기록").pressed.connect(func(): show_page("laps"))
	Kit.word_button(_words, "다시 보기").pressed.connect(func(): replay_pressed.emit())
	Kit.word_button(_words, "나가기").pressed.connect(func(): change_pressed.emit())
	_course_l = Kit.top_right(_score, [["코스", "course"], ["드라이버", "driver"], ["차", "car"], ["실행", "exec"]])
	# 바퀴 기록
	_laps = Control.new()
	_laps.set_anchors_preset(Control.PRESET_FULL_RECT)
	_laps.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_laps.visible = false
	add_child(_laps)
	_overlay = Control.new()
	_overlay.set_anchors_preset(Control.PRESET_FULL_RECT)
	_overlay.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_overlay.draw.connect(_draw_lap)
	_laps.add_child(_overlay)
	Kit.veil(_laps, 0.42)
	Kit.title(_laps, "바퀴 기록")
	_rows = Kit.column(_laps, 280, 4)
	_laps_vals = Kit.top_right(_laps, [["세게 닿은 것만", "hard"], ["접촉", "n"], ["스핀", "spins"]])


func _big(name: String, unit: String) -> Array:
	var v := VBoxContainer.new()
	v.mouse_filter = Control.MOUSE_FILTER_IGNORE
	v.add_theme_constant_override("separation", -10)
	v.add_child(Kit.label(name, &"Name"))
	var h := HBoxContainer.new()
	h.add_theme_constant_override("separation", 12)
	h.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var val := Kit.label("—", &"Score")
	h.add_child(val)
	var u := Kit.label(unit, &"Unit")
	u.size_flags_vertical = Control.SIZE_SHRINK_END
	var um := MarginContainer.new()
	um.add_theme_constant_override("margin_bottom", 26)       # 큰 숫자의 바닥선에 맞춤
	um.size_flags_vertical = Control.SIZE_SHRINK_END
	um.mouse_filter = Control.MOUSE_FILTER_IGNORE
	um.add_child(u)
	h.add_child(um)
	v.add_child(h)
	return [v, val]


func bind(res: Dictionary, _track: Dictionary = {}) -> void:
	_build()
	result = res
	var sc: Dictionary = res.get("score", {})
	_streak.text = str(int(sc.get("best_clean_streak", 0)))
	_best.text = Fmt.lap(sc.get("best_lap"))
	var lb: Dictionary = res.get("labels", {})
	_course_l.course.text = String(lb.get("course", "—"))
	_course_l.driver.text = String(lb.get("driver", "—"))
	_course_l.exec.text = String(lb.get("exec_label", "—"))
	_course_l.car.text = String(lb.get("car", "—"))
	Kit.word_button(_words, "다시 보기").disabled = String((res.get("files", {}) as Dictionary).get("replay", "")) == ""
	# 바퀴 기록
	for b in _row_btns:
		b.queue_free()
	_row_btns.clear()
	var laps: Array = res.get("laps", [])
	var best = sc.get("best_lap")
	var contacts: Array = res.get("contacts", []).filter(func(c): return bool(c.get("counted", true)))
	for r in laps:
		var btn := _lap_row(r, best, contacts)
		_rows.add_child(btn)
		_row_btns.append(btn)
	var back := Kit.words(["뒤로"])
	back.name = "BackWords"
	if _rows.has_node("BackWords"):
		_rows.get_node("BackWords").queue_free()
	_rows.add_child(Kit.gap(20))
	_rows.add_child(back)
	Kit.word_button(back, "뒤로").pressed.connect(func(): show_page("result"))
	_laps_vals.hard.text = "%d바퀴" % int((res.get("score_hard_only", {}) as Dictionary).get("best_clean_streak", 0))
	_laps_vals.n.text = str(contacts.size())
	_laps_vals.spins.text = str(int(res.get("spins", 0)))           # 스핀(접촉과 따로 셈, 11-29). 옛 결과에는 없음 -> 0
	# 들어올 때 초점: 최고 랩 줄
	_sel_lap = 0
	for r in laps:
		if bool(r.get("is_best", false)):
			_sel_lap = int(r.n)
	show_page("result")


func _lap_row(r: Dictionary, best: Variant, contacts: Array) -> Button:
	var n := int(r.n)
	var b := Button.new()
	b.theme_type_variation = &"Row"
	b.custom_minimum_size = Vector2(Kit.COL_W, 72)
	b.set_meta("lap", n)
	var v := VBoxContainer.new()
	v.set_anchors_preset(Control.PRESET_FULL_RECT)
	v.offset_left = 36
	v.offset_right = -36
	v.mouse_filter = Control.MOUSE_FILTER_IGNORE
	v.alignment = BoxContainer.ALIGNMENT_CENTER
	b.add_child(v)
	var h := HBoxContainer.new()
	h.mouse_filter = Control.MOUSE_FILTER_IGNORE
	h.add_theme_constant_override("separation", 24)
	v.add_child(h)
	var nl := Kit.label(str(n), &"Row26")
	nl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	h.add_child(nl)
	if int(r.get("contacts", 0)) > 0:
		h.add_child(Kit.label("접촉 %d" % int(r.contacts), &"Row26"))
	if int(r.get("spins", 0)) > 0:
		h.add_child(Kit.label("스핀 %d" % int(r.spins), &"Row26"))
	var is_best: bool = best != null and absf(float(r.time) - float(best)) < 1e-9
	h.add_child(Kit.label(Fmt.lap(r.time), &"Cell30", Look.WHITE if is_best else Look.DIM))
	# 펼친 줄(초점일 때만): 상자 · 벽 · 세게
	var mine := contacts.filter(func(c): return int(c.get("lap", 0)) == n)
	var ex := HBoxContainer.new()
	ex.name = "Ex"
	ex.add_theme_constant_override("separation", 56)
	ex.mouse_filter = Control.MOUSE_FILTER_IGNORE
	ex.visible = false
	for kv in [["상자", mine.filter(func(c): return String(c.kind) == "box").size()],
			["벽", mine.filter(func(c): return String(c.kind) == "wall").size()],
			["세게", mine.filter(func(c): return bool(c.get("hard", false))).size()],
			["스침", mine.filter(func(c): return bool(c.get("graze", false))).size()],
			["스핀", int(r.get("spins", 0))]]:
		var s := VBoxContainer.new()
		s.mouse_filter = Control.MOUSE_FILTER_IGNORE
		s.add_theme_constant_override("separation", -4)
		s.add_child(Kit.label(String(kv[0]), &"Label22"))
		s.add_child(Kit.label(str(int(kv[1])), &"Value28"))
		ex.add_child(s)
	v.add_child(ex)
	b.focus_entered.connect(func(): _focus_lap(n))
	b.mouse_entered.connect(func(): b.grab_focus())
	return b


func _focus_lap(n: int) -> void:
	_sel_lap = n
	for b in _row_btns:
		var on := int(b.get_meta("lap")) == n
		var ex: Control = b.find_child("Ex", true, false)
		if ex:
			ex.visible = on
		b.custom_minimum_size.y = 142 if on else 72
	_overlay.queue_redraw()


func show_page(page: String) -> void:
	_page = page
	_score.visible = page == "result"
	_laps.visible = page == "laps"
	laps_opened.emit(page == "laps")
	if not is_inside_tree():
		return
	if page == "result":
		_again.grab_focus()
	else:
		for b in _row_btns:
			if int(b.get_meta("lap")) == _sel_lap:
				b.grab_focus()
				return
		if _row_btns.size() > 0:
			_row_btns[0].grab_focus()


func page() -> String:
	return _page


func _to_screen(x: float, y: float) -> Vector2:
	var cam: Camera3D = get_viewport().get_camera_3d()
	if cam == null:
		return Vector2.ZERO
	return _overlay.get_global_transform_with_canvas().affine_inverse() * cam.unproject_position(Geo.to_godot(x, y, 0.0))


func _draw_lap() -> void:
	var tx: Dictionary = result.get("track_xy", {})
	var xs: Array = tx.get("x", [])
	var ys: Array = tx.get("y", [])
	var ls: Array = tx.get("lap", [])
	var pts := PackedVector2Array()
	for i in xs.size():
		if i < ls.size() and int(ls[i]) == _sel_lap:
			pts.append(_to_screen(float(xs[i]), float(ys[i])))
	if pts.size() >= 2:
		_overlay.draw_polyline(pts, Look.WHITE, 2.5, true)
	for c in result.get("contacts", []):
		if not bool(c.get("counted", true)) or int(c.get("lap", 0)) != _sel_lap:
			continue
		var p := _to_screen(float(c.x), float(c.y))
		if bool(c.get("hard", false)):
			_overlay.draw_circle(p, 11.0, Look.WHITE)
		else:
			_overlay.draw_circle(p, 10.0, Color(0.06, 0.07, 0.08))
			_overlay.draw_arc(p, 10.0, 0.0, TAU, 32, Look.WHITE, 3.5, true)
	# 스핀 자리: 3/4만 이어진 고리(주행 중 신호와 같은 모양)
	for sp in result.get("spin_list", []):
		if int(sp.get("lap", 0)) != _sel_lap:
			continue
		_overlay.draw_arc(_to_screen(float(sp.x), float(sp.y)), 13.0, 0.0, TAU * 0.75, 32, Look.WHITE, 3.5, true)


func _process(_dt: float) -> void:
	if visible and _page == "laps":
		_overlay.queue_redraw()


func _unhandled_input(ev: InputEvent) -> void:
	if not visible:
		return
	if ev.is_action_pressed("ui_cancel"):
		if _page == "laps":
			show_page("result")
		else:
			change_pressed.emit()
		get_viewport().set_input_as_handled()


func primary_button() -> Button:
	return _again if _page == "result" else null
