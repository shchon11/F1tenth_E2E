## 결과(round3 08)와 그 안쪽 바퀴 기록(09).
## 결과: 채점 두 항목(무충돌 연속 · 최고 랩)만 크게. 다시 달리기(주 버튼) / 바퀴 기록 · 다시 보기 · 나가기.
##       오른쪽 위 코스 · 드라이버.
## 바퀴 기록: 바퀴마다 시간(세션 최고만 흰색)과 접촉 수. 고른 줄만 펼쳐 상자 · 벽 · 세게. 장면 = 위에서 본 코스 +
##       고른 바퀴의 달린 선 + 접촉 자리(채운 점 = 세게, 빈 점 = 약하게·스침). 오른쪽 위 "세게만 셌을 때" 무충돌 연속.
## 본선(M7-A, format head_to_head): 크게 승자(내 차 | 상대 | 무승부)와 바퀴(내 차 : 상대), 오른쪽 위에 상대 드라이버.
##       바퀴 기록은 두 차의 표를 나란히(차마다 바퀴 · 시간, 최고만 흰색). 고른 줄의 차·바퀴의 선과 접촉을 장면에.
## 다시 보기를 여는 동안 그 낱말 자리에 '읽는 중  1 / 2'(WaitMark: 0.3 s 넘을 때만, 실패 = 까닭 + 다시).
## (12-01 사용성) 바퀴 줄은 한 번 누르면 고름(마우스를 올리기만 하면 그대로). 바퀴가 많으면 목록 창(ListScroll: 휠로 굴림,
## 오른쪽 가는 막대), "뒤로"는 창 밖 아래에 고정.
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
var _laps_scroll: ListScroll
var _laps_box: VBoxContainer
var _laps_words: MarginContainer
var _row_btns: Array = []
var _sel_lap := 0
var _laps_vals := {}
var _overlay: Control
var _title: Label
var _s1: Array = []                 # [상자, 값, 이름표, 단위]
var _s2: Array = []
var _s3: Array = []                 # (본선) 차이
var race := false                   # 본선 결과
var _sel_car := 0
var _race_cols: HBoxContainer       # 본선 바퀴 기록: 두 차의 표
var replay_wait: WaitMark            # 다시 보기 여는 중(그 낱말 자리)
const RACE_NAMES := [Copy.HUD_ME, Copy.OPPONENT]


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
	_title = Kit.title(_score, Copy.RESULT_TITLE)
	var h := HBoxContainer.new()
	h.position = Vector2(96, 290)
	h.add_theme_constant_override("separation", 90)
	h.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_score.add_child(h)
	var s1 := _big(Copy.RESULT_STREAK, Copy.RESULT_STREAK_UNIT)
	var s2 := _big(Copy.RESULT_BEST, Copy.RESULT_BEST_UNIT)
	h.add_child(s1[0])
	h.add_child(s2[0])
	_streak = s1[1]
	_best = s2[1]
	_s1 = s1
	_s2 = s2
	_s3 = _big(Copy.RESULT_DIFF, "")
	h.add_child(_s3[0])
	(_s3[0] as Control).visible = false
	var col := Kit.column(_score, 545, 0)
	_again = Kit.primary(Copy.RESULT_RETRY)
	_again.pressed.connect(func(): again_pressed.emit())
	col.add_child(_again)
	col.add_child(Kit.gap(42))
	_words = Kit.words([Copy.RESULT_LAPS, Copy.RESULT_REPLAY, Copy.RESULT_EXIT])
	col.add_child(_words)
	Kit.word_button(_words, Copy.RESULT_LAPS).pressed.connect(func(): show_page("laps"))
	Kit.word_button(_words, Copy.RESULT_REPLAY).pressed.connect(func():
		if not replay_wait.is_waiting():
			replay_pressed.emit())
	replay_wait = WaitMark.make("replay", Vector2.ZERO).attach(Kit.word_button(_words, Copy.RESULT_REPLAY))
	replay_wait.retry_pressed.connect(func(): replay_pressed.emit())
	_score.add_child(replay_wait)
	Kit.word_button(_words, Copy.RESULT_EXIT).pressed.connect(func(): change_pressed.emit())
	_course_l = Kit.top_right(_score, [[Copy.COURSE, "course"], [Copy.DRIVER, "driver"], [Copy.OPPONENT, "driver_b"], [Copy.CAR, "car"],
		[Copy.OPP_CAR, "car_b"], [Copy.RESULT_EXEC, "exec"]])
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
	Kit.title(_laps, Copy.RESULT_LAPS)
	_laps_scroll = Kit.list_scroll(_laps, Vector2(Kit.COL_X, 280), Vector2(Kit.COL_W, 800))
	_laps_box = VBoxContainer.new()
	_laps_box.custom_minimum_size = Vector2(Kit.COL_W, 0)
	_laps_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_laps_scroll.add_child(_laps_box)
	_rows = VBoxContainer.new()
	_rows.add_theme_constant_override("separation", 4)
	_rows.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_laps_box.add_child(_rows)
	_race_cols = HBoxContainer.new()
	_race_cols.add_theme_constant_override("separation", 24)
	_race_cols.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_race_cols.visible = false
	_laps_box.add_child(_race_cols)
	var lw := Kit.column(_laps, 1100, 0)
	_laps_words = Kit.words([Copy.BACK])
	lw.add_child(_laps_words)
	Kit.word_button(_laps_words, Copy.BACK).pressed.connect(func(): show_page("result"))
	_laps_vals = Kit.top_right(_laps, [[Copy.CAR, "who"], [Copy.RESULT_HARD_ONLY, "hard"], [Copy.CONTACT, "n"],
		[Copy.RESULT_FAULT, "fault"], [Copy.RESULT_SPIN, "spins"]])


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
	return [v, val, v.get_child(0), u]


func bind(res: Dictionary, _track: Dictionary = {}) -> void:
	_build()
	result = res
	race = String(res.get("format", "")) == "head_to_head"
	var sc: Dictionary = res.get("score", {})
	var lb: Dictionary = res.get("labels", {})
	_course_l.course.text = String(lb.get("course", "—"))
	_course_l.driver.text = String(lb.get("driver", "—"))
	_course_l.exec.text = String(lb.get("exec_label", "—"))
	_course_l.car.text = String(lb.get("car", "—"))
	_course_l.driver_b.text = String(lb.get("driver_b", "—"))
	(_course_l.driver_b.get_meta("box") as Control).visible = race
	# (M7-X) 상대 차가 내 차와 다를 때만(같으면 "차" 하나로 충분)
	_course_l.car_b.text = String(lb.get("car_b", "—"))
	(_course_l.car_b.get_meta("box") as Control).visible = race and String(lb.get("car_b_id", lb.get("car_b", ""))) != \
		String(lb.get("car_id", lb.get("car", "")))
	Kit.word_button(_words, Copy.RESULT_REPLAY).disabled = String((res.get("files", {}) as Dictionary).get("replay", "")) == ""
	_rows.visible = not race
	_race_cols.visible = race
	for k in ["who", "fault"]:
		(_laps_vals[k].get_meta("box") as Control).visible = race
	(_s3[0] as Control).visible = race
	if race:
		_bind_race(res)
		show_page("result")
		return
	(_s1[2] as Label).text = Copy.RESULT_STREAK
	(_s1[3] as Label).text = Copy.RESULT_STREAK_UNIT
	(_s2[2] as Label).text = Copy.RESULT_BEST
	(_s2[3] as Label).text = Copy.RESULT_BEST_UNIT
	_streak.text = str(int(sc.get("best_clean_streak", 0)))
	_best.text = Fmt.lap(sc.get("best_lap"))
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
	_laps_vals.hard.text = Copy.RESULT_LAPS_N % int((res.get("score_hard_only", {}) as Dictionary).get("best_clean_streak", 0))
	_laps_vals.n.text = str(contacts.size())
	_laps_vals.spins.text = str(int(res.get("spins", 0)))           # 스핀(접촉과 따로 셈, 11-29). 옛 결과에는 없음 -> 0
	# 들어올 때 초점: 최고 랩 줄
	_sel_lap = 0
	for r in laps:
		if bool(r.get("is_best", false)):
			_sel_lap = int(r.n)
	show_page("result")


## 본선 결과: 크게 승자와 바퀴(내 차 : 상대), 바퀴 기록 = 두 차의 표
func _bind_race(res: Dictionary) -> void:
	var w = res.get("winner")
	(_s1[2] as Label).text = Copy.RESULT_WINNER
	(_s1[3] as Label).text = ""
	_streak.text = Copy.RESULT_DRAW if w == null else RACE_NAMES[int(w)]
	(_s2[2] as Label).text = Copy.RESULT_LAPS_DONE
	(_s2[3] as Label).text = "/ %d" % int(res.get("laps_target", 0))
	var cars: Array = res.get("cars", [])
	var la := int((cars[0] as Dictionary).get("laps_done", 0)) if cars.size() > 0 else 0
	var lb_ := int((cars[1] as Dictionary).get("laps_done", 0)) if cars.size() > 1 else 0
	_best.text = "%d : %d" % [la, lb_]
	(_s3[1] as Label).text = String(res.get("margin_text", "—"))
	for b in _row_btns:
		b.queue_free()
	_row_btns.clear()
	for c in _race_cols.get_children():
		c.queue_free()
	_sel_car = 0
	_sel_lap = 0
	for i in mini(2, cars.size()):
		var car: Dictionary = cars[i]
		var col := VBoxContainer.new()
		col.add_theme_constant_override("separation", 4)
		col.mouse_filter = Control.MOUSE_FILTER_IGNORE
		col.custom_minimum_size.x = (Kit.COL_W - 24.0) * 0.5
		_race_cols.add_child(col)
		var head := VBoxContainer.new()
		head.add_theme_constant_override("separation", -2)
		head.mouse_filter = Control.MOUSE_FILTER_IGNORE
		head.add_child(Kit.label(RACE_NAMES[i], &"Label22"))
		var dn := Kit.label(String(car.get("driver", "—")), &"Value28")
		dn.clip_text = true
		dn.custom_minimum_size.x = col.custom_minimum_size.x
		head.add_child(dn)
		col.add_child(head)
		col.add_child(Kit.gap(8))
		var best = (car.get("score", {}) as Dictionary).get("best_lap")
		for r in car.get("laps", []):
			var btn := _race_lap_row(i, r, best, col.custom_minimum_size.x)
			col.add_child(btn)
			_row_btns.append(btn)
			if _sel_lap == 0 and i == 0:
				_sel_lap = int(r.n)
	_race_vals()


func _race_lap_row(ci: int, r: Dictionary, best: Variant, w: float) -> Button:
	var n := int(r.n)
	var b := Button.new()
	b.theme_type_variation = &"Row"
	b.custom_minimum_size = Vector2(w, 56)
	b.set_meta("lap", n)
	b.set_meta("car", ci)
	var h := HBoxContainer.new()
	h.set_anchors_preset(Control.PRESET_FULL_RECT)
	h.offset_left = 24
	h.offset_right = -20
	h.add_theme_constant_override("separation", 16)
	h.mouse_filter = Control.MOUSE_FILTER_IGNORE
	b.add_child(h)
	var nl := Kit.label(str(n), &"Row26")
	nl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	nl.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	h.add_child(nl)
	if int(r.get("contacts", 0)) > 0:
		var cl := Kit.label(Copy.RESULT_CONTACTS_N % int(r.contacts), &"Row26")
		cl.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
		h.add_child(cl)
	var is_best: bool = best != null and absf(float(r.time) - float(best)) < 1e-9
	var tl := Kit.label(Fmt.lap(r.time), &"Cell30", Look.WHITE if is_best else Look.DIM)
	tl.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	h.add_child(tl)
	b.focus_entered.connect(func():
		_sel_car = ci
		_sel_lap = n
		_race_vals()
		Kit.set_selected(_row_btns, b)
		_overlay.queue_redraw())
	b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	return b


## 바퀴 기록 오른쪽 위(본선): 고른 줄의 차 기준
func _race_vals() -> void:
	var cars: Array = result.get("cars", [])
	if _sel_car >= cars.size():
		return
	var car: Dictionary = cars[_sel_car]
	var cs: Array = (car.get("contacts", []) as Array).filter(func(c): return bool(c.get("counted", true)))
	_laps_vals.who.text = RACE_NAMES[_sel_car]
	_laps_vals.hard.text = Copy.RESULT_LAPS_N % int((car.get("score_hard_only", {}) as Dictionary).get("best_clean_streak", 0))
	_laps_vals.n.text = str(cs.size())
	_laps_vals.fault.text = str(int(car.get("at_fault", 0)))
	_laps_vals.spins.text = str(int(car.get("spins", 0)))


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
		h.add_child(Kit.label(Copy.RESULT_CONTACTS_N % int(r.contacts), &"Row26"))
	if int(r.get("spins", 0)) > 0:
		h.add_child(Kit.label(Copy.RESULT_SPIN_N % int(r.spins), &"Row26"))
	var is_best: bool = best != null and absf(float(r.time) - float(best)) < 1e-9
	h.add_child(Kit.label(Fmt.lap(r.time), &"Cell30", Look.WHITE if is_best else Look.DIM))
	# 펼친 줄(초점일 때만): 상자 · 벽 · 세게
	var mine := contacts.filter(func(c): return int(c.get("lap", 0)) == n)
	var ex := HBoxContainer.new()
	ex.name = "Ex"
	ex.add_theme_constant_override("separation", 56)
	ex.mouse_filter = Control.MOUSE_FILTER_IGNORE
	ex.visible = false
	for kv in [[Copy.KIND_BOX, mine.filter(func(c): return String(c.kind) == "box").size()],
			[Copy.KIND_WALL, mine.filter(func(c): return String(c.kind) == "wall").size()],
			[Copy.KIND_HARD, mine.filter(func(c): return bool(c.get("hard", false))).size()],
			[Copy.KIND_GRAZE, mine.filter(func(c): return bool(c.get("graze", false))).size()],
			[Copy.RESULT_SPIN, int(r.get("spins", 0))]]:
		var s := VBoxContainer.new()
		s.mouse_filter = Control.MOUSE_FILTER_IGNORE
		s.add_theme_constant_override("separation", -4)
		s.add_child(Kit.label(String(kv[0]), &"Label22"))
		s.add_child(Kit.label(str(int(kv[1])), &"Value28"))
		ex.add_child(s)
	v.add_child(ex)
	b.focus_entered.connect(func(): _focus_lap(n))
	b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	return b


func _focus_lap(n: int) -> void:
	_sel_lap = n
	for b in _row_btns:
		var on := int(b.get_meta("lap")) == n
		var ex: Control = b.find_child("Ex", true, false)
		if ex:
			ex.visible = on
		b.custom_minimum_size.y = 142 if on else 72
		b.set_meta("selected", on)
		Kit.refresh_lit(b)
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
			if int(b.get_meta("lap")) == _sel_lap and int(b.get_meta("car", 0)) == _sel_car:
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
	var sfx := "_b" if (race and _sel_car == 1) else ""
	var xs: Array = tx.get("x" + sfx, [])
	var ys: Array = tx.get("y" + sfx, [])
	var ls: Array = tx.get("lap" + sfx, [])
	var pts := PackedVector2Array()
	for i in xs.size():
		if i < ls.size() and int(ls[i]) == _sel_lap:
			pts.append(_to_screen(float(xs[i]), float(ys[i])))
	if pts.size() >= 2:
		_overlay.draw_polyline(pts, Look.WHITE, 2.5, true)
	var src: Dictionary = result
	if race and _sel_car < (result.get("cars", []) as Array).size():
		src = result.cars[_sel_car]
	for c in src.get("contacts", []):
		if not bool(c.get("counted", true)) or int(c.get("lap", 0)) != _sel_lap:
			continue
		var p := _to_screen(float(c.x), float(c.y))
		if bool(c.get("hard", false)):
			_overlay.draw_circle(p, 11.0, Look.WHITE)
		else:
			_overlay.draw_circle(p, 10.0, Color(0.06, 0.07, 0.08))
			_overlay.draw_arc(p, 10.0, 0.0, TAU, 32, Look.WHITE, 3.5, true)
	# 스핀 자리: 3/4만 이어진 고리(주행 중 신호와 같은 모양)
	for sp in src.get("spin_list", []):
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
