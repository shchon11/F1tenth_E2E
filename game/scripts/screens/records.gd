## 기록(round3 18): 지난 세션 목록(최근 먼저). 줄 = 날짜·시각 · 드라이버 · 최고 랩. 오른쪽 위 = 초점 세션의 코스 · 차 · 시간 ·
## 무충돌 연속 · 최고 랩. 장면 = 초점 세션의 코스와 달린 선. 주 버튼 "다시 보기"(그 세션의 기록 파일), 줄을 누르면 그 세션의 결과
## 화면. 위 두 값 줄 = 코스 · 드라이버로 좁혀 보기(전체 / 이름). 보조 낱말: 랩 비교 · 삭제(두 번) · 뒤로.
## (12-01 사용성) 줄을 한 번 누르면 그 세션을 고른다(오른쪽 위 값·장면). 결과 화면 = 두 번 누름·Enter. 마우스를 올리기만
## 하면 아무것도 바뀌지 않는다. 목록 = ListScroll(휠로 굴림, 오른쪽 가는 막대).
## 랩 비교(목업에 없음, 같은 문법): 세션 A에서 "랩 비교" -> 같은 코스의 세션 B를 골라 누름 -> 최고 랩끼리 코스 위 선 겹치기
## (흰 선 = A, 흐린 선 = B)와 구간별 시간 차(B − A) 줄들.
## 수백 개여도: 서버가 요약을 캐시하고, 목록은 6줄 창(고른 줄을 따라감), PageUp/PageDown = 6줄씩.
## 기다림(WaitMark): 목록·결과 열기·랩 비교를 읽는 동안 제목 옆에 '읽는 중', 다시 보기를 여는 동안 주 버튼 자리에 '읽는 중  1 / 2'.
## 0.3 s 안에 오면 아무것도 보이지 않는다. 실패 = 그 자리에 까닭 + 다시.
extends Control

signal back_pressed
signal open_result(rid: String)
signal replay(rid: String)
signal scene_course(course_id: String)

const WINDOW_ROWS := 6           # 주 버튼·보조 낱말까지 1200 안에(7줄이면 보조 낱말이 화면 밖)
const ROW_H := 72.0

var data: Dictionary = {}            # records 메시지
var items: Array = []
var course_f := ""
var driver_f := ""
var focused := ""
var detail: Dictionary = {}          # record 메시지(초점 세션의 결과)
var compare_a := ""                  # 랩 비교: 고른 A(비교 상대를 고르는 중이면)
var cmp: Dictionary = {}             # lap_compare 메시지
var page := "list"                   # list | compare
var _built := false
var _title: Label
var _list_page: Control
var _cmp_page: Control
var _course_row: ValueRow
var _driver_row: ValueRow
var _scroll: ListScroll
var _list: VBoxContainer
var _btns: Array = []
var _replay_btn: Button
var _words: MarginContainer
var _del_btn: Button
var _cmp_btn: Button
var _delete_armed := 0.0
var _vals: Dictionary = {}
var _cmp_rows: VBoxContainer
var _cmp_vals: Dictionary = {}
var _overlay: Control
var _empty: Label
var list_wait: WaitMark              # 목록·결과 열기·랩 비교(제목 옆)
var replay_wait: WaitMark            # 다시 보기 열기(주 버튼 자리)
var _wait_for: Array = []            # 다시 = 마지막으로 기다린 일 [종류, 값...]


func _ready() -> void:
	_build()
	SimLink.data_received.connect(_on_data)


func _build() -> void:
	if _built:
		return
	_built = true
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	_overlay = Control.new()
	_overlay.set_anchors_preset(Control.PRESET_FULL_RECT)
	_overlay.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_overlay.draw.connect(_draw_lines)
	add_child(_overlay)
	Kit.veil(self, 0.48)
	_title = Kit.title(self, Copy.REC_TITLE)
	_list_page = Control.new()
	_list_page.set_anchors_preset(Control.PRESET_FULL_RECT)
	_list_page.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_list_page)
	var col := Kit.column(_list_page, 262, 6)
	_course_row = Kit.value_row("course", Copy.COURSE)
	_course_row.stepped.connect(func(_k, d): _cycle_filter("course", d))
	col.add_child(_course_row)
	_driver_row = Kit.value_row("driver", Copy.DRIVER)
	_driver_row.stepped.connect(func(_k, d): _cycle_filter("driver", d))
	col.add_child(_driver_row)
	_scroll = Kit.list_scroll(_list_page, Vector2(Kit.COL_X, 470), Vector2(Kit.COL_W, ROW_H * WINDOW_ROWS + 4 * (WINDOW_ROWS - 1)))
	_list = VBoxContainer.new()
	_list.add_theme_constant_override("separation", 4)
	_list.custom_minimum_size = Vector2(Kit.COL_W, 0)
	_list.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_scroll.add_child(_list)
	_empty = Kit.label(Copy.REC_EMPTY, &"Row26", Look.DIM)
	_empty.position = Vector2(Kit.TEXT_X, 490)
	_empty.visible = false
	_list_page.add_child(_empty)
	var bcol := Kit.column(_list_page, 470 + ROW_H * WINDOW_ROWS + 4 * (WINDOW_ROWS - 1) + 44, 0)
	bcol.name = "BCol"
	_replay_btn = Kit.primary(Copy.REC_REPLAY)
	_replay_btn.pressed.connect(func(): if focused != "" and not replay_wait.is_waiting(): replay.emit(focused))
	bcol.add_child(_replay_btn)
	bcol.add_child(Kit.gap(42))
	_words = Kit.words([Copy.REC_COMPARE, Copy.DELETE, Copy.BACK])
	bcol.add_child(_words)
	_cmp_btn = Kit.word_button(_words, Copy.REC_COMPARE)
	_cmp_btn.pressed.connect(_on_compare_word)
	_del_btn = Kit.word_button(_words, Copy.DELETE)
	_del_btn.pressed.connect(_on_delete)
	Kit.word_button(_words, Copy.BACK).pressed.connect(_on_back)
	_vals = Kit.top_right(_list_page, [[Copy.COURSE, "course"], [Copy.CAR, "car"], [Copy.REC_DURATION, "dur"],
		[Copy.REC_STREAK, "streak"], [Copy.REC_BEST, "best"]])
	# 랩 비교
	_cmp_page = Control.new()
	_cmp_page.set_anchors_preset(Control.PRESET_FULL_RECT)
	_cmp_page.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_cmp_page.visible = false
	add_child(_cmp_page)
	_cmp_rows = Kit.column(_cmp_page, 280, 6)
	_cmp_vals = Kit.top_right(_cmp_page, [[Copy.REC_LINE_A, "a"], [Copy.REC_LINE_B, "b"]])
	list_wait = WaitMark.make("records", Vector2.ZERO).beside(_title)
	list_wait.retry_pressed.connect(_again)
	add_child(list_wait)
	replay_wait = WaitMark.make("records_replay", Vector2.ZERO).attach(_replay_btn)
	replay_wait.retry_pressed.connect(func(): if focused != "": replay.emit(focused))
	_list_page.add_child(replay_wait)


# ------------------------------------------------------------------ 자료
func open() -> void:
	_build()
	page = "list"
	compare_a = ""
	_show_page()
	request()


func request() -> void:
	_wait_for = ["list"]
	list_wait.begin(Copy.LOADING, ["records"])
	SimLink.request("records", {"course": course_f, "driver": driver_f, "limit": 400})


## 기다림의 '다시': 마지막으로 기다린 일을 다시
func _again() -> void:
	match String(_wait_for[0]) if not _wait_for.is_empty() else "list":
		"open":
			_wait_for = ["open", _wait_for[1]]
			open_result.emit(String(_wait_for[1]))
		"compare":
			SimLink.request("lap_compare", {"a": _wait_for[1], "b": _wait_for[2]})
		_:
			request()


func _on_data(kind: String, m: Dictionary) -> void:
	match kind:
		"records":
			list_wait.done()
			data = m
			items = m.get("items", [])
			_rebuild()
		"record":
			if String(m.get("id", "")) == focused:
				detail = m
				_refresh_vals()
				_overlay.queue_redraw()
		"lap_compare":
			list_wait.done()
			cmp = m
			page = "compare"
			_show_page()


func _cycle_filter(which: String, d: int) -> void:
	var names: Array = [""] + (data.get("courses" if which == "course" else "drivers", []) as Array)
	var cur := course_f if which == "course" else driver_f
	var i := maxi(names.find(cur), 0)
	var nxt := String(names[(i + d + names.size()) % names.size()])
	if which == "course":
		course_f = nxt
	else:
		driver_f = nxt
	request()


func _rebuild() -> void:
	_course_row.set_value(course_f if course_f != "" else Copy.REC_ALL, data.get("courses", []).size() > 0)
	_driver_row.set_value(driver_f if driver_f != "" else Copy.REC_ALL, data.get("drivers", []).size() > 0)
	var keep := focused
	for b in _btns:
		_list.remove_child(b)
		b.queue_free()
	_btns.clear()
	var shown := items
	if compare_a != "":
		var ca := _item(compare_a)
		shown = items.filter(func(it): return String(it.course_id) == String(ca.get("course_id", "")) and String(it.id) != compare_a)
	for it in shown:
		var b := _row(it)
		_list.add_child(b)
		_btns.append(b)
	_empty.visible = _btns.is_empty()
	var target: Button = null
	for b in _btns:
		if String(b.get_meta("id")) == keep:
			target = b
	if target == null and not _btns.is_empty():
		target = _btns[0]
	if target != null and is_inside_tree() and visible:
		if not (get_viewport().gui_get_focus_owner() is ValueRow):
			target.grab_focus()
		_on_focus(String(target.get_meta("id")))
		_mark()
	elif target == null:
		focused = ""
		_refresh_vals()


func _item(rid: String) -> Dictionary:
	for it in items:
		if String(it.id) == rid:
			return it
	return {}


func _row(it: Dictionary) -> Button:
	var b := Button.new()
	b.theme_type_variation = &"Row"
	b.custom_minimum_size = Vector2(Kit.COL_W, ROW_H)
	b.set_meta("id", String(it.id))
	var h := HBoxContainer.new()
	h.set_anchors_preset(Control.PRESET_FULL_RECT)
	h.offset_left = 36
	h.offset_right = -36
	h.add_theme_constant_override("separation", 24)
	h.mouse_filter = Control.MOUSE_FILTER_IGNORE
	b.add_child(h)
	var w := Kit.label(String(it.when), &"Row26", Look.DIM)
	w.custom_minimum_size.x = 168
	w.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	h.add_child(w)
	# (M7-A) 본선 기록: 두 드라이버(내 차 대 상대)
	var dtext := String(it.driver)
	if String(it.get("format", "")) == "head_to_head":
		dtext = Copy.REC_VS % [String(it.driver), String(it.get("driver_b", "—"))]
	var d := Kit.label(dtext, &"Row26")
	d.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	d.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	d.clip_text = true
	h.add_child(d)
	var bl := Kit.label(Fmt.lap(it.get("best_lap")), &"Cell30")
	bl.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	h.add_child(bl)
	b.focus_entered.connect(func(): _on_focus(String(it.id)))
	Kit.pickable(b, func(): _on_pick(String(it.id)), func(): _on_focus(String(it.id)))
	return b


func _on_focus(rid: String) -> void:
	if rid == focused and not detail.is_empty():
		return
	focused = rid
	detail = {}
	_mark()
	_refresh_vals()
	_overlay.queue_redraw()
	var it := _item(rid)
	if not it.is_empty():
		scene_course.emit(String(it.course_id))
		SimLink.request("record_get", {"id": rid})


## 고른 세션 줄만 띠(초점이 주 버튼·보조 낱말로 가도 남음)
func _mark() -> void:
	var chosen: Button = null
	for b in _btns:
		if is_instance_valid(b) and String(b.get_meta("id")) == focused:
			chosen = b
	Kit.set_selected(_btns, chosen)


func _on_pick(rid: String) -> void:
	if list_wait.is_waiting() and String(_wait_for[0] if not _wait_for.is_empty() else "") in ["open", "compare"]:
		return                                  # 여는 중(두 번 누름이 두 번 오지 않게)
	if compare_a != "":
		_wait_for = ["compare", compare_a, rid]
		list_wait.begin(Copy.LOADING, ["lap_compare"])
		SimLink.request("lap_compare", {"a": compare_a, "b": rid})
		return
	_wait_for = ["open", rid]
	open_result.emit(rid)


func _refresh_vals() -> void:
	var it := _item(focused)
	_vals.course.text = String(it.get("course", "—"))
	_vals.car.text = String(it.get("car", "—"))
	_vals.dur.text = (Copy.SECONDS_N % int(round(float(it.duration_s)))) if it.get("duration_s") != null else "—"
	_vals.streak.text = str(int(it.get("best_streak", 0))) if not it.is_empty() else "—"
	_vals.best.text = Fmt.lap(it.get("best_lap")) if not it.is_empty() else "—"
	_replay_btn.disabled = not bool(it.get("replay", false))
	_cmp_btn.disabled = it.is_empty()
	_del_btn.disabled = it.is_empty() or compare_a != ""
	_title.text = Copy.REC_COMPARE if compare_a != "" else Copy.REC_TITLE


func _on_compare_word() -> void:
	if compare_a == "":
		if focused == "":
			return
		compare_a = focused
		_cmp_btn.text = Copy.REC_COMPARE_CANCEL
	else:
		compare_a = ""
		_cmp_btn.text = Copy.REC_COMPARE
	_rebuild()
	_refresh_vals()


func _on_delete() -> void:
	if focused == "":
		return
	if _delete_armed <= 0.0 or App.elapsed_s() > _delete_armed:
		_delete_armed = App.elapsed_s() + 3.0
		_del_btn.text = Copy.REC_DELETE_CONFIRM
		return
	_delete_armed = 0.0
	_del_btn.text = Copy.DELETE
	var i := 0
	for k in _btns.size():
		if String(_btns[k].get_meta("id")) == focused:
			i = k
	var gone := focused
	focused = String(_btns[i + 1].get_meta("id")) if i + 1 < _btns.size() else (String(_btns[i - 1].get_meta("id")) if i > 0 else "")
	_wait_for = ["list"]
	list_wait.begin(Copy.LOADING, ["record_delete"])
	SimLink.request("record_delete", {"id": gone, "course": course_f, "driver": driver_f})


func _on_back() -> void:
	list_wait.clear()
	if page == "compare":
		page = "list"
		_show_page()
		return
	if compare_a != "":
		_on_compare_word()
		return
	back_pressed.emit()


func _show_page() -> void:
	_list_page.visible = page == "list"
	_cmp_page.visible = page == "compare"
	if page == "compare":
		_title.text = Copy.REC_COMPARE
		_build_compare()
	else:
		_refresh_vals()
		if is_inside_tree() and not _btns.is_empty():
			for b in _btns:
				if String(b.get_meta("id")) == focused:
					b.grab_focus()
	_overlay.queue_redraw()


func _build_compare() -> void:
	for c in _cmp_rows.get_children():
		c.queue_free()
	var sides: Array = cmp.get("sides", [])
	if sides.size() < 2:
		return
	var a: Dictionary = sides[0]
	var b: Dictionary = sides[1]
	_cmp_vals.a.text = "%s · %s · %s" % [String(a.when), String(a.driver), Fmt.lap(a.best)]
	_cmp_vals.b.text = "%s · %s · %s" % [String(b.when), String(b.driver), Fmt.lap(b.best)]
	var first: Control = null
	var diffs: Array = cmp.get("sector_diff", [])
	for i in diffs.size():
		var r := Kit.value_row("s%d" % (i + 1), Copy.REC_SECTOR % (i + 1))
		r.set_value(Fmt.signed(float(diffs[i]), 3), false)
		r.set_detail([[Copy.REC_LINE_A, "%.3f" % float(a.sectors[i])], [Copy.REC_LINE_B, "%.3f" % float(b.sectors[i])]])
		_cmp_rows.add_child(r)
		if first == null:
			first = r
	var lr := Kit.value_row("lap", Copy.REC_LAP_TIME)
	lr.set_value(Fmt.signed(float(cmp.lap_diff), 3) if cmp.get("lap_diff") != null else "—", false)
	lr.set_detail([[Copy.REC_LINE_A, Fmt.lap(a.best)], [Copy.REC_LINE_B, Fmt.lap(b.best)]])
	_cmp_rows.add_child(lr)
	# (11-30) 차 설정: 두 기록의 지문(시뮬에 들어간 값 묶음)이 같음 / 다름 / 모름(지문 전의 기록). 값은 서버가 정한 글
	var cs: Dictionary = cmp.get("car_setting", {})
	var cr := Kit.value_row("car_setting", Copy.REC_CAR_SETTING)
	cr.set_value(String(cs.get("text", Copy.REC_UNKNOWN)), false)
	cr.set_detail([[Copy.REC_LINE_A, _fp_text(a)], [Copy.REC_LINE_B, _fp_text(b)]])
	_cmp_rows.add_child(cr)
	_cmp_rows.add_child(Kit.gap(36))
	var w := Kit.words([Copy.BACK])
	_cmp_rows.add_child(w)
	Kit.word_button(w, Copy.BACK).pressed.connect(_on_back)
	if first != null and is_inside_tree():
		first.grab_focus()


func _fp_text(side: Dictionary) -> String:
	var fp := String(side.get("car_fp", ""))
	return fp.substr(0, 8) if fp != "" else "—"


# ------------------------------------------------------------------ 장면 위 선
func _to_screen(x: float, y: float) -> Vector2:
	var cam: Camera3D = get_viewport().get_camera_3d() if is_inside_tree() else null
	if cam == null or cam.is_position_behind(Geo.to_godot(x, y, 0.0)):
		return Vector2(-1e4, -1e4)
	return _overlay.get_global_transform_with_canvas().affine_inverse() * cam.unproject_position(Geo.to_godot(x, y, 0.0))


func _draw_lines() -> void:
	if page == "compare":
		var sides: Array = cmp.get("sides", [])
		for k in range(sides.size() - 1, -1, -1):
			var pts := PackedVector2Array()
			for p in sides[k].xy:
				pts.append(_to_screen(float(p[0]), float(p[1])))
			if pts.size() >= 2:
				_overlay.draw_polyline(pts, Look.WHITE if k == 0 else Color(Look.WHITE, 0.38), 3.0 if k == 0 else 2.5, true)
		return
	var tx: Dictionary = detail.get("track_xy", {})
	var xs: Array = tx.get("x", [])
	var ys: Array = tx.get("y", [])
	var ls: Array = tx.get("lap", [])
	var pts2 := PackedVector2Array()
	for i in xs.size():
		if i < ls.size() and int(ls[i]) > 0:
			pts2.append(_to_screen(float(xs[i]), float(ys[i])))
	if pts2.size() >= 2:
		_overlay.draw_polyline(pts2, Color(Look.WHITE, 0.55), 2.0, true)


func _process(_dt: float) -> void:
	if visible:
		_overlay.queue_redraw()


func focus_default() -> void:
	if page == "compare":
		return
	if not _replay_btn.disabled:
		_replay_btn.grab_focus()
	elif not _btns.is_empty():
		(_btns[0] as Button).grab_focus()


func primary_button() -> Button:
	return _replay_btn if page == "list" else null


func _unhandled_input(ev: InputEvent) -> void:
	if not visible:
		return
	if ev.is_action_pressed("ui_cancel"):
		_on_back()
		get_viewport().set_input_as_handled()
	elif ev is InputEventKey and (ev as InputEventKey).pressed and (ev as InputEventKey).keycode in [KEY_PAGEDOWN, KEY_PAGEUP]:
		var i := 0
		for k in _btns.size():
			if (_btns[k] as Button).has_focus():
				i = k
		i = clampi(i + (WINDOW_ROWS if (ev as InputEventKey).keycode == KEY_PAGEDOWN else -WINDOW_ROWS), 0, _btns.size() - 1)
		if not _btns.is_empty():
			(_btns[i] as Button).grab_focus()
		get_viewport().set_input_as_handled()
