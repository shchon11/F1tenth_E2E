extends TestCase
## 마우스·키보드 사용성(12-01) 회귀 시험(서버 없이):
## - 마우스를 올리기만 해서는 고른 것·값이 바뀌지 않는다(코스 목록·값 줄·기록·차고 갈래·훈련 목록).
## - 휠: 고르지 않은 값 줄 위에서는 값이 그대로이고 목록이 굴러간다. 눌러 고른 줄에서만 값이 바뀐다. Esc·바깥 누름 = 고름 풂.
## - 목록 줄을 한 번 누르면 고르기만 한다(화면이 바뀌지 않음). 두 번 누름·Enter = 그 줄의 일.
## 헤드리스에서는 뷰포트가 마우스 위치로 올려놓은 컨트롤을 정하지 않으므로, 올림은 컨트롤에 NOTIFICATION_MOUSE_ENTER를 보내고
## 누름·휠은 그 컨트롤의 입력 처리(gui_input 신호·_gui_input)에 직접 넣는다(앱이 받는 길과 같은 함수).


func _root() -> Window:
	return (Engine.get_main_loop() as SceneTree).root


func _mount_script(path: String) -> Control:
	var c := Control.new()
	c.set_script(load(path))
	_root().add_child(c)
	if c.has_method("_build"):
		c._build()
	return c


func _press(at: Vector2 = Vector2(10, 10), double: bool = false, button: int = MOUSE_BUTTON_LEFT) -> InputEventMouseButton:
	var e := InputEventMouseButton.new()
	e.button_index = button
	e.pressed = true
	e.double_click = double
	e.position = at
	e.global_position = at
	return e


func _release(e: InputEventMouseButton) -> InputEventMouseButton:
	var r := e.duplicate() as InputEventMouseButton
	r.pressed = false
	r.double_click = false
	return r


func _wheel(down: bool = true) -> InputEventMouseButton:
	var e := InputEventMouseButton.new()
	e.button_index = MOUSE_BUTTON_WHEEL_DOWN if down else MOUSE_BUTTON_WHEEL_UP
	e.pressed = true
	e.factor = 1.0
	return e


func _hover(c: Control) -> void:
	c.notification(Control.NOTIFICATION_MOUSE_ENTER)


## 시험 실행기(SceneTree._initialize)에서는 노드가 트리 안에 들지 않아 _ready가 불리지 않는다: 값 줄의 연결을 직접
func _row(key: String) -> ValueRow:
	var r := Kit.value_row(key, key)
	r._ready()
	return r


func _courses(n: int) -> Array:
	var out: Array = []
	for i in n:
		out.append({"id": "c%d" % i, "name": "Course %d %d" % [i, 2026 - i]})
	return out


func _click(b: Button, double: bool = false) -> void:
	var e := _press(Vector2(10, 10), double)
	b.gui_input.emit(e)
	b.gui_input.emit(_release(e))


# ------------------------------------------------------------------ 올림만으로는 아무것도 안 바뀜
func test_hover_changes_no_selection_on_course_list() -> void:
	var cl := _mount_script("res://scripts/screens/course_list.gd")
	cl.bind(_courses(9), "c2")
	cl.focus_default()
	eq(cl.focused_id(), "c2", "들어오면 지금 코스를 고름")
	var fo := _root().gui_get_focus_owner()
	for b in cl.buttons:
		_hover(b)
	eq(cl.focused_id(), "c2", "목록 위로 마우스를 지나가도 고른 코스 그대로")
	check(_root().gui_get_focus_owner() == fo, "올림만으로 초점이 옮겨 가지 않음")
	_hover(Kit.word_button(cl._words, "편집"))
	eq(cl.focused_id(), "c2", "'편집'으로 마우스를 옮겨도 고른 코스 그대로")
	cl.queue_free()


func test_hover_changes_nothing_on_value_rows() -> void:
	var box := VBoxContainer.new()
	_root().add_child(box)
	var steps: Array = []
	var rows: Array = []
	for k in ["a", "b", "c"]:
		var r := _row(k)
		box.add_child(r)
		r.set_value("1")
		r.stepped.connect(func(key, d): steps.append([key, d]))
		rows.append(r)
	for r in rows:
		_hover(r)
		check(not (r as ValueRow).has_focus(), "올림만으로 값 줄 초점 없음: %s" % r.key)
		check(not (r as ValueRow).armed, "올림만으로 값 줄 고름 없음: %s" % r.key)
		(r as ValueRow)._gui_input(_wheel())
	eq(steps.size(), 0, "고르지 않은 줄 위의 휠은 값을 바꾸지 않음")
	box.queue_free()


func test_hover_changes_nothing_on_records_and_garage_and_train() -> void:
	var rec := _mount_script("res://scripts/screens/records.gd")
	rec.visible = true
	rec.data = {"courses": ["IFAC 2026"], "drivers": ["d"]}
	rec.items = [{"id": "r1", "when": "11-30 01:00", "driver": "d", "course": "IFAC 2026", "course_id": "kr26-hall", "best_lap": 9.1},
		{"id": "r2", "when": "11-30 02:00", "driver": "d", "course": "IFAC 2026", "course_id": "kr26-hall", "best_lap": 9.5}]
	rec._rebuild()
	var first := String(rec.focused)
	for b in rec._btns:
		_hover(b)
	eq(String(rec.focused), first, "기록: 올림만으로 고른 세션 그대로")
	rec.queue_free()
	var g := _mount_script("res://scripts/screens/garage.gd")
	g.show_list()
	var fo := _root().gui_get_focus_owner()
	for b in g._branch_btns:
		_hover(b)
	check(_root().gui_get_focus_owner() == fo, "차고: 올림만으로 갈래 초점 안 옮김")
	eq(g.page, "list", "차고: 올림만으로 갈래가 열리지 않음")
	g.queue_free()
	var t := _mount_script("res://scripts/screens/train.gd")
	t.sources = [{"id": "local", "kind": "local", "runs": [{"name": "run_a", "status": "running"}, {"name": "run_b", "status": "finished"}]}]
	t._rebuild()
	var keep: Dictionary = t.focused.duplicate()
	for b in t._btns:
		_hover(b)
	eq(t.focused, keep, "훈련: 올림만으로 고른 실행 그대로")
	t.queue_free()


# ------------------------------------------------------------------ 휠·고름
func test_wheel_changes_value_only_after_press() -> void:
	var r := _row("k")
	_root().add_child(r)
	r.set_value("1")
	var steps: Array = []
	r.stepped.connect(func(_k, d): steps.append(d))
	r._gui_input(_wheel())
	eq(steps.size(), 0, "누르기 전: 휠로 값 안 바뀜")
	var p := _press()
	r._gui_input(p)
	r._gui_input(_release(p))
	check(r.armed, "한 번 누르면 줄을 고름(값 바꾸는 중)")
	check((r.get_node("H/Value") as Label).has_theme_stylebox_override("normal"), "고른 줄: 값 자리에 흰 바탕")
	eq(steps.size(), 0, "누름만으로는 값 안 바뀜(전에는 한 칸 넘어감)")
	r._gui_input(_wheel(true))
	r._gui_input(_wheel(false))
	eq(steps, [1, -1], "고른 줄: 휠 아래 = +1, 위 = -1")
	var esc := InputEventAction.new()
	esc.action = "ui_cancel"
	esc.pressed = true
	r._gui_input(esc)
	check(not r.armed, "Esc = 고름 풂")
	r._gui_input(_wheel())
	eq(steps.size(), 2, "풀린 줄: 휠로 값 안 바뀜")
	# 화살표는 바로 누를 수 있다(한 칸 + 고름)
	(r.get_node("H/Next") as Button).pressed.emit()
	eq(steps.size(), 3, "› 화살표 = 한 칸")
	check(r.armed, "화살표를 누르면 그 줄을 고름")
	# 바깥 누름 = 고름 풂
	r._input(_press(Vector2(5000, 5000)))
	check(not r.armed, "줄 밖을 누르면 고름 풂")
	r.queue_free()


func test_drag_changes_armed_row() -> void:
	var r := _row("k")
	_root().add_child(r)
	r.set_value("1")
	var steps: Array = []
	r.stepped.connect(func(_k, d): steps.append(d))
	var p := _press()
	r._gui_input(p)
	r._gui_input(_release(p))            # 첫 누름 = 고름
	r._gui_input(_press())                # 고른 줄에서 누른 채 끌기
	var mm := InputEventMouseMotion.new()
	mm.relative = Vector2(60, 0)
	mm.button_mask = MOUSE_BUTTON_MASK_LEFT
	r._gui_input(mm)
	eq(steps, [1, 1], "고른 줄을 오른쪽으로 60 px 끌면 두 칸")
	r.queue_free()


func test_wheel_scrolls_list_and_is_eaten_at_end() -> void:
	var host := Control.new()
	_root().add_child(host)
	var sc := Kit.list_scroll(host, Vector2(60, 100), Vector2(636, 300))
	var v := VBoxContainer.new()
	sc.add_child(v)
	for i in 20:
		var r := _row("r%d" % i)
		v.add_child(r)
		r.set_value("1")
	# 헤드리스 시험은 프레임이 돌지 않으므로 배치를 직접 맞춘다
	v.notification(Container.NOTIFICATION_SORT_CHILDREN)
	sc.notification(Container.NOTIFICATION_SORT_CHILDREN)
	var vb := sc.get_v_scroll_bar()
	if vb.max_value <= vb.page:
		vb.max_value = v.get_combined_minimum_size().y
		vb.page = sc.size.y
	check(sc.is_long(), "20줄 > 창: 긴 목록(막대를 그림)")
	var row0 := v.get_child(0) as ValueRow
	row0._gui_input(_wheel())          # 고르지 않은 줄: 받지 않음 -> 위(목록)로
	sc._gui_input(_wheel())
	check(sc.scroll_vertical > 0, "휠 = 목록이 굴러감: %d" % sc.scroll_vertical)
	sc.scroll_vertical = 100000
	var at_end := sc.scroll_vertical
	sc._gui_input(_wheel())
	eq(sc.scroll_vertical, at_end, "끝에서는 더 안 감")
	host.queue_free()


# ------------------------------------------------------------------ 한 번 누름 = 고르기만
func test_single_press_on_course_selects_without_changing_screen() -> void:
	var cl := _mount_script("res://scripts/screens/course_list.gd")
	cl.bind(_courses(9), "c0")
	cl.focus_default()
	var picked: Array = []
	cl.picked.connect(func(cid): picked.append(cid))
	var edits: Array = []
	cl.edit_pressed.connect(func(cid): edits.append(cid))
	var b3: Button = cl.buttons[3]
	_click(b3)
	eq(picked.size(), 0, "한 번 누름: 달리기 화면으로 가지 않음")
	eq(cl.focused_id(), String(b3.get_meta("id")), "한 번 누름 = 그 코스를 고름")
	check(bool(b3.get_meta("selected", false)), "고른 줄 표시(흰 띠)")
	# 아래 '편집'으로 마우스를 옮겨 누름: 지나가는 줄들은 고른 것을 바꾸지 않는다
	for i in range(4, cl.buttons.size()):
		_hover(cl.buttons[i])
	Kit.word_button(cl._words, "편집").pressed.emit()
	eq(edits, [String(b3.get_meta("id"))], "편집 = 고른 코스")
	# 앞서 고른 줄(c0)은 띠와 먹색 글이 풀려야 한다(같은 줄을 두 번 고른 뒤 풀어도)
	var b0: Button = cl.buttons[0]
	check(not b0.has_theme_stylebox_override("normal"), "풀린 줄: 흰 띠 없음")
	check(not b0.has_theme_color_override("font_color") or b0.get_theme_color("font_color") != Look.INK, "풀린 줄: 먹색 글이 남지 않음")
	_click(b3, true)
	eq(picked, [String(b3.get_meta("id"))], "두 번 누름 = 그 코스로 달리기")
	cl.primary_button().pressed.emit()
	eq(picked.size(), 2, "주 버튼 '달리기' = 고른 코스로 달리기")
	cl.queue_free()


func test_single_press_on_record_and_run_selects_only() -> void:
	var rec := _mount_script("res://scripts/screens/records.gd")
	rec.visible = true
	rec.data = {"courses": [], "drivers": []}
	rec.items = [{"id": "r1", "when": "a", "driver": "d", "course_id": "x", "best_lap": 9.0},
		{"id": "r2", "when": "b", "driver": "d", "course_id": "x", "best_lap": 9.0}]
	rec._rebuild()
	var opened: Array = []
	rec.open_result.connect(func(rid): opened.append(rid))
	var b2: Button = rec._btns[1]
	_click(b2)
	eq(opened.size(), 0, "기록: 한 번 누름은 결과 화면으로 가지 않음")
	eq(String(rec.focused), "r2", "기록: 한 번 누름 = 고름")
	_click(b2, true)
	eq(opened, ["r2"], "기록: 두 번 누름 = 결과")
	rec.queue_free()
	var t := _mount_script("res://scripts/screens/train.gd")
	t.visible = true
	t.sources = [{"id": "local", "kind": "local", "runs": [{"name": "run_a", "status": "running"}, {"name": "run_b", "status": "running"}]}]
	t._rebuild()
	var rb: Button = t._btns[1]
	_click(rb)
	eq(t.page, "list", "훈련: 한 번 누름은 실행 하나를 열지 않음")
	eq(String(t.focused.get("name", "")), "run_b", "훈련: 한 번 누름 = 고름")
	t.queue_free()


func test_setup_row_press_selects_not_steps() -> void:
	var s: Control = (load("res://scenes/screens/setup.tscn") as PackedScene).instantiate()
	_root().add_child(s)
	s._build_rows()
	var r: ValueRow = s.rows.duration
	r._ready()
	r.set_value("90초")
	var before := r.value_text()
	var p := _press()
	r._gui_input(p)
	r._gui_input(_release(p))
	eq(r.value_text(), before, "레이스 준비: 줄을 누르기만 해서는 값이 넘어가지 않음")
	check(r.armed, "레이스 준비: 누른 줄을 고름")
	s.queue_free()


## (12-01) 훈련 목록의 새 오른쪽·관전: 그래프 위 올림 = 그 업데이트 값만 보임(고른 실행·지점 그대로), 그래프 한 번 누름 = 지점 고름,
## 실행 줄 한 번 누름 = 고름만, 두 번 누름 = 관전, 관전의 ‹ › = 차 바꿈(화면이 바뀌지 않음), Esc = 목록
func test_train_trends_hover_press_and_double_press_spectate() -> void:
	var t := _mount_script("res://scripts/screens/train.gd")
	t.visible = true
	var w := Node3D.new()
	var gs := GDScript.new()
	gs.source_code = "extends Node3D\nclass Rec:\n\textends RefCounted\n\tvar visible := false\n\tfunc set_plan(_p): pass\n" + \
		"\tfunc setup(_b): pass\n\tfunc set_poses(_a, _b, _c = []): pass\n\tfunc set_state(_d): pass\n\tfunc push(_d, _t, _s): pass\n" + \
		"var plan_view := Rec.new()\nvar boxes_view := Rec.new()\nvar car_view := Rec.new()\nvar cam := Camera3D.new()\n" + \
		"func contact_fx(_x, _y, _h): pass\n"
	gs.reload()
	w.set_script(gs)
	t.world = w
	t.sources = [{"id": "local", "kind": "local", "runs": [
		{"name": "run_a", "status": "running", "update": 120, "checkpoints": [50, 100]},
		{"name": "run_b", "status": "running", "update": 80, "checkpoints": [50]}]}]
	t._rebuild()
	var rb: Button = t._btns[1]
	_click(rb)
	eq(String(t.focused.get("name", "")), "run_b", "한 번 누름 = 고름")
	eq(t.page, "list", "한 번 누름은 관전으로 가지 않음")
	_click(t._btns[0])
	eq(t.ck_u, 100, "고른 실행의 지점 = 가장 최근 지점")
	# 고른 실행의 추이(u1~120): 올린 자리의 값은 추이가 있는 데까지만(12-01)
	var tr := {"update": [], "laps_per_min": []}
	for u in range(1, 121):
		tr.update.append(u)
		tr.laps_per_min.append(3.0)
	t.trends["local:run_a"] = {"trend": tr, "t": 0.0, "got": true}
	t._refresh_side()
	var mm := InputEventMouseMotion.new()
	mm.position = Vector2(t.graphs.x_of(60.0), 120)
	t.graphs._gui_input(mm)
	eq(t.graphs.hover_u, 60, "그래프 위 올림: 그 업데이트의 값을 보임")
	eq(String(t.focused.get("name", "")), "run_a", "올림만으로 고른 실행 그대로")
	eq(t.ck_u, 100, "올림만으로 지점 그대로")
	var p := _press(Vector2(t.graphs.x_of(55.0), 120))
	t.graphs._gui_input(p)
	eq(t.ck_u, 50, "그래프 한 번 누름 = 가장 가까운 지점을 고름")
	eq(t.page, "list", "그래프 누름은 화면을 바꾸지 않음")
	_click(t._btns[0], true)
	eq(t.page, "watch", "두 번 누름 = 관전")
	var before: Dictionary = t.watch.duplicate()
	t._w_next.pressed.emit()
	eq(t.page, "watch", "‹ ›는 화면을 바꾸지 않음")
	eq(t.watch.get("name"), before.get("name"), "같은 실행")
	var esc := InputEventAction.new()
	esc.action = "ui_cancel"
	esc.pressed = true
	t._unhandled_input(esc)
	eq(t.page, "list", "Esc = 목록")
	w.free()
	t.queue_free()
