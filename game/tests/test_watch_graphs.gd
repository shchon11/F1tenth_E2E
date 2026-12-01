extends TestCase
## (12-02) 관전의 그래프 판(책임자 "그래프 이런식으로 말고 이거 자체를 볼 수있게. 비교할 수 있는 것도"): 훈련 목록 오른쪽의 그림
## (TrendGraphs) 그대로 + 비교 목록(보는 지도를 달리는 학습을 겹침·뺌). 겹친 학습·색은 목록 그래프와 같은 벌(코스마다, 앱 설정).

const T := preload("res://scripts/screens/train.gd")


func _tr(u0: int, u1: int, lpm: float) -> Dictionary:
	var t := {"update": [], "laps_per_min": [], "speed": [], "contacts_per_min": [], "stopped": []}
	for u in range(u0, u1 + 1):
		t.update.append(u)
		t.laps_per_min.append(lpm)
		t.speed.append(2.6)
		t.contacts_per_min.append(0.4)
		t.stopped.append(0.014)
	return t


## 관전 시험용 장면(렌더러 없이): train.gd가 쓰는 world의 부품 + 카메라의 전체 시점 자리
func _fake_world() -> Node3D:
	var gs := GDScript.new()
	gs.source_code = """extends Node3D
class Rec:
	extends RefCounted
	var visible := true
	var full_region := Rect2()
	func set_plan(p): pass
	func setup(b): pass
	func set_poses(a, b, c = []): pass
	func set_state(d): pass
	func push(d, t, s): pass
var plan_view := Rec.new()
var boxes_view := Rec.new()
var car_view := Rec.new()
var cam := Rec.new()
func contact_fx(x, y, hard): pass
"""
	gs.reload()
	var w := Node3D.new()
	w.set_script(gs)
	return w


func _sources() -> Array:
	return [
		{"id": "Hinton", "runs": [{"name": "p3i3", "status": "running", "update": 108, "updates": 1000, "courses": ["kr26-hall"],
			"updated_at": 50.0}]},
		{"id": "NEO", "runs": [
			{"name": "p1m2", "status": "stopped", "update": 380, "updates": 1000, "courses": ["kr26-hall"], "updated_at": 30.0},
			{"name": "p2m2", "status": "stopped", "update": 314, "updates": 1000, "courses": ["icra2022", "iv2026"], "updated_at": 40.0},
			{"name": "p2iv", "status": "stopped", "update": 200, "updates": 1000, "courses": ["iv2026"], "past": true, "updated_at": 9.0}]},
		{"id": "ACE", "runs": [
			{"name": "p1n1", "status": "stopped", "update": 510, "updates": 1000, "courses": ["kr26-hall"], "past": true, "updated_at": 20.0},
			{"name": "p1m1", "status": "stopped", "update": 300, "updates": 1000, "courses": ["kr26-hall"], "past": true, "updated_at": 10.0},
			{"name": "bis_exec", "status": "stopped", "update": 21, "updates": 25, "courses": ["kr26-hall"], "trial": true, "past": true},
			{"name": "smoke", "status": "finished", "update": 2, "updates": 2, "courses": ["kr26-hall"], "past": true},
			{"name": "p1x", "status": "stopped", "update": 250, "updates": 1000, "courses": ["icra2022"], "past": true, "updated_at": 8.0}]},
	]


## 관전 중인 훈련 화면(p3i3, IFAC 2026). 겹친 학습 설정은 비우고 시작
func _train(watch_src := "Hinton", watch_name := "p3i3", course := "kr26-hall") -> Control:
	Prefs._data.erase("trend_overlays")
	Keys.install()
	Gfx._loaded = false
	Gfx.ensure_loaded()
	var t := Control.new()
	t.set_script(load("res://scripts/screens/train.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(t)
	t._build()
	t.visible = true
	t.world = _fake_world()
	t.sources = _sources()
	t._show("watch")
	t.watch = {"source": watch_src, "name": watch_name, "course": course, "rep": -1}
	t.trends[watch_src + ":" + watch_name] = {"trend": _tr(1, 108, 3.9), "t": 0.0, "got": true}
	return t


func _done(t: Control) -> void:
	t.world.free()
	t.free()
	Prefs._data.erase("trend_overlays")


func _row_names(t: Control) -> Array:
	return t._w_cmp_list.get_children().map(func(b): return String(b.get_meta("label")))


func _row(t: Control, name: String) -> Button:
	for b in t._w_cmp_list.get_children():
		if String(b.get_meta("label")) == name:
			return b
	return null


func _names(ov: Array) -> Array:
	return ov.map(func(o): return String(o.name))


## 판 = 목록의 그림 그대로(같은 부품 · 같은 축 · 같은 눈금), 좁게. 세로선 = 지금 update, 누름은 아무것도 하지 않음.
## 자리: 오른쪽 위 띠 아래 ~ 속도 줄 위, 화면 가운데(따라가는 차)는 비움
func test_panel_is_the_list_graph() -> void:
	var t := _train()
	t._w_panel_show(true)
	t._watch_trend_refresh(true)
	var g: TrendGraphs = t._w_graphs
	eq(g.get_script(), t.graphs.get_script(), "목록의 그래프와 같은 부품(TrendGraphs)")
	eq((g.own.get("update", []) as Array).size(), 108, "보는 학습의 추이")
	eq(g.x_end, t._x_end(), "가로축 = 목록과 같은 끝(u1 ~ 가장 큰 목표)")
	near(g.x_of(1.0), g.px0, 1e-6, "u1 = 그림 왼쪽")
	near(g.x_of(float(g.x_end)), g.px1, 1e-6, "목록 끝 = 그림 오른쪽")
	check(g.px1 - g.px0 >= 480.0 and g.gh >= 88.0, "읽을 만한 크기(폭 %d px, 그림 높이 %d px)" % [int(g.px1 - g.px0), int(g.gh)])
	eq(g.specs().map(func(s): return String(s[0])), [Copy.G_LAPS_PER_MIN, Copy.G_SPEED, Copy.G_CONTACTS_PER_MIN, Copy.G_STOPPED],
		"그림 넷(목록과 같은 이름 · 단위)")
	eq(g.sel_u, 108, "세로선 = 지금 update")
	t._watch_trend_now(111)
	eq(g.sel_u, 111, "학습 차 묶음의 update가 오면 세로선이 바로 옮김")
	var r: Rect2 = g.get_global_rect()
	check(r.position.y >= 150.0, "오른쪽 위 띠(코스 · 학습 · 업데이트 · 차) 아래: 위 %d" % int(r.position.y))
	check(r.position.x + g.px0 - 140.0 > 1000.0, "눈금 값까지 화면 가운데(따라가는 차) 오른쪽: %d" % int(r.position.x + g.px0 - 140.0))
	var lr: Rect2 = t._w_cmp_scroll.get_global_rect()
	check(lr.position.y > r.end.y and lr.end.y < 1036.0, "비교 목록은 그림 아래, 속도 줄 · ‹ › 위(%d ~ %d)" % [int(lr.position.y), int(lr.end.y)])
	var n := [0]
	g.picked.connect(func(_u): n[0] += 1)
	var mb := InputEventMouseButton.new()
	mb.button_index = MOUSE_BUTTON_LEFT
	mb.pressed = true
	mb.position = Vector2(g.x_of(50.0), 100.0)
	g._gui_input(mb)
	eq(n[0], 0, "관전 그림은 눌러도 아무것도 고르지 않음")
	eq(g.mouse_default_cursor_shape, Control.CURSOR_ARROW, "누를 것이 아니라 손 모양 커서 없음")
	_done(t)


## 비교: 목록 = 보는 지도를 달리는 학습(켠 것 먼저, 시험 실행 · 다른 코스 뺌). 누르면 선이 생기고(추이를 받는 동안 '불러오는 중'),
## 다시 누르면 사라진다. 색은 넣을 때 정한 것(다른 학습을 빼도 그대로), 훈련 목록 그래프와 같은 벌
func test_compare_lines_follow_picker() -> void:
	var sent: Array = []
	var on_req := func(op: String, f: Dictionary): sent.append([op, f.duplicate()])
	SimLink.requested.connect(on_req)
	var t := _train()
	t.focused = {"source": "Hinton", "name": "p3i3"}
	t.toggle_overlay("NEO", "p1m2")                       # 훈련 목록에서 겹쳐 둔 학습(그 코스의 벌)
	t.trends["NEO:p1m2"] = {"trend": _tr(1, 380, 4.6), "t": 0.0, "got": true}
	t._w_panel_show(true)
	t._watch_trend_refresh(true)
	eq(_names(t._w_graphs.overlays), ["p1m2"], "처음 = 훈련 목록이 그 코스에 보이던 겹침")
	eq(_row_names(t), ["p1m2", "p1n1", "p1m1"], "같은 코스의 학습(켠 것 먼저, 최근 것부터), 시험 실행 · 다른 코스 · 보는 학습은 없음")
	var r1 := _row(t, "p1m2")
	check(bool(r1.get_meta("on")) and (r1.get_node("Value") as Label).text == Copy.ON, "켠 줄 = 켬")
	eq((r1.get_node("Swatch") as ColorRect).color, TrendGraphs.OVERLAY_COLORS[0], "켠 줄의 색 선 = 그래프 선 색")
	eq((_row(t, "p1n1").get_node("Value") as Label).text, Copy.OFF, "끈 줄 = 끔")
	sent.clear()
	_row(t, "p1n1").pressed.emit()                         # 누름 = 켬
	eq(t.ov_keys("kr26-hall"), ["NEO:p1m2", "ACE:p1n1"], "켬 = 그 코스의 벌에 넣음")
	check(sent.any(func(s): return s[0] == "train_trend" and String(s[1].name) == "p1n1"), "추이를 허브에 물음(끝난 학습)")
	check(t.w_trend_wait.is_waiting() and t.w_trend_wait.word == Copy.LOADING, "받는 동안 그래프 판에 '불러오는 중'")
	eq(_names(t._w_graphs.overlays), ["p1m2"], "추이가 오기 전에는 선 없음")
	t._on_data("train_trend", {"source": "ACE", "name": "p1n1", "trend": _tr(1, 510, 4.2)})
	eq(_names(t._w_graphs.overlays), ["p1m2", "p1n1"], "추이가 오면 선이 생김")
	eq(t._w_graphs.overlays[1].color, TrendGraphs.OVERLAY_COLORS[1], "새 학습 = 빈 색 번호(1)")
	check(not t.w_trend_wait.is_waiting(), "다 오면 기다림 끝")
	_row(t, "p1m2").pressed.emit()                         # 다시 누름 = 끔
	eq(_names(t._w_graphs.overlays), ["p1n1"], "끄면 그 선이 사라짐")
	eq(t._w_graphs.overlays[0].color, TrendGraphs.OVERLAY_COLORS[1], "남은 학습의 색은 그대로")
	eq(_row_names(t), ["p1n1", "p1m2", "p1m1"], "켠 것이 위로")
	# 훈련 목록(같은 학습을 고름) = 같은 겹침 · 같은 색
	t.page = "list"
	eq(t.overlay_keys, ["ACE:p1n1"], "훈련 목록도 같은 벌")
	eq(t._overlays()[0].color, TrendGraphs.OVERLAY_COLORS[1], "두 화면에서 같은 색")
	SimLink.requested.disconnect(on_req)
	_done(t)


## 지도 바꾸기(여러 지도 학습): 그 순간 그 지도의 비교(겹친 선 · 목록)로, 앞 지도의 겹친 선은 남지 않음(늦게 온 추이도),
## 그 지도의 겹친 학습 추이를 받는 동안 '불러오는 중'
func test_map_switch_follows_map() -> void:
	var t := _train("NEO", "p2m2", "icra2022")
	t.fleet = FleetView.new()
	t.fleet_last = {"course": "icra2022", "courses": [{"id": "icra2022", "name": "ICRA 2022", "n": 3},
		{"id": "iv2026", "name": "IV 2026", "n": 3}]}
	t.overlay_sets = {"icra2022": [["ACE:p1x", 0]], "iv2026": [["NEO:p2iv", 0]]}
	t.trends["ACE:p1x"] = {"trend": _tr(1, 250, 3.0), "t": 0.0, "got": true}
	t._w_panel_show(true)
	t._watch_trend_refresh(true)
	eq(_names(t._w_graphs.overlays), ["p1x"], "ICRA 2022: 그 지도의 겹침")
	eq(_row_names(t), ["p1x"], "ICRA 2022의 학습만")
	var ev := InputEventAction.new()
	ev.action = "ui_down"
	ev.pressed = true
	t._unhandled_input(ev)
	eq(String(t.watch.course), "iv2026", "↓ = 다음 지도")
	eq(_names(t._w_graphs.overlays), [], "바꾼 순간 앞 지도의 겹친 선이 사라짐")
	eq(_row_names(t), ["p2iv"], "비교 목록 = 그 지도의 학습")
	check(t.w_trend_wait.is_waiting(), "그 지도의 겹친 학습 추이를 받는 동안 '불러오는 중'")
	t._on_data("train_trend", {"source": "ACE", "name": "p1x", "trend": _tr(1, 260, 3.1)})
	eq(_names(t._w_graphs.overlays), [], "늦게 온 앞 지도 학습의 추이는 그리지 않음")
	t._on_data("train_trend", {"source": "NEO", "name": "p2iv", "trend": _tr(1, 200, 2.0)})
	eq(_names(t._w_graphs.overlays), ["p2iv"], "그 지도의 겹친 선")
	check(not t.w_trend_wait.is_waiting(), "다 오면 기다림 끝")
	eq((t._w_graphs.own.get("update", []) as Array).size(), 108, "보는 학습의 선은 그대로")
	ev.action = "ui_up"
	t._unhandled_input(ev)
	eq(_names(t._w_graphs.overlays), ["p1x"], "↑ = 앞 지도의 겹침으로(받아 둔 추이)")
	t.fleet.free()
	_done(t)


## 겹친 학습은 앱 설정(Prefs)에 남는다: 다시 켠 화면이 같은 벌 · 같은 색. 설정의 이상한 값은 버림
func test_compare_prefs_persist() -> void:
	var t := _train()
	t.toggle_overlay_in("kr26-hall", "NEO:p1m2")
	t.toggle_overlay_in("kr26-hall", "ACE:p1n1")
	eq(Prefs.get_value("trend_overlays"), {"kr26-hall": [["NEO:p1m2", 0], ["ACE:p1n1", 1]]}, "켤 때마다 설정에")
	var saved = JSON.parse_string(JSON.stringify(Prefs.get_value("trend_overlays")))      # 파일로 갔다 옴(색 번호가 실수로)
	Prefs.set_value("trend_overlays", saved)
	var t2 := Control.new()
	t2.set_script(load("res://scripts/screens/train.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(t2)
	t2._build()
	eq(t2.overlay_sets, {"kr26-hall": [["NEO:p1m2", 0], ["ACE:p1n1", 1]]}, "다시 켠 화면이 같은 벌 · 같은 색 번호")
	t2.free()
	eq(T.load_overlays({"a": "x", "b": [["nocolon", 0], ["A:b", 7], ["A:b", 1], ["A:c", 2]]}), {"b": [["A:b", 2]]},
		"모양이 다른 값 · 같은 학습 · 같은 색 번호는 버림, 색 번호는 범위 안으로")
	eq(T.load_overlays(null), {}, "설정이 없으면 빈 벌")
	_done(t)


## 키보드만: Tab = 비교 목록(줄이 초점을 받음), ←→ · Enter · Space = 켬/끔, Esc · Tab = 나옴(관전은 그대로). 마우스만: 줄은 초점을
## 받지 않아 누른 뒤에도 ←→ ↑↓는 차 · 지도. G · '그래프' = 판 켜고 끔(설정에 기억), 판이 켜진 동안 전체 시점은 판 왼쪽에.
## (시험 실행기는 장면 나무 밖에서 돌아 실제 초점은 옮길 수 없다: 줄이 받는 키 이벤트를 그대로 넣는다)
func test_keyboard_and_mouse() -> void:
	var t := _train()
	t.focused = {"source": "Hinton", "name": "p3i3"}
	t.toggle_overlay("NEO", "p1m2")
	t.trends["NEO:p1m2"] = {"trend": _tr(1, 380, 4.6), "t": 0.0, "got": true}
	t._w_panel_show(true)
	t._watch_trend_refresh(true)
	check(t._w_cmp_list.get_children().all(func(b): return (b as Control).focus_mode == Control.FOCUS_NONE),
		"마우스로 누른 줄이 초점을 가져가지 않음")
	check(Kit.word_button(t._w_trend_words, Copy.WATCH_TRENDS).focus_mode == Control.FOCUS_NONE, "'그래프' 낱말도")
	var tab := InputEventAction.new()
	tab.action = "ui_focus_next"
	tab.pressed = true
	t._unhandled_input(tab)
	check(t._w_picking and t._w_cmp_list.get_children().all(func(b): return (b as Control).focus_mode == Control.FOCUS_ALL),
		"Tab = 비교 목록(줄이 초점을 받음)")
	var right := InputEventAction.new()
	right.action = "ui_right"
	right.pressed = true
	_row(t, "p1m2").gui_input.emit(right)
	eq(t.ov_keys("kr26-hall"), [], "→ = 켬/끔(p1m2 끔)")
	check(_row(t, "p1m2").focus_mode == Control.FOCUS_ALL, "다시 지은 목록도 초점을 받음(목록 안에 머묾)")
	var sp := InputEventAction.new()
	sp.action = "ui_primary"
	sp.pressed = true
	_row(t, "p1n1").gui_input.emit(sp)
	eq(t.ov_keys("kr26-hall"), ["ACE:p1n1"], "Space = 켬")
	_row(t, "p1n1").pressed.emit()                          # Enter = 누름
	eq(t.ov_keys("kr26-hall"), [], "Enter = 끔")
	var esc := InputEventAction.new()
	esc.action = "ui_cancel"
	esc.pressed = true
	_row(t, "p1n1").gui_input.emit(esc)
	check(not t._w_picking and t.page == "watch", "Esc = 목록에서만 나옴(관전은 그대로)")
	check(t._w_cmp_list.get_children().all(func(b): return (b as Control).focus_mode == Control.FOCUS_NONE),
		"나오면 줄은 다시 초점을 받지 않음(←→ ↑↓는 차 · 지도)")
	t._unhandled_input(tab)
	_row(t, "p1m1").gui_input.emit(tab)
	check(not t._w_picking, "Tab = 목록에서 나옴")
	eq(t.world.cam.full_region, T.W_FULL_REGION, "판이 켜진 동안 전체 시점은 판 왼쪽에")
	var was := bool(Gfx.get_value("watch_trends"))
	var g := InputEventKey.new()
	g.keycode = KEY_G
	g.pressed = true
	t._unhandled_input(g)
	check(not t._w_panel.visible and bool(Gfx.get_value("watch_trends")) == false, "G = 판 끔 + 설정에 기억")
	eq(t.world.cam.full_region, Rect2(), "판을 끄면 전체 시점은 원래 자리")
	t._unhandled_input(tab)
	check(not t._w_picking, "판이 꺼져 있으면 Tab은 아무것도 하지 않음")
	Kit.word_button(t._w_trend_words, Copy.WATCH_TRENDS).pressed.emit()
	check(t._w_panel.visible and bool(Gfx.get_value("watch_trends")), "'그래프' = 다시 켬")
	Gfx.set_value("watch_trends", was)
	_done(t)
