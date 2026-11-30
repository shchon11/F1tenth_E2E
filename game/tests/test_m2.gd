extends TestCase
## M2 화면 시험(서버 없이): 글꼴 합자 끄기, Space 바로 가기, 코스 편집 조작(놓기·옮기기·돌리기·크기·시각·자유 입력·지우기),
## 레이스 준비의 배치 고르기와 막힘 확인, 결과의 바퀴 기록, HUD 층.


func _mount(path: String) -> Control:
	var inst: Control = (load(path) as PackedScene).instantiate()
	(Engine.get_main_loop() as SceneTree).root.add_child(inst)
	return inst


func _mount_script(path: String) -> Control:
	var c := Control.new()
	c.set_script(load(path))
	(Engine.get_main_loop() as SceneTree).root.add_child(c)
	if c.has_method("_build"):
		c._build()
	return c


func test_ligatures_off_and_tnum_only_for_numbers() -> void:
	var ts := TextServerManager.get_primary_interface()
	var f := Look.font(700) as FontVariation
	for tag in ["liga", "clig", "calt", "rlig"]:
		eq(int(f.opentype_features.get(ts.name_to_tag(tag), -1)), 0, "%s 꺼짐(map12x16의 x가 ×로 바뀌지 않게)" % tag)
	check(not f.opentype_features.has(ts.name_to_tag("tnum")), "보통 글자는 고정폭 숫자 아님")
	var n := Look.font(700, true) as FontVariation
	eq(int(n.opentype_features.get(ts.name_to_tag("tnum"), 0)), 1, "바뀌는 숫자는 tnum")


func test_space_is_primary_shortcut_not_ui_accept() -> void:
	Keys.install()
	var space := InputEventKey.new()
	space.keycode = KEY_SPACE
	space.physical_keycode = KEY_SPACE
	space.pressed = true
	check(InputMap.event_is_action(space, "ui_primary"), "Space = 주 버튼 바로 가기")
	check(not InputMap.event_is_action(space, "ui_accept"), "Space가 초점 단추를 먼저 누르지 않게 ui_accept에서 뺌")


func _edit_with_course() -> Control:
	var e := _mount_script("res://scripts/screens/course_edit.gd")
	e.course = {"id": "kr26-hall", "name": "IFAC 2026"}
	e.layouts = {"presets": [{"w": 0.22, "d": 0.18, "h": 0.30}, {"w": 0.29, "d": 0.23, "h": 0.30}, {"w": 0.35, "d": 0.32, "h": 0.30}],
		"limits": {"w": [0.1, 0.45], "d": [0.1, 0.45], "h": [0.1, 0.4]}, "max_boxes": 18, "items": []}
	# 직선 중심선(x축 방향)
	var cl := PackedFloat32Array()
	for i in 40:
		cl.append(float(i) * 0.5)
		cl.append(0.0)
	e.view = {"centerline": cl}
	e.rule_remove = 50.0
	return e


func test_course_edit_box_operations() -> void:
	var e := _edit_with_course()
	var i: int = e.add_box(Vector2(3.0, 0.2))
	eq(i, 0, "빈 곳 = 상자 놓기, 놓은 상자를 고름")
	eq(e.doc.boxes.size(), 1, "상자 하나")
	near(float(e.doc.boxes[0].yaw), 0.0, 1e-4, "차로 방향(중심선 접선)으로 놓임")
	eq(e.box_at(Vector2(3.05, 0.25)), 0, "상자 위를 누르면 그 상자")
	eq(e.box_at(Vector2(6.0, 0.0)), -1, "빈 곳")
	e.move_selected(Vector2(4.0, -0.3))
	near(float(e.doc.boxes[0].x), 4.0, 1e-6, "끌어 옮기기 x")
	e.rotate_selected(deg_to_rad(15.0))
	near(float(e.doc.boxes[0].yaw), deg_to_rad(15.0), 1e-5, "돌리기")
	e._on_box_step("size", 1)
	near(float(e.doc.boxes[0].w), 0.35, 1e-6, "크기 빠른 선택: 다음 = 규정 최대 가로")
	near(float(e.doc.boxes[0].d), 0.32, 1e-6, "규정 최대 세로")
	e._on_box_step("h", -1)
	near(float(e.doc.boxes[0].h), 0.29, 1e-6, "높이 1 cm 줄임")
	e._on_box_typed("size", "30 25 28")
	near(float(e.doc.boxes[0].w), 0.30, 1e-6, "자유 입력(cm) 가로")
	near(float(e.doc.boxes[0].d), 0.25, 1e-6, "자유 입력 세로")
	near(float(e.doc.boxes[0].h), 0.28, 1e-6, "자유 입력 높이")
	e._on_box_typed("w", "0.9")
	near(float(e.doc.boxes[0].w), 0.45, 1e-6, "범위 밖은 상한으로")
	e._on_box_step("on", 1)
	near(float(e.doc.boxes[0].on), 5.0, 1e-6, "놓이는 시각 5초")
	eq(String(e.doc.boxes[0].off), "rule", "치움 기본 = 규칙")
	e._on_box_step("off", -1)
	eq(String(e.doc.boxes[0].off), "never", "치움: 치우지 않음")
	check(e.dirty, "바꾸면 저장 안 한 상태")
	e.add_box(Vector2(8.0, 0.0))
	eq(e.doc.boxes.size(), 2, "둘째 상자")
	e.delete_selected()
	eq(e.doc.boxes.size(), 1, "지우기")
	eq(e.sel, -1, "지우면 고름 풀림")
	# 출발선: 중심선에 붙어서 옮겨짐
	e.set_start(Vector2(5.0, 0.4))
	near(e.start_xy.y, 0.0, 1e-4, "출발선은 중심선 위")
	e.shift_start(2.0)
	near(e.start_xy.x, 7.0, 1e-3, "출발선을 코스를 따라 2 m")
	e.queue_free()


func test_setup_layout_choice_and_blocked_confirm() -> void:
	var cat := JSON.parse_string(FileAccess.get_file_as_string("res://tests/fixtures/catalog.json")) as Dictionary
	var s := _mount("res://scenes/screens/setup.tscn")
	s.connected = true
	s.bind_catalog(cat)
	s._on_data("layouts", {"course": "kr26-hall", "items": [{"id": "a", "name": "시험 배치", "n": 3, "status": "blocked"}],
		"random": true, "random_n": 64})
	s._on_step("layout", -1)
	eq(String(s.pick.boxes.source), "layout", "무작위 #1에서 왼쪽 = 저장된 배치")
	eq(String(s.rows.layout.value_text()), "시험 배치" + Copy.SETUP_BLOCKED, "막힌 배치 표기")
	var got := []
	s.go_pressed.connect(func(sp): got.append(sp))
	s._on_go()
	eq(got.size(), 0, "막힌 배치: 첫 누름은 확인만")
	eq(String(s.primary_button().text), "그래도 출발", "한 번 더 누르면 출발")
	s._on_go()
	eq(got.size(), 1, "두 번째 누름 = 출발")
	eq(String(got[0].boxes.id), "a", "구성에 배치 id")
	s.queue_free()


func test_hud_layers_and_three_blocks() -> void:
	var h := _mount_script("res://scripts/screens/live_hud.gd")
	h.bind_session({"duration_s": 60.0, "remove_ticks": [30.0], "boxes": []})
	h.set_layers_temp({"minimap": false, "lidar": false, "plan": false, "gauge": false, "laps": false})
	check(not h._minimap.visible and not h._laps_box.visible and not h._gauge_l.visible, "기본: 층 모두 끔")
	h.set_layers_temp({"minimap": true, "laps": true, "gauge": true})
	check(h._minimap.visible and h._laps_box.visible and h._gauge_l.visible and h._gauge_r.visible, "층 켬")
	h.on_state({"status": "running", "t_left": 34.0, "duration_s": 60.0, "cars": [{"x": 0, "y": 0, "yaw": 0, "v": 6.9,
		"best_streak": 2, "clean_streak": 1, "best_lap": 7.94, "lap_t": 1.29, "steer": 0.1, "cmd_steer": 0.12, "ax": 1.0}]})
	h._process(0.0)                              # 상태 하나: 시계 = 그 상태의 시각(값 그대로)
	eq(h._streak.text, "2", "큰 숫자 = 세션 최고 연속(대회 점수)")
	eq(h._now_streak.text, "1", "지금 이어지는 수는 바퀴 기록 층에")
	eq(h._best.text, "7.940", "최고 랩")
	eq(h._lap.text, "1.290", "이번 랩(1/1000 s)")
	eq(h._time.text, "0:34.000", "남은 시간(1/1000 s)")
	eq(h._speed.text, "6.9", "속도")
	h.on_event({"type": "boxes_removed"})
	check(h._notice.visible and h._notice.text == Copy.HUD_REMOVE, "장애물 제거 알림")
	h.queue_free()


func test_result_laps_page() -> void:
	var r := _mount("res://scenes/screens/result.tscn")
	var res := {"score": {"best_clean_streak": 2, "best_lap": 7.512}, "score_hard_only": {"best_clean_streak": 4},
		"labels": {"course": "IFAC 2026", "driver": "scan31b u475"}, "files": {"replay": "/x.tenthrec"},
		"laps": [{"n": 1, "time": 7.94, "contacts": 0, "is_best": false}, {"n": 2, "time": 8.093, "contacts": 3, "is_best": false},
			{"n": 3, "time": 7.512, "contacts": 0, "is_best": true}],
		"contacts": [{"lap": 2, "kind": "box", "hard": true, "x": 0, "y": 0}, {"lap": 2, "kind": "box", "hard": false, "x": 0, "y": 0},
			{"lap": 2, "kind": "wall", "hard": false, "graze": true, "x": 0, "y": 0}]}
	r.bind(res)
	eq(r._streak.text, "2", "무충돌 연속")
	eq(r._best.text, "7.512", "최고 랩")
	eq(r._course_l.course.text, "IFAC 2026", "오른쪽 위 코스")
	eq(r._laps_vals.hard.text, Copy.RESULT_LAPS_N % 4, "세게 닿은 것만 셌을 때(한 단계 안쪽)")
	eq(r._row_btns.size(), 3, "바퀴 줄")
	eq(r._sel_lap, 3, "들어올 때 초점 = 최고 랩 줄")
	r._focus_lap(2)
	var ex: Control = r._row_btns[1].find_child("Ex", true, false)
	check(ex != null and ex.visible, "고른 줄만 펼침")
	r.queue_free()
