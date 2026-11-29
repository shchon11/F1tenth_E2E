extends TestCase
## M5 화면 시험(서버 없이): 훈련 목록(이 PC 실행 + 닿지 않는 원격 묶음), 실행 하나(지점 줄·채점 줄·곡선), 달려 보기 = 등록 요청,
## 새 훈련(띄우기 꺼짐, 코스 고르기), 메인 메뉴의 "훈련"이 켜짐.


func _mount() -> Control:
	var c := Control.new()
	c.set_script(load("res://scripts/screens/train.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(c)
	c._build()
	return c


func _list_msg() -> Dictionary:
	return {"sources": [
		{"id": "local", "name": "이 PC", "kind": "local", "reachable": true, "runs": [
			{"name": "p1a3cr", "status": "running", "update": 60, "updates": 1000, "speed": 0.71, "stopped": 0.33, "laps_per_min": 0.11,
			 "courses": ["kr26-hall"], "course_names": ["IFAC 2026"], "checkpoints": [50],
			 "last_score": {"update": 50.0, "clean_streak_laps": 1.5}},
			{"name": "p1old", "status": "finished", "update": 100, "updates": 100, "courses": [], "course_names": [], "checkpoints": []}]},
		{"id": "ACE", "name": "ACE", "kind": "remote", "reachable": false, "runs": [
			{"name": "p1a3", "status": "running", "update": 300, "updates": 1000, "courses": ["kr26-hall"], "course_names": ["IFAC 2026"],
			 "checkpoints": [50, 100, 150]}]}], "pending": []}


func test_list_rows_and_unreachable_group() -> void:
	var t := _mount()
	t.visible = true
	t._on_data("train_list", _list_msg())
	eq(t._btns.size(), 3, "실행 세 줄(이 PC 둘 + ACE 마지막 값 하나)")
	eq(String(t._btns[0].text), "p1a3cr", "실행 이름 그대로")
	eq(String((t._btns[0].get_node("Upd") as Label).text), "60 / 1000", "update / 계획")
	var group: Label = t._list.get_node("Group_ACE").get_child(0)
	check(group.text.contains("닿지 않음"), "닿지 않는 원격은 묶음 이름표에만 표시")
	t._on_focus("local", "p1a3cr")
	eq(t._vals.course.text, "IFAC 2026", "오른쪽 위 코스")
	eq(t._vals.status.text, "도는 중", "상태")
	eq(t._vals.stopped.text, "33 %", "멈춤 비율")
	check(t._vals.score.text.begins_with("u50"), "마지막 채점")
	t.queue_free()


## (11-29 연구실 PC) 실행이 하나도 없고 원격이 닿지 않을 때: "실행 없음"과 "ACE   닿지 않음"이 같은 자리에 겹쳐 그려졌다.
## 이제 "실행 없음"은 목록 흐름의 마지막 줄 -> 묶음 이름표 아래로 쌓이고 두 사각형이 겹치지 않는다.
func test_empty_list_does_not_overlap_unreachable_group() -> void:
	var t := _mount()
	t.visible = true
	t._show("list")
	t._on_data("train_list", {"sources": [
		{"id": "local", "name": "이 PC", "kind": "local", "reachable": true, "runs": []},
		{"id": "ACE", "name": "ACE", "kind": "remote", "reachable": false, "runs": []}], "pending": []})
	eq(t._btns.size(), 0, "실행 없음")
	var group: MarginContainer = t._list.get_node("Group_ACE")
	var empty: MarginContainer = t._list.get_node("Empty")
	var gl: Label = group.get_child(0)
	check(gl.text.contains("닿지 않음"), "묶음 이름표 = ACE 닿지 않음")
	check(_shown(t._empty, t) and _shown(gl, t), "둘 다 보임")
	eq(t._empty.get_parent(), empty, "실행 없음 = 목록 안의 줄(고정 자리 아님)")
	check(empty.get_index() > group.get_index(), "실행 없음 줄은 묶음 이름표 뒤(아래)")
	# 시험은 프레임을 돌리지 않아 배치가 비어 있다 -> 세로 상자(간격 0)가 하는 그대로 쌓아 두 글자 사각형을 계산
	var y := 0.0
	var rects := {}
	for c in t._list.get_children():
		var cc := c as Control
		if not cc.visible:
			continue
		var top := float(cc.get_theme_constant("margin_top")) if cc is MarginContainer else 0.0
		var bot := float(cc.get_theme_constant("margin_bottom")) if cc is MarginContainer else 0.0
		var h := cc.custom_minimum_size.y
		if cc is MarginContainer:
			h = maxf(h, top + (cc.get_child(0) as Label).get_minimum_size().y + bot)
		if cc is MarginContainer:
			rects[cc.name] = Rect2(0.0, y + top, 1.0, (cc.get_child(0) as Label).get_minimum_size().y)
		y += h
	var gr: Rect2 = rects.get(&"Group_ACE", Rect2())
	var er: Rect2 = rects.get(&"Empty", Rect2())
	check(gr.size.y > 0.0 and er.size.y > 0.0, "글자 높이 있음 (%s, %s)" % [gr, er])
	check(not gr.intersects(er) and er.position.y >= gr.end.y, "겹치지 않고 아래: 닿지 않음 %s, 실행 없음 %s" % [gr, er])
	# 실행이 들어오면 실행 없음 줄은 숨고, 다시 비면 다시 보임(같은 노드를 다시 씀)
	t._on_data("train_list", _list_msg())
	check(not empty.visible, "실행이 있으면 숨김")
	eq(t._list.get_child(t._list.get_child_count() - 1), empty, "늘 마지막 줄")
	t._on_data("train_list", {"sources": [{"id": "local", "name": "이 PC", "kind": "local", "reachable": true, "runs": []}],
		"pending": []})
	check(empty.visible and is_instance_valid(t._empty), "다시 비면 보임")
	t.queue_free()


## (M7-B) 시험 실행(서버가 trial로 표시)은 묶음 끝의 "시험 실행 N개" 한 줄로 접히고, 누르면 그 아래에 펼쳐지며 다시 누르면 접힌다.
## 차례는 서버가 준 그대로(도는 것 먼저).
func test_trial_runs_fold_and_expand() -> void:
	var t := _mount()
	t.visible = true
	t._show("list")
	var msg := _list_msg()
	var ace: Array = msg.sources[1].runs
	ace.append({"name": "t7_next_full", "status": "running", "update": 235, "updates": 260, "trial": true})
	ace.append({"name": "p1a3_keep", "status": "stopped", "update": 160, "updates": 400, "trial": true})
	ace.append({"name": "bis4_curr_safe", "status": "stopped", "update": 33, "updates": 40, "trial": true})
	ace.append({"name": "p1a4", "status": "stopped", "update": 190, "updates": 1000})
	t._on_data("train_list", msg)
	var names: Array = t._btns.map(func(b): return String(b.text))
	eq(names, ["p1a3cr", "p1old", "p1a3", "p1a4", "시험 실행 3개"], "시험 실행은 묶음 끝 한 줄(서버 차례 그대로)")
	var fold: Button = t._list.get_node("Fold_ACE")
	eq(String((fold.get_node("Upd") as Label).text), "도는 중 1", "접은 줄의 값 = 그 가운데 도는 실행 수")
	t.toggle_fold("ACE")
	names = t._btns.map(func(b): return String(b.text))
	eq(names, ["p1a3cr", "p1old", "p1a3", "p1a4", "시험 실행 3개", "t7_next_full", "p1a3_keep", "bis4_curr_safe"], "누르면 그 아래에 펼침")
	eq(t.focused, {"source": "ACE", "name": "", "fold": true}, "펼친 뒤에도 접은 줄에 머묾")
	eq(t._vals.course.text, "—", "접은 줄은 실행 값 없음")
	t._on_data("train_list", msg)
	eq(t._btns.size(), 8, "새 목록이 와도 펼친 채")
	t._on_focus("ACE", "t7_next_full")
	eq(t._vals.status.text, "도는 중", "펼친 시험 실행도 고를 수 있음")
	t.toggle_fold("ACE")
	eq(t._btns.size(), 5, "다시 누르면 접힘")
	t.queue_free()


## n에서 top까지 모든 조상의 visible(헤드리스 시험은 프레임을 돌리지 않아 is_visible_in_tree가 늘 거짓)
func _shown(n: Node, top: Node) -> bool:
	while n != null:
		if n is CanvasItem and not (n as CanvasItem).visible:
			return false
		if n == top:
			return true
		n = n.get_parent()
	return false


func test_run_page_checkpoint_scores_and_register() -> void:
	var t := _mount()
	t.visible = true
	t._on_data("train_list", _list_msg())
	t._open_run("local", "p1a3cr")
	eq(t.page, "run", "실행 하나")
	var ser := {"update": [], "speed": [], "laps_per_min": [], "contacts_wall_per_min": [], "contacts_prop_per_min": [],
		"contacts_car_per_min": [], "stopped": []}
	for u in range(1, 121):
		ser.update.append(u); ser.speed.append(0.5 + u * 0.01); ser.laps_per_min.append(u * 0.02)
		ser.contacts_wall_per_min.append(3.0); ser.contacts_prop_per_min.append(0.5); ser.contacts_car_per_min.append(0.0)
		ser.stopped.append(0.3)
	t._on_data("train_run", {"source": "local", "run": {"name": "p1a3cr", "question": "질문: 덜 박는가", "update": 120,
		"updates": 1000, "series": ser, "checkpoint_files": [{"update": 50}, {"update": 100}],
		"scores": {"columns": ["update", "condition", "clean_streak_laps"], "rows": [
			{"update": 100.0, "condition": "real", "clean_streak_laps": 4.25, "no_hard_session_share": 0.3, "rehit_ratio": 9.0,
			 "best_lap_s": 7.91}]}}, "baselines": [{"name": "scan31b u475", "condition": "real", "clean_streak_laps": 11.1}]})
	eq(t._q.text, "덜 박는가", "질문(로그 첫 줄)")
	eq(t._run_rows.ck.value_text(), "u100", "지점 = 가장 최근 체크포인트")
	eq(t._run_rows.streak.value_text(), "4.2바퀴", "그 지점의 채점")
	eq(t._run_rows.best.value_text(), "7.91 s", "최고 랩")
	t._step_ck(-1)
	eq(t._run_rows.ck.value_text(), "u50", "지점 옮기기")
	eq(t._run_rows.streak.value_text(), "—", "채점 없는 지점")
	check(not t._go.disabled, "달려 보기 켜짐")
	t._show("scores")
	check(t._table.get_child_count() >= 9 * 3, "채점 표: 머리 + 기준선 + 실행 줄")
	var cells: Array = t._table.get_children().map(func(c): return (c as Label).text)
	check("scan31b u475" in cells, "기준선 줄")
	t.queue_free()


func test_new_run_launch_disabled() -> void:
	var t := _mount()
	t.visible = true
	t._open_new()
	t._on_data("train_new", {"courses": [{"id": "kr26-hall", "name": "IFAC 2026"}, {"id": "iv2024", "name": "IV 2024"}],
		"recipes": [{"id": "p1_base"}, {"id": "p1_a3"}], "inits": [{"id": "", "name": "없음"}, {"id": "local:p1a3cr:50", "name": "p1a3cr u50"}],
		"wheres": [{"id": "local:0", "name": "이 PC GPU 0", "kind": "local", "source": "local", "gpu": 0}]})
	check(t._launch.disabled, "띄우기는 꺼져 있음(명령만)")
	eq(t._new_rows.recipe.value_text(), "p1_a3", "구성 기본")
	t._new_step("init", 1)
	eq(t._new_rows.init.value_text(), "p1a3cr u50", "이어 받을 체크포인트")
	t._open_courses()
	eq(t.page, "new_courses", "코스 고르기")
	t._toggle_course("kr26-hall", t._course_rows.get_child(0))
	t._toggle_course("iv2024", t._course_rows.get_child(1))
	t._back()
	eq(t._new_rows.courses.value_text(), "2개", "여러 코스 = 기반")
	t._on_data("train_command", {"command": "echo x", "display": "echo x", "mode": "기반", "world": "새로 만듦"})
	eq(t._new_vals.mode.text, "기반", "방식")
	eq(t._cmd_label.text, "echo x", "명령을 보여 줌")
	t.queue_free()


func test_menu_training_enabled() -> void:
	var m: Control = load("res://scenes/screens/main_menu.tscn").instantiate()
	(Engine.get_main_loop() as SceneTree).root.add_child(m)
	check(not (m.get_node("Menu/Training") as Button).disabled, "메인 메뉴의 훈련이 켜짐")
	m.queue_free()


func test_fleet_view_instances_and_styles() -> void:
	var f := FleetView.new()
	(Engine.get_main_loop() as SceneTree).root.add_child(f)
	var x := PackedFloat32Array([0.0, 1.0, 2.0])
	var y := PackedFloat32Array([0.0, 0.0, 0.0])
	var yaw := PackedFloat32Array([0.0, 0.5, 1.0])
	var ids := PackedInt32Array([0, 1, 2])
	f.push(x, y, yaw, ids, 0.1)
	eq(f.count, 3, "차 셋")
	eq(f._mmi.multimesh.instance_count, 3, "인스턴스 셋(한 번에 그림)")
	eq(f._mmi.multimesh.buffer.size(), 3 * 16, "변환 12 + 값 4")
	eq(f._trail.multimesh.instance_count, 3 * FleetView.SEGS, "꼬리 토막: 차마다 SEGS개")
	f._t_cur -= 10.0                      # 묶음 사이 시간이 다 지난 것으로(이어 그리기 끝 = 다음 묶음의 출발)
	f.push(PackedFloat32Array([0.1, 1.1, 2.1]), y, yaw, ids, 0.1, 1)
	var b := f._mmi.multimesh.buffer
	check(absf(b[12] - 0.1) < 1e-5 and absf(b[13]) < 1e-5, "차 0: 다음 묶음까지 앞으로 0.1 m(차 틀)")
	eq(b[16 + 15], 0.0, "대표 차(1)는 실루엣을 그리지 않음(진짜 모형)")
	check(absf(b[15] - FleetView.ALPHA_CAR) < 1e-6, "다른 차는 아주 옅게")
	f._t_cur -= 10.0
	f.push(PackedFloat32Array([0.2, 1.2, 2.2]), y, yaw, ids, 0.1)
	var tb := f._trail.multimesh.buffer
	eq(tb[16 * 0 + 13], 1.0, "꼬리 0(이번 구간) 켬")
	eq(tb[16 * 1 + 13], 1.0, "꼬리 1(지난 구간) 켬")
	eq(tb[16 * 3 + 13], 0.0, "아직 없는 구간은 끔")
	# 판이 새로 시작해 크게 뛴 차는 이어 그리지 않고 바로 옮기고 꼬리를 지움
	f._t_cur -= 10.0
	f.push(PackedFloat32Array([0.3, 9.0, 2.3]), y, yaw, ids, 0.1)
	eq((f._sx[0] as PackedFloat32Array)[1], 9.0, "1.5 m 넘게 뛴 차는 바로 그 자리")
	tb = f._trail.multimesh.buffer
	var off := 0
	for k in FleetView.SEGS:
		off += int(tb[16 * (FleetView.SEGS + k) + 13])
	eq(off, 0, "뛴 차의 꼬리는 모두 끔")
	f.set_style("cars")
	check(not f._trail.visible, "실루엣만")
	f.queue_free()


## (M6-S) 실루엣 = 대표 차 3D 모형의 바닥 외곽: 모형 메시를 직접 재서 맞추고, 셰이더의 크기·가운데가 그 값
func test_fleet_silhouette_matches_model() -> void:
	var cv: Node3D = load("res://scripts/race/car_view.gd").new()
	cv._ready()                               # 대표 차를 그리는 그 노드(모형 + 바퀴 + 차체 나눔)를 만든다
	cv.set_state({"x": 0.0, "y": 0.0, "yaw": 0.0, "steer": 0.0})
	# 차(CarView 원점 = 무게중심) 아래 보이는 메시 전부의 외곽: 부모에서 내려오며 변환을 곱함(트리 밖이라 global 없이)
	var lo := Vector2(INF, INF)
	var hi := Vector2(-INF, -INF)
	var stack: Array = [[cv, Transform3D()]]
	var meshes := 0
	while not stack.is_empty():
		var it: Array = stack.pop_back()
		var n: Node = it[0]
		var tf: Transform3D = it[1]
		if n is Node3D and not (n as Node3D).visible:
			continue                            # 숨은 바퀴 흐림 사본
		if n is MeshInstance3D:
			meshes += 1
			var a := (n as MeshInstance3D).mesh.get_aabb()
			for i in 8:
				var p := tf * a.get_endpoint(i)
				lo = lo.min(Vector2(p.x, -p.z))
				hi = hi.max(Vector2(p.x, -p.z))
		for c in n.get_children():
			stack.append([c, tf * (c as Node3D).transform if c is Node3D else tf])
	check(meshes > 10, "모형 메시를 읽음 (%d개)" % meshes)
	var f := FleetView.new()
	f._ensure()
	var ft: Rect2 = f.foot
	check(ft.position.distance_to(lo) < 0.002 and ft.end.distance_to(hi) < 0.002,
		"실루엣 외곽 = 모형 외곽 (%s vs %s ~ %s)" % [ft, lo, hi])
	check(absf(ft.size.x - 0.556) < 0.01 and absf(ft.size.y - 0.341) < 0.01, "길이 0.556 · 폭 0.341 m (%s)" % ft.size)
	check(absf(ft.size.x - 0.58) > 0.02, "묶음 머리의 0.58 × 0.31(충돌 상자)이 아님")
	var hc: Vector2 = f._mat.get_shader_parameter("half_car")
	var cc: Vector2 = f._mat.get_shader_parameter("center")
	check(hc.distance_to(ft.size * 0.5) < 1e-5, "셰이더 반 크기 = 외곽 절반")
	check(absf(cc.x - ft.get_center().x) < 1e-5 and cc.x > 0.02, "외곽 가운데는 무게중심보다 앞(%.3f m)" % cc.x)
	var q: Vector2 = f._mat.get_shader_parameter("quad")
	check(q.x > ft.size.x and q.y > ft.size.y, "그리는 사각형은 외곽 + 여백(안티에일리어싱 자리)")
	check(float(f._mat.get_shader_parameter("radius")) > 0.0, "모서리 둥긂 유지")
	f.free()
	cv.free()
