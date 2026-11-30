extends TestCase
## 주행 준비의 장애물 놓기(12-01): 공용 계산(BoxPlace), 배치 상태 들어가기·놓기·옮기기·돌리기·지우기·크기, 서버 검사의
## 막힌 장애물 표시, 저장 안 하고 출발(boxes {source: list}), 새 배치로 저장·덮어쓰기.

const PRESETS := [{"w": 0.29, "d": 0.23, "h": 0.30}, {"w": 0.40, "d": 0.30, "h": 0.30}, {"w": 0.20, "d": 0.20, "h": 0.20}]
var _sent: Array = []


func _mount_setup() -> Control:
	var cat := JSON.parse_string(FileAccess.get_file_as_string("res://tests/fixtures/catalog.json")) as Dictionary
	var s: Control = (load("res://scenes/screens/setup.tscn") as PackedScene).instantiate()
	(Engine.get_main_loop() as SceneTree).root.add_child(s)
	s.connected = true
	s.bind_catalog(cat)
	s._on_data("layouts", {"course": "kr26-hall", "items": [{"id": "a", "name": "시험 배치", "n": 1, "status": "ok"}],
		"random": true, "random_n": 64, "presets": PRESETS, "max_boxes": 18})
	return s


func _on_req(op: String, fields: Dictionary) -> void:
	_sent.append([op, fields.duplicate(true)])


func _last(op: String) -> Dictionary:
	for i in range(_sent.size() - 1, -1, -1):
		if String(_sent[i][0]) == op:
			return _sent[i][1]
	return {}


func test_box_place_math() -> void:
	var boxes := [{"x": 1.0, "y": 0.0, "yaw": 0.0, "w": 0.4, "d": 0.2}, {"x": 3.0, "y": 0.0, "yaw": PI / 2, "w": 0.4, "d": 0.2}]
	eq(BoxPlace.box_at(boxes, Vector2(1.15, 0.05)), 0, "상자 안의 점")
	eq(BoxPlace.box_at(boxes, Vector2(3.05, 0.18)), 1, "돌린 상자: 긴 쪽이 y")
	eq(BoxPlace.box_at(boxes, Vector2(2.0, 0.0)), -1, "빈 곳")
	var cl := PackedFloat32Array([0, 0, 10, 0, 10, 10, 0, 10])
	near(float(BoxPlace.new_box(Vector2(5, 0.2), cl, PRESETS[0]).yaw), 0.0, 1e-6, "새 상자는 차로 방향(아래 변 = +x)")
	near(float(BoxPlace.new_box(Vector2(9.8, 5), cl, PRESETS[0]).yaw), PI / 2, 1e-6, "오른쪽 변 = +y")
	var b := {"w": 0.29, "d": 0.23, "h": 0.30}
	BoxPlace.step_size(b, PRESETS, 1)
	eq([b.w, b.d], [0.40, 0.30], "크기 한 단계 위")
	BoxPlace.step_size(b, PRESETS, -2)
	eq([b.w, b.d], [0.20, 0.20], "두 단계 아래(돌아감)")
	eq(BoxPlace.why(["gap", "wall"]), "%s · %s" % [Copy.BOX_WHY.gap, Copy.BOX_WHY.wall], "까닭 낱말")
	eq(BoxPlace.problems({"problems": [{"i": 2, "kinds": ["start"]}]}), {2: ["start"]}, "검사 -> 상자별 문제")


func test_placing_edit_check_and_go_without_saving() -> void:
	_sent.clear()
	SimLink.requested.connect(_on_req)
	var s := _mount_setup()
	var modes: Array = []
	s.placing_changed.connect(func(on): modes.append(on))
	s.bind_preview({"course": "kr26-hall", "boxes": [{"x": 1.0, "y": 0.0, "yaw": 0.0, "w": 0.29, "d": 0.23, "h": 0.3, "i": 0}],
		"check": {"status": "ok", "problems": []}, "layout": "무작위 #1"})
	# 배치 상태 밖에서 미리 보기를 누르면 배치 상태로(올리기만으로는 아무 일 없음)
	var mv := InputEventMouseMotion.new()
	mv.position = Vector2(400, 300)
	s.placer._map_input(mv)
	check(not s.placing(), "마우스를 올리기만 하면 그대로")
	var mb := InputEventMouseButton.new()
	mb.button_index = MOUSE_BUTTON_LEFT
	mb.pressed = true
	mb.position = Vector2(400, 300)
	s.placer._map_input(mb)
	check(s.placing(), "미리 보기 누름 = 배치 상태")
	eq(modes, [true], "시점을 바꾸라는 신호(위에서 보기)")
	eq(s.placer.boxes.size(), 1, "미리 보기의 장애물을 받음")
	# 놓기·옮기기·돌리기·크기
	var i: int = s.placer.add_at(Vector2(4.0, 0.5))
	eq(i, 1, "빈 곳 = 장애물 추가(고름)")
	eq(String(s.pick.boxes.source), "list", "고친 배치(저장 전)")
	check(String(s.rows.layout.value_text()) == "무작위 #1" + Copy.SETUP_EDITED, "줄 값: %s" % s.rows.layout.value_text())
	check(s.rows.box_size.visible, "고른 장애물의 크기 줄")
	s.placer.move_selected(Vector2(4.5, 0.4))
	s.placer.rotate_selected(BoxPlace.STEP_ROT)
	s._on_step("box_size", 1)
	var b: Dictionary = s.pick.boxes.list[1]
	check(Vector2(float(b.x), float(b.y)).distance_to(Vector2(4.5, 0.4)) < 1e-5, "옮김: %s, %s" % [b.x, b.y])
	near(float(b.yaw), float(BoxPlace.new_box(Vector2(4.0, 0.5), null, PRESETS[0]).yaw) + BoxPlace.STEP_ROT, 1e-6, "돌림")
	eq([b.w, b.d], [0.40, 0.30], "크기 줄 = 크기 단계")
	# 0.25 s 뒤 서버 검사(1대1이 아니면 rules 없음)
	s._check_due = 0.0001
	s._process(0.0)
	var req := _last("layout_check")
	eq((req.get("boxes", []) as Array).size(), 2, "검사에 고친 상자 둘")
	check(not req.has("rules"), "예선: 상대 출발 자리 없음")
	s._on_data("check", {"seq": s._check_seq, "check": {"status": "blocked", "problems": [{"i": 1, "kinds": ["gap"]}]}})
	check(String(s.rows.layout.value_text()).ends_with(Copy.SETUP_BLOCKED), "막힘 표기")
	eq(BoxPlace.problems(s.placer.check), {1: ["gap"]}, "막힌 장애물 = 미리 보기에서 붉은 테 + '%s'" % Copy.BOX_WHY.gap)
	# 지우기(오른쪽 누름과 같은 일)
	s.placer.delete_at(0)
	eq((s.pick.boxes.list as Array).size(), 1, "지움")
	# 출발: 배치 상태도 끝, 막혔으면 한 번 확인
	s._on_data("check", {"seq": s._check_seq, "check": {"status": "blocked", "problems": [{"i": 0, "kinds": ["gap"]}]}})
	var got: Array = []
	s.go_pressed.connect(func(sp): got.append(sp))
	s._on_go()
	check(not s.placing(), "출발 = 배치 상태 끝")
	eq(modes, [true, false], "원래 시점으로")
	eq(got.size(), 0, "막힌 배치: 첫 누름은 확인")
	s._on_go()
	eq(got.size(), 1, "저장 안 하고 출발")
	var bx: Dictionary = got[0].boxes
	eq([String(bx.source), (bx.list as Array).size(), String(bx.name)], ["list", 1, Copy.SETUP_EDITED_NAME % "무작위 #1"],
		"구성 = 고친 상자 + 기록에 남을 이름")
	SimLink.requested.disconnect(_on_req)
	s.queue_free()


func test_save_new_and_overwrite() -> void:
	_sent.clear()
	SimLink.requested.connect(_on_req)
	var s := _mount_setup()
	s._on_step("layout", -1)                                   # 무작위 #1 -> 저장된 배치 "시험 배치"
	eq(String(s.pick.boxes.source), "layout", "저장된 배치를 고름")
	s.bind_preview({"course": "kr26-hall", "boxes": [{"x": 1.0, "y": 0.0, "yaw": 0.0, "w": 0.29, "d": 0.23, "h": 0.3, "i": 0}],
		"check": {"status": "ok", "problems": []}})
	s.begin_placing()
	s.placer.add_at(Vector2(3.0, 0.0))
	check(s._save_words.visible and Kit.word_button(s._save_words, Copy.PLACE_OVERWRITE).visible, "저장된 배치를 고침: 새 배치로 저장 · 덮어쓰기")
	s.save_layout(true)
	var req := _last("layout_save")
	eq([String(req.layout.get("id", "")), String(req.layout.name), (req.layout.boxes as Array).size()], ["a", "시험 배치", 2], "덮어쓰기 = 그 배치 id·이름")
	s._on_data("layout", {"course": "kr26-hall", "saved": true, "layout": {"id": "a", "name": "시험 배치"}, "check": {"status": "ok"}})
	eq([String(s.pick.boxes.source), String(s.pick.boxes.id)], ["layout", "a"], "저장 뒤 = 그 배치")
	check(not s._save_words.visible, "저장했으면 저장 낱말 숨김")
	s.placer.add_at(Vector2(5.0, 0.0))
	s.save_layout(false)
	eq(String(_last("layout_save").layout.name), Copy.EDIT_LAYOUT_N % 1, "새 배치로 저장 = 비어 있는 '배치 n'")
	check(not _last("layout_save").layout.has("id"), "새 배치: id 없음")
	s.end_placing()
	SimLink.requested.disconnect(_on_req)
	s.queue_free()


func test_labels_group_same_reason_and_dodge_others() -> void:
	var c := Control.new()
	(Engine.get_main_loop() as SceneTree).root.add_child(c)
	# 카메라가 없으면 모든 점이 화면 (0, 0): 같은 까닭 셋 = 낱말 하나, 다른 까닭 = 겹치지 않게 비킴
	var boxes: Array = []
	for i in 4:
		boxes.append({"x": float(i) * 0.3, "y": 0.0, "yaw": 0.0, "w": 0.25, "d": 0.2})
	var bad := {0: ["box"], 1: ["box"], 2: ["box"], 3: ["wall"]}
	var ls: Array = BoxPlace.labels(c, boxes, bad)
	eq(ls.size(), 2, "같은 까닭 셋은 하나로: %s" % [ls.map(func(l): return l.txt)])
	eq(int(ls[0].n), 3, "묶인 장애물 수")
	check(not (ls[0].rect as Rect2).intersects(ls[1].rect), "다른 낱말끼리 겹치지 않음")
	c.queue_free()


func test_small_boxes_still_pickable() -> void:
	var boxes := [{"x": 0.0, "y": 0.0, "yaw": 0.0, "w": 0.2, "d": 0.2}]
	eq(BoxPlace.box_at(boxes, Vector2(0.25, 0.0)), -1, "기본 여유(6 cm) 밖")
	eq(BoxPlace.box_at(boxes, Vector2(0.25, 0.0), 0.2), 0, "화면에서 작으면 여유를 넓힘(24 px 이상)")


func test_plan_camera_zoom_and_pan() -> void:
	var cam := Camera3D.new()
	cam.set_script(load("res://scripts/race/race_camera.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(cam)
	cam.set_track_rect(Rect2(0, 0, 30, 12))
	cam.set_mode("plan", true)
	var s0: float = cam.size
	var p0: Vector3 = cam.transform.origin
	cam.set_plan_view(0.5, Vector2(2.0, -1.0))
	near(cam.size, s0 * 0.5, 1e-4, "확대 = 보이는 범위 반")
	# 눈 = 코스 가운데 + 이동 - 오른쪽 * (왼쪽 기둥 몫 340 px × 1 px의 m): 배율이 반이면 그 몫도 반
	var shift0 := 340.0 * s0 / 1200.0
	near(cam.transform.origin.x - p0.x, 2.0 + shift0 * 0.5, 1e-3, "이동: 시뮬 x +2 m")
	near(cam.transform.origin.z - p0.z, 1.0, 1e-3, "이동: 시뮬 y -1 m(고도 좌표 z = -y)")
	cam.set_plan_view(0.0001, Vector2.ZERO)
	near(float(cam.plan_zoom), cam.PLAN_ZOOM_MIN, 1e-9, "확대 한계")
	cam.set_mode("plan", true)
	eq([cam.plan_zoom, cam.plan_pan], [1.0, Vector2.ZERO], "위에서 보기로 다시 들어가면 처음 보기")
	cam.queue_free()
