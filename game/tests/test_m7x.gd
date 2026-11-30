extends TestCase
## M7-X 본선 화면 시험(서버 없이): 준비 화면이 서로 다른 학습된 드라이버를 상대로 고르고, 서버 검사(race_check)의 "못 달림"
## 답이면 그 줄 값 뒤 "함께 못 달림" + 알림 줄에 이유 + 출발 막힘(옛 답은 버림), 본선 미리 보기 요청에 규칙, 장면에 상대
## 출발선과 상대 차(서버 start_b).

const CATALOG := "res://tests/fixtures/catalog.json"


func _json(p: String) -> Dictionary:
	var d = JSON.parse_string(FileAccess.get_file_as_string(p))
	return d if typeof(d) == TYPE_DICTIONARY else {}


func _catalog() -> Dictionary:
	var cat := _json(CATALOG)
	for r in cat.get("rules", []):
		if String(r.get("format", "")) == "head_to_head":
			r["available"] = true
	# 두 번째 차(차고에서 만든 차): 상대 차 줄이 바뀔 수 있게
	var cars: Array = cat.get("cars", [])
	if cars.size() == 1:
		var c2: Dictionary = (cars[0] as Dictionary).duplicate(true)
		c2["id"] = "s2-car"
		c2["name"] = "S2 차"
		c2["builtin"] = false
		cars.append(c2)
	return cat


func _mount(path: String) -> Control:
	var inst: Control = (load(path) as PackedScene).instantiate()
	(Engine.get_main_loop() as SceneTree).root.add_child(inst)
	return inst


func test_setup_two_learned_drivers_and_race_check() -> void:
	var s := _mount("res://scenes/screens/setup.tscn")
	s.bind_catalog(_catalog())
	s.set_connected(true)
	s.apply_spec({"rules": "kr-event-h2h", "driver": "scan31b-u475", "driver_b": "hs43b-u900"})
	eq(String(s.spec().driver_b), "hs43b-u900", "상대 = 다른 학습된 드라이버(행마다 자기 실행기)")
	eq(String(s.rows.driver_b.value_text()), "hs43b u900", "상대 줄 값 그대로(답 전)")
	check(not s.race_blocked(), "검사 답이 오기 전에는 막지 않음")
	check(not (s.get_node("%Go") as Button).disabled, "출발 가능(답 전)")
	var key: String = s._race_key
	check(key != "" and key.contains("hs43b-u900"), "고른 값으로 서버에 물음(열쇠)")
	# 옛 답(다른 열쇠)은 버림
	s.set_race_check({"key": "옛 열쇠", "ok": false, "reasons": [{"row": "car_b", "text": "옛 이유"}]})
	check(not s.race_blocked(), "옛 답은 버림")
	# 상대 차를 바꾸면 다시 묻고, 못 달림 답이면 줄 값 뒤 표시 + 알림 줄에 이유 + 출발 막힘
	s.apply_spec({"car_b": "s2-car"})
	check(String(s._race_key) != key, "상대 차가 바뀌면 다시 물음")
	var why := "LiDAR 기종이 다릅니다(빔 1081 / 3200, 시야 270° / 360°): 한 시뮬에 LiDAR 한 종류"
	s.set_race_check({"key": s._race_key, "ok": false, "reasons": [{"row": "car_b", "text": why}]})
	check(s.race_blocked(), "못 달림 답")
	eq(String(s.rows.car_b.value_text()), "S2 차" + Copy.SETUP_PAIR_NO, "상대 차 줄 값 뒤 표시")
	eq(String(s.rows.driver_b.value_text()), "hs43b u900", "이유가 걸리지 않은 줄은 그대로")
	eq(String((s.get_node("%Message") as Label).text), why, "알림 줄 = 이유 문장")
	check((s.get_node("%Go") as Button).disabled, "출발 막힘")
	# 드라이버 짝 이유는 상대 드라이버 줄에
	s.apply_spec({"car_b": "traxxas-slash-4x4"})
	s.set_race_check({"key": s._race_key, "ok": false,
		"reasons": [{"row": "driver_b", "text": "hs43b u900와 scan31b u475의 계획 추종 설정이 다릅니다(decision_every)"}]})
	eq(String(s.rows.driver_b.value_text()), "hs43b u900" + Copy.SETUP_PAIR_NO, "상대 드라이버 줄 값 뒤 표시")
	eq(String(s.rows.car_b.value_text()), "Traxxas Slash 4x4", "상대 차 줄은 그대로")
	# 됨 답이면 표시·알림을 지우고 출발
	s.set_race_check({"key": s._race_key, "ok": true, "reasons": []})
	check(not s.race_blocked(), "됨 답")
	eq(String((s.get_node("%Message") as Label).text), "", "이 검사가 쓴 알림은 지움")
	check(not (s.get_node("%Go") as Button).disabled, "출발 가능")
	# 다른 알림(연결 끊김 같은)은 검사가 지우지 않음
	s.set_message("서버와 연결이 끊겼습니다")
	s._refresh()
	eq(String((s.get_node("%Message") as Label).text), "서버와 연결이 끊겼습니다", "다른 알림은 그대로")
	# 예선이면 검사 답과 상관없이 막지 않음
	s.set_race_check({"key": s._race_key, "ok": false, "reasons": [{"row": "car_b", "text": why}]})
	s.apply_spec({"rules": "kr-event-quali"})
	check(not s.race_blocked(), "예선은 본선 검사로 막지 않음")
	s.queue_free()


func test_simlink_forwards_race_check() -> void:
	# 흐름에서 잡은 고장(11-30): SimLink가 모르는 자료 종류를 버려 준비 화면이 서버 검사 답을 받지 못했다
	var got := []
	var cb := func(kind: String, m: Dictionary): got.append([kind, m])
	SimLink.data_received.connect(cb)
	SimLink._on_payload(MsgPack.encode({"k": "race_check", "v": SimLink.SCHEMA_VERSION, "key": "k1", "ok": false,
		"reasons": [{"row": "car_b", "text": "x"}]}))
	SimLink.data_received.disconnect(cb)
	eq(got.size(), 1, "race_check 자료를 화면에 넘김")
	if got.size() == 1:
		eq(String(got[0][0]), "race_check", "종류")
		eq(String(got[0][1].key), "k1", "열쇠 그대로")


func test_setup_preview_request_carries_rules_for_race() -> void:
	var s := _mount("res://scenes/screens/setup.tscn")
	s.bind_catalog(_catalog())
	s.set_connected(true)
	var k_quali: String = s._last_preview_key
	s.apply_spec({"rules": "kr-event-h2h"})
	check(String(s._last_preview_key) != k_quali, "본선으로 바꾸면 미리 보기를 다시 물음(상대 출발선)")
	check(String(s._last_preview_key).contains("true"), "미리 보기 열쇠에 본선 여부")
	s.queue_free()


func test_result_shows_opponent_car_only_when_different() -> void:
	var r := _mount("res://scenes/screens/result.tscn")
	var res := {"format": "head_to_head", "winner": 1, "laps_target": 3, "margin_text": "1.2 초",
		"labels": {"course": "IFAC 2026", "driver": "scan31b u475", "driver_b": "hs43b u900", "car": "Traxxas Slash 4x4",
			"car_id": "traxxas-slash-4x4", "car_b": "무거운 차", "car_b_id": "무거운-차", "exec_label": "실차 방식"},
		"score": {}, "files": {}, "track_xy": {}, "cars": [
			{"name": "내 차", "driver": "scan31b u475", "laps": [], "laps_done": 2, "score": {}, "score_hard_only": {},
				"contacts": [], "at_fault": 0, "spins": 0, "spin_list": []},
			{"name": "상대", "driver": "hs43b u900", "laps": [], "laps_done": 3, "score": {}, "score_hard_only": {},
				"contacts": [], "at_fault": 0, "spins": 0, "spin_list": []}]}
	r.bind(res)
	eq(r._course_l.driver_b.text, "hs43b u900", "상대 = 다른 학습된 드라이버")
	eq(r._course_l.car_b.text, "무거운 차", "상대 차")
	check((r._course_l.car_b.get_meta("box") as Control).visible, "상대 차가 다르면 보임")
	res.labels.car_b = "Traxxas Slash 4x4"
	res.labels.car_b_id = "traxxas-slash-4x4"
	r.bind(res)
	check(not (r._course_l.car_b.get_meta("box") as Control).visible, "같은 차면 숨김")
	r.queue_free()


func test_track_view_second_start_line() -> void:
	var tv := Node3D.new()
	tv.set_script(load("res://scripts/race/track_view.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(tv)
	tv.build({"hoses": [], "walls_poly": [], "lane": {}, "bounds": [0, 0, 20, 10], "sectors": []})
	tv.set_start_line({"x": 1.0, "y": 2.0, "yaw": 0.0, "wl": 1.0, "wr": 1.0})
	var keep: Transform3D = tv.start_xform
	tv.set_start_line_b({"x": 15.0, "y": 8.0, "yaw": PI, "wl": 0.8, "wr": 1.1})
	check(tv.get_node_or_null("start_line_b") != null, "상대 출발선 그림")
	check(tv.get_node_or_null("start_line") != null, "내 출발선은 그대로")
	check(tv.start_xform.origin.is_equal_approx(keep.origin), "카메라가 읽는 내 출발선 자리는 그대로")
	var pos: Vector3 = (tv.get_node("start_line_b") as Node3D).position
	check(absf(pos.x - 15.0) < 0.5, "상대 출발선 자리(x)")
	tv.set_start_line_b({})
	check(tv.get_node_or_null("start_line_b") == null, "본선이 아니면 지움")
	tv.queue_free()


func test_world_preview_shows_opponent_start() -> void:
	# 시험 실행기(_initialize)에서는 장면이 트리 밖이라 @onready·_ready가 돌지 않는다: 손으로 잇고 _ready를 부른다
	var w: Node3D = (load("res://scenes/race_world.tscn") as PackedScene).instantiate()
	w.track_view = w.get_node("Track")
	w.boxes_view = w.get_node("Boxes")
	w.plan_view = w.get_node("Plan")
	w.car_view = w.get_node("Car")
	w.lidar_view = w.get_node("Lidar")
	w.cam = w.get_node("Camera")
	w._ready()
	check(w.opp_view != null and not w.opp_view.visible, "처음엔 상대 차 숨김")
	var sb := {"x": 15.0, "y": 8.0, "yaw": PI, "wl": 1.0, "wr": 1.0, "spawn_x": 16.0, "spawn_y": 8.0, "spawn_yaw": PI}
	w.show_opp_start(sb)
	check(w.opp_view.visible, "본선 미리 보기: 상대 차 보임")
	check(w.track_view.get_node_or_null("start_line_b") != null, "상대 출발선 보임")
	near(w.opp_view.transform.origin.x, 16.0, 1e-4, "상대 차 = 출발 자리(선 1 m 뒤)")
	check(not w.cam.rival_ok, "미리 보기는 카메라 순환에 상대 따라가기를 넣지 않음")
	w.show_opp_start({})
	check(not w.opp_view.visible, "예선 미리 보기: 상대 차 숨김")
	check(w.track_view.get_node_or_null("start_line_b") == null, "상대 출발선 지움")
	w.free()


## 새로 받은 저장소: 저장 파일이 없는 학습된 드라이버는 값 뒤 "체크포인트 없음"(흐림) + 출발 막힘. 긴 값은 글을 줄여 줄 안에
## 맞추고(줄이 넓어져 이름표가 밀리지 않게), 막힌 출발 대신 그 드라이버 줄에 초점(초점 띠가 막힌 단추를 빈 흰 단추로 덮었다).
## 저장된 배치 은행이 없는 코스는 (Copy.SETUP_RANDOM % 1) + Copy.SETUP_NO_BANK.
func test_setup_fresh_clone_missing_files() -> void:
	var cat := _catalog()
	for d in cat.get("drivers", []):
		if String(d.get("id", "")) == "scan31b-u475":
			d["available"] = false
			d["why_not"] = "체크포인트 없음"
	for c in cat.get("courses", []):
		if String(c.get("id", "")) == "kr26-hall":
			c["saved_layouts"] = 0
			c["saved_missing"] = true
	var root := (Engine.get_main_loop() as SceneTree).root
	var keep_theme := root.theme
	root.theme = Look.theme()                  # 앱처럼(main.gd) 뿌리에 테마: 글 크기가 있어야 줄 너비 맞춤을 잰다
	var s := _mount("res://scenes/screens/setup.tscn")
	s.bind_catalog(cat)
	s.set_connected(true)
	s.layouts["kr26-hall"] = {"course": "kr26-hall", "items": [], "random": true, "random_n": 999}
	s.apply_spec({"rules": "kr-event-quali", "course": "kr26-hall", "driver": "scan31b-u475",
		"boxes": {"source": "random", "seed": 1, "count": 3}})
	eq(String(s.rows.driver.value_text()), "scan31b u475" + Copy.SETUP_NO_CKPT, "학습된 드라이버: 체크포인트 없음")
	check((s.get_node("%Go") as Button).disabled, "출발 막힘")
	var val := s.rows.driver.get_node("H/Value") as Label
	var fs := val.get_theme_font_size("font_size")
	check(fs < 34 and fs >= 22, "긴 값은 글을 줄임(%d)" % fs)
	var nm := s.rows.driver.get_node("H/Name") as Label
	var name_w := nm.get_theme_font("font", &"RowName").get_string_size(nm.text, HORIZONTAL_ALIGNMENT_LEFT, -1, 28).x
	var room: float = 636.0 - 36.0 - 22.0 - 112.0 - 36.0 - 28.0 - name_w
	check(val.get_theme_font("font", &"RowValue").get_string_size(val.text, HORIZONTAL_ALIGNMENT_LEFT, -1, fs).x <= room + 0.5,
		"줄인 글이 줄 안에 들어감")
	eq(s._blocking_row(), s.rows.driver, "막힌 출발 대신 초점을 둘 줄 = 드라이버 줄")
	s.focus_default()
	check(not (s.get_node("%Go") as Button).has_focus(), "막힌 출발에는 초점을 두지 않음")
	eq(String(s.rows.layout.value_text()), (Copy.SETUP_RANDOM % 1) + Copy.SETUP_NO_BANK, "은행 없는 코스: 무작위 + 알림")
	s.apply_spec({"driver": "ftg"})
	check(not (s.get_node("%Go") as Button).disabled, "기준선은 출발 가능")
	check(not val.has_theme_font_size_override("font_size"), "짧은 값은 원래 크기(맞춤 크기를 거둠)")
	s.queue_free()
	root.theme = keep_theme
