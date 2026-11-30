extends TestCase
## M7-A 본선(1대1) 화면 시험(서버 없이): 준비 화면의 방식 예선/본선과 본선 줄(상대 드라이버·상대 차·목표 바퀴), 주행 HUD의
## 두 차 표와 간격, 결과의 승자·바퀴·차이와 두 차 바퀴 표, 다시 보기의 둘째 차, 카메라의 상대 따라가기, 미니맵의 상대 점.

const CATALOG := "res://tests/fixtures/catalog.json"


func _json(p: String) -> Dictionary:
	var d = JSON.parse_string(FileAccess.get_file_as_string(p))
	return d if typeof(d) == TYPE_DICTIONARY else {}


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


## 고정 목록에서 본선 규칙을 달릴 수 있게(서버 목록과 같게: M7-A부터 available)
func _catalog() -> Dictionary:
	var cat := _json(CATALOG)
	for r in cat.get("rules", []):
		if String(r.get("format", "")) == "head_to_head":
			r["available"] = true
	return cat


func test_setup_race_rows_and_spec() -> void:
	var s := _mount("res://scenes/screens/setup.tscn")
	s.bind_catalog(_catalog())
	check(not s.is_race(), "기본 방식 = 예선")
	for k in ["driver_b", "car_b", "laps"]:
		check(not (s.rows[k] as Control).visible, "예선에는 본선 줄 없음: " + k)
	check(not s.spec().has("driver_b"), "예선 구성에는 상대 없음")
	s.apply_spec({"rules": "kr-event-h2h"})
	check(s.is_race(), "방식 = 본선")
	eq(String(s.rows.rules.value_text()), Copy.SETUP_H2H, "모드 줄의 값 = 1대1")
	for k in ["driver_b", "car_b", "laps"]:
		check((s.rows[k] as Control).visible, "본선 줄 보임: " + k)
	var sp: Dictionary = s.spec()
	eq(String(sp.driver_b), "scan31b-u475", "상대 기본 = 내 드라이버(같은 드라이버끼리는 늘 됨)")
	eq(String(sp.car_b), "traxxas-slash-4x4", "상대 차 기본 = 내 차")
	eq(int(sp.laps), 10, "목표 바퀴 기본 = 규칙 파일 win.first_to_laps")
	eq(String(s.rows.laps.value_text()), Copy.SETUP_LAPS_N % 10, "랩 수 표기")
	# (M7-X) 서로 다른 학습된 드라이버도 상대로 고른다(행마다 자기 실행기; 못 들어가는 짝은 서버 검사가 알림 -> test_m7x)
	check(s.opp_runnable("hs43b-u900"), "다른 학습된 드라이버도 상대로 고름")
	check(s.opp_runnable("ftg"), "기준선은 상대로 고름")
	var seen := {}
	for i in 4:
		s._on_step("driver_b", 1)
		seen[String(s.pick.driver_b)] = true
	check(seen.has("hs43b-u900"), "상대 순환에 다른 학습 드라이버가 나옴")
	s.apply_spec({"driver_b": "ftg", "laps": 5})
	sp = s.spec()
	eq(String(sp.driver_b), "ftg", "상대 = Follow-the-Gap")
	eq(int(sp.laps), 5, "목표 5바퀴")
	s._on_step("laps", 1)
	eq(int(s.spec().laps), 10, "목표 바퀴 다음 값")
	eq(String(sp.exec), "real", "학습된 내 차의 실행 방식은 그대로")
	# 줄 11개가 출발·뒤로와 함께 한 화면(1200) 안에
	check(int((s.rows.course as Control).custom_minimum_size.y) <= 60, "본선은 줄 높이를 줄임")
	s.apply_spec({"rules": "kr-event-quali"})
	check(not s.is_race() and not (s.rows.driver_b as Control).visible, "예선으로 돌아가면 본선 줄 숨김")
	check(not s.spec().has("laps"), "예선 구성에는 목표 바퀴 없음")
	s.queue_free()


func _race_state() -> Dictionary:
	return {"status": "running", "t": 20.0, "t_left": 70.0, "duration_s": 90.0,
		"race": {"laps_target": 5, "gap_m": 12.44, "leader": 0, "laps": [2, 1], "d": [100.0, 87.6], "focus": 0},
		"cars": [
			{"x": 0, "y": 0, "yaw": 0, "v": 5.0, "vy": 0.0, "speed": 5.0, "lap": 2, "lap_t": 3.21, "last_lap": 7.584,
				"best_lap": 7.584, "steer": 0.0, "cmd_steer": 0.0, "ax": 0.0, "of": 5, "gap_m": 12.44},
			{"x": 5, "y": 1, "yaw": 1, "v": 3.0, "vy": 0.0, "speed": 3.0, "lap": 1, "lap_t": 8.0, "last_lap": 10.294,
				"best_lap": 10.294, "steer": 0.0, "cmd_steer": 0.0, "ax": 0.0, "of": 5, "gap_m": -12.44}]}


func test_hud_race_table_and_focus() -> void:
	var h := _mount_script("res://scripts/screens/live_hud.gd")
	h.bind_session({"duration_s": 90.0, "remove_ticks": [], "boxes": [], "format": "head_to_head", "laps_target": 5})
	check(h.race, "본선 세션")
	check(h._race_box.visible and not h._top_left.visible, "왼쪽 위 = 본선 덩어리(예선 덩어리 숨김)")
	h.on_state(_race_state())
	h._process(0.0)
	eq(h._race_gap.text, "+12.4 m", "간격(내 차 기준, + = 앞섬)")
	eq((h._race_cells[0][0] as Label).text, "2/5", "내 차 바퀴 / 목표")
	eq((h._race_cells[1][0] as Label).text, "1/5", "상대 바퀴 / 목표")
	eq((h._race_cells[0][1] as Label).text, "3.210", "내 차 이번 랩(1/1000 s)")
	eq((h._race_cells[1][2] as Label).text, "10.294", "상대 직전 랩")
	eq(h._speed.text, "5.0", "속도 = 내 차(따라가는 차)")
	h.focus = 1
	h._process(0.2)
	eq(h._speed.text, "3.0", "상대를 따라가면 속도 = 상대")
	check(h._minimap.has_car_b, "미니맵에 상대 점")
	h.on_event({"type": "lap", "car": 1, "lap": 1, "time": 10.294, "clean": true, "contacts": 0})
	h.on_event({"type": "lap", "car": 0, "lap": 2, "time": 7.584, "clean": false, "contacts": 1})
	var live_cells: Array = h._race_lap_rows.get_children().filter(func(c): return not c.is_queued_for_deletion())
	eq(live_cells.size(), 8, "바퀴 기록 층: 두 바퀴 x 네 칸")
	h.on_event({"type": "race_end", "winner": 0})
	check(h._notice.visible and h._notice.text.contains("내 차"), "경주 끝 알림 = 승자")
	h.on_event({"type": "contact", "kind": "car", "car": -1, "pair": true, "x": 1.0, "y": 2.0, "hard": true, "counted": true})
	eq(h._minimap.contacts.size(), 1, "차끼리 접촉 자리")
	# 예선 세션으로 돌아오면 예선 덩어리
	h.bind_session({"duration_s": 60.0, "remove_ticks": [], "boxes": []})
	check(not h.race and h._top_left.visible and not h._race_box.visible, "예선 = 예선 덩어리")
	h.queue_free()


func _race_result() -> Dictionary:
	var laps_a := []
	for i in 4:
		laps_a.append({"n": i + 1, "time": [7.685, 7.584, 8.863, 9.374][i], "contacts": [0, 0, 1, 2][i], "t_end": 8.0 * (i + 1)})
	var laps_b := [{"n": 1, "time": 10.294, "contacts": 0, "t_end": 11.0}, {"n": 2, "time": 9.322, "contacts": 0, "t_end": 20.0}]
	return {"format": "head_to_head", "winner": 0, "laps_target": 4, "margin_text": "22.0 m",
		"labels": {"course": "IFAC 2026", "driver": "scan31b u475", "driver_b": "HYU_WS 5398fba", "car": "Traxxas Slash 4x4",
			"exec_label": "실차"},
		"score": {"best_clean_streak": 2, "best_lap": 7.584}, "files": {"replay": "/x.tenthrec"},
		"track_xy": {"x": [0, 1, 2], "y": [0, 0, 0], "lap": [1, 1, 2], "x_b": [5, 6, 7], "y_b": [1, 1, 1], "lap_b": [1, 1, 1]},
		"cars": [
			{"name": "내 차", "driver": "scan31b u475", "laps": laps_a, "laps_done": 4, "score": {"best_lap": 7.584},
				"score_hard_only": {"best_clean_streak": 3}, "contacts": [{"lap": 3, "kind": "wall", "x": 0, "y": 0}],
				"at_fault": 1, "spins": 0, "spin_list": []},
			{"name": "상대", "driver": "HYU_WS 5398fba", "laps": laps_b, "laps_done": 2, "score": {"best_lap": 9.322},
				"score_hard_only": {"best_clean_streak": 2}, "contacts": [], "at_fault": 0, "spins": 1, "spin_list": []}]}


func test_result_race_winner_and_two_tables() -> void:
	var r := _mount("res://scenes/screens/result.tscn")
	r.bind(_race_result())
	check(r.race, "본선 결과")
	eq(r._streak.text, "내 차", "큰 값 = 승자")
	eq(r._best.text, "4 : 2", "바퀴 = 내 차 : 상대")
	eq((r._s3[1] as Label).text, "22.0 m", "차이")
	check((r._s3[0] as Control).visible, "차이 보임(본선)")
	eq(r._course_l.driver_b.text, "HYU_WS 5398fba", "오른쪽 위 상대 드라이버")
	eq(r._row_btns.size(), 6, "두 차의 바퀴 줄(4 + 2)")
	check(r._race_cols.visible and not r._rows.visible, "바퀴 기록 = 두 차 표")
	r.show_page("laps")
	eq(r._laps_vals.who.text, "내 차", "오른쪽 위 = 고른 차")
	eq(r._laps_vals.fault.text, "1", "책임(차끼리 접촉)")
	r._row_btns[4].focus_entered.emit()
	eq(r._sel_car, 1, "상대 줄을 고르면 상대 차")
	eq(r._laps_vals.who.text, "상대", "오른쪽 위 = 상대")
	eq(r._laps_vals.spins.text, "1", "상대 스핀")
	# 예선 결과를 다시 넣으면 예선 모양
	r.bind({"score": {"best_clean_streak": 2, "best_lap": 7.5}, "labels": {}, "laps": [], "contacts": []})
	check(not r.race and not (r._s3[0] as Control).visible, "예선 결과에는 차이 없음")
	eq((r._s1[2] as Label).text, Copy.RESULT_STREAK, "예선 이름표로 돌아옴")
	r.queue_free()


func test_replay_two_cars_state() -> void:
	var rb := _mount_script("res://scripts/screens/replay_bar.gd")
	var got := []
	rb.frame.connect(func(st): got.append(st))
	var f := {"t": PackedFloat32Array([0.0, 0.025, 0.05]), "x": PackedFloat32Array([0, 1, 2]), "y": PackedFloat32Array([0, 0, 0]),
		"yaw": PackedFloat32Array([0, 0, 0]), "lap": PackedFloat32Array([0, 0, 1]), "lap_t": PackedFloat32Array([NAN, NAN, 0.1]),
		"gap_m": PackedFloat32Array([0.5, 0.6, 0.7]), "last_lap": PackedFloat32Array([NAN, NAN, 7.5]),
		"x_b": PackedFloat32Array([10, 11, 12]), "y_b": PackedFloat32Array([1, 1, 1]), "yaw_b": PackedFloat32Array([3, 3, 3]),
		"lap_b": PackedFloat32Array([1, 1, 1]), "lap_t_b": PackedFloat32Array([2.0, 2.025, 2.05]),
		"last_lap_b": PackedFloat32Array([9.3, 9.3, 9.3])}
	rb.open({"frames": f, "cars": 2, "session": {"duration_s": 10.0, "laps_target": 3, "boxes": []}, "boxes_track": []})
	rb.seek(1.0)                                 # 끝(t1)으로 잘림 = 마지막 프레임
	var st: Dictionary = got[-1]
	eq((st.cars as Array).size(), 2, "다시 보기 상태 프레임 = 두 차")
	near(float(st.cars[1].x), 12.0, 1e-6, "상대 위치")
	eq(int(st.cars[1].lap), 1, "상대 바퀴")
	near(float(st.race.gap_m), 0.7, 1e-6, "간격")
	eq(int(st.race.laps_target), 3, "목표 바퀴")
	rb.queue_free()


func test_camera_rival_mode_only_with_two_cars() -> void:
	var cam := Camera3D.new()
	cam.set_script(load("res://scripts/race/race_camera.gd"))
	var a := Node3D.new()
	var b := Node3D.new()
	cam.follow_main = a
	cam.follow_rival = b
	cam.follow = a
	cam.set_mode("rival")
	eq(String(cam.mode), "follow", "상대가 없으면 상대 따라가기 없음")
	cam.rival_ok = true
	cam.set_mode("follow")
	eq(String(cam.next_mode()), "rival", "본선 순환: 따라가기 다음 = 상대 따라가기")
	check(cam.follow == b, "상대 따라가기는 상대 차를 따라감")
	eq(String(cam.next_mode()), "chase", "그다음 = 추격")
	check(cam.follow == a, "다른 시점은 내 차")
	for n in [cam, a, b]:
		n.free()
