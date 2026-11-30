extends TestCase
## M3 화면 시험(서버 없이): 차고(갈래·값 바꾸기·출처 가정·저장 버튼·읽기 전용·센서 장면 값), 기록(목록·좁혀 보기·랩 비교 고르기),
## 레이스 준비의 차 줄과 드라이버 호환(센서가 다르면 고를 수 없음).

const CAR := "res://tests/fixtures/car_view.json"
const CATALOG := "res://tests/fixtures/catalog.json"


func _json(p: String) -> Dictionary:
	return JSON.parse_string(FileAccess.get_file_as_string(p))


func _mount_script(path: String) -> Control:
	var c := Control.new()
	c.set_script(load(path))
	(Engine.get_main_loop() as SceneTree).root.add_child(c)
	if c.has_method("_build"):
		c._build()
	return c


func _garage() -> Control:
	var g := _mount_script("res://scripts/screens/garage.gd")
	var m := _json(CAR)
	g.cars = [{"id": m.car.id, "name": m.car.name}]
	g._on_data("car", m)
	return g


func test_garage_branches_and_rows() -> void:
	var g := _garage()
	eq(g.BRANCHES.size(), 7, "갈래 일곱(섀시 타이어 구동 조향 센서 컴퓨터 외관)")
	eq(g._parts.lidar.text, "Hokuyo UST-10LX", "오른쪽 위 = 부품 모델명")
	eq(g._parts.compute.text, "Jetson AGX Orin", "컴퓨터 모델명")
	g.open_branch("steering")
	var cd: ValueRow = g._rows["steering.cmd_delay"]
	eq(cd.value_text(), "0.033 s", "명령 지연 = 지연 예산의 학습용 값")
	var win: ValueRow = g._rows["steering.servo_window"]
	eq(win.value_text(), "−0.254 / +0.412 rad", "서보 창(치우친 창) 그대로")
	check(not win.can_change, "서보 창은 읽기 전용(시뮬 조향 한계가 대칭 하나)")
	var det: Array = g._detail_of(g._row_data("steering.servo_window"))
	check(det.any(func(p): return p[0] == "시뮬" and p[1] == "읽기 전용"), "읽기 전용 줄은 펼치면 '시뮬 읽기 전용'")
	check(not g._save_btn.visible, "바꾼 값이 없으면 저장 버튼 없음")
	g.step("steering.cmd_delay", 1)
	eq(cd.value_text(), "0.034 s", "오른쪽 한 칸 = 1 ms")
	check(g._save_btn.visible, "바꾼 값이 생기면 저장 버튼")
	eq(g._detail_of(g._row_data("steering.cmd_delay")), [[Copy.GARAGE_SRC, Copy.GARAGE_SRC_ASSUMED]], "손으로 고친 값의 출처 = 추정")
	g.step("steering.servo_window", 1)
	check(not g.pending.has("steering.servo_window"), "읽기 전용 줄은 바뀌지 않음")
	g.queue_free()


func test_garage_sensor_scene_and_typed_values() -> void:
	var g := _garage()
	var got := {}
	g.scene_changed.connect(func(mode, data): got["mode"] = mode; got["data"] = data)
	g.open_branch("sensors")
	eq(String(got.mode), "garage_sensor", "센서 갈래 = 뒤 위 카메라 + 바닥 시야")
	near(float(got.data.mount_x), 0.12555, 1e-6, "장착 위치(무게중심 앞)")
	check(g._rows.has("compat"), "달릴 수 있는 드라이버 줄")
	eq((g._rows["compat"] as ValueRow).value_text(), "3 / 3", "기본 차: 셋 다")
	g.typed("lidar.mount_pitch", "-2.5")
	near(float(got.data.pitch), deg_to_rad(-2.5), 1e-6, "숫자 입력(음수) -> 장면의 기울기가 따라감")
	eq((g._rows["lidar.mount_pitch"] as ValueRow).value_text(), "−2.5°", "도 단위, 빼기 기호")
	g.typed("lidar.mount_x", "0.2")
	near(float(got.data.mount_x), 0.2, 1e-9, "장착 위치가 따라감")
	g.open_branch("compute")
	g.typed("compute.inference", "30")
	near(float(g.pending["compute.inference"]), 0.030, 1e-9, "추론 시간 30 ms(한 값)")
	g.typed("compute.inference", "5-12")
	eq(g.pending["compute.inference"], [0.005, 0.012], "범위로도 넣을 수 있음(가정 범위)")
	g.step("compute.model", 1)
	eq(String(g.pending["compute.model"]), "Jetson Orin NX", "기종 빠른 선택")
	check(not g.pending.has("compute.inference"), "기종을 고르면 추론 시간은 그 기종의 가정 범위로")
	eq((g._rows["compute.inference"] as ValueRow).value_text(), "8 – 47 ms", "Orin NX 가정 범위")
	g.queue_free()


func test_records_list_filters_and_compare_pick() -> void:
	var r := _mount_script("res://scripts/screens/records.gd")
	var items := [
		{"id": "a3", "when": "11-29 00:23", "course": "IFAC 2026", "course_id": "kr26-hall", "driver": "scan31b u475",
			"car": "Traxxas Slash 4x4", "best_lap": 7.512, "best_streak": 2, "duration_s": 60.0, "replay": true},
		{"id": "a2", "when": "11-29 00:19", "course": "IFAC 2026", "course_id": "kr26-hall", "driver": "hs43b u900",
			"car": "Traxxas Slash 4x4", "best_lap": 7.095, "best_streak": 1, "duration_s": 60.0, "replay": false},
		{"id": "a1", "when": "11-29 00:05", "course": "ICCAS 2025", "course_id": "kr25-iccas", "driver": "Follow-the-Gap",
			"car": "Traxxas Slash 4x4", "best_lap": 10.741, "best_streak": 3, "duration_s": 90.0, "replay": true}]
	r._on_data("records", {"items": items, "courses": ["IFAC 2026", "ICCAS 2025"], "drivers": ["scan31b u475"], "total": 3, "n": 3})
	eq(r._btns.size(), 3, "세 세션")
	eq(r._course_row.value_text(), "전체", "코스 좁혀 보기 기본 = 전체")
	r._on_focus("a2")
	eq(r._vals.best.text, "7.095", "오른쪽 위 최고 랩")
	eq(r._vals.dur.text, "60초", "시간")
	check(r._replay_btn.disabled, "기록 파일이 없으면 다시 보기 흐리게")
	r._on_focus("a3")
	check(not r._replay_btn.disabled, "있으면 켬")
	r._on_compare_word()
	eq(r.compare_a, "a3", "랩 비교: A = 초점 세션")
	eq(r._btns.size(), 1, "B 고르기: 같은 코스의 다른 세션만")
	eq(String(r._btns[0].get_meta("id")), "a2", "IFAC 2026의 다른 세션")
	r._on_back()
	eq(r.compare_a, "", "뒤로 = 비교 취소")
	r.queue_free()


func test_setup_car_row_blocks_incompatible_driver() -> void:
	var cat := _json(CATALOG)
	var s: Control = (load("res://scenes/screens/setup.tscn") as PackedScene).instantiate()
	(Engine.get_main_loop() as SceneTree).root.add_child(s)
	s.set_connected(true)
	s.bind_catalog(cat)
	eq(String(s.rows.car.value_text()), "Traxxas Slash 4x4", "차 줄")
	var cars: Array = (cat.cars as Array).duplicate(true)
	var wide: Dictionary = cars[0].duplicate(true)
	wide.id = "wide"
	wide.name = "시야 180"
	wide.compat = {"scan31b-u475": "no", "hs43b-u900": "no", "ftg": "ok"}
	cars.append(wide)
	s.set_cars(cars)
	s._on_step("car", 1)
	eq(String(s.pick.car), "wide", "차 바꿈")
	check(s.get_node("%Go").disabled, "고른 드라이버가 이 차의 센서로 학습되지 않았으면 출발 흐리게")
	check(String(s.rows.driver.value_text()).ends_with(Copy.SETUP_SENSOR_DIFF), "드라이버 값에 사실 한 낱말")
	s._on_step("driver", 1)
	eq(String(s.pick.driver), "ftg", "드라이버 좌우 = 이 차로 달릴 수 있는 드라이버만")
	eq(String(s.spec().car), "wide", "구성에 차")
	# (M6-S 3단계) 3D 차: FTG는 '바꿔 읽음'(adapt) = 고를 수 있고, 값에 한 낱말
	var c3: Dictionary = cars[0].duplicate(true)
	c3.id = "c3d"
	c3.name = "3D 차"
	c3.compat = {"scan31b-u475": "no", "hs43b-u900": "no", "ftg": "adapt"}
	cars.append(c3)
	s.set_cars(cars)
	s._on_step("car", 1)
	eq(String(s.pick.car), "c3d", "3D 차로 바꿈")
	eq(String(s.pick.driver), "ftg", "FTG 그대로")
	check(not s.get_node("%Go").disabled, "바꿔 읽는 드라이버는 출발 가능")
	check(String(s.rows.driver.value_text()).ends_with("3D 단면"), "드라이버 값에 '3D 단면'")
	s.queue_free()


func test_garage_compat_row_shows_the_adapt_reason() -> void:
	var g := _garage()
	g.compat = {"levels": {"scan31b-u475": "no", "ftg": "adapt"}, "why": {"ftg": ["수평 단면 ±5 cm"]},
		"runnable": 1, "total": 2}
	g.open_branch("sensors")
	g._refresh_compat_row()
	var det: Array = (g._rows["compat"] as ValueRow)._detail
	check(det.any(func(p): return String(p[1]) == "수평 단면 ±5 cm"), "FTG 칸 = 서버가 준 바꿔 읽는 방법")
	check(det.any(func(p): return String(p[1]) == Copy.GARAGE_NO_PICK), "학습된 드라이버 = 고를 수 없음")
	g.queue_free()


func test_garage_fan_follows_mount_pitch() -> void:
	var g := Node3D.new()
	g.set_script(load("res://scripts/race/garage_view.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(g)
	g._ready()
	g.set_lidar({"pitch": deg_to_rad(4.0), "mount_z": 0.11, "range_max": 10.0})
	near(g.reach(0.0), 0.11 / tan(deg_to_rad(4.0)), 0.01, "앞이 4° 아래: 바닥에 닿는 1.57 m에서 시야가 끝남")
	near(g.reach(PI), 10.0, 1e-6, "뒤쪽 빔은 위로: 최대 거리")
	g.set_lidar({"pitch": 0.0})
	near(g.reach(0.0), 10.0, 1e-6, "수평이면 최대 거리")
	g.queue_free()
