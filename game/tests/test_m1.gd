extends TestCase
## M1 화면 시험(서버 없이): 파이썬 서버가 만든 실제 목록·결과(고정 자료)를 각 화면에 넣어 값이 맞게 들어가는지.
## 고정 자료를 다시 만들려면 보고서의 명령(서버 결과 json 복사)을 돈다.

const CATALOG := "res://tests/fixtures/catalog.json"
const RESULT := "res://tests/fixtures/result_quali.json"


func _load_json(path: String) -> Dictionary:
	var d = JSON.parse_string(FileAccess.get_file_as_string(path))
	return d if typeof(d) == TYPE_DICTIONARY else {}


func _mount(path: String) -> Control:
	var inst: Control = (load(path) as PackedScene).instantiate()
	(Engine.get_main_loop() as SceneTree).root.add_child(inst)
	return inst


func _family(f: Font) -> String:
	var base: Font = (f as FontVariation).base_font if f is FontVariation else f
	return String(base.resource_path) if base else ""


func test_look_single_font_family() -> void:
	var th := Look.theme()
	check(th != null, "테마가 없습니다")
	for t in Look.TYPES:
		var f := th.get_font(&"font", t)
		check(f != null and _family(f).contains("Pretendard"), "%s 글꼴이 한 가족(Pretendard)이 아닙니다: %s" % [t, _family(f) if f else "없음"])
	for t in ["Primary", "Row", "MenuItem", "Word"]:
		check(_family(th.get_font(&"font", t)).contains("Pretendard"), "%s 단추 글꼴" % t)
	# 가장 작은 글씨 22px(디자인 A안)
	for t in Look.TYPES:
		check(int(Look.TYPES[t][1]) >= 22, "%s 글씨가 22px보다 작습니다" % t)


func test_lap_color_rules() -> void:
	eq(Look.lap_color(7.5, 7.5), Look.WHITE, "세션 최고 = 흰색")
	eq(Look.lap_color(8.0, 7.5), Look.DIM, "나머지 = 흐린 흰색(강조색 없음)")
	eq(Look.lap_color(null, 7.5), Look.DIM, "없는 값")


func test_setup_builds_spec_from_catalog() -> void:
	var cat := _load_json(CATALOG)
	check(not cat.is_empty(), "목록 고정 자료가 없습니다")
	var s := _mount("res://scenes/screens/setup.tscn")
	s.bind_catalog(cat)
	var spec: Dictionary = s.spec()
	eq(spec.course, "kr26-hall", "첫 코스")
	eq(String(s.rows.course.value_text()), "IFAC 2026", "코스 이름 = 대회 이름")
	eq(String(s.rows.driver.value_text()), "scan31b u475", "드라이버 이름 = 실행 이름 + update")
	eq(spec.rules, "kr-event-quali", "기본 규칙 = 팀이 겪은 국내 형식")
	eq(spec.car, "traxxas-slash-4x4", "기본 차 = 대회 차 설정(차고의 기본 차, M3)")
	eq(String(s.rows.car.value_text()), "Traxxas Slash 4x4", "차 이름 = 모델명")
	check(not spec.has("physics"), "차를 고르면 물리 프로필은 보내지 않음")
	eq(spec.exec, "real", "기본 실행 방식 = 실차 방식")
	eq(int(spec.boxes.count), 3, "상자 3개")
	eq(String(s.rows.rules.value_text()), "예선", "방식 = 규칙의 짧은 이름")
	eq(String(s.rows.exec.value_text()), "실차 방식", "실행 기본 = 실차 방식")
	# (12-01 밤) 실차 방식의 추종기: 기본 계획 추종, MAP은 고를 수 있음(값은 Prefs에 남음), 실차 방식이 아니면 줄이 없음
	check(s.rows.follower.visible, "실차 방식 + 학습된 드라이버 = 추종기 줄")
	eq(String(s.rows.follower.value_text()), "계획 추종 (기본)", "추종기 기본 = 계획 추종")
	eq(String(spec.follower), "track", "구성의 추종기 기본")
	s._on_step("follower", 1)
	eq(String(s.spec().follower), "map", "다음 값 = MAP")
	eq(String(s.rows.follower.value_text()), "MAP", "줄 값")
	eq(String(Prefs.get_value("follower", "")), "map", "고른 추종기는 Prefs에")
	s._on_step("follower", 1)
	eq(String(s.spec().follower), "track", "한 바퀴 돌아 계획 추종")
	s.apply_spec({"exec": "ideal"})
	check(not s.rows.follower.visible and not s.spec().has("follower"), "이상 실행엔 추종기가 없음")
	s.apply_spec({"exec": "real"})
	s.apply_spec({"driver": "ftg", "duration_s": 60.0, "remove_at_s": 30.0, "boxes": {"source": "saved", "index": 5}})
	spec = s.spec()
	eq(spec.driver, "ftg", "드라이버 고름")
	eq(float(spec.duration_s), 60.0, "세션 길이")
	eq(float(spec.remove_at_s), 30.0, "치우는 시각")
	eq(String(spec.boxes.source), "random", "M1 은행 번호 -> 무작위")
	eq(int(spec.boxes.seed), 6, "은행 5번 = 무작위 #6")
	eq(String(s.rows.layout.value_text()), "무작위 #6", "배치 이름: 내부 용어(exam3 n / 64) 없음")
	eq(spec.exec, "real", "기준선은 실행 방식을 고르지 않음")
	check(not s.rows.follower.visible and not spec.has("follower"), "기준선(직접 명령)엔 추종기 줄이 없음")
	s._on_step("driver", 1)
	check(String(s.pick.driver) != "ftg", "값 줄 오른쪽 = 다음 드라이버")
	# 화면 글자에 절대 경로가 없다
	for l in s.find_children("*", "Label", true, false):
		check(not String((l as Label).text).contains("/home"), "글자에 경로: " + (l as Label).text)
	s.queue_free()


func test_result_binds_score_and_tables() -> void:
	var res := _load_json(RESULT)
	check(not res.is_empty(), "결과 고정 자료가 없습니다")
	var r := _mount("res://scenes/screens/result.tscn")
	r.bind(res)
	eq(r._streak.text, str(int(res.score.best_clean_streak)), "무충돌 연속 바퀴")
	eq(r._best.text, Fmt.lap(res.score.best_lap), "최고 랩")
	eq(r._row_btns.size(), res.laps.size(), "바퀴 기록 줄 수")
	eq(r.page(), "result", "들어올 때 = 결과(채점 두 항목)")
	r.show_page("laps")
	eq(r.page(), "laps", "한 단계 안쪽 = 바퀴 기록")
	# 화면 글자에 내부 용어·경로가 없다
	for l in r.find_children("*", "Label", true, false):
		var t := String((l as Label).text)
		check(not t.contains("exam3") and not t.contains("/home"), "내부 용어·경로: " + t)
	r.queue_free()


func test_minimap_rotates_tall_course_into_wide_panel() -> void:
	var m := Minimap.new()
	m.size = Vector2(400, 300)
	m.set_course([], [0.0, 0.0, 4.0, 20.0])
	m._fit()
	var a := m.to_screen(0.0, 0.0)
	var b := m.to_screen(0.0, 20.0)
	check(absf(b.x - a.x) > absf(b.y - a.y), "길쭉한 코스는 가로로 돌려 그립니다")
	m.free()
