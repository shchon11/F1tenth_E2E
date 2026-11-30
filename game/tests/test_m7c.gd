extends TestCase
## M7-C(11-30) 화면 시험(서버 없이): 기록의 랩 비교에 '차 설정' 줄 -- 두 기록의 차 설정 지문이 같음 / 다름 / 모름(지문 전의 기록).


func _records() -> Control:
	var c := Control.new()
	c.set_script(load("res://scripts/screens/records.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(c)
	if c.has_method("_build"):
		c._build()
	return c


func _side(id: String, fp: String) -> Dictionary:
	return {"id": id, "when": "11-30 03:00", "driver": "hs43b u900", "car": "Traxxas Slash 4x4", "lap": 2, "best": 7.4,
		"sectors": [2.4, 2.6, 2.4], "xy": [], "car_fp": fp}


func _car_row(r: Control) -> ValueRow:
	for c in r._cmp_rows.get_children():          # 앞 비교의 줄은 지우는 중(queue_free): 건너뜀
		if c is ValueRow and String(c.key) == "car_setting" and not c.is_queued_for_deletion():
			return c
	return null


func test_compare_shows_car_setting_row() -> void:
	var r := _records()
	for case in [["a1b2c3d4e5f6", "a1b2c3d4e5f6", "같음"], ["a1b2c3d4e5f6", "0f0f0f0f0f0f", "다름"], ["", "0f0f0f0f0f0f", "모름"]]:
		var st: String = "same" if case[2] == "같음" else ("diff" if case[2] == "다름" else "unknown")
		r._on_data("lap_compare", {"course": "IFAC 2026", "sides": [_side("a", case[0]), _side("b", case[1])],
			"sector_diff": [0.0, 0.0, 0.0], "lap_diff": 0.0, "car_setting": {"state": st, "text": case[2]}})
		var row := _car_row(r)
		check(row != null, "랩 비교에 차 설정 줄")
		if row == null:
			continue
		eq(row.value_text(), String(case[2]), "차 설정 값 = 서버가 정한 글")
		check(not row.can_change, "읽기만")
		var want_a: String = "—" if String(case[0]) == "" else String(case[0]).substr(0, 8)
		eq(String(row._detail[0][1]), want_a, "펼친 줄: 흰 선의 지문 앞 8자리(없으면 —)")
	# 서버가 차 설정을 보내지 않은 옛 비교 메시지: 모름
	r._on_data("lap_compare", {"course": "IFAC 2026", "sides": [_side("a", ""), _side("b", "")], "sector_diff": [],
		"lap_diff": null})
	var row2 := _car_row(r)
	check(row2 != null and row2.value_text() == Copy.REC_UNKNOWN, "차 설정 없는 비교 = 알 수 없음")
	r.queue_free()
