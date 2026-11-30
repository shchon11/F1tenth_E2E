extends TestCase
## (12-01) 설정 화면과 그래픽 품질(Gfx): 단계 묶음, 항목을 따로 바꾸면 사용자 지정, 자동 = GPU 이름으로 고르고 60 fps를 계속 못 지키면
## 한 단계 내림(저절로 올리지 않음), 값 줄 화면. 시험은 파일을 쓰지 않는다(Prefs.memory_only).


func _fresh() -> void:
	Gfx._loaded = false
	Gfx.override = {}
	Gfx.drops.clear()
	Gfx._fwin.clear()
	Gfx._slow_since_us = -1
	Gfx.ensure_loaded()


func test_levels_and_custom() -> void:
	_fresh()
	Gfx.set_quality("low")
	eq(String(Gfx.item("fleet")), "box", "낮음: 관전 차 = 상자")
	eq(String(Gfx.item("effects")), "off", "낮음: 화면 효과 끔")
	Gfx.set_quality("high")
	eq(String(Gfx.item("fleet")), "model", "높음: 모형")
	near(float(Gfx.item("scale")), 1.0, 1e-6, "높음: 렌더 배율 100 %")
	eq(Gfx.quality_text(), "높음", "값 줄 글")
	Gfx.step_item("shadows", -1)
	eq(String(Gfx.get_value("quality")), "custom", "항목 하나를 바꾸면 사용자 지정")
	eq(String(Gfx.item("shadows")), "low", "그 항목만 바뀜")
	eq(String(Gfx.item("fleet")), "model", "나머지는 그대로")
	eq(Gfx.quality_text(), "사용자 지정", "값 줄 글")
	Gfx.step_quality(1)
	eq(String(Gfx.get_value("quality")), "low", "사용자 지정에서 넘기면 단계로(자동 다음)")


func test_auto_pick_by_gpu_name() -> void:
	_fresh()
	Gfx.data["quality"] = "auto"
	Gfx.data["auto_gpu"] = ""
	eq(Gfx.auto_pick("NVIDIA GeForce MX450"), "low", "MX450 = 낮음")
	Gfx.data["auto_gpu"] = ""
	eq(Gfx.auto_pick("NVIDIA GeForce GTX 1650"), "mid", "GTX 1650 = 중간")
	Gfx.data["auto_gpu"] = ""
	eq(Gfx.auto_pick("NVIDIA GeForce RTX 4060 Ti"), "high", "4060 Ti = 높음")
	eq(Gfx.quality_text(), "자동 · 높음", "자동이면 고른 단계를 값 옆에")
	Gfx.data["auto_level"] = "mid"
	eq(Gfx.auto_pick("NVIDIA GeForce RTX 4060 Ti"), "mid", "같은 GPU면 고른(내린) 단계 그대로")
	eq(Gfx.auto_pick("NVIDIA GeForce MX450"), "low", "GPU가 바뀌면 다시 고름")


func test_auto_drops_one_level_when_slow() -> void:
	_fresh()
	Gfx.data["quality"] = "auto"
	Gfx.data["auto_level"] = "high"
	var t := Time.get_ticks_usec() + 100000000
	for k in 300:
		check(not Gfx.watch_frame(t, 16.7), "60 fps면 그대로")
		t += 16700
	Gfx.watch_frame(t, 70.0)                          # 한 번 끊김
	t += 70000
	for k in 120:
		Gfx.watch_frame(t, 16.7)
		t += 16700
	eq(Gfx.level(), "high", "한 번 끊긴 것으로는 내려가지 않음")
	var dropped := false
	for k in 400:                                     # 50 fps가 8 s
		dropped = Gfx.watch_frame(t, 20.0) or dropped
		t += 20000
	check(dropped and Gfx.level() == "mid", "계속 느리면 한 단계만 내림: %s" % Gfx.level())
	eq(Gfx.drops.size(), 1, "내린 기록 하나")
	for k in 600:
		Gfx.watch_frame(t, 10.0)
		t += 10000
	eq(Gfx.level(), "mid", "빨라져도 저절로 올리지 않음(오락가락 금지)")
	Gfx.set_quality("high")
	for k in 400:
		Gfx.watch_frame(t, 25.0)
		t += 25000
	eq(Gfx.level(), "high", "직접 고른 단계는 내리지 않음")


func test_settings_screen_rows() -> void:
	_fresh()
	Gfx.set_quality("high")
	var sc: Control = (load("res://scripts/screens/settings.gd") as GDScript).new()
	(Engine.get_main_loop() as SceneTree).root.add_child(sc)
	sc._build()
	sc.open()
	for k in ["quality", "scale", "shadows", "aa", "effects", "fleet", "countdown", "auto_update", "fps_cap", "vsync", "window"]:
		check(sc._rows.has(k), "줄 %s" % k)
	eq((sc._rows["quality"] as ValueRow).value_text(), "높음", "품질 줄 값")
	sc._on_step("fleet", -1)
	eq((sc._rows["quality"] as ValueRow).value_text(), "사용자 지정", "항목을 바꾸면 품질 줄이 사용자 지정")
	eq((sc._rows["fleet"] as ValueRow).value_text(), Copy.FLEET_LITE, "관전 차량 한 칸 내림")
	var cd := bool(Gfx.get_value("countdown"))
	sc._on_step("countdown", 1)
	eq(bool(Gfx.get_value("countdown")), not cd, "출발 3·2·1 켜고 끄기")
	sc._on_step("countdown", 1)
	var au := Gfx.auto_update_on()
	sc._on_step("auto_update", 1)
	check((sc._rows["auto_update"] as ValueRow).value_text().ends_with("다음 실행부터"), "자동 업데이트는 다음 실행부터")
	Gfx.data["auto_update"] = au
	for k in ["scale", "shadows", "aa", "effects", "fleet", "countdown", "fps_cap", "vsync", "window"]:
		check(not (sc._rows[k] as ValueRow).value_text().is_empty(), "값 있음 %s" % k)
	sc.queue_free()
	Gfx.set_quality("auto")
