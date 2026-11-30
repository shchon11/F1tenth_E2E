extends TestCase
## 훈련 추이 그림의 축(12-01 책임자: 이어 받은 실행의 추이가 불안해 보임 = 실행마다 자기 값 범위로 세로축을 맞춘 탓).
## 세로 = 지표마다 고정 눈금(실행을 바꿔도 같음), 가로 = u1 ~ 목록 공통 끝(같은 update는 같은 자리, 부모 구간 포함),
## 이어 받은 직후의 낮은 값은 그리되 범위에 쓰지 않음, 눈금 값 셋.


func _tr(u0: int, u1: int, lpm: float, wobble: float) -> Dictionary:
	var t := {"update": [], "laps_per_min": [], "speed": [], "contacts_per_min": [], "stopped": []}
	for u in range(u0, u1 + 1):
		t.update.append(u)
		t.laps_per_min.append(lpm + (wobble if u % 2 == 0 else -wobble))
		t.speed.append(4.0)
		t.contacts_per_min.append(0.3)
		t.stopped.append(0.01)
	return t


func _graph() -> TrendGraphs:
	var g := TrendGraphs.new()
	(Engine.get_main_loop() as SceneTree).root.add_child(g)
	g.size = Vector2(1100, 760)
	return g


func test_same_update_same_place_across_runs() -> void:
	var a := _graph()
	var b := _graph()
	a.x_end = 1000
	b.x_end = 1000
	a.set_run(_tr(1, 470, 6.0, 0.1), {}, 0, [], [], -1, 470, 1000, false)
	# 이어 받은 실행: 자기 구간 u301~374, 부모 p1b4는 u300에서 갈라짐
	b.set_run(_tr(301, 374, 5.5, 0.1), _tr(1, 313, 3.0, 0.1), 300, [], [], -1, 374, 1000, false)
	for u in [1.0, 300.0, 374.0, 500.0, 1000.0]:
		near(a.x_of(u), b.x_of(u), 1e-6, "u%d: 두 실행에서 같은 자리" % int(u))
	near(b.x_of(1.0), TrendGraphs.PX0, 1e-6, "이어 받은 실행도 u1부터(부모 구간 포함)")
	near(b.x_of(1000.0), TrendGraphs.PX1, 1e-6, "끝 = 목록 공통 끝")
	eq(TrendGraphs.points(b.parent, "laps_per_min", 1.0, b.parent_u).size(), 300, "부모 구간 = u1 ~ 갈라진 지점")
	a.free()
	b.free()


func test_fixed_vertical_scale_and_ticks() -> void:
	var g := _graph()
	var calm := [5.9, 6.0, 6.1]
	var wild := [0.5, 7.5]
	eq(g._scale_of("laps_per_min", calm), g._scale_of("laps_per_min", wild), "분당 바퀴: 값과 상관없이 같은 눈금")
	eq(g._scale_of("laps_per_min", calm), Vector2(0, 8), "분당 바퀴 0 ~ 8")
	eq(g._scale_of("speed", calm), Vector2(0, 6), "속도 0 ~ 6 m/s")
	eq(g._scale_of("stopped", calm), Vector2(0, 100), "멈춤 0 ~ 100 %")
	eq(g._scale_of("lap_clean_time_med", calm), Vector2(6, 14), "깨끗한 랩 시간 6 ~ 14 s")
	for k in ["laps_per_min", "speed", "contacts_per_min", "stopped", "lap_clean_time_med"]:
		var ts: Array = TrendGraphs.SCALES[k][2]
		check(ts.size() >= 2 and ts.size() <= 4, "%s: 눈금 값 두세 개(+ 아래 0)" % k)
	# (12-01) 분당 접촉: 로그 눈금 0 ~ 30, 학습 초반 25/분과 끝 무렵 1/분이 한 그림에서 구분(예전 0 ~ 2 눈금은 잘려 평평)
	check(TrendGraphs.norm("contacts_per_min", 25.0) > 0.9 and TrendGraphs.norm("contacts_per_min", 1.0) < 0.3,
		"접촉 25/분은 위쪽, 1/분은 아래쪽")
	check(TrendGraphs.norm("contacts_per_min", 1.98) < TrendGraphs.norm("contacts_per_min", 3.0), "2와 3이 구분됨")
	# 모두 아래가 0(뒤집지 않음)
	for gs in g.specs():
		for ln in gs[1]:
			check(not bool(ln[3]), "%s: 위아래를 뒤집지 않음" % ln[0])
	g.free()


func test_fork_dip_drawn_but_not_used_for_range() -> void:
	var g := _graph()
	var own := _tr(301, 340, 5.5, 0.05)
	own["new_col"] = []
	for i in own.update.size():
		own.new_col.append(0.2 if i < 2 else 5.5)       # 이어 받은 직후 두 업데이트는 낮게 찍힘(차를 새로 놓음)
	var par := _tr(1, 300, 5.0, 0.05)
	par["new_col"] = []
	for i in par.update.size():
		par.new_col.append(5.0)
	g.set_run(own, par, 300, [], [], -1, 340, 1000, false)
	var vals: Array = []
	for p in TrendGraphs.points(par, "new_col", 1.0, 300) + TrendGraphs.points(own, "new_col", 1.0, -1, 1):
		if p != null and not ((p as Vector2).x > 300 and (p as Vector2).x <= 300 + TrendGraphs.SKIP_AFTER_FORK):
			vals.append((p as Vector2).y)
	var r := g._scale_of("new_col", vals)
	check(r.x > 4.0, "고정 눈금이 없는 열: 이어 받은 직후 값은 범위에서 뺌(아래 %.2f)" % r.x)
	near(float((TrendGraphs.points(own, "new_col", 1.0, -1, 1)[0] as Vector2).y), 0.2, 1e-6, "그 값도 그린다")
	g.free()


func test_train_axis_end_is_common() -> void:
	var t := Control.new()
	t.set_script(load("res://scripts/screens/train.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(t)
	t._build()
	t.sources = [{"id": "ACE", "runs": [{"name": "p1n1", "update": 470, "updates": 1000}, {"name": "smoke", "update": 25, "updates": 25}]},
		{"id": "local", "runs": [{"name": "x", "update": 1200, "updates": 0}]}]
	eq(t._x_end(), 1200, "가로축 끝 = 목록의 실행들 가운데 가장 큰 목표(지금이 더 크면 지금)")
	t.free()


## (12-01) 관전 화면 아래의 학습 추이 넷: 보는 실행의 추이(목록과 같은 값), 학습 차 묶음의 update에 세로선, G · '추이'로 보이기/숨기기
func test_watch_trend_strip() -> void:
	Gfx._loaded = false
	Gfx.ensure_loaded()
	var t := Control.new()
	t.set_script(load("res://scripts/screens/train.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(t)
	t._build()
	t.sources = [{"id": "ACE", "runs": [{"name": "p1m1", "update": 40, "updates": 1000}]}]
	t.watch = {"source": "ACE", "name": "p1m1"}
	t.trends["ACE:p1m1"] = {"trend": _tr(1, 40, 3.0, 2.0), "t": 0.0}
	t._watch_trend_refresh()
	var st: TrendStrip = t._w_trend
	check(st != null and st.position.y + st.size.y < 1030.0, "속도 표시 위(아래 막 안)")
	eq((st.own.get("update", []) as Array).size(), 40, "보는 실행의 추이")
	t._watch_trend_now(42)
	eq(st.now_u, 42, "학습 차 묶음의 update에 세로선")
	var was := st.visible
	t._toggle_trends()
	check(st.visible != was and bool(Gfx.get_value("watch_trends")) == st.visible, "보이기/숨기기 + 설정에 기억")
	t._toggle_trends()
	t.free()


## (12-01) 올려 둔 자리: 학습의 값이 있는 데까지만(오른쪽 빈 자리에서는 세로선·u 글 없음)
func test_hover_hidden_past_data() -> void:
	var g := _graph()
	g.x_end = 1000
	g.set_run(_tr(1, 164, 6.0, 0.0), {}, 0, [], [], 150, 164, 1000, false)
	var mm := InputEventMouseMotion.new()
	mm.position = Vector2(g.x_of(234.0), 100.0)
	g._gui_input(mm)
	eq(g.hover_u, -1, "학습이 아직 닿지 않은 u234: 숨김")
	mm.position = Vector2(g.x_of(100.0), 100.0)
	g._gui_input(mm)
	eq(g.hover_u, 100, "값이 있는 자리")
	eq(g.data_end(), 164, "값의 끝 = 마지막 update")
	g.free()


## (12-01) 다른 학습의 추이 겹치기: C·오른쪽 누름으로 넣고 뺌, 고른 학습은 아님, 많아야 3, 추이를 받은 것만 그림
func test_overlay_other_runs() -> void:
	var sent: Array = []
	var on_req := func(op: String, f: Dictionary): sent.append([op, f.duplicate()])
	SimLink.requested.connect(on_req)
	var t := Control.new()
	t.set_script(load("res://scripts/screens/train.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(t)
	t._build()
	t.focused = {"source": "ACE", "name": "p1m1"}
	t.toggle_overlay("ACE", "p1m1")
	eq(t.overlay_keys, [], "고른 학습 자신은 겹치지 않음")
	t.toggle_overlay("ACE", "p1n1")
	eq(t.overlay_keys, ["ACE:p1n1"], "겹침")
	check(sent.any(func(s): return s[0] == "train_trend" and s[1].name == "p1n1"), "끝난 학습도 추이를 물음(허브)")
	for n in ["p1r5", "p1r4", "p1r3"]:
		t.toggle_overlay("ACE", n)
	eq(t.overlay_keys, ["ACE:p1r5", "ACE:p1r4", "ACE:p1r3"], "많아야 3: 가장 먼저 넣은 것이 빠짐")
	t.toggle_overlay("ACE", "p1r4")
	eq(t.overlay_keys, ["ACE:p1r5", "ACE:p1r3"], "다시 누르면 뺌")
	t.trends["ACE:p1r5"] = {"trend": _tr(1, 300, 4.0, 0.0), "t": 0.0, "got": true}
	var ov: Array = t._overlays()
	eq(ov.size(), 1, "추이를 받은 학습만")
	eq([ov[0].name, ov[0].color], ["p1r5", TrendGraphs.OVERLAY_COLORS[0]], "이름(선 끝) + 넣은 차례의 색")
	# 그 열이 없는 학습은 그 그림에서만 빠짐: 주 열 점이 없으면 선 없음
	eq(TrendGraphs.points({"update": [1, 2], "speed": [3.0, 3.1]}, "laps_per_min", 1.0).size(), 0, "열이 없으면 점 없음")
	SimLink.requested.disconnect(on_req)
	t.free()
