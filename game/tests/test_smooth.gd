extends TestCase
## (12-01 책임자 "툭툭 끊기면서 바뀌는 게 짜쳐, 쭈르르륵 스무스하게") 서버 값이 10 Hz로 와도 HUD 숫자가 화면 주기(60 Hz)마다
## 한 방향으로 흐르는지, 더하는 지연이 받는 간격 하나 안인지, 멈춤·끝에서 서버 값에 서는지, 랩이 끝나는 순간 정해지는 값이
## 서버 값 그대로 바뀌는지. 벽시계는 가짜(LiveValues.fake_wall)로 센다(시험이 실제 시간을 기다리지 않음).

const FPS := 60.0
const RX_HZ := 10.0
const W0 := 100.0


func _hud() -> Control:
	var c := Control.new()
	c.set_script(load("res://scripts/screens/live_hud.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(c)
	c._build()
	c.bind_session({"duration_s": 60.0, "remove_ticks": [30.0], "boxes": []})
	c.set_layers_temp({"minimap": true, "gauge": true})
	return c


## 예선 상태 한 장: 시각 t, 이번 랩 = 2 + t, 남은 시간 = 60 − t, 속도 = 1 + 0.8 t(가속)
func _quali(t: float, status: String = "running") -> Dictionary:
	return {"t": t, "status": status, "t_left": 60.0 - t, "duration_s": 60.0, "speed": 1.0,
		"cars": [{"x": 3.0 * t, "y": 0.0, "yaw": 0.0, "v": 1.0 + 0.8 * t, "vy": 0.0, "speed": 1.0 + 0.8 * t, "lap": 0,
			"lap_t": 2.0 + t, "best_lap": 7.94, "best_streak": 1, "clean_streak": 1, "steer": 0.05 * t, "cmd_steer": 0.05 * t,
			"ax": 0.8}]}


## 시각(벽시계 W0 + k / RX_HZ + 흔들림)에 상태 k를 받고 화면 주기마다 HUD를 돌린다. 돌려줌: 주기마다 {w, lap, time, best, spd,
## spd_text, now}
func _run(h: Control, seconds: float, frame_of: Callable, jitter: float = 0.0, start_k: int = 0) -> Array:
	var rng := RandomNumberGenerator.new()
	rng.seed = 7
	var arrivals: Array = []
	var n_rx := int(seconds * RX_HZ) + 2
	for k in n_rx:
		arrivals.append(W0 + float(start_k + k) / RX_HZ + (rng.randf_range(0.0, jitter) if k > 0 else 0.0))
	var rows: Array = []
	var k := 0
	var w0 := W0 + float(start_k) / RX_HZ
	for n in int(seconds * FPS):
		var w := w0 + float(n) / FPS
		while k < arrivals.size() and float(arrivals[k]) <= w + 1e-9:
			h.vals.fake_wall = float(arrivals[k])
			h.on_state(frame_of.call(start_k + k))
			k += 1
		h.vals.fake_wall = w
		h._process(1.0 / FPS)
		rows.append({"w": w, "lap": String(h._lap.text), "time": String(h._time.text), "best": String(h._best.text),
			"spd": float(h.vals.car_value(0, "speed")), "spd_text": String(h._speed.text), "now": float(h.vals.now)})
	return rows


static func _secs(clock_text: String) -> float:
	var p := clock_text.split(":")
	return float(p[0]) * 60.0 + float(p[1]) if p.size() == 2 else float(clock_text)


func test_hud_runs_every_frame_at_10hz() -> void:
	var h := _hud()
	var rows := _run(h, 3.0, func(k): return _quali(float(k) / RX_HZ))
	var bad_lap := 0
	var bad_time := 0
	var bad_spd := 0
	var max_lag := 0.0
	for n in range(30, rows.size()):                   # 0.5 s 뒤부터(받는 간격을 잰 뒤)
		var a: Dictionary = rows[n - 1]
		var b: Dictionary = rows[n]
		if not (float(b.lap) > float(a.lap)):
			bad_lap += 1
		if not (_secs(b.time) < _secs(a.time)):
			bad_time += 1
		if not (float(b.spd) > float(a.spd)) or float(b.spd_text) < float(a.spd_text):
			bad_spd += 1
		# 서버의 지금 시각(상태 k가 W0 + k/10에 옴) − 화면 시각 = 더한 지연
		max_lag = maxf(max_lag, (float(b.w) - W0) - float(b.now))
		near(float(b.lap), 2.0 + float(b.now), 0.0006, "이번 랩 = 화면 시각의 서버 랩 시간")
		near(_secs(b.time), 60.0 - float(b.now), 0.0006, "남은 시간 = 화면 시각의 서버 값")
	eq(bad_lap, 0, "이번 랩이 화면 주기마다 커짐(1/1000 s 자리가 흐름)")
	eq(bad_time, 0, "남은 시간이 화면 주기마다 줄어듦")
	eq(bad_spd, 0, "속도가 화면 주기마다 보간되어 커짐(글은 거꾸로 가지 않음)")
	check(max_lag <= 0.1 + 1.0 / FPS + 1e-6, "더한 지연이 받는 간격(0.1 s) 하나 안: %.3f s" % max_lag)
	check(rows[-1].lap.split(".")[1].length() == 3, "이번 랩은 1/1000 s까지: %s" % rows[-1].lap)
	check(String(rows[-1].time).length() == 8, "남은 시간 m:ss.sss: %s" % rows[-1].time)
	h.queue_free()


func test_hud_monotonic_with_arrival_jitter() -> void:
	var h := _hud()
	var rows := _run(h, 3.0, func(k): return _quali(float(k) / RX_HZ), 0.035)
	var bad := 0
	for n in range(30, rows.size()):
		if not (float(rows[n].lap) > float(rows[n - 1].lap)) or not (_secs(rows[n].time) < _secs(rows[n - 1].time)):
			bad += 1
	eq(bad, 0, "도착이 0~35 ms 흔들려도 시간이 주기마다 한 방향으로 흐름")
	h.queue_free()


func test_hud_stops_on_pause_and_end_at_server_values() -> void:
	var h := _hud()
	h.input_enabled = false                       # 멈춤 메뉴(초점 잡기)는 이 시험의 몫이 아님: 값만 본다
	_run(h, 1.5, func(k): return _quali(float(k) / RX_HZ))
	# t = 1.5 s에서 멈춤: 서버는 같은 시각의 상태를 계속 보낸다
	var rows := _run(h, 0.6, func(_k): return _quali(1.5, "paused"), 0.0, 15)
	var last: Dictionary = rows[-1]
	eq(String(last.lap), Fmt.lap(3.5), "멈춤: 이번 랩 = 서버가 멈춘 값")
	eq(String(last.time), Fmt.clock(58.5), "멈춤: 남은 시간 = 서버가 멈춘 값")
	var moved_late := false
	for n in range(1, rows.size()):
		check(float(rows[n].lap) >= float(rows[n - 1].lap), "멈출 때 뒤로 가지 않음")
		if n > 20 and String(rows[n].lap) != String(rows[n - 1].lap):
			moved_late = true
	check(not moved_late, "멈춘 뒤 0.33 s 안에 섬")
	# 끝: 남은 시간 0
	var end := _quali(60.0, "finished")
	end.t_left = 0.0
	h.vals.fake_wall = W0 + 100.0
	h.on_state(end)
	h._process(1.0 / FPS)
	eq(String(h._time.text), "0:00.000", "끝: 남은 시간 0")
	h.queue_free()


## 랩이 상태 사이(1.2 s와 1.3 s 사이의 1.25 s)에서 끝남: 이번 랩은 옛 랩과 새 랩을 섞지 않고 끝난 순간 0부터, 최고 랩은 같은
## 주기에 서버 값(7.512) 그대로
func test_lap_commit_snaps_to_server_value() -> void:
	var h := _hud()
	var frame := func(k: int) -> Dictionary:
		var t := float(k) / RX_HZ
		var st := _quali(t)
		var c: Dictionary = st.cars[0]
		if t < 1.25:
			c.lap_t = 6.262 + t
		else:
			c.lap_t = t - 1.25
			c.lap = 1
			c.best_lap = 7.512
			c.last_lap = 7.512
		return st
	var rows := _run(h, 2.0, frame)
	var reset_at := -1
	for n in range(1, rows.size()):
		var a := float(rows[n - 1].lap)
		var b := float(rows[n].lap)
		check(b <= 7.512 + 1e-9, "끝난 랩 시간을 넘지 않음: %s" % rows[n].lap)
		if b < a:
			check(reset_at < 0, "한 번만 0으로")
			reset_at = n
			check(b < 0.05, "끝난 순간부터 셈: %s" % rows[n].lap)
			check(a > 7.45, "옛 랩은 끝까지 흐름: %s" % rows[n - 1].lap)
	check(reset_at > 0, "랩이 끝남")
	if reset_at > 0:
		eq(String(rows[reset_at].best), "7.512", "랩이 0으로 돌아가는 주기에 최고 랩 = 서버 값")
		eq(String(rows[reset_at - 1].best), "7.940", "그 전 주기는 옛 최고 랩")
	h.queue_free()


func test_lap_and_clock_formats() -> void:
	eq(Fmt.clock(59.9996), "1:00.000", "반올림으로 1분")
	eq(Fmt.clock(34.0), "0:34.000", "1분 아래도 m:ss.sss")
	eq(Fmt.clock(0.0012), "0:00.001", "1/1000 s")
	eq(Fmt.clock(-3.0), "0:00.000", "음수는 0")
	eq(Fmt.clock(null), "—", "없는 값")


## 흐르는 숫자를 쓰는 글자 단계는 숫자 폭이 모두 같다(tnum): 1/1000 s 자리가 흘러도 글이 흔들리지 않음
func test_running_digits_are_fixed_width() -> void:
	var th := Look.theme()
	for v in [&"Hud", &"HudTime", &"HudSpeed", &"HudSmall", &"Cell30"]:
		var f: Font = th.get_font(&"font", v)
		var size := th.get_font_size(&"font_size", v)
		var w0 := f.get_string_size("0", HORIZONTAL_ALIGNMENT_LEFT, -1, size).x
		var same := true
		for ch in "123456789":
			same = same and absf(f.get_string_size(ch, HORIZONTAL_ALIGNMENT_LEFT, -1, size).x - w0) < 0.01
		check(same, "%s: 숫자 폭이 같음" % v)
		near(f.get_string_size("1:11.111", HORIZONTAL_ALIGNMENT_LEFT, -1, size).x,
			f.get_string_size("0:00.000", HORIZONTAL_ALIGNMENT_LEFT, -1, size).x, 0.01, "%s: 같은 자리 수 = 같은 폭" % v)


## 궤적은 차 그림의 재생 시계 시각의 것(양옆 궤적 사이 보간): 40 Hz 계단으로 앞서 그리지 않음
func test_plan_follows_car_clock() -> void:
	var gs := GDScript.new()
	gs.source_code = "extends Node3D\nvar t := -1.0\nfunc clock_t() -> float:\n\treturn t\n"
	gs.reload()
	var car := Node3D.new()
	car.set_script(gs)
	var pv := MeshInstance3D.new()
	pv.set_script(load("res://scripts/race/plan_view.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(pv)
	pv._ready()
	pv.clock_from = car
	pv.queue(1.0, PackedFloat32Array([0, 0, 3, 1, 0, 3, 2, 0, 3]))
	pv.queue(1.1, PackedFloat32Array([1, 0, 3, 2, 0, 3, 3, 0, 3]))
	eq(pv.points, 0, "차의 시계가 닿기 전에는 그리지 않음")
	car.t = 1.05
	pv._process(1.0 / FPS)
	var v: PackedVector3Array = (pv.mesh as ImmediateMesh).surface_get_arrays(0)[Mesh.ARRAY_VERTEX]
	near((v[0].x + v[1].x) * 0.5, 0.5, 1e-4, "두 궤적 사이 시각 = 점마다 보간")
	car.t = 1.1
	pv._process(1.0 / FPS)
	v = (pv.mesh as ImmediateMesh).surface_get_arrays(0)[Mesh.ARRAY_VERTEX]
	near((v[0].x + v[1].x) * 0.5, 1.0, 1e-4, "다음 궤적 시각 = 그 궤적")
	pv.queue(1.2, PackedFloat32Array([5, 0, 3, 6, 0, 3]))           # 점 수가 다름: 섞지 않음
	car.t = 1.15
	pv._process(1.0 / FPS)
	eq(pv.points, 3, "점 수가 다른 궤적과는 섞지 않고 지난 것")
	pv.queue_free()
	car.free()
	# 드라이버는 0.1 s마다 궤적을 내고 그동안 차가 그 위를 지나간다: 지나간 앞부분은 잘라 차 자리부터
	var cut: PackedFloat32Array = (load("res://scripts/race/plan_view.gd") as GDScript).call("trim_passed",
		PackedFloat32Array([0, 0, 2, 0.5, 0, 3, 1.0, 0, 4, 1.5, 0, 5]), Vector2(0.7, 0.05))
	eq(cut.size(), 9, "지나간 두 점 대신 차 자리 한 점")
	near(cut[0], 0.7, 1e-5, "차 자리(궤적 위로 내린 점)부터")
	near(cut[2], 3.4, 1e-5, "그 자리의 계획 속도(보간)")
	near(cut[3], 1.0, 1e-6, "다음 점은 그대로")


## 일시정지(같은 시각의 상태) 뒤 다시 달리면 차의 재생 시계가 곧바로 실시간으로 흐른다(전에는 멈춘 동안의 상태로 배속을
## 낮게 재서 느리게 출발했다가 따라잡음)
func test_car_clock_resumes_at_real_time() -> void:
	var c := Node3D.new()
	c.set_script(load("res://scripts/race/car_view.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(c)
	c._ready()
	var t := 0.0
	var prev := Time.get_ticks_usec()
	var ratios: Array = []
	for f in 96:
		OS.delay_msec(16)
		var now := Time.get_ticks_usec()
		var dt := (now - prev) / 1e6
		prev = now
		var running := f < 30 or f >= 66              # 0.5 s 달림, 0.6 s 멈춤, 다시 달림
		if running:
			t += dt
		var st := "running" if running else "paused"
		var tk := floorf(t / 0.025) * 0.025
		c.push({"x": 3.0 * tk, "y": 0.0, "yaw": 0.0, "v": 3.0, "vy": 0.0, "steer": 0.0, "wf": 3.0, "wr": 3.0}, tk, st)
		var before: float = c.clock_t()
		c._process(dt)
		if f >= 70 and f < 84:
			ratios.append((float(c.clock_t()) - before) / dt)
	var lo: float = ratios.min()
	check(lo > 0.6, "다시 달린 직후 재생 시계가 실시간 가까이 흐름(주기당 최소 %.2f)" % lo)
	c.queue_free()


## (12-01 관전 "버벅여") 학습 차 묶음(학습 쪽 시각 wt 0.35 s 간격)이 0~0.15 s 흔들려 오고 가끔 둘씩 몰려 와도 재생 시계는 화면
## 주기마다 벽시계와 거의 같은 빠르기로 흐르고(0.9~1.1배) 서지 않는다. PPO 갱신으로 끊기면 서고(끊긴 시간을 잼), 다음 묶음은 새 구간
func test_play_clock_smooth_under_jitter_and_pause() -> void:
	var clk := PlayClock.new()
	var rng := RandomNumberGenerator.new()
	rng.seed = 11
	var arrivals: Array = []
	for k in 60:
		var late := rng.randf_range(0.0, 0.15)
		if k % 9 == 4:
			late = 0.30                                # 몰려 옴: 다음 것과 거의 같이
		arrivals.append([200.0 + 0.35 * k + late, 1000.0 + 0.35 * k])
	arrivals.sort_custom(func(a, b): return a[0] < b[0])
	var ratios: Array = []
	var holds := 0
	var prev := -1.0
	var j := 0
	for n in int(21.0 * FPS):
		var w := 200.0 + float(n) / FPS
		clk.fake_wall = w
		while j < arrivals.size() and float(arrivals[j][0]) <= w:
			clk.push(float(arrivals[j][1]))
			j += 1
		var now := clk.advance(1.0 / FPS if n > 0 else 0.0)
		if n > int(3.0 * FPS) and prev >= 0.0:
			ratios.append((now - prev) * FPS)
			if now - prev < 1e-6:
				holds += 1
		prev = now
	eq(holds, 0, "흔들려 와도 서지 않음")
	check(ratios.min() >= 0.9 - 1e-6 and ratios.max() <= 1.1 + 1e-6, "빠르기 0.9~1.1배: %.3f ~ %.3f" % [ratios.min(), ratios.max()])
	check(clk.delay > 0.35 and clk.delay < 0.8, "지터 버퍼 = 간격 + 늦음(%.2f s)" % clk.delay)
	# 갱신 멈춤 10 s: 시계는 마지막 묶음 뒤 조금(외삽)에서 서고, 끊긴 시간이 늘어남
	var last := float(arrivals[-1][1])
	for n in int(10.0 * FPS):
		clk.fake_wall = 221.0 + float(n) / FPS
		clk.advance(1.0 / FPS)
	check(clk.now <= last + 0.15 + 1e-6, "끊긴 동안 마지막 묶음 뒤 조금에서 섬")
	check(clk.starved_for() > 9.0, "끊긴 시간(%.1f s)" % clk.starved_for())
	clk.fake_wall = 231.0
	check(clk.push(last + 12.0), "갱신 뒤 첫 묶음 = 새 구간")
	clk.advance(1.0 / FPS)
	check(clk.now <= last + 12.0 and clk.now > last + 11.0, "새 구간에서 다시 시작(%.2f)" % (clk.now - last))


## (12-01) 훈련 화면 숫자: 바뀌면 0.25 s에 새 값으로 굴러가고(한 방향, 끝은 정확히 새 값), 처음 값·없는 값은 바로
func test_num_roll_rolls_then_lands_exactly() -> void:
	var l := Label.new()
	(Engine.get_main_loop() as SceneTree).root.add_child(l)
	var fmt := func(x: float) -> String: return "u%d" % roundi(x)
	NumRoll.force = true
	NumRoll.show(l, 280, fmt)
	eq(l.text, "u280", "처음 값은 바로")
	NumRoll.show(l, 300, fmt)
	var tw: Tween = l.get_meta("roll_tw")
	check(tw != null and tw.is_valid(), "바뀌면 굴러감")
	var seen: Array = []
	for k in 6:
		tw.custom_step(0.05)
		seen.append(int(l.text.substr(1)))
	for k in range(1, seen.size()):
		check(seen[k] >= seen[k - 1], "한 방향으로: %s" % str(seen))
	check(seen[0] > 280 and seen[0] < 300, "중간 값을 지나감: %s" % str(seen))
	eq(l.text, "u300", "0.25 s 뒤 = 새 값 그대로")
	NumRoll.show(l, null, fmt)
	eq(l.text, "—", "없는 값은 바로 —")
	NumRoll.show(l, 5, fmt)
	eq(l.text, "u5", "없는 값 뒤의 첫 값은 바로")
	NumRoll.force = false
	l.queue_free()
