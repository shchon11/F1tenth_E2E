extends TestCase
## 차 그림(11-29, 책임자 "시뮬에서 바퀴가 안 굴러가"): 네 바퀴가 바퀴 둘레 속도로 구르고(후진이면 반대), 앞바퀴만 실제
## 조향각만큼 꺾이고, 회전 중심이 바퀴 중심에 있고(덜컹거림 없음), 차체만 롤·피치로 기운다.


func _car() -> Node3D:
	var c := Node3D.new()
	c.set_script(load("res://scripts/race/car_view.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(c)
	c._ready()                       # 시험 실행기 안에서는 _ready가 미뤄진다(두 번 불려도 한 번만 만든다)
	c.set_meta("feed", {})
	return c


## 상태 40 Hz를 화면 60 Hz 사이사이에 넣는다(주행과 같게: 재생 시계는 최신 상태를 따라 흐른다)
func _feed(c: Node3D, v: float, wr: float, steer: float, roll: float = 0.0, pitch: float = 0.0) -> void:
	c.set_meta("feed", {"v": v, "wr": wr, "steer": steer, "roll": roll, "pitch": pitch, "k": 0})
	for k in 8:
		_push_next(c)


func _push_next(c: Node3D) -> void:
	var f: Dictionary = c.get_meta("feed")
	var k: int = f.k
	var t := k * 0.025
	c.push({"x": f.v * t, "y": 0.0, "yaw": 0.0, "v": f.v, "vy": 0.0, "steer": f.steer, "roll": f.roll, "pitch": f.pitch,
		"wf": f.v, "wr": f.wr}, t, "running")
	f.k = k + 1


## 한 화면 주기(상태 하나를 더 받고): 재생 시계가 흐른 시뮬 시간과 그동안 돈 각
func _frame(c: Node3D) -> Array:
	_push_next(c)
	var clock0: float = c.get("_clock")
	var f0: float = c.spin_f
	var r0: float = c.spin_r
	c._process(1.0 / 60.0)
	var dsim: float = float(c.get("_clock")) - clock0
	return [dsim, wrapf(c.spin_f - f0, -PI, PI), wrapf(c.spin_r - r0, -PI, PI)]


func test_wheel_nodes_pivot_at_wheel_centres() -> void:
	var c := _car()
	var wheels: Dictionary = c.get("_wheels")
	eq(wheels.size(), 4, "바퀴 노드 넷(glb의 wheel_fl/fr/rl/rr)")
	var want := {"wheel_fl": Vector3(0.3302, 0.145, 0.056), "wheel_fr": Vector3(0.3302, -0.145, 0.056),
		"wheel_rl": Vector3(0.0, 0.145, 0.056), "wheel_rr": Vector3(0.0, -0.145, 0.056)}
	_feed(c, 3.0, 3.0, 0.3)
	for k in 30:
		c._process(1.0 / 60.0)
	for wn in want:
		var w: Node3D = wheels[wn][0]
		check(w.transform.origin.distance_to(want[wn]) < 1e-4, "%s 회전 중심 = 바퀴 중심(돌려도 그대로): %s" % [wn, w.transform.origin])
	check(c.body != null and c.body.get_child_count() == 8, "섀시 7 + LiDAR가 차체 노드 아래(바퀴 제외)")
	c.queue_free()


func test_wheels_roll_at_wheel_speed_and_reverse() -> void:
	var c := _car()
	_feed(c, 4.0, 4.0, 0.0)
	c._process(1.0 / 60.0)
	var got := 0
	for k in 20:
		var r := _frame(c)
		if float(r[0]) > 1e-4:
			got += 1
			near(float(r[2]), 4.0 / 0.0587 * float(r[0]), 1e-3, "뒤바퀴 각 = 둘레 속도 / 반지름 × 시뮬 시간")
			near(float(r[1]), 4.0 / 0.0587 * float(r[0]), 1e-3, "앞바퀴도 같은 속도")
	check(got > 5, "재생 시계가 흐름(%d 주기)" % got)
	c.queue_free()
	var b := _car()
	_feed(b, -1.5, -1.5, 0.0)
	b._process(1.0 / 60.0)
	var neg := 0
	for k in 20:
		var r := _frame(b)
		if float(r[0]) > 1e-4:
			check(float(r[2]) < 0.0, "후진이면 반대로 구름")
			neg += 1
	check(neg > 5, "후진 주기")
	b.queue_free()


func test_wheelspin_shows_rear_faster_than_front() -> void:
	var c := _car()
	_feed(c, 2.0, 5.0, 0.0)        # 급가속: 뒤축이 차보다 빨리 돎(시뮬 omega_r)
	c._process(1.0 / 60.0)
	var r := _frame(c)
	check(float(r[0]) > 0.0 and absf(float(r[2])) > 2.0 * absf(float(r[1])), "헛도는 뒤바퀴가 앞바퀴보다 빨리 돎")
	c.queue_free()


func test_front_steer_only_and_body_attitude() -> void:
	var c := _car()
	_feed(c, 0.0, 0.0, 0.35, 0.02, -0.015)
	for k in 30:
		c._process(1.0 / 60.0)
	var wheels: Dictionary = c.get("_wheels")
	var fl: Node3D = wheels["wheel_fl"][0]
	var rl: Node3D = wheels["wheel_rl"][0]
	var fwd := fl.transform.basis.x
	near(atan2(fwd.y, fwd.x), 0.35, 1e-3, "앞바퀴 = 실제 조향각(왼쪽 +)")
	var rfwd := rl.transform.basis.x
	near(atan2(rfwd.y, rfwd.x), 0.0, 1e-3, "뒤바퀴는 꺾이지 않음")
	var bb: Basis = c.body.transform.basis
	near(bb.x.y, 0.0, 1e-6, "차체 요 없음")
	near(-bb.z.y, sin(0.02), 1e-5, "롤 +이면 위 축이 오른쪽(-y)으로 = 오른쪽이 내려감(왼쪽 선회의 바깥)")
	near(bb.x.z, -sin(-0.015), 1e-4, "피치 -(가속 때 뒤로 앉음)이면 앞(+x)이 올라감")
	near(wheels["wheel_fl"][0].transform.origin.z, 0.056, 1e-6, "바퀴는 바닥에 남음(차체만 기움)")
	c.set_state({"x": 0.0, "y": 0.0, "yaw": 0.0, "steer": 0.0})
	near(c.body.transform.basis.x.z, 0.0, 1e-6, "서 있는 차는 수평")
	c.queue_free()


## 다시 보기처럼(40 Hz 기록을 60 Hz 화면 시계로 꺼내 넣음) 앞으로 2 s 건너뛰어도 재생 시계가 고르게 흐른다(11-29: 건너뛴 뒤
## 1 s 동안 배속을 3배로 잘못 재서 시계가 40 Hz 계단으로 움직였다 -> 바퀴·차가 1 / 24 / 24 ms로 끊김)
func test_replay_forward_seek_stays_smooth() -> void:
	var c := _car()
	var t := 2.0
	var fi := 0
	var last := -1.0
	var prev_clock := -1.0
	var steps: Array = []
	var prev_w := Time.get_ticks_usec()
	for f in 70:
		OS.delay_msec(16)
		var now := Time.get_ticks_usec()
		var dt := (now - prev_w) / 1e6
		prev_w = now
		t += dt
		if f == 30:
			t += 2.0                         # 다시 보기에서 앞으로 건너뜀
		var i := int(floor(t / 0.025))
		if float(i) * 0.025 != last:
			last = float(i) * 0.025
			c.push({"x": 3.0 * last, "y": 0.0, "yaw": 0.0, "v": 3.0, "vy": 0.0, "steer": 0.0, "wf": 3.0, "wr": 3.0}, last, "running")
		c._process(dt)
		var ck: float = c.get("_clock")
		if f >= 34:
			steps.append((ck - prev_clock) / dt)
		prev_clock = ck
	var lo: float = steps.min()
	var hi: float = steps.max()
	check(lo > 0.5 and hi < 1.6, "건너뛴 뒤 재생 시계가 화면 시계와 비슷하게 흐름(주기당 비율 %.2f~%.2f)" % [lo, hi])
	c.queue_free()
