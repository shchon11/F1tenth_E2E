## 차 한 대: 기존 콘솔과 같은 glb(ROS 좌표: 뒤 차축 중심, x 앞, z 위)를 불러 시뮬 자세(무게중심)에 둔다.
## 서버 상태(40 Hz, 시뮬 시각 t)를 화면 주기(60 Hz)로 **보간**한다: 받은 상태를 버퍼에 두고, 재생 시계(시뮬 시각)가
## 가장 최근 상태보다 LAG만큼 뒤에서 벽시계 × 배속으로 흐른다. 배속은 최근 1 s 동안 받은 상태의 (시뮬 진행 / 벽시계)로
## 재고, 시계가 목표에서 벗어나면 천천히 당긴다(배속이 0.9~1.0에서 흔들려도 화면의 움직임은 일정).
## 일시정지면 배속 0 -> 마지막 상태에 멈춘다. 시각이 뒤로 가면(처음부터·새 세션) 버퍼를 비우고 바로 맞춘다.
##
## 바퀴와 차체(11-29 M3, 책임자 "시뮬에서 바퀴가 안 굴러가"):
## - glb의 바퀴 노드 넷(wheel_fl/fr/rl/rr)은 원점이 바퀴 중심(앞 x 0.3302, 뒤 0, 좌우 ±0.145, 높이 0.056)이고 축이
##   ROS y(좌우)다. 굴림 = 그 축으로 돌림, 조향 = ROS z(위)로 돌림(앞 둘만). 회전 중심이 바퀴 중심이라 덜컹거리지 않는다.
## - 굴리는 속도 = 서버가 보낸 바퀴 둘레 속도 ÷ 모델 바퀴 반지름(0.0587 m). 뒤 = 시뮬의 뒤축 회전체(omega_r x r_w):
##   급가속에서 헛돌고 제동에서 잠기는 것이 그대로 보인다. 앞 = 굴러가는 바퀴. 값이 없으면(옛 기록) 차 속도. 후진이면 반대로.
##   회전 각은 재생 시계(시뮬 시각)로 적분한다: 일시정지면 멈추고, 배속이면 그만큼 빨리 돈다.
## - 조향 = 상태의 `steer`(시뮬 상태 열 6: 서보를 지난 실제 앞바퀴 각, 명령이 아님).
## - 차체 = 시뮬의 롤·피치(스프링 위 질량) 그대로. 바퀴는 바닥에 남고 섀시·LiDAR만 무게중심을 축으로 기운다.
extends Node3D

const CAR_SCENE := "res://assets/models/f1tenth_car.glb"
const LR := 0.17145          # 무게중심 -> 뒤 차축 [m] (params.VehicleParams.lr)
const LAG := 0.06            # 재생 시계가 가장 최근 상태보다 뒤에 있는 양 [시뮬 s] (40 Hz 두 주기 남짓)
const WHEEL_R := 0.0587      # 모델 바퀴(고무) 반지름 [m]: glb 메시 지름 0.1174
const COG_Z := 0.074         # 차체가 기우는 축의 높이 [m] (params.VehicleParams.h의 실제 무게중심 높이)
const FRONT := ["wheel_fl", "wheel_fr"]
const REAR := ["wheel_rl", "wheel_rr"]

var steer := 0.0
var roll := 0.0
var pitch := 0.0
var spin_f := 0.0                  # 바퀴 회전 각 [rad] (앞 / 뒤)
var spin_r := 0.0
var wheel_speed_f := 0.0           # 바퀴 둘레 속도 [m/s] (앞 / 뒤) — 시험이 읽는다
var wheel_speed_r := 0.0
var vel_world := Vector3.ZERO      # 보간된 속도(Godot 좌표) — 카메라가 읽는다
var speed := 0.0
var contact_age := 99.0            # 마지막 접촉 뒤 지난 시간 [s] — 카메라·접촉 표시가 읽는다
var _has_target := false
var _wheels := {}            # 이름 -> [노드, 처음 basis]
var model: Node3D
var body: Node3D             # 섀시·LiDAR(롤·피치로 기움)
var _buf: Array = []         # [[t, x, y, yaw, steer, vx, vy, roll, pitch, wf, wr], ...] 시뮬 시각 순
var _clock := -1.0
var _rx: Array = []          # [[벽시계 s, 시뮬 t], ...] 최근 1 s 받은 기록(배속 재기)
var _rate := 0.0
var _running := false
## (M7-A 본선) 상대 차는 밝은 회색(디자인 A: 강조색 없음, 밝기로만 구분): 모형이 거의 검은색이라 곱하기로는 안 바뀌어
## 모든 재질에 회색 빛(emission)을 더한다. 0 = 그대로(내 차). 장면에 넣기 전에 정한다
var lift := 0.0
## (12-01 관전) 바깥 재생 시계: 있으면 상태 시각을 그 시계로 재생(배속을 재지 않음). ext_scale = 시뮬 초 / 재생 시계 초
## (학습 결정 0.1 s가 학습 쪽 0.35 s마다 오면 0.29): 바퀴 굴림·카메라가 읽는 속도를 화면에서 움직이는 빠르기에 맞춘다
var ext_clock: PlayClock
var ext_scale := 1.0


func _ready() -> void:
	if get_node_or_null("model") != null:      # 두 번 불려도(시험이 직접 부름) 한 번만 만든다
		return
	var holder := Node3D.new()
	holder.name = "model"
	# ROS(z 위) -> Godot(y 위): x축으로 -90°. 뒤 차축 원점을 무게중심 기준으로 LR만큼 뒤로.
	holder.transform = Transform3D(Basis(Vector3.RIGHT, -PI / 2.0), Vector3(-LR, 0, 0))
	add_child(holder)
	var packed: PackedScene = load(CAR_SCENE)
	if packed:
		model = packed.instantiate()
		holder.add_child(model)
		_fix_materials(model)
		for wn in FRONT + REAR:
			var w := model.find_child(wn, true, false) as Node3D
			if w:
				_wheels[wn] = [w, w.transform.basis]
				_add_blur(w)
		_split_body()
	else:   # 모델이 없으면 임시 상자
		var mi := MeshInstance3D.new()
		var bm := BoxMesh.new()
		bm.size = Vector3(0.58, 0.31, 0.12)
		mi.mesh = bm
		mi.position = Vector3(LR, 0, 0.08)
		holder.add_child(mi)


## 차 모형의 바닥 위 외곽(위에서 본 사각형): 시뮬 차 틀(무게중심 원점, x 앞, y 왼쪽) [m]. glb의 메시 전부(차체 + 곧은
## 바퀴)의 AABB를 이 노드가 모형을 놓는 변환(holder: ROS -> Godot, 뒤 차축 -> 무게중심)으로 옮겨 잰다. 한 번 재고 기억.
## 11-29 측정: x −0.242 ~ +0.314 (길이 0.556, 가운데가 무게중심보다 0.036 앞), y ±0.170 (폭 0.341, 바퀴 허브까지).
## 학습 묶음 머리의 차 크기(0.58 × 0.31, 시뮬 충돌 상자)와 다르다: 학습 화면의 실루엣(FleetView)은 이 값을 쓴다.
static var _foot := Rect2()


static func model_footprint() -> Rect2:
	if _foot.has_area():
		return _foot
	var packed: PackedScene = load(CAR_SCENE)
	if packed == null:
		_foot = Rect2(-0.29, -0.155, 0.58, 0.31)          # 모형이 없으면 임시 상자와 같은 크기
		return _foot
	var inst := packed.instantiate()
	var holder := Transform3D(Basis(Vector3.RIGHT, -PI / 2.0), Vector3(-LR, 0, 0))
	var lo := Vector2(INF, INF)
	var hi := Vector2(-INF, -INF)
	var stack: Array = [[inst, holder]]
	while not stack.is_empty():
		var it: Array = stack.pop_back()
		var n: Node = it[0]
		var tf: Transform3D = it[1]
		if n is MeshInstance3D and (n as MeshInstance3D).mesh != null:
			var a := (n as MeshInstance3D).mesh.get_aabb()
			for i in 8:
				var p := tf * a.get_endpoint(i)            # Godot 차 틀: x 앞, z 오른쪽
				var q := Vector2(p.x, -p.z)
				lo = lo.min(q)
				hi = hi.max(q)
		for c in n.get_children():
			stack.append([c, tf * (c as Node3D).transform if c is Node3D else tf])
	inst.free()
	_foot = Rect2(lo, hi - lo) if hi.x > lo.x else Rect2(-0.29, -0.155, 0.58, 0.31)
	return _foot


## 빨리 도는 바퀴의 흐림: 바퀴 메시의 반투명 사본 BLUR_N개를 바퀴 노드 아래에 두고, 이 화면 주기에 돈 각(Δ)을
## 나눠 그 앞 자리들에 놓는다(셔터가 열린 동안 쓸고 지나간 자리). 한 주기에 BLUR_FROM rad보다 덜 돌면 숨긴다.
## 없으면 휠 살(5쌍)·타이어 돌기(26개)가 화면 주기와 맞물려 거꾸로 천천히 도는 것처럼 보인다(수레바퀴 착시, 11-29 연속 캡처).
const BLUR_N := 3
const BLUR_FROM := 0.30
const BLUR_ALPHA := 0.38
var _blur := {}              # 바퀴 노드 -> [사본 Node3D, ...]


func _add_blur(w: Node3D) -> void:
	var ghosts: Array = []
	for k in BLUR_N:
		var g := Node3D.new()
		g.name = "blur_%d" % k
		g.visible = false
		for c in w.get_children():
			if c is MeshInstance3D:
				var src := c as MeshInstance3D
				var mi := MeshInstance3D.new()
				mi.mesh = src.mesh
				mi.transform = src.transform
				mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
				for s in src.mesh.get_surface_count():
					var m := src.get_surface_override_material(s)
					if m == null:
						m = src.mesh.surface_get_material(s)
					if m is StandardMaterial3D:
						var gm := (m as StandardMaterial3D).duplicate() as StandardMaterial3D
						gm.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
						gm.albedo_color = Color(gm.albedo_color, BLUR_ALPHA)
						mi.set_surface_override_material(s, gm)
				g.add_child(mi)
		w.add_child(g)
		ghosts.append(g)
	_blur[w] = ghosts


func _set_blur(w: Node3D, sweep: float) -> void:
	var on := absf(sweep) >= BLUR_FROM
	var ghosts: Array = _blur.get(w, [])
	for k in ghosts.size():
		var g: Node3D = ghosts[k]
		g.visible = on
		if on:
			g.transform.basis = Basis(Vector3(0, 1, 0), -sweep * float(k + 1) / float(BLUR_N + 1))


## 바퀴가 아닌 노드(섀시 7개 + LiDAR)를 무게중심(뒤 차축 앞 LR, 높이 COG_Z)에 둔 "body" 아래로 옮긴다.
func _split_body() -> void:
	body = Node3D.new()
	body.name = "body"
	var pivot := Vector3(LR, 0.0, COG_Z)
	body.position = pivot
	var keep: Array = []
	for c in model.get_children():
		if c is Node3D and not String(c.name) in FRONT + REAR:
			keep.append(c)
	model.add_child(body)
	for c in keep:
		var n := c as Node3D
		var tf := n.transform
		model.remove_child(n)
		n.owner = null
		body.add_child(n)
		n.transform = Transform3D(tf.basis, tf.origin - pivot)


## glb의 정점 색을 바탕색으로 쓰게 한다(콘솔 렌더러와 같은 모양).
func _fix_materials(n: Node) -> void:
	if n is MeshInstance3D:
		var mi := n as MeshInstance3D
		for s in mi.mesh.get_surface_count():
			var m := mi.mesh.surface_get_material(s)
			if m is StandardMaterial3D:
				var sm := (m as StandardMaterial3D).duplicate() as StandardMaterial3D
				sm.vertex_color_use_as_albedo = true
				sm.vertex_color_is_srgb = true
				if lift > 0.0:
					sm.emission_enabled = true
					sm.emission = Color(lift, lift, lift * 1.02)
					sm.emission_energy_multiplier = 1.0
				mi.set_surface_override_material(s, sm)
	for c in n.get_children():
		_fix_materials(c)


## 바로 그 자세에 둔다(메뉴·준비·차고 화면의 서 있는 차). 바퀴는 멈춤, 차체는 수평.
func set_state(car: Dictionary) -> void:
	_buf.clear()
	_rx.clear()
	_clock = -1.0
	transform = Geo.pose_transform(car.x, car.y, car.yaw)
	steer = float(car.get("steer", 0.0))
	roll = float(car.get("roll", 0.0))
	pitch = float(car.get("pitch", 0.0))
	wheel_speed_f = 0.0
	wheel_speed_r = 0.0
	vel_world = Vector3.ZERO
	speed = 0.0
	_has_target = true
	for wn in _wheels:
		_set_blur(_wheels[wn][0], 0.0)
	_wheels_apply()


## 서 있는 차의 앞바퀴만 돌린다(차고 조향 갈래: 왼쪽 끝까지 꺾은 모습).
func set_static_steer(a: float) -> void:
	steer = a
	_wheels_apply()


## 주행 상태 한 장(시뮬 시각 t). 버퍼에 넣고, 화면 주기마다 보간해서 그린다.
func push(car: Dictionary, t: float, status: String) -> void:
	var now := Time.get_ticks_usec() / 1e6
	var jump := 0.5 if ext_clock == null else 3.0          # 관전(묶음 간격 0.35 s 안팎)은 3 s 넘게 끊겨야 새로
	if not _buf.is_empty() and (t < float(_buf[-1][0]) - 1e-6 or t > float(_buf[-1][0]) + jump):
		# 처음부터 / 새 세션 / 다시 보기에서 앞뒤로 건너뜀. 앞으로 건너뛴 것도 끊는다: 그대로 두면 배속 재기(최근 1 s)가
		# 건너뛴 시간을 배속으로 읽어 1 s 동안 3배 넘게 달리고, 재생 시계가 최신 상태에 걸려 40 Hz 계단으로 움직였다
		# (11-29 다시 보기 연속 캡처: 바퀴·차가 1 ms / 24 ms / 24 ms로 끊겨 움직임)
		_buf.clear()
		_rx.clear()
		_clock = -1.0
		_rate = 0.0
	if bool(car.get("contact", false)):
		contact_age = 0.0
	var yaw := float(car.yaw)
	var v := float(car.get("v", 0.0))
	var vy := float(car.get("vy", 0.0))
	var vx_w := v * cos(yaw) - vy * sin(yaw)
	var vy_w := v * sin(yaw) + vy * cos(yaw)
	var row := [t, float(car.x), float(car.y), yaw, float(car.get("steer", 0.0)), vx_w, vy_w,
		_num(car.get("roll"), 0.0), _num(car.get("pitch"), 0.0), _num(car.get("wf"), v), _num(car.get("wr"), v)]
	if not _buf.is_empty() and absf(t - float(_buf[-1][0])) < 1e-6:
		_buf[-1] = row
	else:
		_buf.append(row)
	while _buf.size() > 40:
		_buf.pop_front()
	var was := _running
	_running = status == "running"
	if _running and not was:
		# 출발·계속(12-01): 멈춰 있던 동안의 상태(같은 시각)로 배속을 재면 1 s 동안 배속이 낮게 나와 차가 느리게 출발했다가
		# 뒤처진 만큼 빨리 따라잡았다(출발·일시정지 뒤 덜컥임). 달리기 시작한 때부터 다시 잰다(그 전에는 실시간으로 봄)
		_rx.clear()
		_rate = 0.0
	if _running:
		_rx.append([now, t])
	while _rx.size() > 2 and now - float(_rx[0][0]) > 1.0:
		_rx.pop_front()
	if not _has_target:
		_has_target = true


## 지금 그린 자세의 시뮬 시각(재생 시계). 아직 없으면 −1. 궤적(plan_view)이 같은 시각의 것을 그리려고 읽는다
func clock_t() -> float:
	return _clock


## 숫자면 그 값, 없거나 NaN(옛 기록)이면 대신 값.
static func _num(x: Variant, fallback: float) -> float:
	if x == null or not (x is float or x is int):
		return fallback
	var f := float(x)
	return fallback if is_nan(f) else f


func _process(dt: float) -> void:
	contact_age += dt
	if not _has_target or _buf.is_empty():
		return
	var newest := float(_buf[-1][0])
	var before := _clock
	var ahead := 0.0
	if ext_clock != null:
		# (12-01 관전) 바깥 재생 시계(학습 차 전부와 같은 시계, 묶음 시각 wt): 그 시각 그대로. 가장 최근 상태 뒤로는 시계가
		# 허락한 만큼(늦은 묶음) 마지막 두 상태의 빠르기로 앞으로
		_clock = ext_clock.sample()
		ahead = maxf(0.0, _clock - newest)
	else:
		var goal := newest - LAG
		# 배속: 최근 1 s 동안 받은 상태의 시뮬 진행 / 벽시계
		var r := 0.0
		if _running:
			r = 1.0                     # 잴 만큼 받기 전(시작·건너뛴 직후 0.15 s)에는 실시간으로 본다
			var dw := float(_rx[-1][0]) - float(_rx[0][0]) if _rx.size() >= 2 else 0.0
			if dw > 0.15:
				r = clampf((float(_rx[-1][1]) - float(_rx[0][1])) / dw, 0.0, 8.0)
		_rate = r if _rate == 0.0 else lerpf(_rate, r, 1.0 - exp(-dt / 0.5))
		if _clock < 0.0 or absf(goal - _clock) > 0.5:
			_clock = goal
		else:
			_clock += dt * _rate
			_clock += (goal - _clock) * (1.0 - exp(-dt / 0.4))     # 천천히 당김
		_clock = minf(_clock, newest)
	var s := _sample(minf(_clock, newest))
	if ahead > 0.0 and _buf.size() >= 2:
		var p: Array = _buf[-2]
		var q: Array = _buf[-1]
		var k := ahead / maxf(float(q[0]) - float(p[0]), 1e-6)
		s[0] += (float(q[1]) - float(p[1])) * k
		s[1] += (float(q[2]) - float(p[2])) * k
		s[2] += wrapf(float(q[3]) - float(p[3]), -PI, PI) * k
	transform = Geo.pose_transform(s[0], s[1], s[2])
	steer = s[3]
	vel_world = Geo.to_godot(s[4], s[5], 0.0) * ext_scale
	speed = Vector2(s[4], s[5]).length()
	roll = s[6]
	pitch = s[7]
	wheel_speed_f = s[8]
	wheel_speed_r = s[9]
	# 바퀴 회전: 이 화면 주기에 흐른 시뮬 시간만큼(시계가 튄 주기·뒤로 간 주기는 돌리지 않는다)
	var dsim := _clock - before
	var sweep_f := 0.0
	var sweep_r := 0.0
	if before >= 0.0 and dsim > 0.0 and dsim < 0.25:
		sweep_f = wheel_speed_f / WHEEL_R * dsim * ext_scale
		sweep_r = wheel_speed_r / WHEEL_R * dsim * ext_scale
		spin_f = fposmod(spin_f + sweep_f, TAU)
		spin_r = fposmod(spin_r + sweep_r, TAU)
	for wn in _wheels:
		_set_blur(_wheels[wn][0], sweep_f if wn in FRONT else sweep_r)
	_wheels_apply()


## 시뮬 시각 t의 [x, y, yaw, steer, vx, vy, roll, pitch, wf, wr] (양옆 상태 사이 선형, 각은 짧은 쪽으로)
func _sample(t: float) -> Array:
	var n := _buf.size()
	if n == 1 or t <= float(_buf[0][0]):
		return (_buf[0] as Array).slice(1)
	for i in range(n - 1, 0, -1):
		var a: Array = _buf[i - 1]
		var b: Array = _buf[i]
		if t >= float(a[0]):
			var f := clampf((t - float(a[0])) / maxf(float(b[0]) - float(a[0]), 1e-6), 0.0, 1.0)
			var out: Array = []
			for k in range(1, a.size()):
				out.append(lerp_angle(a[k], b[k], f) if k == 3 else lerpf(a[k], b[k], f))
			return out
	return (_buf[-1] as Array).slice(1)


func _wheels_apply() -> void:
	for wn in _wheels:
		var w: Node3D = _wheels[wn][0]
		var front: bool = wn in FRONT
		var b := Basis(Vector3(0, 1, 0), spin_f if front else spin_r)      # 굴림: 바퀴 축(ROS y)
		if front:
			b = Basis(Vector3(0, 0, 1), steer) * b                          # 조향: 위 축(ROS z)
		w.transform.basis = b * _wheels[wn][1]
	if body != null:
		# 롤: 앞 축(ROS x) +이면 오른쪽이 내려감(왼쪽 선회의 바깥). 피치: 옆 축(ROS y) +이면 앞이 내려감(제동)
		body.transform.basis = Basis(Vector3(0, 1, 0), pitch) * Basis(Vector3(1, 0, 0), roll)
