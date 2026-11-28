## 차 한 대: 기존 콘솔과 같은 glb(ROS 좌표: 뒤 차축 중심, x 앞, z 위)를 불러 시뮬 자세(무게중심)에 둔다.
## 서버 상태(40 Hz, 시뮬 시각 t)를 화면 주기(60 Hz)로 **보간**한다: 받은 상태를 버퍼에 두고, 재생 시계(시뮬 시각)가
## 가장 최근 상태보다 LAG만큼 뒤에서 벽시계 × 배속으로 흐른다. 배속은 최근 1 s 동안 받은 상태의 (시뮬 진행 / 벽시계)로
## 재고, 시계가 목표에서 벗어나면 천천히 당긴다(배속이 0.9~1.0에서 흔들려도 화면의 움직임은 일정).
## 일시정지면 배속 0 -> 마지막 상태에 멈춘다. 시각이 뒤로 가면(처음부터·새 세션) 버퍼를 비우고 바로 맞춘다.
extends Node3D

const CAR_SCENE := "res://assets/models/f1tenth_car.glb"
const LR := 0.17145          # 무게중심 -> 뒤 차축 [m] (params.VehicleParams.lr)
const LAG := 0.06            # 재생 시계가 가장 최근 상태보다 뒤에 있는 양 [시뮬 s] (40 Hz 두 주기 남짓)

var steer := 0.0
var vel_world := Vector3.ZERO      # 보간된 속도(Godot 좌표) — 카메라가 읽는다
var speed := 0.0
var contact_age := 99.0            # 마지막 접촉 뒤 지난 시간 [s] — 카메라·접촉 표시가 읽는다
var _has_target := false
var _wheels := {}            # 이름 -> [노드, 처음 basis]
var model: Node3D
var _buf: Array = []         # [[t, x, y, yaw, steer, vx, vy], ...] 시뮬 시각 순
var _clock := -1.0
var _rx: Array = []          # [[벽시계 s, 시뮬 t], ...] 최근 1 s 받은 기록(배속 재기)
var _rate := 0.0
var _running := false


func _ready() -> void:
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
		for wn in ["wheel_fl", "wheel_fr"]:
			var w := model.find_child(wn, true, false) as Node3D
			if w:
				_wheels[wn] = [w, w.transform.basis]
	else:   # 모델이 없으면 임시 상자
		var mi := MeshInstance3D.new()
		var bm := BoxMesh.new()
		bm.size = Vector3(0.58, 0.31, 0.12)
		mi.mesh = bm
		mi.position = Vector3(LR, 0, 0.08)
		holder.add_child(mi)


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
				mi.set_surface_override_material(s, sm)
	for c in n.get_children():
		_fix_materials(c)


## 바로 그 자세에 둔다(메뉴·준비 화면의 서 있는 차).
func set_state(car: Dictionary) -> void:
	_buf.clear()
	_rx.clear()
	_clock = -1.0
	transform = Geo.pose_transform(car.x, car.y, car.yaw)
	steer = float(car.get("steer", 0.0))
	vel_world = Vector3.ZERO
	speed = 0.0
	_has_target = true
	_wheels_apply()


## 주행 상태 한 장(시뮬 시각 t). 버퍼에 넣고, 화면 주기마다 보간해서 그린다.
func push(car: Dictionary, t: float, status: String) -> void:
	var now := Time.get_ticks_usec() / 1e6
	if not _buf.is_empty() and t < float(_buf[-1][0]) - 1e-6:
		_buf.clear()          # 처음부터 / 새 세션
		_rx.clear()
		_clock = -1.0
	if bool(car.get("contact", false)):
		contact_age = 0.0
	var yaw := float(car.yaw)
	var v := float(car.get("v", 0.0))
	var vy := float(car.get("vy", 0.0))
	var vx_w := v * cos(yaw) - vy * sin(yaw)
	var vy_w := v * sin(yaw) + vy * cos(yaw)
	var row := [t, float(car.x), float(car.y), yaw, float(car.get("steer", 0.0)), vx_w, vy_w]
	if not _buf.is_empty() and absf(t - float(_buf[-1][0])) < 1e-6:
		_buf[-1] = row
	else:
		_buf.append(row)
	while _buf.size() > 40:
		_buf.pop_front()
	_running = status == "running"
	_rx.append([now, t])
	while _rx.size() > 2 and now - float(_rx[0][0]) > 1.0:
		_rx.pop_front()
	if not _has_target:
		_has_target = true


func _process(dt: float) -> void:
	contact_age += dt
	if not _has_target or _buf.is_empty():
		return
	var newest := float(_buf[-1][0])
	var goal := newest - LAG
	# 배속: 최근 1 s 동안 받은 상태의 시뮬 진행 / 벽시계
	var r := 0.0
	if _running and _rx.size() >= 2:
		var dw := float(_rx[-1][0]) - float(_rx[0][0])
		if dw > 0.15:
			r = clampf((float(_rx[-1][1]) - float(_rx[0][1])) / dw, 0.0, 8.0)
	_rate = r if _rate == 0.0 else lerpf(_rate, r, 1.0 - exp(-dt / 0.5))
	if _clock < 0.0 or absf(goal - _clock) > 0.5:
		_clock = goal
	else:
		_clock += dt * _rate
		_clock += (goal - _clock) * (1.0 - exp(-dt / 0.4))     # 천천히 당김
	_clock = minf(_clock, newest)
	var s := _sample(_clock)
	transform = Geo.pose_transform(s[0], s[1], s[2])
	steer = s[3]
	vel_world = Geo.to_godot(s[4], s[5], 0.0)
	speed = Vector2(s[4], s[5]).length()
	_wheels_apply()


## 시뮬 시각 t의 [x, y, yaw, steer, vx, vy] (양옆 상태 사이 선형, 각은 짧은 쪽으로)
func _sample(t: float) -> Array:
	var n := _buf.size()
	if n == 1 or t <= float(_buf[0][0]):
		var a: Array = _buf[0]
		return [a[1], a[2], a[3], a[4], a[5], a[6]]
	for i in range(n - 1, 0, -1):
		var a: Array = _buf[i - 1]
		var b: Array = _buf[i]
		if t >= float(a[0]):
			var f := clampf((t - float(a[0])) / maxf(float(b[0]) - float(a[0]), 1e-6), 0.0, 1.0)
			return [lerpf(a[1], b[1], f), lerpf(a[2], b[2], f), lerp_angle(a[3], b[3], f), lerpf(a[4], b[4], f),
				lerpf(a[5], b[5], f), lerpf(a[6], b[6], f)]
	var z: Array = _buf[-1]
	return [z[1], z[2], z[3], z[4], z[5], z[6]]


func _wheels_apply() -> void:
	for wn in _wheels:
		var w: Node3D = _wheels[wn][0]
		w.transform.basis = Basis(Vector3(0, 0, 1), steer) * _wheels[wn][1]
