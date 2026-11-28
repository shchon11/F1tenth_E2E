## 카메라. 주행 중 시점 셋(전환 키 하나, 고른 것은 Prefs에 저장):
##   follow(기본) 방위 고정 따라가기 — 카메라 방향(요)은 세계 기준으로 고정, 비스듬히 내려다보는 높은 자리에서 차의
##           위치만 따라간다. 화면이 돌지 않는다. 진행 방향으로 살짝 앞을 보는 오프셋은 저역 통과(0.6 s).
##   full    코스 전체가 들어오는 고정 카메라(준비·결과 화면 구도와 같은 비스듬한 조감, 가운데 정렬).
##   chase   추격 — 방향은 차의 헤딩이 아니라 저역 통과한 진행 방향(속도 벡터, 시간 상수 0.6 s) + 요 속도 상한.
##           롤·피치는 따라가지 않고, 저속(1 m/s 미만)·접촉 직후 0.8 s는 방향을 붙잡는다.
## 메뉴용(순환에 안 들어감): show(서 있는 차) / overview(코스 조감, 왼쪽 기둥을 비켜 오른쪽에) / top(바로 위, 정사영).
## 시점이 바뀌면 순간 이동하지 않고 0.4 s 동안 앞 자리에서 새 자리로 옮겨 간다(위치·방향·시야각 보간).
## 위치는 임계 감쇠 스프링 + 목표 속도 앞먹임(일정 속도에서 뒤처짐 없음, 충돌로 차가 멈출 때만 부드럽게 따라 멈춤).
extends Camera3D

const MODES := ["follow", "full", "chase"]          # 주행 중 순환
const MENU_MODES := ["show", "overview", "top", "plan", "result", "wheel"]
# wheel: 확인용(자동 흐름의 {"camera": "wheel"}). 차 옆 0.8 m, 바퀴 높이에서 차에 붙어 따라간다(지연 없음) -> 연속 캡처에서
# 바퀴 굴림·조향·차체 기울기만 움직여 보인다.
const BLEND_S := 0.4
# 따라가기: 차가 화면 높이의 약 8 %가 되는 거리(시험 캡처로 확인)
const FOLLOW_DIST := 5.6
const FOLLOW_PITCH := 0.92          # 내려다보는 각 [rad] (약 53°)
const FOLLOW_FOV := 50.0
const LOOK_AHEAD_S := 0.16          # 앞보기 = 속도 × 0.16 s, 최대 1.4 m
const LOOK_AHEAD_MAX := 1.4
const LOOK_TAU := 0.6
const SPRING_W := 9.0               # 위치 스프링 고유 진동수 [rad/s]
# 추격
const CHASE_BACK := 2.4
const CHASE_UP := 1.25
const CHASE_TAU := 0.6
const CHASE_MAX_YAW_RATE := 1.4     # [rad/s]

var mode := "follow"
var follow: Node3D                  # car_view (보간된 자세, vel_world, speed, contact_age)
var track_rect := Rect2(0, 0, 10, 10)
var orbit_yaw := 0.9
var orbit_pitch := 0.75
var orbit_dist := 4.5

var _azimuth := Vector3(0, 0, -1)   # 따라가기 카메라가 보는 수평 방향(Godot 좌표)
var _focus := Vector3.ZERO          # 스프링 상태(위치, 속도)
var _focus_v := Vector3.ZERO
var _look := Vector3.ZERO           # 저역 통과한 앞보기 오프셋
var _heading := 0.0                 # 추격의 저역 통과 진행 방향(Godot rotation.y 기준)
var _snap := true                   # 다음 프레임에 상태를 목표로 바로 맞춤
var _blend_t := 1.0
var _from := Transform3D()
var _from_fov := 50.0
var _prev_target_focus := Vector3.ZERO


func set_track_rect(r: Rect2) -> void:
	track_rect = r
	# 긴 축이 화면 가로에 눕도록: 코스가 시뮬 y로 길면 카메라는 시뮬 +x 쪽을 본다(그 반대도)
	if r.size.y > r.size.x:
		_azimuth = Vector3(1, 0, 0)               # 시뮬 +x = Godot +x
	else:
		_azimuth = Vector3(0, 0, -1)              # 시뮬 +y = Godot -z
	_snap = true


func set_mode(m: String, instant: bool = false) -> void:
	var nm := m if (m in MODES or m in MENU_MODES) else "follow"
	var was := mode
	mode = nm
	if instant or not is_inside_tree() or projection == PROJECTION_ORTHOGONAL or nm in ["top", "plan"]:
		_blend_t = 1.0
		_snap = true
	elif was != nm:
		_from = global_transform
		_from_fov = fov
		_blend_t = 0.0
	if nm in ["follow", "chase"] and was != nm:
		_snap = true
	if nm == "result" and was != nm:
		orbit_yaw = 0.9
	_apply_static()


func next_mode() -> String:
	set_mode(MODES[(maxi(MODES.find(mode), 0) + 1) % MODES.size()] if mode in MODES else "follow")
	return mode


## 차가 없는 고정 구도(전체·조감·위)는 여기서 바로 정한다.
## plan: 바로 위(정사영), 왼쪽 기둥(x 0~700)을 비켜 오른쪽 영역(x 720~1880, y 70~1130)에 코스를 맞춘다. 코스가 시뮬 y로
## 길면 90° 돌려 긴 축을 화면 가로로(편집·바퀴 기록 화면).
func _apply_static() -> void:
	if mode == "plan":
		projection = PROJECTION_ORTHOGONAL
		var rot := track_rect.size.y > track_rect.size.x * 1.1
		var w := track_rect.size.y if rot else track_rect.size.x
		var h := track_rect.size.x if rot else track_rect.size.y
		var area := Vector2(1160.0, 1060.0)
		size = maxf(h * 1200.0 / area.y, w * 1200.0 / area.x) * 1.06
		var px := size / 1200.0                     # 화면 1 px의 m
		var c := track_rect.get_center()
		var shift := (1300.0 - 960.0) * px          # 영역 가운데(1300)가 코스 가운데에 오도록 카메라를 왼쪽으로
		var basis := Basis.from_euler(Vector3(-PI / 2.0, 0, 0))
		if rot:
			basis = Basis(Vector3.UP, -PI / 2.0) * basis
		var right := basis.x
		var eye := Geo.to_godot(c.x, c.y, 30.0) - right * shift
		global_transform = Transform3D(basis, eye)
		near = 0.1
		far = 100.0
		return
	if mode == "top":
		projection = PROJECTION_ORTHOGONAL
		var vp := get_viewport().get_visible_rect().size if is_inside_tree() else Vector2(1920, 1200)
		var aspect := vp.x / maxf(vp.y, 1.0)
		size = maxf(track_rect.size.y, track_rect.size.x / aspect) * 1.12
		var c := track_rect.get_center()
		global_transform = Transform3D(Basis.from_euler(Vector3(-PI / 2.0, 0, 0)), Geo.to_godot(c.x, c.y, 30.0))
		near = 0.1
		far = 100.0
		return
	projection = PROJECTION_PERSPECTIVE


func _static_target(m: String) -> Array:
	# 코스의 긴 축이 화면 가로에 눕게(따라가기와 같은 방위), 비스듬히 위에서. overview(준비·결과·코스 목록)는 왼쪽
	# 기둥을 비켜 화면 오른쪽에 코스가 오게 바라보는 점을 옮긴다. full(주행 중 전체)은 가운데.
	var c := track_rect.get_center()
	var f := Vector2(_azimuth.x, -_azimuth.z)                  # 시뮬 좌표의 보는 방향
	var r := Vector2(f.y, -f.x)                                 # 화면 오른쪽
	var long_span := maxf(track_rect.size.x, track_rect.size.y)
	var short_span := minf(track_rect.size.x, track_rect.size.y)
	# 화면 가로 시야 약 60°: 긴 축이 화면 폭의 ~90 %(전체) 또는 ~60 %(조감, 오른쪽 영역)가 되는 거리
	var d := maxf(long_span * 1.0, short_span * 1.6)
	var tgt := c
	if m == "overview":
		d = maxf(long_span * 1.5, short_span * 2.0)
		tgt = c - r * long_span * 0.33
	var eye := Vector2(tgt.x, tgt.y) - f * d * 0.62
	return [Transform3D(Basis(), Geo.to_godot(eye.x, eye.y, d * 0.80)).looking_at(Geo.to_godot(tgt.x, tgt.y, 0.0), Vector3.UP), 40.0]


func _unhandled_input(ev: InputEvent) -> void:
	if mode != "show":
		return
	if ev is InputEventMouseButton:
		var mb := ev as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_WHEEL_UP:
			orbit_dist = maxf(1.2, orbit_dist * 0.9)
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			orbit_dist = minf(30.0, orbit_dist * 1.1)


func _car_pos() -> Vector3:
	if follow == null:
		return Geo.to_godot(track_rect.get_center().x, track_rect.get_center().y)
	return follow.global_transform.origin


func _car_vel() -> Vector3:
	if follow != null and "vel_world" in follow:
		return follow.vel_world
	return Vector3.ZERO


func _process(dt: float) -> void:
	if mode in ["top", "plan"]:
		return
	dt = clampf(dt, 0.0, 0.1)
	var target: Transform3D
	var tfov := FOLLOW_FOV
	if mode in ["overview", "full"]:
		var st := _static_target(mode)
		target = st[0]
		tfov = st[1]
		near = 0.1
		far = 200.0
	elif mode == "result":
		# 결과: 차 뒤 3/4 자리에서 천천히 돈다(초당 4°)
		orbit_yaw += dt * deg_to_rad(4.0)
		var car2 := follow.global_transform if follow else Transform3D()
		var fwd2 := car2.basis.x.normalized()
		var side2 := car2.basis.z.normalized()
		var d2 := -fwd2 * cos(orbit_yaw) + side2 * sin(orbit_yaw)
		var eye2 := car2.origin + d2 * 1.25 + Vector3.UP * 0.42
		target = Transform3D(Basis(), eye2).looking_at(car2.origin + Vector3.UP * 0.06 - side2 * 0.28, Vector3.UP)
		tfov = 46.0
		near = 0.03
		far = 80.0
	elif mode == "wheel":
		var cw := follow.global_transform if follow else Transform3D()
		var fw := cw.basis.x.normalized()
		var sw := cw.basis.z.normalized()
		target = Transform3D(Basis(), cw.origin + sw * 0.8 + fw * 0.05 + Vector3.UP * 0.16).looking_at(
			cw.origin + Vector3.UP * 0.06 + fw * 0.05, Vector3.UP)
		tfov = 42.0
		near = 0.02
		far = 60.0
		_blend_t = 1.0
	elif mode == "show":
		var car := follow.global_transform if follow else Transform3D()
		var fwd := car.basis.x.normalized()
		var side := car.basis.z.normalized()
		var eye := car.origin + fwd * 0.95 + side * 0.55 + Vector3.UP * 0.28
		var look := car.origin + Vector3.UP * 0.08 + side * 0.32 - fwd * 0.05
		target = Transform3D(Basis(), eye).looking_at(look, Vector3.UP)
		tfov = 50.0
		near = 0.03
		far = 80.0
	else:
		var pos := _car_pos()
		var vel := _car_vel()
		var flat_v := Vector3(vel.x, 0.0, vel.z)
		var speed := flat_v.length()
		# 앞보기 오프셋: 진행 방향 × 속도, 저역 통과
		var want_look := flat_v * LOOK_AHEAD_S
		if want_look.length() > LOOK_AHEAD_MAX:
			want_look = want_look.normalized() * LOOK_AHEAD_MAX
		if _snap:
			_look = want_look
		else:
			_look = _look.lerp(want_look, 1.0 - exp(-dt / LOOK_TAU))
		var goal := pos + _look
		var goal_v := (goal - _prev_target_focus) / maxf(dt, 1e-3) if not _snap else Vector3.ZERO
		_prev_target_focus = goal
		if _snap:
			_focus = goal
			_focus_v = Vector3.ZERO
		else:
			# 임계 감쇠 스프링 + 목표 속도 앞먹임
			var acc := (goal - _focus) * SPRING_W * SPRING_W + (goal_v - _focus_v) * 2.0 * SPRING_W
			_focus_v += acc * dt
			_focus += _focus_v * dt
		if mode == "follow":
			var back := -_azimuth * cos(FOLLOW_PITCH) * FOLLOW_DIST
			var up := Vector3.UP * sin(FOLLOW_PITCH) * FOLLOW_DIST
			target = Transform3D(Basis(), _focus + back + up).looking_at(_focus, Vector3.UP)
			tfov = FOLLOW_FOV
			near = 0.1
			far = 120.0
		else:
			# 추격: 저역 통과한 진행 방향, 요 속도 상한. 저속·접촉 직후에는 방향 유지
			var want_h := _heading
			var contact_age := float(follow.get("contact_age")) if follow != null and "contact_age" in follow else 9.0
			if speed > 1.0 and contact_age > 0.8:
				want_h = atan2(-flat_v.z, flat_v.x)            # Godot 평면에서 시뮬 yaw와 같은 각
			elif _snap and follow != null:
				want_h = follow.global_transform.basis.get_euler().y
			if _snap:
				_heading = want_h
			else:
				var dh := wrapf(want_h - _heading, -PI, PI)
				var step := dh * (1.0 - exp(-dt / CHASE_TAU))
				step = clampf(step, -CHASE_MAX_YAW_RATE * dt, CHASE_MAX_YAW_RATE * dt)
				_heading = wrapf(_heading + step, -PI, PI)
			var fwd := Vector3(cos(_heading), 0.0, -sin(_heading))
			var back_d := CHASE_BACK + minf(speed, 8.0) * 0.06
			var eye := _focus - _look - fwd * back_d + Vector3.UP * CHASE_UP
			target = Transform3D(Basis(), eye).looking_at(_focus - _look + fwd * 1.8, Vector3.UP)
			tfov = 58.0 + minf(speed, 8.0) * 0.8
			near = 0.05
			far = 80.0
	_snap = false
	if _blend_t < 1.0:
		_blend_t = minf(1.0, _blend_t + dt / BLEND_S)
		var k := smoothstep(0.0, 1.0, _blend_t)
		var q := _from.basis.get_rotation_quaternion().slerp(target.basis.get_rotation_quaternion(), k)
		global_transform = Transform3D(Basis(q), _from.origin.lerp(target.origin, k))
		fov = lerpf(_from_fov, tfov, k)
	else:
		global_transform = target
		fov = tfov
