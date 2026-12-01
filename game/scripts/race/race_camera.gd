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

const MODES := ["follow", "chase", "bev", "full"]   # 주행 중 순환(C): 따라가기 → 추격 → BEV → 전체
## (M7-A 본선) 차가 둘이면 따라가기 다음에 '상대 따라가기'(rival: 따라가기와 같은 구도로 상대 차를 따라감)
const MODES_RACE := ["follow", "rival", "chase", "bev", "full"]
const MENU_MODES := ["show", "overview", "low", "upper", "top", "plan", "result", "wheel", "garage", "garage_steer", "garage_sensor", "chase_old",
	"prep"]
# prep(4차 SPEC §1.2): 세션 준비 동안 지금 자리에서 출발선의 차 뒤 자리(추격의 자리)까지 준비 시간 내내 한 번에 내려온다.
# 걸리는 시간 = 지난번 준비 시간(없으면 20 s). 끝 20 %는 차 둘레를 초당 4°로 돌아 차 뒤에 닿는다(시간을 넘기면 계속 돈다).
# 준비가 끝나면 주행 카메라로 0.8 s(set_mode의 blend_s), 그만이면 조감으로 0.4 s. 실패하면 그 자리에 선다(prep_hold).
const PREP_ORBIT_DEG_S := 4.0
# 차고(round3 10~12): garage = 차 앞 3/4(차만), garage_steer = 앞 낮게(앞바퀴), garage_sensor = 뒤 위(바닥의 LiDAR 시야)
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
# 추격(11-29 책임자: "너무 둔해서 오히려 더 멀미난다" -> 다시 잡음): 차 뒤에 거의 단단히 붙는다. 방향은 차의 헤딩을 짧은
# 시간 상수(0.12 s)로, 요 속도 상한 없음. 차체 미끄럼각이 크면(15°에서 30°로 섞음) 헤딩 대신 속도 방향을 따라 스핀 때 화면이
# 휙 돌지 않게. 위치 지연 0.06 s. 시선은 차 앞 2.2 m + 선회 안쪽으로 조금. 롤·피치는 따르지 않음(수평). 시야각 고정 62°,
# 뒤 1.3 m · 높이 0.56 m(SPEC §5의 추적 자리). 예전 값(chase_old)은 전후 비교용으로만 남김(순환에 없음).
const CH_HEAD_TAU := 0.12
const CH_POS_TAU := 0.06
const CH_BACK := 1.3
const CH_UP := 0.56
const CH_FOV := 62.0
const CH_LOOK := 2.2
const CH_SLIP_A := deg_to_rad(15.0)
const CH_SLIP_B := deg_to_rad(30.0)
# BEV(11-29): 바로 위에서 직교 투영, 차를 가운데. 방위 = 지도 고정(따라가기와 같은 방위) | 차 기준(차가 늘 위)
const BEV_SPAN_DEFAULT := 10.0             # 11-29 PM: 14 m는 차·LiDAR 점이 작았다
const BEV_SPAN_MIN := 4.0
const BEV_SPAN_MAX := 60.0
var bev_span := BEV_SPAN_DEFAULT
## (12-01) 위에서 보기(plan)의 확대 배율(1 = 코스 전체, 작을수록 확대)과 이동(시뮬 m). plan으로 들어갈 때마다 처음으로
var plan_zoom := 1.0
var plan_pan := Vector2.ZERO
const PLAN_ZOOM_MIN := 0.06
const PLAN_ZOOM_MAX := 1.5
var bev_heading := "map"
## (12-02) 전체 시점이 코스를 맞출 화면 자리(비면 기본 x 90~1830). 관전의 그래프 판이 켜진 동안 판 왼쪽으로(차가 판 밑에 깔리지 않게)
var full_region := Rect2()
var _ch_pos := Vector3.ZERO
var _ch_head := 0.0
var _ch_prev_head := 0.0
var _ch_turn := 0.0
var _bev_head := 0.0
# 추격(예전 값, chase_old)
const CHASE_BACK := 2.4
const CHASE_UP := 1.25
const CHASE_TAU := 0.6
const CHASE_MAX_YAW_RATE := 1.4     # [rad/s]

var mode := "follow"
var follow: Node3D                  # car_view (보간된 자세, vel_world, speed, contact_age) -- 지금 따라가는 차
var follow_main: Node3D             # 내 차(world가 넣음)
var follow_rival: Node3D            # 상대 차(본선)
var rival_ok := false               # 상대 차가 있음(본선): 순환에 rival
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
var _blend_dur := BLEND_S
var prep_T := 20.0
var prep_t0 := 0.0
var prep_hold := false
var _prep_from := Transform3D()
var _prep_from_fov := 40.0
var _from := Transform3D()
var _from_fov := 50.0
var _prev_target_focus := Vector3.ZERO


func _ready() -> void:
	# 차 그림(내 차·상대, 0)이 이번 주기의 보간 자세를 정한 뒤에 따라간다(12-01: 상대 차는 장면에서 카메라 뒤에 붙어
	# 상대 따라가기가 한 주기 늦은 자세를 읽었다 -> 화면 주기 간격이 흔들리면 차가 화면에서 떨림)
	process_priority = 2
	bev_span = clampf(float(Prefs.get_value("bev_span", BEV_SPAN_DEFAULT)), BEV_SPAN_MIN, BEV_SPAN_MAX)
	bev_heading = String(Prefs.get_value("bev_heading", "map"))


func set_track_rect(r: Rect2) -> void:
	track_rect = r
	# 긴 축이 화면 가로에 눕도록: 코스가 시뮬 y로 길면 카메라는 시뮬 +x 쪽을 본다(그 반대도)
	if r.size.y > r.size.x:
		_azimuth = Vector3(1, 0, 0)               # 시뮬 +x = Godot +x
	else:
		_azimuth = Vector3(0, 0, -1)              # 시뮬 +y = Godot -z
	_snap = true


func set_mode(m: String, instant: bool = false, blend_s: float = BLEND_S) -> void:
	var nm := m if (m in MODES or m in MENU_MODES or (m == "rival" and rival_ok)) else "follow"
	var was := mode
	if nm == "prep":
		if was != "prep":
			begin_prep(prep_T)
		return
	mode = nm
	if nm == "plan":
		plan_zoom = 1.0
		plan_pan = Vector2.ZERO
	_blend_dur = maxf(blend_s, 0.01)
	if follow_main != null:
		follow = follow_rival if (nm == "rival" and follow_rival != null) else follow_main
	if instant or not is_inside_tree() or projection == PROJECTION_ORTHOGONAL or nm in ["top", "plan", "bev"]:
		_blend_t = 1.0
		_snap = true
	elif was != nm:
		_from = global_transform
		_from_fov = fov
		_blend_t = 0.0
	if nm in ["follow", "rival", "chase", "chase_old", "bev"] and was != nm:
		_snap = true
	if nm == "result" and was != nm:
		orbit_yaw = 0.9
	_apply_static()


## (12-01) 위에서 보기의 확대·이동(주행 준비의 장애물 놓기). zoom은 범위 안으로
func set_plan_view(zoom: float, pan: Vector2) -> void:
	plan_zoom = clampf(zoom, PLAN_ZOOM_MIN, PLAN_ZOOM_MAX)
	plan_pan = pan
	if mode == "plan":
		_apply_static()


## 세션 준비 카메라를 지금 자리에서 시작한다(T = 지난번 준비 시간)
func begin_prep(T: float) -> void:
	_prep_from = global_transform
	_prep_from_fov = fov
	prep_t0 = App.elapsed_s()
	prep_T = maxf(T, 1.0)
	prep_hold = false
	mode = "prep"
	_blend_t = 1.0
	projection = PROJECTION_PERSPECTIVE


func set_prep_T(T: float) -> void:
	prep_T = maxf(T, 1.0)


## 차 둘레 자리: theta = 0이면 차 뒤(추격 카메라의 자리), +면 차 왼쪽으로 돈다
func _prep_pose(theta: float) -> Transform3D:
	var car := follow.global_transform if follow else Transform3D(Basis(), _car_pos())
	var fwd := Vector3(car.basis.x.x, 0.0, car.basis.x.z).normalized()
	if fwd.length() < 0.5:
		fwd = Vector3(1, 0, 0)
	var side := Vector3(-fwd.z, 0.0, fwd.x)
	var dir := -fwd * cos(theta) + side * sin(theta)
	var eye := car.origin + dir * CH_BACK + Vector3.UP * CH_UP
	return Transform3D(Basis(), eye).looking_at(car.origin - dir * CH_LOOK, Vector3.UP)


func set_bev_span(v: float) -> void:
	bev_span = clampf(v, BEV_SPAN_MIN, BEV_SPAN_MAX)
	if mode == "bev":
		size = bev_span
	Prefs.set_value("bev_span", bev_span)


func set_bev_heading(h: String) -> void:
	bev_heading = "car" if h == "car" else "map"
	_snap = true


func next_mode() -> String:
	var ms: Array = MODES_RACE if rival_ok else MODES
	set_mode(ms[(maxi(ms.find(mode), 0) + 1) % ms.size()] if mode in ms else "follow")
	return mode


## 차가 없는 고정 구도(전체·조감·위)는 여기서 바로 정한다.
## plan: 바로 위(정사영), 왼쪽 기둥(x 0~700)을 비켜 오른쪽 영역(x 720~1880, y 70~1130)에 코스를 맞춘다. 코스가 시뮬 y로
## 길면 90° 돌려 긴 축을 화면 가로로(편집·바퀴 기록 화면).
func _apply_static() -> void:
	if mode == "bev":
		projection = PROJECTION_ORTHOGONAL
		size = bev_span
		near = 0.5
		far = 80.0
		return
	if mode == "plan":
		projection = PROJECTION_ORTHOGONAL
		var rot := track_rect.size.y > track_rect.size.x * 1.1
		var w := track_rect.size.y if rot else track_rect.size.x
		var h := track_rect.size.x if rot else track_rect.size.y
		var area := Vector2(1160.0, 1060.0)
		size = maxf(h * 1200.0 / area.y, w * 1200.0 / area.x) * 1.06 * plan_zoom
		var px := size / 1200.0                     # 화면 1 px의 m
		var c := track_rect.get_center()
		var shift := (1300.0 - 960.0) * px          # 영역 가운데(1300)가 코스 가운데에 오도록 카메라를 왼쪽으로
		var basis := Basis.from_euler(Vector3(-PI / 2.0, 0, 0))
		if rot:
			basis = Basis(Vector3.UP, -PI / 2.0) * basis
		var right := basis.x
		var eye := Geo.to_godot(c.x + plan_pan.x, c.y + plan_pan.y, 30.0) - right * shift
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
	# 코스의 긴 축이 화면 가로에 눕게(따라가기와 같은 방위), 비스듬히 위에서. overview(준비·결과·코스 목록·기록)는 왼쪽 기둥을
	# 비켜 화면 오른쪽 영역(x 760~1860, y 190~1100)에, full(주행 중 전체)은 HUD를 비켜 가운데(x 90~1830, y 230~1040)에
	# 코스 외곽 상자가 꼭 들어가게 거리와 바라보는 점을 맞춘다(11-29: 13 m 코스가 목록 글자 밑으로, 44 m 코스가 화면 밖으로).
	var key := [m, track_rect, get_viewport().get_visible_rect().size if is_inside_tree() else Vector2(1920, 1200), full_region]
	if _fit_cache.get("key") == key:
		return _fit_cache.val
	# low(M5 훈련 실행, SPEC §5): 코스가 화면 아래 1/3로(위에 진행 곡선)
	# low(4차 설계 06): 그래프 아래 x 830~1790, y 770~1090. upper(4차 설계 05 훈련 목록): x 740~1880, y 300~680
	var region := Rect2(90, 230, 1740, 810)
	match m:
		"overview": region = Rect2(760, 190, 1100, 910)
		"low": region = Rect2(830, 770, 960, 320)
		"upper": region = Rect2(740, 300, 1140, 380)
		"full":
			if full_region.has_area():
				region = full_region
	var c := track_rect.get_center()
	var f := Vector2(_azimuth.x, -_azimuth.z)                  # 시뮬 좌표의 보는 방향(화면 위쪽)
	var r := Vector2(f.y, -f.x)                                 # 화면 오른쪽
	var long_span := maxf(track_rect.size.x, track_rect.size.y)
	var short_span := minf(track_rect.size.x, track_rect.size.y)
	var d := maxf(long_span * 1.0, short_span * 1.6)
	var tgt := c
	var fov_v := 40.0
	var out: Array = []
	for it in 6:
		var eye := tgt - f * d * 0.62
		var tf := Transform3D(Basis(), Geo.to_godot(eye.x, eye.y, d * 0.80)).looking_at(Geo.to_godot(tgt.x, tgt.y, 0.0), Vector3.UP)
		out = [tf, fov_v]
		if not is_inside_tree():
			break
		var bb := _project_rect(tf, fov_v)
		if bb.size.x <= 0.0:
			break
		var sc := maxf(bb.size.x / region.size.x, bb.size.y / region.size.y)
		var px_m := d * 2.0 * tan(deg_to_rad(fov_v) * 0.5) / get_viewport().get_visible_rect().size.y   # 화면 1 px의 m(대략)
		var off := region.get_center() - bb.get_center()
		tgt = tgt - r * off.x * px_m + f * off.y * px_m * 1.4
		d *= clampf(sc, 0.5, 2.0)
	_fit_cache = {"key": key, "val": out}
	return out


var _fit_cache := {}


## 코스 외곽 상자(바닥과 호스 높이)의 화면 위 상자: 이 자세의 카메라로
func _project_rect(tf: Transform3D, fov_v: float) -> Rect2:
	var keep := global_transform
	var keep_fov := fov
	global_transform = tf
	fov = fov_v
	var lo := Vector2(INF, INF)
	var hi := Vector2(-INF, -INF)
	for x in [track_rect.position.x, track_rect.end.x]:
		for y in [track_rect.position.y, track_rect.end.y]:
			for z in [0.0, 0.3]:
				var p3 := Geo.to_godot(x, y, z)
				if is_position_behind(p3):
					continue
				var p := unproject_position(p3)
				lo = Vector2(minf(lo.x, p.x), minf(lo.y, p.y))
				hi = Vector2(maxf(hi.x, p.x), maxf(hi.y, p.y))
	global_transform = keep
	fov = keep_fov
	return Rect2(lo, hi - lo) if hi.x > lo.x else Rect2()


func _unhandled_input(ev: InputEvent) -> void:
	if mode == "bev":
		# BEV 확대·축소: 휠, PageUp/PageDown. 보이는 범위(m)는 Prefs에 남는다
		var z := 0.0
		if ev is InputEventMouseButton and (ev as InputEventMouseButton).pressed:
			var mb0 := ev as InputEventMouseButton
			z = -1.0 if mb0.button_index == MOUSE_BUTTON_WHEEL_UP else (1.0 if mb0.button_index == MOUSE_BUTTON_WHEEL_DOWN else 0.0)
		elif ev.is_action_pressed("zoom_in"):
			z = -1.0
		elif ev.is_action_pressed("zoom_out"):
			z = 1.0
		if z != 0.0:
			set_bev_span(bev_span * (1.15 if z > 0.0 else 1.0 / 1.15))
			get_viewport().set_input_as_handled()
		return
	if mode != "show":
		return
	if ev is InputEventMouseButton:
		var mb := ev as InputEventMouseButton
		if mb.position.x < 700.0:
			return                    # (12-01) 왼쪽 메뉴 위의 휠은 장면을 당기지 않음(장면 쪽에서만 확대·축소)
		if mb.button_index == MOUSE_BUTTON_WHEEL_UP:
			orbit_dist = maxf(1.2, orbit_dist * 0.9)
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			orbit_dist = minf(30.0, orbit_dist * 1.1)


## 추격(새 값): 위 설명. 차의 헤딩(보간된 차 자세)과 속도 방향을 미끄럼각으로 섞고, 짧은 시간 상수로 따른다.
func _chase_target(dt: float) -> Transform3D:
	var cg := follow.global_transform if follow else Transform3D(Basis(), _car_pos())
	var fx := cg.basis.x
	var head := atan2(-fx.z, fx.x)                       # Godot 평면에서 시뮬 yaw와 같은 각
	var vel := _car_vel()
	var sp := Vector2(vel.x, vel.z).length()
	var want := head
	if sp > 1.0:
		var vdir := atan2(-vel.z, vel.x)
		var slip := absf(wrapf(vdir - head, -PI, PI))
		var w := smoothstep(CH_SLIP_A, CH_SLIP_B, slip)
		want = head + wrapf(vdir - head, -PI, PI) * w
	if _snap:
		_ch_head = want
		_ch_pos = cg.origin
		_ch_prev_head = want
		_ch_turn = 0.0
	else:
		# 앞먹임: 차가 이번 주기에 돈 만큼·간 만큼 먼저 옮기고, 남은 차이만 시간 상수로 줄인다(일정한 선회·속도에서 뒤처짐 0 —
		# 앞먹임 없이 0.12 s로 따르면 요 속도 3 rad/s에서 20° 뒤처지고 6 m/s에서 0.35 m 뒤처져 차가 화면에서 움직였다)
		var rate := wrapf(want - _ch_prev_head, -PI, PI) / maxf(dt, 1e-3)
		_ch_turn = lerpf(_ch_turn, rate, 1.0 - exp(-dt / 0.15))
		_ch_head = wrapf(_ch_head + _ch_turn * dt, -PI, PI)
		_ch_head = wrapf(_ch_head + wrapf(want - _ch_head, -PI, PI) * (1.0 - exp(-dt / CH_HEAD_TAU)), -PI, PI)
		_ch_pos += Vector3(vel.x, 0.0, vel.z) * dt
		_ch_pos = _ch_pos.lerp(cg.origin, 1.0 - exp(-dt / CH_POS_TAU))
	_ch_prev_head = want
	var fwd := Vector3(cos(_ch_head), 0.0, -sin(_ch_head))
	var left := Vector3(-sin(_ch_head), 0.0, -cos(_ch_head))
	var eye := _ch_pos - fwd * CH_BACK + Vector3.UP * CH_UP
	var inside := clampf(_ch_turn * 0.04, -0.15, 0.15)       # 선회 안쪽으로 시선 조금(요 속도 1 rad/s에 4 cm, 15 cm까지)
	var look := _ch_pos + fwd * CH_LOOK + left * inside
	return Transform3D(Basis(), eye).looking_at(look, Vector3.UP)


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
	if mode == "prep":
		_process_prep()
		return
	dt = clampf(dt, 0.0, 0.1)
	var target: Transform3D
	var tfov := FOLLOW_FOV
	if mode in ["overview", "full", "low", "upper"]:
		var st := _static_target(mode)
		target = st[0]
		tfov = st[1]
		near = 0.1
		far = maxf(200.0, maxf(track_rect.size.x, track_rect.size.y) * 5.0)        # 큰 코스(40 m 넘는)도 끝까지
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
	elif mode in ["garage", "garage_steer", "garage_sensor"]:
		var cg := follow.global_transform if follow else Transform3D()
		var fg := cg.basis.x.normalized()
		var sg := cg.basis.z.normalized()
		var eye_g: Vector3
		var look_g: Vector3
		match mode:
			"garage":
				# 목업 10: 차 앞 3/4, 차가 화면 오른쪽 2/3를 채움(왼쪽 기둥은 비움)
				eye_g = cg.origin + fg * 0.60 - sg * 0.46 + Vector3.UP * 0.34
				look_g = cg.origin + Vector3.UP * 0.05 + sg * 0.24 - fg * 0.10
				tfov = 46.0
			"garage_steer":
				# 목업 11: 앞에서 낮게, 앞바퀴(왼쪽 끝까지 꺾음)가 보이게
				eye_g = cg.origin + fg * 1.05 - sg * 0.30 + Vector3.UP * 0.17
				look_g = cg.origin + fg * 0.06 + sg * 0.26 + Vector3.UP * 0.05
				tfov = 44.0
			_:
				eye_g = cg.origin - fg * 2.6 + sg * 0.0 + Vector3.UP * 3.4
				look_g = cg.origin + fg * 3.2 + sg * 1.6
				tfov = 62.0
		target = Transform3D(Basis(), eye_g).looking_at(look_g, Vector3.UP)
		near = 0.02
		far = 80.0
	elif mode == "bev":
		var cb := follow.global_transform if follow else Transform3D(Basis(), _car_pos())
		var up_dir := _azimuth
		if bev_heading == "car":
			var fb := cb.basis.x
			var hb := atan2(-fb.z, fb.x)
			_bev_head = hb if _snap else _bev_head + wrapf(hb - _bev_head, -PI, PI) * (1.0 - exp(-dt / 0.06))
			up_dir = Vector3(cos(_bev_head), 0.0, -sin(_bev_head))
		target = Transform3D(Basis(), cb.origin + Vector3.UP * 25.0).looking_at(cb.origin, up_dir)
		projection = PROJECTION_ORTHOGONAL
		size = bev_span
		near = 0.5
		far = 80.0
		_blend_t = 1.0
	elif mode == "chase":
		target = _chase_target(dt)
		tfov = CH_FOV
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
		if mode in ["follow", "rival"]:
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
		_blend_t = minf(1.0, _blend_t + dt / _blend_dur)
		var k := smoothstep(0.0, 1.0, _blend_t)
		var q := _from.basis.get_rotation_quaternion().slerp(target.basis.get_rotation_quaternion(), k)
		global_transform = Transform3D(Basis(q), _from.origin.lerp(target.origin, k))
		fov = lerpf(_from_fov, tfov, k)
	else:
		global_transform = target
		fov = tfov


func _process_prep() -> void:
	if prep_hold:
		return
	var e := App.elapsed_s() - prep_t0
	var rate := deg_to_rad(PREP_ORBIT_DEG_S)
	var t_down := 0.8 * prep_T
	if e < t_down:
		# 눈 자리와 보는 점을 함께 옮긴다(보는 점: 처음 구도가 바닥에서 보던 점 -> 차 앞). 회전만 보간하면 내려오는 동안
		# 코스가 화면 구석으로 쏠렸다(11-30 캡처)
		var k := smoothstep(0.0, 1.0, e / t_down)
		var goal_th := -0.2 * prep_T * rate
		var goal_tf := _prep_pose(goal_th)
		var car := follow.global_transform.origin if follow else _car_pos()
		var fwd0 := -_prep_from.basis.z
		var look0 := _prep_from.origin + fwd0 * 10.0
		if fwd0.y < -0.05:
			look0 = _prep_from.origin + fwd0 * (_prep_from.origin.y / -fwd0.y)
		var look1 := goal_tf.origin + (-goal_tf.basis.z) * (CH_BACK + CH_LOOK)
		var eye := _prep_from.origin.lerp(goal_tf.origin, k)
		# 낮은 자리에서 시작하면(결과 화면의 차 옆) 코스를 가로질러 호스를 뚫고 가지 않게 위로 둥글게 넘어간다
		var lift := maxf(0.0, 0.35 * _prep_from.origin.distance_to(goal_tf.origin) - _prep_from.origin.y)
		eye.y += sin(PI * k) * lift
		var look := look0.lerp(look1, smoothstep(0.0, 1.0, minf(1.0, e / t_down * 1.25)))
		if eye.distance_to(look) < 0.05:
			look = car
		global_transform = Transform3D(Basis(), eye).looking_at(look, Vector3.UP)
		fov = lerpf(_prep_from_fov, CH_FOV, k)
		near = lerpf(0.1, 0.03, k)
	else:
		global_transform = _prep_pose((e - prep_T) * rate)
		fov = CH_FOV
		near = 0.03
	far = maxf(200.0, maxf(track_rect.size.x, track_rect.size.y) * 5.0)
