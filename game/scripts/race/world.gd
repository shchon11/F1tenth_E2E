## 주행 장면(3D): 코스·상자·궤적·차·LiDAR 점(2D 스캔 + 3D 점 구름)·카메라. 데이터를 받는 입구는 build/begin/apply 셋뿐.
extends Node3D

@onready var track_view: Node3D = $Track
@onready var boxes_view: Node3D = $Boxes
@onready var plan_view: MeshInstance3D = $Plan
@onready var car_view: Node3D = $Car
@onready var lidar_view: MeshInstance3D = $Lidar
@onready var cam: Camera3D = $Camera

var track: Dictionary = {}


var garage: Node3D                 # 차고 장면(바닥 + LiDAR 시야), 차고 화면에서만 보임
var in_garage := false
var hose_view: Node3D              # 편집 중인 호스(M4)
var hose_editing := false
var cloud_view: CloudView          # 3D LiDAR 점 구름(M6-S): 프레임에 pts3가 있을 때만, LiDAR 층과 함께 켜짐
var opp_view: Node3D               # (M7-A 본선) 상대 차: 같은 모형, 밝은 회색. 상태 프레임에 차가 둘일 때만 보임
const OPP_LIFT := 0.34


func _ready() -> void:
	cam.follow = car_view
	cam.set_mode("follow", true)
	hose_view = Node3D.new()
	hose_view.name = "EditHoses"
	hose_view.set_script(load("res://scripts/race/hose_view.gd"))
	hose_view.track_view = track_view
	add_child(hose_view)
	garage = Node3D.new()
	garage.name = "Garage"
	garage.set_script(load("res://scripts/race/garage_view.gd"))
	garage.visible = false
	add_child(garage)
	cloud_view = CloudView.new()
	add_child(cloud_view)
	opp_view = Node3D.new()
	opp_view.name = "Opp"
	opp_view.set_script(load("res://scripts/race/car_view.gd"))
	opp_view.set("lift", OPP_LIFT)
	opp_view.visible = false
	add_child(opp_view)
	cam.follow_main = car_view
	cam.follow_rival = opp_view
	plan_view.clock_from = car_view          # 궤적은 차 그림의 재생 시계 시각의 것(12-01)


## 차고(round3 §5 메인 → 차고: 코스와 호스가 사라지고 차만 남음): 코스·상자·홀·궤적·LiDAR 점을 숨기고 차를 원점에 세운다.
func enter_garage() -> void:
	in_garage = true
	for n in [track_view, boxes_view, plan_view, lidar_view, $Hall, opp_view]:
		(n as Node3D).visible = false
	cloud_view.clear()
	garage.visible = true
	car_view.set_state({"x": 0.0, "y": 0.0, "yaw": 0.0, "steer": 0.0})
	$WorldEnvironment.environment.fog_enabled = false


## 차고 바닥이 먼 곳에서 어둠으로 사라지게(목업 10~12: 수평선 없이 차만): 안개를 가까이. 센서 갈래는 10 m 시야가 보이게 멀리
func garage_fog(mode: String) -> void:
	var env: Environment = $WorldEnvironment.environment
	env.fog_enabled = true
	env.fog_depth_begin = 6.0 if mode == "garage_sensor" else 1.2
	env.fog_depth_end = 16.0 if mode == "garage_sensor" else 5.0


func leave_garage() -> void:
	if not in_garage:
		return
	in_garage = false
	garage.visible = false
	garage.set_fan_visible(false)
	for n in [track_view, boxes_view, $Hall]:
		(n as Node3D).visible = true
	car_view.set_static_steer(0.0)
	$WorldEnvironment.environment.fog_enabled = true


func build(p_track: Dictionary) -> void:
	track = p_track
	preview_course = ""
	track_view.build(p_track)
	$Hall.build(track_view.bounds)
	lidar_view.configure(p_track.get("lidar", {}))
	cam.set_track_rect(track_view.bounds)
	boxes_view.setup(p_track.get("boxes", []))
	set_two_cars(false)                           # 상대 차는 차가 둘인 상태 프레임이 오면 보인다
	set_camera(cam.mode)
	print("TENTH_TRACK %s %.1f m hoses=%d hose_vertices=%d" % [p_track.get("name", "?"), float(p_track.get("length_m", 0.0)),
		p_track.get("hoses", []).size(), track_view.hose_vertices])


## 메뉴·준비 화면의 장면: 세션 없이 서버 미리 보기(코스 기하 + 상자 + 출발 자세)로 그린다.
var preview_course := ""
var preview_key := ""


## 출발·결승선(흰 띠): 미리 보기·편집에서 출발선 자리를 그린다(세션은 track의 sectors로 그린다).
func set_start_line(st: Dictionary) -> void:
	track_view.set_start_line(st)


## 호스 편집(M4): 서버 기하의 호스 대신 앱이 그리는 호스. curves = [[곡선, 굵기, 닫힘], ...]
func edit_hoses(on: bool, curves: Array = []) -> void:
	hose_editing = on
	track_view.show_server_hoses(not on)
	hose_view.visible = on
	if on:
		hose_view.set_hoses(curves)
	else:
		hose_view.clear()


## 호스 편집(M4): 검사 결과의 바닥(차로) 마스크. 코스 경계가 바뀌면(새 코스의 바닥) 카메라도 맞춘다
func edit_lane(lane: Dictionary, p_bounds: Rect2 = Rect2()) -> void:
	track_view.set_lane(lane, p_bounds)
	if p_bounds.has_area():
		$Hall.build(track_view.bounds)
		cam.set_track_rect(track_view.bounds)
		set_camera(cam.mode, true)


## 새 코스(M4): 서버 코스 없이 빈 바닥에서 시작. 코스 기하를 비우고 바닥만.
func build_blank(p_bounds: Rect2) -> void:
	var b := [p_bounds.position.x, p_bounds.position.y, p_bounds.end.x, p_bounds.end.y]
	build_preview({"course": "_new", "geom_key": "_new:%s" % str(b), "hoses": [], "walls_poly": [], "outline": [],
		"lane": {}, "bounds": b, "length_m": 0.0, "duct_height": 0.33, "centerline": PackedFloat32Array(), "boxes": []})


## 편집 화면: 상자를 바로 다시 그린다(저장 전).
func set_edit_boxes(boxes: Array) -> void:
	var list: Array = []
	for i in boxes.size():
		var b: Dictionary = (boxes[i] as Dictionary).duplicate()
		b["i"] = i
		list.append(b)
	boxes_view.setup(list)
	boxes_view.set_poses([], true)


## 접촉 한 번 = 바닥에 흰 고리 하나가 0.7 s 퍼지며 사라진다(세게 닿으면 조금 크게). 한 가지 신호.
func contact_fx(x: float, y: float, hard: bool) -> void:
	var ring := MeshInstance3D.new()
	var tm := TorusMesh.new()
	tm.inner_radius = 0.16
	tm.outer_radius = 0.19
	tm.rings = 32
	tm.ring_segments = 6
	ring.mesh = tm
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.albedo_color = Color(1, 1, 1, 0.9)
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	ring.material_override = m
	ring.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	ring.position = Geo.to_godot(x, y, 0.02)
	ring.scale = Vector3(1, 0.15, 1)
	add_child(ring)
	var tw := create_tween().set_parallel(true)
	var s := 2.6 if hard else 1.8
	tw.tween_property(ring, "scale", Vector3(s, 0.15, s), 0.7).set_trans(Tween.TRANS_QUAD).set_ease(Tween.EASE_OUT)
	tw.tween_property(m, "albedo_color:a", 0.0, 0.7)
	tw.chain().tween_callback(ring.queue_free)


## 스핀 한 번(접촉과 구분): 바닥에 3/4만 이어진 흰 고리가 반 바퀴 돌며 0.8 s에 사라진다. 접촉(닫힌 고리가 퍼짐)과 같은 크기의 신호 하나.
func spin_fx(x: float, y: float) -> void:
	var mi := MeshInstance3D.new()
	var im := ImmediateMesh.new()
	im.surface_begin(Mesh.PRIMITIVE_TRIANGLE_STRIP)
	var n := 36
	for i in n + 1:
		var a := float(i) / float(n) * TAU * 0.75
		im.surface_add_vertex(Vector3(cos(a) * 0.34, 0.0, sin(a) * 0.34))
		im.surface_add_vertex(Vector3(cos(a) * 0.40, 0.0, sin(a) * 0.40))
	im.surface_end()
	mi.mesh = im
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	m.albedo_color = Color(1, 1, 1, 0.9)
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mi.material_override = m
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.position = Geo.to_godot(x, y, 0.02)
	add_child(mi)
	var tw := create_tween().set_parallel(true)
	tw.tween_property(mi, "rotation:y", PI, 0.8).set_trans(Tween.TRANS_QUAD).set_ease(Tween.EASE_OUT)
	tw.tween_property(m, "albedo_color:a", 0.0, 0.8)
	tw.chain().tween_callback(mi.queue_free)


func build_preview(pv: Dictionary) -> void:
	# 같은 코스 기하를 이미 가졌으면 서버가 기하를 빼고 보낸다(geom_key)
	if pv.has("hoses") and (String(pv.get("geom_key", "")) != preview_key or track.is_empty()):
		preview_course = String(pv.get("course", ""))
		preview_key = String(pv.get("geom_key", ""))
		App.set_meta("geom_key", preview_key)
		track = pv
		track_view.build(pv)
		$Hall.build(track_view.bounds)
		cam.set_track_rect(track_view.bounds)
		if hose_editing:
			track_view.show_server_hoses(false)
	boxes_view.setup(pv.get("boxes", []))
	boxes_view.set_poses([], true)
	var st: Dictionary = pv.get("start", {})
	if not st.is_empty():
		set_start_line(st)
		car_view.set_state({"x": float(st.get("spawn_x", st.x)), "y": float(st.get("spawn_y", st.y)),
			"yaw": float(st.get("spawn_yaw", st.yaw)), "steer": 0.0})
	lidar_view.clear()
	cloud_view.clear()
	plan_view.set_plan(null)
	set_two_cars(false)
	show_opp_start(pv.get("start_b", {}))
	if cam.mode in ["show", "overview", "low", "upper"]:
		set_camera(cam.mode)
	_fit_to_course(cam.mode)


## (M7-X) 본선 준비: 상대 출발선과 상대 차(반 바퀴 앞, 선 1 m 뒤 출발 자리) -- 세션이 쓰는 자리 그대로(서버 미리 보기의
## start_b). 비면(예선) 지우고 숨긴다. 카메라 순환(상대 따라가기)은 건드리지 않는다: 세션 상태 프레임이 정한다
func show_opp_start(sb: Dictionary) -> void:
	track_view.set_start_line_b(sb)
	if sb.is_empty() or in_garage:
		opp_view.visible = false
		return
	opp_view.set_state({"x": float(sb.get("spawn_x", sb.x)), "y": float(sb.get("spawn_y", sb.y)),
		"yaw": float(sb.get("spawn_yaw", sb.yaw)), "steer": 0.0})
	opp_view.visible = true


func apply_state(st: Dictionary) -> void:
	var cars: Array = st.get("cars", [])
	if cars.size() > 0:
		car_view.push(cars[0], float(st.get("t", 0.0)), String(st.get("status", "")))
	if cars.size() > 1:
		if not opp_view.visible:
			set_two_cars(true)
		opp_view.push(cars[1], float(st.get("t", 0.0)), String(st.get("status", "")))
	elif opp_view.visible:
		set_two_cars(false)
	var scans: Array = st.get("scans", [])
	if scans.size() > 0 and lidar_view.visible:
		lidar_view.set_scan(scans[0])
	cloud_view.apply_frame(st)
	if plan_view.visible:
		plan_view.queue(float(st.get("t", 0.0)), st.get("plan"))     # 차가 그 시각에 닿으면 그림(보간)
	if st.has("boxes"):
		boxes_view.set_poses(st.get("boxes", []), bool(st.get("boxes_on", false)), st.get("alive", []))


func set_camera(mode: String, instant: bool = false, blend_s: float = 0.4) -> void:
	cam.set_mode(mode, instant, blend_s)
	# 궤적은 보는 차(본선의 상대 따라가기 = 상대)의 것이 온다: 그 차의 재생 시계에 맞춘다
	plan_view.clock_from = cam.follow if cam.follow != null else car_view
	# 위에서 보기는 정사영이라 거리 안개를 끄고, 천장(홀)을 숨기고, 바닥 격자를 보인다(재기 좋게)
	var plan := mode in ["top", "plan", "bev"]            # 직교 투영(위에서): 안개·화면 공간 효과·그림자 끔
	_plan_view_mode = plan
	_scene_fx(plan)
	_fit_to_course(mode)
	# 홀(벽·천장 조명)은 홀 안의 낮은 시점에서만: 코스 전체를 높이서 보는 구도는 천장 위에 있다
	$Hall.visible = mode in ["follow", "rival", "chase", "show", "result"] and not in_garage
	track_view.set_grid((0.35 if mode == "bev" else 0.6) if plan else 0.0)      # BEV: 옅은 1 m 격자(여유를 눈으로 잼)
	if lidar_view.material_override:
		lidar_view.material_override.point_size = 4.0 if mode == "bev" else (3.0 if mode != "top" else 2.0)
	cloud_view.set_point_size(3.0 if mode == "bev" else 2.0)


var _plan_view_mode := false


## 장면 효과: 위에서 보는 화면(정사영)은 안개·SSR·SSAO·글로우·해 그림자를 끈다(11-29 캡처: 회색 구름·네모 얼룩; 그림자 지도 타일이
## 바닥에 네모 얼룩). 그 밖에는 켜되 그래픽 품질(Gfx)이 허락하는 만큼만
func _scene_fx(plan: bool) -> void:
	var env: Environment = $WorldEnvironment.environment
	env.fog_enabled = not plan
	env.ssr_enabled = not plan
	env.ssao_enabled = not plan
	env.glow_enabled = not plan
	var sun := $Sun as DirectionalLight3D
	sun.shadow_enabled = not plan
	Gfx.limit_scene(env, sun)


## 그래픽 품질이 바뀌면(설정·자동) 지금 시점 그대로 장면 효과를 다시
func apply_gfx() -> void:
	_scene_fx(_plan_view_mode)


## 코스 크기에 맞춘 안개·그림자·가시 거리(11-29 PM: 26 m 넘는 코스(IROS 2026 43.9 × 23.5 m)가 코스 고르기·레이스 준비에서
## 안 보였다 — 조감 카메라가 66 m 떨어져 있는데 안개가 46 m에서 끝나 모두 검게 덮였다). 코스 전체를 보는 구도(조감·전체)는
## 카메라 거리(race_camera._static_target과 같은 식)에서 코스 끝까지를 안개 시작 밖에 두고, 그림자 거리도 그만큼 늘린다.
## 차 가까이의 구도(따라가기·추격·결과·메뉴)는 홀 분위기의 원래 값(14~46 m, 그림자 30 m).
func _fit_to_course(mode: String) -> void:
	var env: Environment = $WorldEnvironment.environment
	var sun := $Sun as DirectionalLight3D
	var r: Rect2 = cam.track_rect
	var long_span := maxf(r.size.x, r.size.y)
	var short_span := minf(r.size.x, r.size.y)
	if mode in ["overview", "full", "low", "upper"]:
		var d := maxf(long_span * 1.5, short_span * 2.0) if mode != "full" else maxf(long_span, short_span * 1.6)
		var reach := d * 1.6 + long_span                 # 카메라에서 코스 먼 끝까지(구도 맞춤이 거리를 늘릴 수 있어 넉넉히)
		env.fog_depth_begin = maxf(14.0, reach * 1.05)
		env.fog_depth_end = maxf(46.0, reach * 1.8)
		sun.directional_shadow_max_distance = maxf(90.0, reach * 1.2)
		cam.far = maxf(200.0, reach * 2.0)
	else:
		env.fog_depth_begin = 14.0
		env.fog_depth_end = 46.0
		sun.directional_shadow_max_distance = 30.0


## (4차 SPEC §1.2) 세션 준비 카메라: 지금 자리에서 출발선의 차 뒤까지 T초 동안. 장면 효과는 낮은 시점의 것(안개·그림자 켬)
func begin_prep_camera(T: float) -> void:
	var env: Environment = $WorldEnvironment.environment
	env.fog_enabled = true
	env.ssr_enabled = true
	env.ssao_enabled = true
	env.glow_enabled = true
	($Sun as DirectionalLight3D).shadow_enabled = true
	_plan_view_mode = false
	Gfx.limit_scene(env, $Sun as DirectionalLight3D)
	track_view.set_grid(0.0)
	cam.begin_prep(T)


## 차를 지금 코스의 출발 자리에 세운다(결과 화면에서 다시 달리기: 준비 카메라가 출발선의 차로 내려오게)
func place_at_start() -> void:
	var st: Dictionary = track.get("start", {})
	if st.is_empty() or not st.has("x"):
		return
	car_view.set_state({"x": float(st.get("spawn_x", st.x)), "y": float(st.get("spawn_y", st.y)),
		"yaw": float(st.get("spawn_yaw", st.get("yaw", 0.0))), "steer": 0.0})


func next_camera() -> String:
	var m: String = cam.next_mode()
	set_camera(m)
	return m


## (M7-A 본선) 상대 차를 보이거나 숨기고, 카메라 순환에 '상대 따라가기'를 넣거나 뺀다
func set_two_cars(on: bool) -> void:
	opp_view.visible = on and not in_garage
	cam.rival_ok = on
	if not on and cam.mode == "rival":
		set_camera("follow")


## 지금 카메라가 따라가는 차(0 내 차, 1 상대): 서버에 보는 차를 알릴 때·HUD 속도
func followed_car() -> int:
	return 1 if cam.mode == "rival" else 0


func set_layer(name: String, on: bool) -> void:
	match name:
		"lidar":
			lidar_view.visible = on
			cloud_view.set_enabled(on)
		"plan":
			plan_view.visible = on
			if not on:
				plan_view.set_plan(null)


## BEV(직교): LiDAR 점 크기를 확대 배율에 맞춘다(지름 약 3 cm, 3~8 px). 궤적·접촉 고리는 세계 크기라 저절로 맞는다
func _process(_dt: float) -> void:
	if cam.mode == "prep":
		# 내려오는 동안: 천장 아래로 들어오면 홀(벽·천장 조명)이 보인다
		$Hall.visible = cam.global_transform.origin.y < 6.6 and not in_garage
	if cam.mode == "bev" and lidar_view.material_override:
		var px_per_m := 1200.0 / maxf(cam.bev_span, 1.0)
		lidar_view.material_override.point_size = clampf(0.03 * px_per_m, 3.0, 8.0)
