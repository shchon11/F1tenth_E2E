## 주행 장면(3D): 코스·상자·궤적·차·LiDAR 점·카메라. 데이터를 받는 입구는 build/begin/apply 셋뿐.
extends Node3D

@onready var track_view: Node3D = $Track
@onready var boxes_view: Node3D = $Boxes
@onready var plan_view: MeshInstance3D = $Plan
@onready var car_view: Node3D = $Car
@onready var lidar_view: MeshInstance3D = $Lidar
@onready var cam: Camera3D = $Camera

var track: Dictionary = {}


func _ready() -> void:
	cam.follow = car_view
	cam.set_mode("follow", true)


func build(p_track: Dictionary) -> void:
	track = p_track
	preview_course = ""
	track_view.build(p_track)
	$Hall.build(track_view.bounds)
	lidar_view.configure(p_track.get("lidar", {}))
	cam.set_track_rect(track_view.bounds)
	boxes_view.setup(p_track.get("boxes", []))
	set_camera(cam.mode)
	print("TENTH_TRACK %s %.1f m hoses=%d hose_vertices=%d" % [p_track.get("name", "?"), float(p_track.get("length_m", 0.0)),
		p_track.get("hoses", []).size(), track_view.hose_vertices])


## 메뉴·준비 화면의 장면: 세션 없이 서버 미리 보기(코스 기하 + 상자 + 출발 자세)로 그린다.
var preview_course := ""
var preview_key := ""


## 출발·결승선(흰 띠): 미리 보기·편집에서 출발선 자리를 그린다(세션은 track의 sectors로 그린다).
func set_start_line(st: Dictionary) -> void:
	track_view.set_start_line(st)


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
	boxes_view.setup(pv.get("boxes", []))
	boxes_view.set_poses([], true)
	var st: Dictionary = pv.get("start", {})
	if not st.is_empty():
		set_start_line(st)
		car_view.set_state({"x": float(st.get("spawn_x", st.x)), "y": float(st.get("spawn_y", st.y)),
			"yaw": float(st.get("spawn_yaw", st.yaw)), "steer": 0.0})
	lidar_view._mesh.clear_surfaces()
	plan_view.set_plan(null)
	if cam.mode in ["show", "overview"]:
		set_camera(cam.mode)


func apply_state(st: Dictionary) -> void:
	var cars: Array = st.get("cars", [])
	if cars.size() > 0:
		car_view.push(cars[0], float(st.get("t", 0.0)), String(st.get("status", "")))
	var scans: Array = st.get("scans", [])
	if scans.size() > 0 and lidar_view.visible:
		lidar_view.set_scan(scans[0])
	if plan_view.visible:
		plan_view.set_plan(st.get("plan"))
	if st.has("boxes"):
		boxes_view.set_poses(st.get("boxes", []), bool(st.get("boxes_on", false)), st.get("alive", []))


func set_camera(mode: String, instant: bool = false) -> void:
	cam.set_mode(mode, instant)
	# 위에서 보기는 정사영이라 거리 안개를 끄고, 천장(홀)을 숨기고, 바닥 격자를 보인다(재기 좋게)
	var plan := mode in ["top", "plan"]
	$WorldEnvironment.environment.fog_enabled = not plan
	# 정사영에서 SSR·SSAO·글로우는 화면 공간 얼룩만 만든다(11-29 캡처: 위에서 보는 화면에 회색 구름·네모 얼룩)
	$WorldEnvironment.environment.ssr_enabled = not plan
	$WorldEnvironment.environment.ssao_enabled = not plan
	$WorldEnvironment.environment.glow_enabled = not plan
	# 해 그림자: 카메라에서 그림자 거리 끝에 바닥이 걸리면 그림자 지도 타일이 네모 얼룩으로 보인다(위에서 보는 화면은
	# 카메라가 30 m 위). 위에서 보는 화면은 끄고, 코스 전체를 보는 높은 구도는 거리를 늘린다
	var sun := $Sun as DirectionalLight3D
	sun.shadow_enabled = not plan
	sun.directional_shadow_max_distance = 90.0 if mode in ["overview", "full"] else 30.0
	# 홀(벽·천장 조명)은 홀 안의 낮은 시점에서만: 코스 전체를 높이서 보는 구도는 천장 위에 있다
	$Hall.visible = mode in ["follow", "chase", "show", "result"]
	track_view.set_grid(0.6 if plan else 0.0)
	if lidar_view.material_override:
		lidar_view.material_override.point_size = 3.0 if mode != "top" else 2.0


func next_camera() -> String:
	var m: String = cam.next_mode()
	set_camera(m)
	return m


func set_layer(name: String, on: bool) -> void:
	match name:
		"lidar":
			lidar_view.visible = on
		"plan":
			plan_view.visible = on
			if not on:
				plan_view.set_plan(null)
