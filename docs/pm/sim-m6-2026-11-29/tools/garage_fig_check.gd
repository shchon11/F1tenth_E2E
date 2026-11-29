extends SceneTree
## 차고 시야 그림 확인(일회용): 세 가지 센서(2D 360° 뒤 가림 / 3D 회전 32채널 / 3D 비반복 앞 70°)를 뒤 위에서 본 그림 셋
## 실행(화면 있는 Godot, 창 8×8): cd game && env -u WAYLAND_DISPLAY DISPLAY=:0 ./tools/godot.sh --path .capture_host --resolution 8x8 -s <이 파일의 절대 경로> -- '<출력_%d.png>'
var vps: Array = []
var n := 0
const CASES := [
	{"fov": TAU, "occlusion": [[2.35619, 3.14159], [-3.14159, -2.35619]], "range_max": 30.0, "type": "2d"},
	{"fov": TAU, "occlusion": [[2.35619, 3.14159], [-3.14159, -2.35619]], "range_max": 30.0, "type": "3d",
		"vfov_min": -0.436, "vfov_max": 0.262, "channels": 32.0, "mount_z": 0.2},
	{"fov": 1.2287, "occlusion": [], "range_max": 30.0, "type": "3d", "vfov_min": -0.674, "vfov_max": 0.674, "channels": 0.0,
		"mount_z": 0.2},
]
func _init() -> void:
	for c in CASES:
		var vp := SubViewport.new()
		vp.size = Vector2i(960, 600)
		vp.own_world_3d = true
		vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
		root.add_child(vp)
		var env := WorldEnvironment.new()
		var e := Environment.new()
		e.background_mode = Environment.BG_COLOR
		e.background_color = Color(0.05, 0.05, 0.06)
		e.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
		e.ambient_light_color = Color(0.8, 0.8, 0.8)
		env.environment = e
		vp.add_child(env)
		var sun := DirectionalLight3D.new()
		sun.rotation_degrees = Vector3(-60, 30, 0)
		vp.add_child(sun)
		var cam := Camera3D.new()
		vp.add_child(cam)
		cam.look_at_from_position(Vector3(-3.2, 3.0, 2.2), Vector3(0.6, 0.0, 0.0), Vector3.UP)
		cam.current = true
		var cv = load("res://scripts/race/car_view.gd").new()
		vp.add_child(cv)
		cv.set_state({"x": 0.0, "y": 0.0, "yaw": 0.0, "steer": 0.0})
		var g := Node3D.new()
		g.set_script(load("res://scripts/race/garage_view.gd"))
		vp.add_child(g)
		vps.append([vp, g, c])
	process_frame.connect(_tick)
func _tick() -> void:
	n += 1
	if n == 2:
		for it in vps:
			it[1].set_lidar(it[2])
			it[1].set_fan_visible(true)
			print("case arcs=", it[1].arcs, " rings=", it[1].channel_rings, " pattern=", it[1].pattern_points)
	if n == 10:
		var out := OS.get_cmdline_user_args()[0]
		for i in vps.size():
			(vps[i][0] as SubViewport).get_texture().get_image().save_png(out % i)
		print("saved")
		quit()
