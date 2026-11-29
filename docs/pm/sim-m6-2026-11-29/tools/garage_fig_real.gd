extends SceneTree
## (M6-S 3단계) 차고 3D 시야 그림을 실제 시뮬레이터 스캔으로(garage_fig_check.gd의 02·03은 그림용 무늬였음): garage_scan_real.py가
## 둥근 방(반지름 2.5 m 벽 + 바닥)에서 1초 돌린 시뮬레이터 점(scan_fast = 한 프레임, scan_slow = 1초)을 차고 장면(garage_view.gd)에
## 넣어 뒤 위에서 본 그림. 카메라·장면은 garage_fig_check.gd와 같음(비교용).
## 실행(화면 있는 Godot, 창 8×8): cd game && env -u WAYLAND_DISPLAY DISPLAY=:0 ./tools/godot.sh --path .capture_host --resolution 8x8 \
##   -s <이 파일의 절대 경로> -- <garage_scan_real.json> '<출력_%d.png>'
var vps: Array = []
var n := 0


func _init() -> void:
	var args := OS.get_cmdline_user_args()
	var doc: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(args[0]))
	# 그림마다 한 시간 창: 기종마다 한 프레임(0.1 s), 비반복형은 1초 누적을 한 장 더(누적 점을 밝게 그려 덮임이 보이게)
	var jobs: Array = []
	for c in doc.cases:
		jobs.append([c, PackedFloat32Array(c.scan_fast), String(c.name) + " 0.1 s"])
		if (c.scan_slow as Array).size() >= 3:
			jobs.append([c, PackedFloat32Array(c.scan_slow), String(c.name) + " 1 s"])
	for jb in jobs:
		var c: Dictionary = jb[0]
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
		var lid: Dictionary = (c.lidar as Dictionary).duplicate()
		lid["scan_fast"] = jb[1]
		lid["scan_slow"] = PackedFloat32Array()
		vps.append([vp, g, lid, String(jb[2])])
	process_frame.connect(_tick)


func _tick() -> void:
	n += 1
	if n == 2:
		for it in vps:
			it[1].set_lidar(it[2])
			it[1].set_fan_visible(true)
			print("case ", it[3], " real=", it[1].has_real_scan(), " points=", it[1].pattern_points, " rings=", it[1].channel_rings)
	if n == 10:
		var out := OS.get_cmdline_user_args()[1]
		for i in vps.size():
			(vps[i][0] as SubViewport).get_texture().get_image().save_png(out % i)
		print("saved")
		quit()
