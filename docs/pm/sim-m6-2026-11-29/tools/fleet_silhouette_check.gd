extends SceneTree
## 실루엣 크기 확인(일회용): 위에서 정사영으로 3D 모형 한 대 + 옆에 같은 방향의 실루엣 두 대(불투명도 1)를 그려 PNG로
## 실행(화면 있는 Godot, 창 8×8): cd game && env -u WAYLAND_DISPLAY DISPLAY=:0 ./tools/godot.sh --path .capture_host --resolution 8x8 -s <이 파일의 절대 경로> -- <출력.png>
var vp: SubViewport
var n := 0
func _init() -> void:
	vp = SubViewport.new()
	vp.size = Vector2i(1200, 800)
	vp.own_world_3d = true
	vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	vp.transparent_bg = false
	root.add_child(vp)
	var env := WorldEnvironment.new()
	var e := Environment.new()
	e.background_mode = Environment.BG_COLOR
	e.background_color = Color(0.08, 0.08, 0.09)
	e.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	e.ambient_light_color = Color(0.9, 0.9, 0.9)
	env.environment = e
	vp.add_child(env)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-70, 30, 0)
	vp.add_child(sun)
	var cam := Camera3D.new()
	cam.projection = Camera3D.PROJECTION_ORTHOGONAL
	cam.size = 1.6                           # 세로 1.6 m
	cam.position = Vector3(0, 5, 0)
	cam.rotation_degrees = Vector3(-90, 0, 0)
	vp.add_child(cam)
	cam.current = true
	var cv = load("res://scripts/race/car_view.gd").new()
	vp.add_child(cv)
	cv.set_state({"x": 0.0, "y": 0.0, "yaw": 0.0, "steer": 0.0})
	var f := FleetView.new()
	vp.add_child(f)
	f.set_style("cars")
	# 모형 왼쪽 0.45 m · 오른쪽 0.45 m에 같은 자세의 실루엣, 가운데(모형 밑)에도 하나
	f.push(PackedFloat32Array([0.0, 0.0, 0.0]), PackedFloat32Array([0.45, -0.45, 0.0]), PackedFloat32Array([0.0, 0.0, 0.0]),
		PackedInt32Array([0, 1, 2]), 0.1)
	var b := f._mmi.multimesh.buffer
	for i in 3:
		b[16 * i + 15] = 0.8
	f._mmi.multimesh.buffer = b
	f._set_phase(1.0)
	f.set_process(false)
	# 1 cm 격자 대신 외곽 막대: 모형 외곽을 가는 선으로(측정값 확인)
	var ft: Rect2 = f.foot
	print("foot ", ft)
	process_frame.connect(_tick)
func _tick() -> void:
	n += 1
	if n == 8:
		var img := vp.get_texture().get_image()
		img.save_png(OS.get_cmdline_user_args()[0])
		print("saved")
		quit()
