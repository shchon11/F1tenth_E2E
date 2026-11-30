## 앱 전역(자동 로드 App): 명령줄 인자, 에이전트용 캡처·측정, 대화형 창 처리.
##
## 사용자 인자(`--` 뒤):
##   --server=host:port  --transport=tcp|ws|udp|shm  --autostart   (연결 뒤 start 명령)
##   --camera=chase|top  --capture=<png 경로>  --capture-after=<초>  --capture-size=1920x1200
##   --metrics=<json 경로>  --quit-after=<초>  --offscreen
## M1 흐름 캡처: --capture-plan=setup:3,live:15,live:40,result:3  --capture-dir=<폴더>
##   화면 이름과 그 화면에 들어간 뒤의 초. 계획을 다 찍으면 앱이 스스로 끝난다(--quit-after-plan=<초>, 기본 1.5).
##   --spec=<json> --go-after=<초> 는 main.gd가 읽는다(준비 화면에서 고르고 출발).
## --offscreen: 화면을 가로채지 않는 에이전트 모드. 창은 실행기(tools/tenth.py)가 만든 override.cfg 덕에
##   포커스를 받지 않는 8×8 창으로 생기고, 장면은 content_scale(viewport)로 캡처 해상도 그대로 렌더된다.
extends Node

var args := {}
var offscreen := false
var _t0_ms := 0
var _captured := false
var _fps_samples: Array = []
var _frame_ms: Array = []
var _gpu_ms: Array = []       # (12-01) 화면 한 장을 그리는 GPU 시간 [ms] (RenderingServer 잼)
var _tick_us: Array = []      # 그 화면의 시각 [µs] (최근 구간 통계)
var _last_tick := 0
var _inject: Array = []      # [[동작, 초], ...] 남은 입력 주입
var _plan: Array = []        # [[화면, 초, 찍음], ...]
var _entered := {}           # 화면 -> 처음 들어간 시각
var _plan_done_at := -1.0
var _shots := 0
# --burst=<화면>:<시작 초>:<길이 초>:<간격 초>[:<가로 픽셀>] : 연속 캡처(카메라 흔들림 측정). 메모리에 줄여 담았다가
# 끝나면 한꺼번에 PNG로 쓴다(찍는 동안 디스크 쓰기로 프레임이 밀리지 않게) + 프레임마다 카메라·차 자세 JSON.
var _burst := {}
var _burst_imgs: Array = []
var _burst_log: Array = []
var _burst_next := 0.0
var _burst_done := true


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	args = parse_args(OS.get_cmdline_user_args())
	offscreen = args.has("offscreen")
	# --inject=race_toggle@4,race_reset@7 : 정해진 시각에 입력 동작을 넣는다(키보드 없이 입력 경로 전체를 시험)
	for item in String(args.get("inject", "")).split(",", false):
		var p := item.split("@")
		_inject.append([p[0], float(p[1])])
	for item in String(args.get("capture-plan", "")).split(",", false):
		var p := item.split(":")
		_plan.append([p[0], float(p[1]), false])
	if args.has("burst"):
		var b := String(args["burst"]).split(":")
		_burst = {"screen": b[0], "start": float(b[1]), "len": float(b[2]), "dt": float(b[3]),
			"w": int(b[4]) if b.size() > 4 else 960}
		_burst_done = false
	_t0_ms = Time.get_ticks_msec()
	var size := capture_size()
	if offscreen:
		get_tree().root.content_scale_mode = Window.CONTENT_SCALE_MODE_VIEWPORT
		get_tree().root.content_scale_size = size
		get_tree().root.content_scale_aspect = Window.CONTENT_SCALE_ASPECT_IGNORE
		Engine.max_fps = int(args.get("max-fps", 60))   # 0 = 제한 없음(렌더 여유 측정용, 수직 동기도 꺼야 함)
	else:
		DisplayServer.window_set_title("TENTH")


static func parse_args(raw: PackedStringArray) -> Dictionary:
	var d := {}
	for a in raw:
		if not a.begins_with("--"):
			continue
		var kv := a.substr(2).split("=", true, 1)
		d[kv[0]] = kv[1] if kv.size() > 1 else true
	return d


func arg(name: String, default: Variant = null) -> Variant:
	return args.get(name, default)


func capture_size() -> Vector2i:
	var s := String(args.get("capture-size", "1920x1200")).split("x")
	return Vector2i(int(s[0]), int(s[1]))


func server_endpoint() -> Array:
	var s := String(args.get("server", "127.0.0.1:47800"))
	var i := s.rfind(":")
	return [s.substr(0, i), int(s.substr(i + 1))]


func elapsed_s() -> float:
	return (Time.get_ticks_msec() - _t0_ms) / 1000.0


func _process(_dt: float) -> void:
	var now := Time.get_ticks_usec()
	if _last_tick > 0:
		_frame_ms.append((now - _last_tick) / 1000.0)
		if _frame_ms.size() > 20000:
			_frame_ms.remove_at(0)
	_last_tick = now
	var vp := get_tree().root.get_viewport_rid()
	RenderingServer.viewport_set_measure_render_time(vp, true)
	_gpu_ms.append(RenderingServer.viewport_get_measured_render_time_gpu(vp))
	_tick_us.append(now)
	if _gpu_ms.size() > 20000:
		_gpu_ms.remove_at(0)
		_tick_us.remove_at(0)
	var t := elapsed_s()
	while not _inject.is_empty() and t >= float(_inject[0][1]):
		var name: String = _inject.pop_front()[0]
		for pressed in [true, false]:
			var ev := InputEventAction.new()
			ev.action = name
			ev.pressed = pressed
			Input.parse_input_event(ev)
		print("TENTH_INJECT %s @ %.2f s" % [name, t])
	if args.has("capture") and not _captured and t >= float(args.get("capture-after", 5.0)):
		_captured = true
		_capture(String(args["capture"]))
	for item in _plan:
		if not item[2] and _entered.has(item[0]) and t - float(_entered[item[0]]) >= float(item[1]):
			item[2] = true
			_shots += 1
			var d := String(args.get("capture-dir", "user://captures"))
			_capture_to(d.path_join("%02d_%s_%ds.png" % [_shots, item[0], int(item[1])]))
	if not _burst_done and _entered.has(_burst.screen):
		var bt := t - float(_entered[_burst.screen]) - float(_burst.start)
		if bt >= _burst_next and bt <= float(_burst.len) + 1e-6:
			_burst_next += float(_burst.dt)
			_burst_grab(bt)
		elif bt > float(_burst.len):
			_burst_done = true
			_burst_save()
	if (not _plan.is_empty() or not _burst.is_empty()) and not args.has("steps") and _plan_done_at < 0.0 \
			and _plan.all(func(x): return x[2]) and _burst_done:
		_plan_done_at = t
	if _plan_done_at > 0.0 and t - _plan_done_at >= float(args.get("quit-after-plan", 1.5)):
		finish()
	if args.has("quit-after") and t >= float(args["quit-after"]):
		finish()


func _burst_grab(bt: float) -> void:
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	var w := int(_burst.w)
	if w > 0 and img.get_width() > w:
		img.resize(w, int(round(float(img.get_height()) * w / img.get_width())), Image.INTERPOLATE_BILINEAR)
	_burst_imgs.append(img)
	var cam := get_viewport().get_camera_3d()
	var row := {"t": bt, "frame": Engine.get_frames_drawn()}
	if cam != null:
		var e := cam.global_transform.basis.get_euler()
		var o := cam.global_transform.origin
		row["cam"] = [o.x, o.y, o.z, e.x, e.y, e.z, cam.fov]
	var car := get_tree().root.find_child("Car", true, false) as Node3D
	if car != null:
		var co := car.global_transform.origin
		row["car"] = [co.x, co.y, co.z, car.global_transform.basis.get_euler().y]
		if cam != null and not cam.is_position_behind(co):
			# 추격 시점 확인(11-29): 차의 화면 좌표와, 카메라 수평 방향과 차 진행 방향의 차이(지연 각)
			var px := cam.unproject_position(co)
			row["car_px"] = [px.x, px.y]
			var cf := -cam.global_transform.basis.z
			if "vel_world" in car:
				var vw: Vector3 = car.get("vel_world")
				if Vector2(vw.x, vw.z).length() > 0.5:
					row["lag_deg"] = rad_to_deg(wrapf(atan2(-vw.z, vw.x) - atan2(-cf.z, cf.x), -PI, PI))
			row["car_yaw"] = car.global_transform.basis.get_euler().y
		if "spin_r" in car:
			row["wheel"] = {"spin_f": car.get("spin_f"), "spin_r": car.get("spin_r"), "wf": car.get("wheel_speed_f"),
				"wr": car.get("wheel_speed_r"), "steer": car.get("steer"), "roll": car.get("roll"), "pitch": car.get("pitch"),
				"speed": car.get("speed")}
	row["sim_t"] = float(SimLink.state.get("t", 0.0))
	_burst_log.append(row)


func _burst_save() -> void:
	var d := String(args.get("capture-dir", "user://captures")).path_join(String(_burst.get("dir", "burst")))
	var abs_dir := d if d.is_absolute_path() else ProjectSettings.globalize_path("res://").path_join(d)
	DirAccess.make_dir_recursive_absolute(abs_dir)
	for i in _burst_imgs.size():
		(_burst_imgs[i] as Image).save_png(abs_dir.path_join("b_%03d.png" % i))
	var f := FileAccess.open(abs_dir.path_join("burst.json"), FileAccess.WRITE)
	f.store_string(JSON.stringify(_burst_log, " "))
	f.close()
	print("TENTH_BURST %s %d" % [abs_dir, _burst_imgs.size()])
	_burst_imgs.clear()


## 자동 흐름의 {"burst": [길이 초, 간격 초, 가로 픽셀, 폴더 이름]}: 지금부터 연속 캡처(지금 화면 기준).
func start_burst(screen: String, length: float, every: float, width: int, folder: String = "burst") -> void:
	_burst = {"screen": screen, "start": elapsed_s() - float(_entered.get(screen, elapsed_s())), "len": length,
		"dt": every, "w": width, "dir": folder}
	_burst_imgs.clear()
	_burst_log.clear()
	_burst_next = 0.0
	_burst_done = false


## 이름을 붙여 한 장(자동 흐름 --steps의 shot): <capture-dir>/<번호>_<이름>.png
func shot(name: String) -> void:
	_shots += 1
	var d := String(args.get("capture-dir", "user://captures"))
	_capture_to(d.path_join("%02d_%s.png" % [_shots, name]))


## 화면 이름이 바뀔 때 main.gd가 부른다(캡처 계획의 기준 시각).
func screen_entered(name: String) -> void:
	if not _entered.has(name):
		_entered[name] = elapsed_s()


func _capture_to(path: String) -> void:
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	var abs_path := path if path.is_absolute_path() else ProjectSettings.globalize_path("res://").path_join(path)
	DirAccess.make_dir_recursive_absolute(abs_path.get_base_dir())
	var err := img.save_png(abs_path)
	print("TENTH_CAPTURE %s %dx%d %s" % [abs_path, img.get_width(), img.get_height(), error_string(err)])


func _capture(path: String) -> void:
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	var abs_path := path if path.is_absolute_path() else ProjectSettings.globalize_path("res://").path_join(path)
	DirAccess.make_dir_recursive_absolute(abs_path.get_base_dir())
	var err := img.save_png(abs_path)
	print("TENTH_CAPTURE %s %dx%d %s" % [abs_path, img.get_width(), img.get_height(), error_string(err)])
	if not args.has("quit-after"):
		finish()


## 측정 결과를 쓰고 끝낸다(메트릭 경로가 있으면).
func finish() -> void:
	if args.has("metrics"):
		var fps := 1000.0 / maxf(SimLink.percentile(_frame_ms, 0.5), 0.001)
		var m := {
			"transport": SimLink.transport, "elapsed_s": elapsed_s(),
			"frames_rendered": Engine.get_frames_drawn(), "fps_median": fps,
			"frame_ms_p50": SimLink.percentile(_frame_ms, 0.5), "frame_ms_p95": SimLink.percentile(_frame_ms, 0.95),
			"frame_ms_p99": SimLink.percentile(_frame_ms, 0.99),
			"state_frames": SimLink.stats.frames, "bytes": SimLink.stats.bytes,
			"latency_ms_p50": SimLink.percentile(SimLink.stats.latency_ms, 0.5),
			"latency_ms_p95": SimLink.percentile(SimLink.stats.latency_ms, 0.95),
			"rtt_ms_p50": SimLink.percentile(SimLink.stats.rtt_ms, 0.5),
			"rtt_ms_p95": SimLink.percentile(SimLink.stats.rtt_ms, 0.95),
			"decode_us_p50": SimLink.percentile(SimLink.stats.decode_us, 0.5),
			"seq_gaps": SimLink.stats.seq_gaps, "torn": SimLink.stats.torn,
			"ack_ms": SimLink.stats.ack_ms, "cmd_to_state_ms": SimLink.stats.cmd_to_state_ms,
			"apply_ms_p50": SimLink.percentile(get_meta("apply_ms", []), 0.5) if has_meta("apply_ms") else NAN,
			"gpu_ms_p50": SimLink.percentile(_gpu_ms, 0.5), "gpu_ms_p95": SimLink.percentile(_gpu_ms, 0.95),
			"adapter": RenderingServer.get_video_adapter_name(),
			"driver": RenderingServer.get_current_rendering_driver_name(),
			"method": RenderingServer.get_current_rendering_method(),
			"godot": Engine.get_version_info().string,
		}
		var path := String(args["metrics"])
		var abs_path := path if path.is_absolute_path() else ProjectSettings.globalize_path("res://").path_join(path)
		DirAccess.make_dir_recursive_absolute(abs_path.get_base_dir())
		var f := FileAccess.open(abs_path, FileAccess.WRITE)
		f.store_string(JSON.stringify(m, "  "))
		f.close()
		print("TENTH_METRICS " + JSON.stringify(m))
	get_tree().quit()


## 최근 s초의 화면 간격·GPU 시간(가운데·95 %) [ms]: 측정 흐름의 프로브
func recent_stats(s: float) -> Dictionary:
	var now := Time.get_ticks_usec()
	var fr: Array = []
	var gp: Array = []
	var n := mini(_tick_us.size(), _frame_ms.size())
	for i in range(n - 1, -1, -1):
		if now - int(_tick_us[_tick_us.size() - n + i]) > int(s * 1e6):
			break
		fr.append(_frame_ms[_frame_ms.size() - n + i])
		gp.append(_gpu_ms[_gpu_ms.size() - n + i])
	return {"frames": fr.size(), "frame_ms_p50": snappedf(SimLink.percentile(fr, 0.5), 0.01),
		"frame_ms_p95": snappedf(SimLink.percentile(fr, 0.95), 0.01), "gpu_ms_p50": snappedf(SimLink.percentile(gp, 0.5), 0.01),
		"gpu_ms_p95": snappedf(SimLink.percentile(gp, 0.95), 0.01)}


func record_apply_ms(v: float) -> void:
	var a: Array = get_meta("apply_ms", [])
	a.append(v)
	if a.size() > 20000:
		a.remove_at(0)
	set_meta("apply_ms", a)
