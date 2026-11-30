extends TestCase
## M6-S 화면 시험(서버 없이): 차고 기종 줄의 출처(규격 + 규격서, 저장 전·후), 360° LiDAR 점(서버 각도 머리, 가림, 프레임
## 유지, 빔을 쏜 자리), 3D 점 구름 보기(합성 pts3), 차고 시야 그림(360° 고리·가림·3D 원뿔·채널 고리·비반복 무늬).

const CAR := "res://tests/fixtures/car_view.json"
const S2 := "SLAMTEC RPLIDAR S2"
const S2_PDF := "RPLIDAR-S2M1_v2.3_en_mirror-gargantua.pdf"
const OCC := [[2.35619, 3.14159], [-3.14159, -2.35619]]


func _json(p: String) -> Dictionary:
	return JSON.parse_string(FileAccess.get_file_as_string(p))


## 서버 car 메시지 모양(M6-S): 고정 자료(옛 판)에 기종 줄(preset) · 차체 가림 줄 · 기종 목록(pdf·verdict)을 얹는다
func _car_msg(model: String) -> Dictionary:
	var m := _json(CAR)
	var c: Dictionary = m.car
	for b in c.branches:
		if String(b.id) != "sensors":
			continue
		for r in b.rows:
			if String(r.key) == "lidar.model":
				r.kind = "preset"
				r.readonly = false
				r.v = model
				r.text = model
				r.detail = [["출처", "제원"]]
		(b.rows as Array).append({"key": "lidar.occlusion", "label": "차체 가림", "text": "없음", "detail": [["출처", "제원"], ["시뮬", "읽기 전용"]],
			"readonly": true, "kind": "text", "unit": "", "scale": 1.0, "dec": 3, "step": null, "lo": null, "hi": null, "v": [],
			"range": null, "src": "spec", "edited": false})
	var lid := [
		{"name": "Hokuyo UST-10LX", "pdf": "UST-10LX_mirror-bremen.pdf", "verdict": "partial", "rows": {
			"lidar.fov": {"v": 4.71238898, "range": null, "text": "270°", "detail": [["출처", "제원"]]},
			"lidar.occlusion": {"v": [], "range": null, "text": "없음", "detail": [["출처", "제원"], ["시뮬", "읽기 전용"]]}}},
		{"name": S2, "pdf": S2_PDF, "verdict": "verified", "rows": {
			"lidar.fov": {"v": TAU, "range": null, "text": "360°", "detail": [["출처", "제원"]]},
			"lidar.beams": {"v": 3200.0, "range": null, "text": "3200", "detail": [["출처", "제원"], ["시뮬", "읽기 전용"]]},
			"lidar.occlusion": {"v": OCC, "range": null, "text": "뒤 90°", "detail": [["출처", "가정"], ["시뮬", "읽기 전용"]]}}},
		{"name": "Hokuyo UST-20LX", "pdf": "", "verdict": "no_pdf", "rows": {}}]
	c.presets = {"compute.model": [{"name": "Jetson AGX Orin", "range": [0.003, 0.017], "rows": {}}], "lidar.model": lid}
	return m


func _garage(model: String) -> Control:
	var g := Control.new()
	g.set_script(load("res://scripts/screens/garage.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(g)
	g._build()
	var m := _car_msg(model)
	g.cars = [{"id": m.car.id, "name": m.car.name}]
	g._on_data("car", m)
	return g


func test_garage_model_source_follows_datasheet() -> void:
	var g := _garage("Hokuyo UST-10LX")
	g.open_branch("sensors")
	eq(g._detail_of(g._row_data("lidar.model")), [[Copy.GARAGE_SRC, Copy.GARAGE_SRC_SPEC], [Copy.GARAGE_SRC_SPEC_DOC, "UST-10LX"]], "저장된 기종: 규격 + 규격서")
	g.step("lidar.model", 1)
	eq(String(g.pending["lidar.model"]), S2, "다음 기종 = S2")
	var det: Array = g._detail_of(g._row_data("lidar.model"))
	eq(det, [[Copy.GARAGE_SRC, Copy.GARAGE_SRC_SPEC], [Copy.GARAGE_SRC_SPEC_DOC, "RPLIDAR-S2M1_v2.3_en"]], "고른 기종(저장 전): 규격 + 문서 이름(.pdf·내려받은 곳 뺌)")
	check(not det.any(func(p): return String(p[1]) == Copy.GARAGE_SRC_ASSUMED), "기종 줄에 '추정' 없음")
	eq(g._detail_of(g._row_data("lidar.fov")), [[Copy.GARAGE_SRC, Copy.GARAGE_SRC_SPEC]], "딸린 시야 = 그 기종의 규격")
	var occ: Array = g._detail_of(g._row_data("lidar.occlusion"))
	check(occ.any(func(p): return p[0] == Copy.GARAGE_SRC and p[1] == Copy.GARAGE_SRC_ASSUMED), "차체 가림(정말 가정인 값)만 '가정'")
	var row: ValueRow = g._rows["lidar.model"]
	check(row._detail == det, "화면 줄의 펼친 값도 같음")
	g.step("lidar.model", 1)
	eq(g._detail_of(g._row_data("lidar.model")), [[Copy.GARAGE_SRC, Copy.GARAGE_SRC_SPEC], [Copy.GARAGE_SRC_STATE, Copy.GARAGE_SRC_UNCONFIRMED]], "규격서와 대조 못 한 기종 = 규격 + 미확인")
	g.typed("lidar.range_max", "12")
	eq(g._detail_of(g._row_data("lidar.range_max")), [[Copy.GARAGE_SRC, Copy.GARAGE_SRC_ASSUMED]], "손으로 바꾼 값은 여전히 가정")
	# 저장 뒤: 서버가 보낸 차(lidar.model = S2, saved)도 같은 출처 줄
	var m := _car_msg(S2)
	m["saved"] = true
	g._on_data("car", m)
	check(g.pending.is_empty(), "저장되면 바꾼 값 없음")
	eq(g._detail_of(g._row_data("lidar.model")), [[Copy.GARAGE_SRC, Copy.GARAGE_SRC_SPEC], [Copy.GARAGE_SRC_SPEC_DOC, "RPLIDAR-S2M1_v2.3_en"]], "저장된 S2: 규격 + 규격서")
	g.queue_free()


func test_garage_scene_gets_360_and_occlusion() -> void:
	var g := _garage("Hokuyo UST-10LX")
	var got := {}
	g.scene_changed.connect(func(mode, data): got["data"] = data)
	g.open_branch("sensors")
	eq(String(got.data.type), "2d", "2D 기종(상하 시야 줄 없음)")
	eq((got.data.occlusion as Array).size(), 0, "UST-10LX: 가림 없음")
	g.step("lidar.model", 1)
	near(float(got.data.fov), TAU, 1e-6, "S2를 고르면 장면 시야 360°")
	eq((got.data.occlusion as Array).size(), 2, "뒤 90° 가림 구간(±π를 걸친 두 조각)")
	near(float(got.data.vfov_max) - float(got.data.vfov_min), 0.0, 1e-9, "상하 시야 없음(2D)")
	g.queue_free()


func test_scan_points_use_server_angles_and_hold_frames() -> void:
	var lv: MeshInstance3D = MeshInstance3D.new()
	lv.set_script(load("res://scripts/race/lidar_view.gd"))
	var n := 3200
	lv.configure({"n": n, "fov": TAU, "angle_min": -PI, "angle_increment": TAU / n, "range_max": 30.0, "mount": [0.13, 0, 0.11]})
	near(lv.increment, TAU / n, 1e-9, "서버의 각 간격 그대로(2π/n, fov/(n−1) 아님)")
	var rng := PackedFloat32Array()
	var hit := PackedByteArray()
	rng.resize(n)
	hit.resize(n)
	var occluded := 0
	for i in n:
		var a := -PI + i * TAU / n
		var rear := absf(a) >= 0.75 * PI - 1e-6
		rng[i] = 65.533 if rear else 2.0                  # 시뮬의 반환 없음 값(가림 빔)
		hit[i] = 0 if rear else 1
		occluded += 1 if rear else 0
	var scan := {"pose": [0.0, 0.0, 0.0], "ranges": rng, "hit": hit, "t_frame": 1.0}
	lv.set_scan(scan)
	eq(lv.last_points, n - occluded, "반환 없음(거리 한계 넘음)은 그리지 않음")
	eq(lv.last_rear, 0, "뒤 90°에는 점이 없음")
	check(n - occluded > 2390 and n - occluded < 2410, "앞 270°의 빔 약 2400개 (%d)" % (n - occluded))
	var f0: int = lv.frames
	lv.set_scan(scan)
	eq(lv.frames, f0, "같은 프레임(t_frame)이 다시 오면 다시 만들지 않음")
	# 빔을 쏜 자리: 첫 빔은 pose0, 마지막 빔은 pose에서
	var s2 := scan.duplicate()
	s2["t_frame"] = 1.1
	s2["pose0"] = [-0.3, 0.0, 0.0]
	lv.set_scan(s2)
	eq(lv.frames, f0 + 1, "새 프레임은 다시 만듦")
	var arr: Array = lv._mesh.surface_get_arrays(0)
	var v: PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
	# 앞 첫 점 = 빔 401(방위 −135° 바로 안쪽): u = 401/3199 -> x 원점 = −0.3 × (1 − u)
	var i0 := 401
	var u := float(i0) / float(n - 1)
	var a0 := -PI + i0 * TAU / n
	near(v[0].x, -0.3 * (1.0 - u) + 2.0 * cos(a0), 1e-3, "첫 점은 그 빔을 쏜 자리에서")
	# 옛 서버(각 간격 없음) + 360°: 2π/n으로
	lv.configure({"n": n, "fov": TAU, "angle_min": -PI})
	near(lv.increment, TAU / n, 1e-9, "옛 머리라도 360°면 2π/n")
	lv.configure({"n": 1081, "fov": 4.712389, "angle_min": -2.3561945})
	near(lv.increment, 4.712389 / 1080.0, 1e-9, "부채꼴은 fov/(n−1)")
	# 3D 기종: 거리 배열(방위 × 고도)을 한 줄로 그리지 않음(점 구름이 맡음)
	lv.configure({"n": n, "fov": TAU, "angle_min": -PI, "angle_increment": TAU / n, "kind": "3d"})
	lv.set_scan(scan)
	eq(lv.last_points, 0, "3D면 2D 점을 그리지 않음")
	lv.free()


func test_cloud_view_synthetic_pts3() -> void:
	var cv := CloudView.new()
	var p := PackedFloat32Array([1.0, 2.0, 0.0, 1.0, 2.0, 0.3, 4.0, -1.0, 0.9])
	cv.apply_frame({"t": 0.0, "pts3": p, "pts3_new": true})
	check(not cv.visible, "LiDAR 층이 꺼져 있으면 숨김")
	cv.set_enabled(true)
	check(cv.visible, "층을 켜면 보임(자료 있음)")
	cv.apply_frame({"pts3": p, "pts3_new": true})
	eq(cv.last_points, 3, "점 셋")
	var v: PackedVector3Array = cv._mesh.surface_get_arrays(0)[Mesh.ARRAY_VERTEX]
	eq(v[1], Vector3(1.0, 2.0, 0.3), "정점은 받은 시뮬 좌표 그대로")
	var g := cv.transform * v[1]
	check(g.is_equal_approx(Geo.to_godot(1.0, 2.0, 0.3)), "노드 변환 = 시뮬 -> Godot (%s)" % g)
	check(CloudView.gray_of(0.0) < CloudView.gray_of(0.3) and CloudView.gray_of(0.3) < CloudView.gray_of(0.6),
		"높을수록 밝게")
	near(CloudView.gray_of(-1.0), 0.30, 1e-6, "바닥 아래도 가장 어두운 단계")
	near(CloudView.gray_of(5.0), 1.0, 1e-6, "높으면 흰색까지만")
	var f0 := cv.frames
	cv.apply_frame({"pts3": p, "pts3_new": false})
	eq(cv.frames, f0, "pts3_new = false면 다시 만들지 않음")
	cv.apply_frame({"scans": [{"pts3": PackedFloat32Array([0.0, 0.0, 0.1]), "pts3_new": true}]})
	eq(cv.last_points, 1, "scans[0] 안의 pts3도 읽음")
	var big := PackedFloat32Array()
	big.resize(25000 * 3)
	cv.apply_frame({"pts3": big, "pts3_new": true})
	eq(cv.last_points, CloudView.MAX_POINTS, "많아야 20000점")
	cv.apply_frame({"scans": [{"ranges": PackedFloat32Array([1.0])}]})
	check(not cv.visible and not cv.has_data, "pts3 없는 프레임(2D 기종) = 숨김")
	cv.set_enabled(false)
	cv.apply_frame({"pts3": p})
	check(not cv.visible, "층을 끄면 자료가 와도 숨김")
	cv.free()


func _gv() -> Node3D:
	var g := Node3D.new()
	g.set_script(load("res://scripts/race/garage_view.gd"))
	g._ready()
	return g


func test_garage_figure_360_ring_and_3d() -> void:
	var g := _gv()
	g.set_fan_visible(true)
	g.set_lidar({"fov": TAU, "occlusion": [], "range_max": 30.0})
	eq(g.arcs.size(), 1, "360° 가림 없음 = 고리 하나")
	check(g._closed(g.arcs[0]), "닫힌 고리")
	g.set_lidar({"occlusion": OCC})
	eq(g.arcs.size(), 1, "뒤 90° 가림 = 앞 270° 한 구간")
	near(float(g.arcs[0][0]), -0.75 * PI, 1e-4, "−135°부터")
	near(float(g.arcs[0][1]), 0.75 * PI, 1e-4, "+135°까지")
	g.set_lidar({"occlusion": [[-0.2, 0.2]]})
	eq(g.arcs.size(), 1, "앞을 가리면 뒤로 이어진 한 구간(±π에서 이음)")
	near(float(g.arcs[0][1]) - float(g.arcs[0][0]), TAU - 0.4, 1e-4, "360° − 가림")
	g.set_lidar({"fov": 4.712389, "occlusion": []})
	near(float(g.arcs[0][0]), -0.75 * PI, 1e-4, "270° 부채꼴")
	eq(g.channel_rings, 0, "2D: 채널 고리 없음")
	check(g._cone.mesh == null and g._pattern.mesh == null, "2D: 원뿔·무늬 없음")
	# 3D 회전 기종(합성): 16채널 −15° ~ +15°, 높이 0.2 m, 360° 뒤 90° 가림
	g.set_lidar({"fov": TAU, "occlusion": OCC, "type": "3d", "vfov_min": deg_to_rad(-15.0), "vfov_max": deg_to_rad(15.0),
		"channels": 16.0, "mount_z": 0.2, "range_max": 30.0})
	check(g.is_3d(), "3D")
	eq(g.channel_rings, 8, "아래를 보는 8채널이 바닥 고리")
	check(g._cone.mesh != null, "상하 시야 원뿔")
	check(g._pattern.mesh == null, "회전 기종: 비반복 무늬 없음")
	near(g.floor_hit(0.0, deg_to_rad(-15.0)), 0.2 / tan(deg_to_rad(15.0)), 1e-3, "가장 낮은 빔은 0.75 m에서 바닥")
	# 3D 비반복(Livox 앞 보기, 합성): 70° × ±38°
	g.set_lidar({"fov": deg_to_rad(70.0), "occlusion": [], "vfov_min": deg_to_rad(-38.0), "vfov_max": deg_to_rad(38.0),
		"channels": 0.0})
	check(g.pattern_points.x > 1000 and g.pattern_points.y > g.pattern_points.x, "0.1 s · 1 s 무늬 점 (%s)" % g.pattern_points)
	eq((g._pattern.mesh as ArrayMesh).get_surface_count(), 2, "점 두 겹(0.1 s 밝게, 1 s 옅게)")
	# 서버 2단계 모양: pattern "livox" + channels = 레이저 수(4) -> 고리 아닌 무늬
	g.set_lidar({"fov": TAU, "vfov_min": deg_to_rad(-7.0), "vfov_max": deg_to_rad(52.0), "channels": 4.0, "pattern": "livox"})
	check(g.is_nonrepetitive() and g.channel_rings == 0 and g.pattern_points.y > 0, "livox: 채널 고리 없이 무늬 점")
	g.set_lidar({"pattern": "rotating", "channels": 32.0})
	check(not g.is_nonrepetitive() and g.channel_rings > 0 and g._pattern.mesh == null, "rotating 32채널: 바닥 고리")
	g.free()


## 서버 2단계 줄 이름(lidar.kind / fov_v_min / fov_v_max / pattern / channels)도 장면 값으로
func test_garage_scene_reads_stage2_rows() -> void:
	var m := _car_msg("Hokuyo UST-10LX")
	var extra := [["lidar.kind", "text", "3d"], ["lidar.fov_v_min", "num", deg_to_rad(-7.0)],
		["lidar.fov_v_max", "num", deg_to_rad(52.0)], ["lidar.pattern", "text", "livox"], ["lidar.channels", "num", 4.0]]
	for b in m.car.branches:
		if String(b.id) == "sensors":
			for e in extra:
				(b.rows as Array).append({"key": e[0], "label": e[0], "text": str(e[2]), "detail": [], "readonly": true,
					"kind": e[1], "unit": "", "scale": 1.0, "dec": 1, "step": null, "lo": null, "hi": null, "v": e[2],
					"range": null, "src": "spec", "edited": false})
	var g := Control.new()
	g.set_script(load("res://scripts/screens/garage.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(g)
	g._build()
	var got := {}
	g.scene_changed.connect(func(mode, data): got["data"] = data)
	g.cars = [{"id": m.car.id, "name": m.car.name}]
	g._on_data("car", m)
	g.open_branch("sensors")
	eq(String(got.data.type), "3d", "종류 = lidar.kind")
	near(float(got.data.vfov_min), deg_to_rad(-7.0), 1e-6, "세로 시야 아래 = fov_v_min")
	near(float(got.data.vfov_max), deg_to_rad(52.0), 1e-6, "세로 시야 위 = fov_v_max")
	eq(String(got.data.pattern), "livox", "주사 방식")
	near(float(got.data.channels), 4.0, 1e-9, "채널(레이저) 수")
	check(not got.data.has("scan_fast"), "서버 실제 빔 표 점이 없으면 그림용 무늬")
	# (3단계) 서버가 그 기종의 빔 표로 둥근 방을 추적한 점(lidar_scan): 기종 이름이 같을 때만 장면으로
	var m2: Dictionary = m.duplicate(true)
	m2["lidar_scan"] = {"model": "Hokuyo UST-10LX", "fast": PackedFloat32Array([1.0, 0.0, 0.0, 2.5, 0.1, 0.5]),
		"slow": PackedFloat32Array(), "room_r": 2.5, "frames": 10}
	g._on_data("car", m2)
	g.open_branch("sensors")
	eq((got.data.scan_fast as PackedFloat32Array).size(), 6, "실제 점 두 개가 장면으로")
	m2["lidar_scan"]["model"] = "다른 기종"
	g._on_data("car", m2)
	g.open_branch("sensors")
	check(not got.data.has("scan_fast"), "기종이 다르면(바꾼 직후) 넘기지 않음")
	g.queue_free()


## (3단계) 실제 스캔 점이 오면 그림용 무늬·바닥 채널 고리 대신 그 점(0.1 s 밝게, 1 s 옅게)
func test_garage_figure_uses_real_scan_points() -> void:
	var g := _gv()
	g.set_fan_visible(true)
	var fast := PackedFloat32Array()
	for i in 100:
		var a := TAU * float(i) / 100.0
		fast.append_array([2.5 * cos(a), 2.5 * sin(a), 0.3])
	g.set_lidar({"fov": TAU, "occlusion": [], "type": "3d", "vfov_min": deg_to_rad(-15.0), "vfov_max": deg_to_rad(15.0),
		"channels": 16.0, "pattern": "rotating", "mount_z": 0.2, "range_max": 30.0, "scan_fast": fast,
		"scan_slow": PackedFloat32Array([0.0, 1.0, 0.0])})
	check(g.has_real_scan(), "실제 스캔 있음")
	eq(g.channel_rings, 0, "실제 점이 고리를 그림(그림용 바닥 고리 없음)")
	eq(g.pattern_points, Vector2i(100, 1), "0.1 s 100점 · 1 s 1점")
	eq((g._pattern.mesh as ArrayMesh).get_surface_count(), 2, "두 겹")
	g.set_lidar({"pattern": "rotating", "channels": 16.0})
	check(not g.has_real_scan() and g.channel_rings == 8, "점이 안 오면(다른 기종) 그림용 고리로 돌아감")
	g.free()
