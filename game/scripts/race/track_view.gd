## 코스 그리기. M1 서버의 track 메시지(`hoses`)면 덕트 호스를 둥근 주름관으로, 아니면(스파이크 서버) 옛 메시 그대로.
## 관의 중심선과 반지름은 서버가 물리·LiDAR와 같은 매끄러운 차로 경계에서 만든다(f1sim/server/course_geometry.py):
## 관의 차로 쪽 면 = 차가 닿고 LiDAR가 맞는 면.
extends Node3D

const FLOOR_GRID := preload("res://scripts/race/floor_grid.gdshader")
const FLOOR_LANE := preload("res://scripts/race/floor_lane.gdshader")
const DUCT := preload("res://scripts/race/duct_hose.gdshader")
const SIDES := 14
## 블록 높이[m](그리는 것만: 물리·LiDAR는 막힌 칸 그대로)
const BLOCK_H := 0.25

var bounds := Rect2()
var length_m := 0.0
var start_xform := Transform3D()
var hose_vertices := 0


var _floor_mi: MeshInstance3D            # 지금 바닥(격자·무광을 거는 곳)
var _grid_amount := 0.0


func build(track: Dictionary) -> void:
	# 옛 자식은 바로 떼어 낸다(11-29): queue_free만 하면 이번 프레임 동안 이름 "floor"가 옛 노드에 남아 새 바닥이 다른 이름을
	# 받았고, set_grid가 옛 바닥(곧 지워질)을 찾아 위에서 보는 화면(바퀴 기록·BEV)에 격자·무광이 걸리지 않았다 ->
	# 바닥 얼룩(fbm)과 값 잡음 격자(네모)가 해 빛에 그대로 보였다
	for c in get_children():
		remove_child(c)
		c.queue_free()
	_floor_mi = null
	var b: Array = track.get("bounds", [0, 0, 10, 10])
	bounds = Rect2(b[0], b[1], b[2] - b[0], b[3] - b[1])
	length_m = float(track.get("length_m", 0.0))
	if track.has("hoses"):
		_build_hoses(track.get("hoses", []))
		_build_blocks(track.get("blocks", []))
		_build_walls(track.get("walls_poly", []), float(track.get("duct_height", 0.33)))
		_build_floor(track.get("lane", {}))
		_build_gates(track.get("sectors", []))
	else:
		_build_spike(track)


# ------------------------------------------------------------------ 덕트 호스(둥근 관)
func _build_hoses(hoses: Array) -> void:
	var mat := ShaderMaterial.new()
	mat.shader = DUCT
	mat.set_shader_parameter("base_color", Look.ENT_DUCT)
	hose_vertices = 0
	for h in hoses:
		var m := tube_mesh(h.get("xy", PackedFloat32Array()), h.get("r", PackedFloat32Array()), bool(h.get("closed", false)))
		if m == null:
			continue
		m.surface_set_material(0, mat)
		var mi := MeshInstance3D.new()
		mi.name = "hose_%d" % get_child_count()        # 이름이 겹치면 Godot이 "@MeshInstance3D@.." 로 바꾼다(편집에서 이름으로 숨김)
		mi.mesh = m
		add_child(mi)


# ------------------------------------------------------------------ 블록(12-01)
## 대회장에 하나씩 놓인 블록(서버 course_geometry.blocks: 막힌 칸 덩어리의 크기·방향): 그 크기의 상자. 덕트 대신.
func _build_blocks(blocks: Array) -> void:
	if blocks.is_empty():
		return
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Look.ENT_BLOCK
	mat.roughness = 0.85
	var box := BoxMesh.new()
	box.size = Vector3.ONE
	box.material = mat
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = box
	mm.instance_count = blocks.size()
	for i in blocks.size():
		var b: Dictionary = blocks[i]
		mm.set_instance_transform(i, block_xform(b))
	var mi := MultiMeshInstance3D.new()
	mi.name = "blocks"
	mi.multimesh = mm
	add_child(mi)


## 블록 하나의 놓임: 시뮬 (x, y, yaw) -> Godot (x, 높이/2, -y), Y축으로 yaw, 크기 (w, 높이, d)
static func block_xform(b: Dictionary) -> Transform3D:
	var basis := Basis(Vector3.UP, float(b.get("yaw", 0.0))) * Basis.from_scale(
		Vector3(float(b.get("w", 0.3)), BLOCK_H, float(b.get("d", 0.3))))
	return Transform3D(basis, Vector3(float(b.get("x", 0.0)), 0.5 * BLOCK_H, -float(b.get("y", 0.0))))


## 중심선(평평한 xy, 시뮬 좌표)과 반지름 배열 -> 관 메시. 관은 바닥에 놓인다(중심 높이 = 반지름).
## UV.x = 관을 따라 잰 거리[m](주름 셰이더), TANGENT = 관 방향.
func tube_mesh(xy: PackedFloat32Array, r: PackedFloat32Array, closed: bool) -> ArrayMesh:
	var n := xy.size() / 2
	if n < 3:
		return null
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var tans := PackedFloat32Array()
	var uvs := PackedVector2Array()
	var idx := PackedInt32Array()
	var ring := SIDES + 1
	verts.resize(n * ring)
	norms.resize(n * ring)
	uvs.resize(n * ring)
	tans.resize(n * ring * 4)
	var arc := 0.0
	for i in n:
		var p := Vector2(xy[2 * i], xy[2 * i + 1])
		var ip := (i - 1 + n) % n if closed else maxi(i - 1, 0)
		var inx := (i + 1) % n if closed else mini(i + 1, n - 1)
		var t := Vector2(xy[2 * inx] - xy[2 * ip], xy[2 * inx + 1] - xy[2 * ip + 1]).normalized()
		if i > 0:
			arc += p.distance_to(Vector2(xy[2 * i - 2], xy[2 * i - 1]))
		var rad := float(r[i]) if i < r.size() else 0.15
		var side := Vector3(-t.y, 0.0, -t.x)        # 시뮬 왼쪽 법선 (-t.y, t.x) -> Godot (x, 0, -y)
		var up := Vector3.UP
		var c := Vector3(p.x, rad, -p.y)
		var tg := Vector3(t.x, 0.0, -t.y)
		for k in ring:
			var th := TAU * float(k) / float(SIDES)
			var d := side * cos(th) + up * sin(th)
			var j := i * ring + k
			verts[j] = c + d * rad
			norms[j] = d
			uvs[j] = Vector2(arc, float(k) / float(SIDES))
			tans[4 * j] = tg.x
			tans[4 * j + 1] = tg.y
			tans[4 * j + 2] = tg.z
			tans[4 * j + 3] = 1.0
	var segs := n if closed else n - 1
	for i in segs:
		var a := i * ring
		var bb := ((i + 1) % n) * ring
		for k in SIDES:
			idx.append_array([a + k, bb + k, a + k + 1, a + k + 1, bb + k, bb + k + 1])
	hose_vertices += verts.size()
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_NORMAL] = norms
	arrays[Mesh.ARRAY_TANGENT] = tans
	arrays[Mesh.ARRAY_TEX_UV] = uvs
	arrays[Mesh.ARRAY_INDEX] = idx
	var m := ArrayMesh.new()
	m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	return m


# ------------------------------------------------------------------ 호스가 아닌 벽: 얇은 판
func _build_walls(walls: Array, height: float) -> void:
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Look.ENT_DUCT.darkened(0.45)
	mat.roughness = 0.95
	mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	for w in walls:
		var xy: PackedFloat32Array = w.get("xy", PackedFloat32Array())
		var n := xy.size() / 2
		if n < 2:
			continue
		var verts := PackedVector3Array()
		var idx := PackedInt32Array()
		for i in n:
			verts.append(Vector3(xy[2 * i], 0.0, -xy[2 * i + 1]))
			verts.append(Vector3(xy[2 * i], height, -xy[2 * i + 1]))
		var segs := n if bool(w.get("closed", false)) else n - 1
		for i in segs:
			var a := 2 * i
			var bb := 2 * ((i + 1) % n)
			idx.append_array([a, bb, a + 1, a + 1, bb, bb + 1])
		var arrays := []
		arrays.resize(Mesh.ARRAY_MAX)
		arrays[Mesh.ARRAY_VERTEX] = verts
		arrays[Mesh.ARRAY_INDEX] = idx
		var st := SurfaceTool.new()
		st.create_from_arrays(arrays, Mesh.PRIMITIVE_TRIANGLES)
		st.generate_normals()
		var mi := MeshInstance3D.new()
		mi.name = "wall_%d" % get_child_count()
		mi.mesh = st.commit()
		mi.material_override = mat
		add_child(mi)


## 호스 편집(M4): 서버가 그린 호스·벽을 숨기고 앱이 그리는 호스(hose_view)를 보인다
func show_server_hoses(on: bool) -> void:
	for c in get_children():
		var n := String(c.name)
		if n.begins_with("hose") or n.begins_with("wall") or n == "blocks":     # 호스 편집 중엔 호스 문서가 그 둘레를 그림
			(c as Node3D).visible = on


## 호스 편집(M4): 바닥의 차로 마스크만 바꾼다(검사 결과의 lane). 바닥이 없으면 만든다.
func set_lane(lane: Dictionary, p_bounds: Rect2 = Rect2()) -> void:
	if p_bounds.has_area():
		bounds = p_bounds
	var f := _floor_mi if is_instance_valid(_floor_mi) else null
	if f != null:
		remove_child(f)
		f.queue_free()
		_floor_mi = null
	_build_floor(lane)


# ------------------------------------------------------------------ 바닥(차로 마스크) · 계시선
func _build_floor(lane: Dictionary) -> void:
	var floor_mi := MeshInstance3D.new()
	floor_mi.name = "floor"
	var pm := PlaneMesh.new()
	pm.size = bounds.size + Vector2(120, 120)          # 홀 바닥: 위에서 보는 화면에서도 끝이 보이지 않게
	floor_mi.mesh = pm
	var fm := ShaderMaterial.new()
	fm.shader = FLOOR_LANE
	fm.set_shader_parameter("base_color", Look.FLOOR)
	fm.set_shader_parameter("lane_color", Look.FLOOR_LANE)
	var shape: Array = lane.get("shape", [])
	var data: PackedByteArray = lane.get("data", PackedByteArray())
	if shape.size() == 2 and data.size() == int(shape[0]) * int(shape[1]):
		var px := PackedByteArray()
		px.resize(data.size())
		for i in data.size():
			px[i] = 255 if data[i] > 0 else 0
		var img := Image.create_from_data(int(shape[1]), int(shape[0]), false, Image.FORMAT_R8, px)
		fm.set_shader_parameter("lane_mask", ImageTexture.create_from_image(img))
		var o: Array = lane.get("origin", [0, 0])
		var cell := float(lane.get("cell", 0.05))
		fm.set_shader_parameter("mask_origin", Vector2(o[0], o[1]))
		fm.set_shader_parameter("mask_size", Vector2(int(shape[1]) * cell, int(shape[0]) * cell))
		fm.set_shader_parameter("has_mask", 1.0)
	floor_mi.material_override = fm
	var c := bounds.get_center()
	floor_mi.position = Geo.to_godot(c.x, c.y, -0.002)
	add_child(floor_mi)
	_floor_mi = floor_mi
	fm.set_shader_parameter("grid_amount", _grid_amount)


func _build_gates(gates: Array) -> void:
	for g in gates:
		var k := int(g.get("k", 0))
		var line := MeshInstance3D.new()
		line.name = "start_line" if k == 0 else "sector_%d" % k
		var bm := BoxMesh.new()
		var wl := float(g.get("wl", 1.2))
		var wr := float(g.get("wr", 1.2))
		bm.size = Vector3(0.10 if k == 0 else 0.04, 0.002, wl + wr)
		line.mesh = bm
		var lm := StandardMaterial3D.new()
		lm.albedo_color = Look.TEXT if k == 0 else Color(Look.TEXT, 0.35)
		lm.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		lm.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		line.material_override = lm
		var xf := Geo.pose_transform(float(g.x), float(g.y), float(g.yaw), 0.002)
		# 선분 가운데: 중심선 점에서 (wl - wr)/2 만큼 왼쪽
		var yaw := float(g.yaw)
		var off := (wl - wr) * 0.5
		xf.origin += Geo.to_godot(-sin(yaw) * off, cos(yaw) * off, 0.0)
		line.transform = xf
		if k == 0:
			start_xform = xf
		add_child(line)


# ------------------------------------------------------------------ 스파이크 서버(옛 메시)
func _build_spike(track: Dictionary) -> void:
	var meshes: Dictionary = track.get("meshes", {})
	var duct_mat := StandardMaterial3D.new()
	duct_mat.albedo_color = Look.ENT_DUCT.darkened(0.4)
	duct_mat.roughness = 0.9
	duct_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	var wall_mat := StandardMaterial3D.new()
	wall_mat.albedo_color = Color(0.20, 0.215, 0.225)
	wall_mat.roughness = 0.95
	wall_mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	for key in ["ducts", "walls"]:
		var m := Geo.mesh_from(meshes.get(key), duct_mat if key == "ducts" else wall_mat)
		if m:
			var mi := MeshInstance3D.new()
			mi.name = key
			mi.mesh = m
			add_child(mi)
	var floor_mi := MeshInstance3D.new()
	floor_mi.name = "floor"
	var pm := PlaneMesh.new()
	pm.size = bounds.size + Vector2(12, 12)
	floor_mi.mesh = pm
	var fm := ShaderMaterial.new()
	fm.shader = FLOOR_GRID
	floor_mi.material_override = fm
	var c := bounds.get_center()
	floor_mi.position = Geo.to_godot(c.x, c.y, -0.002)
	add_child(floor_mi)
	var st: Dictionary = track.get("start", {})
	if not st.is_empty():
		start_xform = Geo.pose_transform(st.x, st.y, st.yaw, 0.001)
		var line := MeshInstance3D.new()
		line.name = "start_line"
		var bm := BoxMesh.new()
		bm.size = Vector3(0.08, 0.002, 2.4)
		line.mesh = bm
		var lm := StandardMaterial3D.new()
		lm.albedo_color = Look.TEXT
		lm.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		line.material_override = lm
		line.transform = start_xform
		add_child(line)


## 출발·결승선 하나만 다시 그린다(미리 보기·편집): st = {x, y, yaw, wl, wr}
func set_start_line(st: Dictionary) -> void:
	var old := get_node_or_null("start_line")
	if old:
		old.name = "start_line_old"
		old.queue_free()
	_build_gates([{"k": 0, "x": st.x, "y": st.y, "yaw": st.yaw, "wl": st.get("wl", 1.0), "wr": st.get("wr", 1.0)}])


## (M7-X) 본선 준비의 상대 출발선(미리 보기): st = {x, y, yaw, wl, wr}, 비면 지운다. 세션은 track의 sectors(car 1)로 그린다
func set_start_line_b(st: Dictionary) -> void:
	var old := get_node_or_null("start_line_b")
	if old:
		remove_child(old)
		old.queue_free()
	if st.is_empty():
		return
	var keep := start_xform                     # 카메라가 읽는 내 출발선 자리는 그대로
	_build_gates([{"k": 0, "x": st.x, "y": st.y, "yaw": st.yaw, "wl": st.get("wl", 1.0), "wr": st.get("wr", 1.0)}])
	start_xform = keep
	# 방금 만든 선(마지막 자식)의 이름: 내 출발선(start_line)과 섞이지 않게
	get_child(get_child_count() - 1).name = "start_line_b"


## 바닥 격자(위에서 보는 화면에서만)
func set_grid(amount: float) -> void:
	_grid_amount = amount
	var f := _floor_mi if is_instance_valid(_floor_mi) else get_node_or_null("floor") as MeshInstance3D
	if f and f.material_override is ShaderMaterial:
		(f.material_override as ShaderMaterial).set_shader_parameter("grid_amount", amount)
