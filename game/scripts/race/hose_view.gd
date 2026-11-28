## 편집 중인 호스(M4): 앱이 가진 호스 선 문서의 곡선을 둥근 주름관으로 바로 그린다(서버 기하를 기다리지 않음).
## 바뀐 호스만 다시 만든다. 관 모양·셰이더는 코스 그리기(track_view)와 같다.
extends Node3D

const DUCT := preload("res://scripts/race/duct_hose.gdshader")

var track_view: Node3D             # tube_mesh를 빌려 쓴다
var _mat: ShaderMaterial
var _keys: Array = []              # 호스마다 마지막으로 그린 모양의 열쇠


func _ensure_mat() -> void:
	if _mat == null:
		_mat = ShaderMaterial.new()
		_mat.shader = DUCT
		_mat.set_shader_parameter("base_color", Look.ENT_DUCT)


## curves: [[PackedVector2Array(곡선), 굵기 m, 닫힘], ...]
func set_hoses(curves: Array) -> void:
	_ensure_mat()
	while get_child_count() > curves.size():
		var c := get_child(get_child_count() - 1)
		remove_child(c)
		c.queue_free()
		_keys.pop_back()
	for i in curves.size():
		var xy: PackedVector2Array = curves[i][0]
		var d := float(curves[i][1])
		var closed := bool(curves[i][2])
		var key := [xy.size(), d, closed, xy[0] if xy.size() > 0 else Vector2.ZERO, xy[xy.size() / 2] if xy.size() > 0 else Vector2.ZERO,
			xy[xy.size() - 1] if xy.size() > 0 else Vector2.ZERO, hash(xy)]
		var mi: MeshInstance3D
		if i < get_child_count():
			mi = get_child(i) as MeshInstance3D
			if _keys[i] == key:
				continue
			_keys[i] = key
		else:
			mi = MeshInstance3D.new()
			mi.name = "edit_hose_%d" % i
			add_child(mi)
			_keys.append(key)
		var flat := PackedFloat32Array()
		var r := PackedFloat32Array()
		for p in xy:
			flat.append(p.x)
			flat.append(p.y)
			r.append(d * 0.5)
		var m: ArrayMesh = track_view.tube_mesh(flat, r, closed) if xy.size() >= 3 else null
		if m != null:
			m.surface_set_material(0, _mat)
		mi.mesh = m


func clear() -> void:
	set_hoses([])
