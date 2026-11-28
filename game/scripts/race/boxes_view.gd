## 상자: 세션(또는 편집 중인 배치)의 상자 목록(크기)을 받고, 상태 프레임의 자세(밀리면 움직임)로 옮긴다.
## 상자마다 놓임/치움(alive): 치워지는 상자는 0.6 s에 걸쳐 투명해지며 사라진다(SPEC §6). 그린 크기 = 닿는 크기.
extends Node3D

const FADE_S := 0.6
var _boxes: Dictionary = {}     # i -> MeshInstance3D
var _mats: Dictionary = {}      # i -> StandardMaterial3D
var _shown: Dictionary = {}     # i -> 지금 보이는가


func setup(boxes: Array) -> void:
	for c in get_children():
		c.queue_free()
	_boxes.clear()
	_mats.clear()
	_shown.clear()
	for b in boxes:
		var mat := StandardMaterial3D.new()
		mat.albedo_color = Look.ENT_BOX
		mat.roughness = 0.82
		var mi := MeshInstance3D.new()
		var bm := BoxMesh.new()
		bm.size = Vector3(float(b.w), float(b.h), float(b.d))
		mi.mesh = bm
		mi.material_override = mat
		mi.set_meta("h", float(b.h))
		add_child(mi)
		var i := int(b.get("i", _boxes.size()))
		_boxes[i] = mi
		_mats[i] = mat
		_shown[i] = true
		_place(mi, float(b.x), float(b.y), float(b.yaw))


func _place(mi: MeshInstance3D, x: float, y: float, yaw: float) -> void:
	mi.transform = Transform3D(Basis(Vector3.UP, yaw), Geo.to_godot(x, y, float(mi.get_meta("h")) * 0.5))


## poses: [[i, x, y, yaw], ...] 살아 있는 상자만. alive: 상자마다 놓였는가(없으면 poses에 있는 것 = 놓임).
func set_poses(poses: Array, boxes_on: bool, alive: Array = []) -> void:
	var seen := {}
	for p in poses:
		var i := int(p[0])
		seen[i] = true
		if _boxes.has(i):
			_place(_boxes[i], float(p[1]), float(p[2]), float(p[3]))
	for i in _boxes:
		var on: bool
		if not alive.is_empty():
			on = i < alive.size() and bool(alive[i])
		else:
			on = boxes_on and (seen.has(i) or poses.is_empty())
		_set_shown(i, on)


func _set_shown(i: int, on: bool) -> void:
	if bool(_shown.get(i, true)) == on:
		return
	_shown[i] = on
	var mi: MeshInstance3D = _boxes[i]
	var mat: StandardMaterial3D = _mats[i]
	if on:
		mat.transparency = BaseMaterial3D.TRANSPARENCY_DISABLED
		mat.albedo_color.a = 1.0
		mi.visible = true
	else:
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		var tw := create_tween()
		tw.tween_property(mat, "albedo_color:a", 0.0, FADE_S)
		tw.tween_callback(func(): if not bool(_shown.get(i, true)): mi.visible = false)


func count_visible() -> int:
	var n := 0
	for i in _boxes:
		if (_boxes[i] as Node3D).visible and bool(_shown.get(i, true)):
			n += 1
	return n
