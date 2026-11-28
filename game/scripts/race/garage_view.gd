## 차고 장면(round3 10~12): 코스·호스 없이 바닥과 차만. 센서 갈래에서는 바닥에 LiDAR 시야(부채꼴)와 1 m 고리(10 m까지)를
## 그린다. 부채꼴은 장착 위치(앞뒤)·높이·기울기·방향·시야·거리를 따라 바뀐다: 기울기가 아래로 향하면 빔이 바닥에 닿는 거리에서
## 부채꼴이 짧아진다(빔 방향의 수직 성분 = −cos(방위) × sin(기울기), lidar.py와 같은 부호: + = 앞이 아래).
## 좌표는 시뮬 좌표(차가 원점, x 앞)로 받아 Godot으로 바꾼다. 차는 world.gd가 원점에 세운다.
extends Node3D

var _floor: MeshInstance3D
var _fan: MeshInstance3D
var _rings: MeshInstance3D
var _mat_fan: StandardMaterial3D
var _mat_line: StandardMaterial3D
var _mat_ring: StandardMaterial3D
var lidar := {"mount_x": 0.12555, "mount_z": 0.11, "pitch": 0.0, "yaw": 0.0, "fov": 4.712389, "range_max": 10.0}
var show_fan := false


func _ready() -> void:
	_floor = MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(80, 80)
	_floor.mesh = pm
	var fm := StandardMaterial3D.new()
	fm.albedo_color = Color(0.165, 0.17, 0.18)
	fm.roughness = 0.92
	_floor.material_override = fm
	_floor.position = Vector3(0, -0.001, 0)
	add_child(_floor)
	_mat_fan = _unshaded(Color(1, 1, 1, 0.13))
	_mat_line = _unshaded(Color(1, 1, 1, 0.55))
	_mat_ring = _unshaded(Color(1, 1, 1, 0.16))
	_fan = MeshInstance3D.new()
	_fan.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(_fan)
	_rings = MeshInstance3D.new()
	_rings.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(_rings)
	_build_rings()
	set_fan_visible(false)


func _unshaded(c: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	m.albedo_color = c
	return m


func set_fan_visible(on: bool) -> void:
	show_fan = on
	_fan.visible = on
	_rings.visible = on
	if on:
		_build_fan()


## 센서 값(시뮬 단위: m, rad)
func set_lidar(p: Dictionary) -> void:
	for k in p:
		lidar[k] = float(p[k])
	if show_fan:
		_build_fan()
		_build_rings()


## 빔 방위 a의 바닥 위 끝 거리(수평): 바닥에 닿으면 그 거리, 아니면 최대 거리
func reach(a: float) -> float:
	var rmax := float(lidar.range_max)
	var down := cos(a) * sin(float(lidar.pitch))
	if down <= 1e-6:
		return rmax
	var hz := cos(a) * cos(float(lidar.pitch))
	var t := float(lidar.mount_z) / down              # 빔 길이
	return minf(rmax, t * sqrt(hz * hz + sin(a) * sin(a)))


func _build_fan() -> void:
	var im := ImmediateMesh.new()
	var fov := float(lidar.fov)
	var n := 180
	var o := Vector2(float(lidar.mount_x), 0.0)
	var yaw := float(lidar.yaw)
	var pts: Array = []
	for i in n + 1:
		var a := -fov / 2.0 + fov * float(i) / float(n)
		var r := reach(a)
		pts.append(o + Vector2(cos(a + yaw), sin(a + yaw)) * r)
	im.surface_begin(Mesh.PRIMITIVE_TRIANGLES, _mat_fan)
	for i in n:
		for q in [o, pts[i], pts[i + 1]]:
			im.surface_add_vertex(Geo.to_godot(q.x, q.y, 0.004))
	im.surface_end()
	im.surface_begin(Mesh.PRIMITIVE_LINE_STRIP, _mat_line)
	im.surface_add_vertex(Geo.to_godot(o.x, o.y, 0.006))
	for p in pts:
		im.surface_add_vertex(Geo.to_godot(p.x, p.y, 0.006))
	im.surface_add_vertex(Geo.to_godot(o.x, o.y, 0.006))
	im.surface_end()
	_fan.mesh = im


func _build_rings() -> void:
	var im := ImmediateMesh.new()
	var o := Vector2(float(lidar.mount_x), 0.0)
	for k in range(1, int(ceil(float(lidar.range_max))) + 1):
		im.surface_begin(Mesh.PRIMITIVE_LINE_STRIP, _mat_ring)
		for i in 129:
			var a := TAU * float(i) / 128.0
			var q := o + Vector2(cos(a), sin(a)) * float(k)
			im.surface_add_vertex(Geo.to_godot(q.x, q.y, 0.003))
		im.surface_end()
	_rings.mesh = im
