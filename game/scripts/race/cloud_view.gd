## 3D LiDAR 점 구름(M6-S 2단계 준비): 서버가 3D 기종일 때 주행 프레임에 보내는 `pts3`(float32 x, y, z 세계 좌표 [m],
## 평평하게 3N개, 많아야 20000점)와 `pts3_new`(새 프레임이면 true)를 점 메시 하나(PRIMITIVE_POINTS 한 면)로 그린다.
## - 좌표: 받은 (x, y, z)를 그대로 정점으로 넣고 노드 변환이 시뮬 -> Godot(x, z, −y)을 한다(점마다 고쳐 쓰는 반복 없음:
##   PackedFloat32Array -> 바이트 -> PackedVector3Array 복사 한 번).
## - 색: 높이로 밝기만(회색 단계, 강조색 없음) -- 셰이더가 정점의 z(시뮬 높이)로 정한다. 바닥 근처 어둡게, 높을수록 밝게.
## - 켜고 끄기: 2D LiDAR 점과 같은 층(주행 화면 키 2 = "LiDAR" 층). pts3가 없는 프레임(2D 기종)에서는 숨는다.
## - pts3_new가 false면(같은 프레임을 다시 보냄) 다시 만들지 않는다. 키가 없으면 받을 때마다 새 프레임으로 본다.
class_name CloudView
extends MeshInstance3D

const MAX_POINTS := 20000
const Z_LO := 0.0                    # 이 높이 이하 = 가장 어두움 [m]
const Z_HI := 0.6                    # 이 높이 이상 = 가장 밝음 [m] (덕트 0.33 m, 상자 0.30 m 위로 조금)

const SHADER := """
shader_type spatial;
render_mode unshaded, cull_disabled, shadows_disabled, fog_disabled;
uniform float point_size = 2.0;
uniform float z_lo = 0.0;
uniform float z_hi = 0.6;
uniform float g_lo = 0.30;
uniform float g_hi = 1.0;
varying float v_g;
void vertex() {
	float u = clamp((VERTEX.z - z_lo) / max(z_hi - z_lo, 1e-3), 0.0, 1.0);
	v_g = mix(g_lo, g_hi, u);
	POINT_SIZE = point_size;
}
void fragment() {
	ALBEDO = vec3(v_g);
}
"""

var enabled := false                 # 층(LiDAR)이 켜졌나
var has_data := false                # 마지막 프레임에 pts3가 있었나
var last_points := 0
var frames := 0
var _mesh := ArrayMesh.new()
var _mat: ShaderMaterial


func _init() -> void:
	name = "Cloud"
	# 시뮬(x 앞, y 왼쪽, z 위) -> Godot(x, y 위, z = −시뮬 y): 열 = 시뮬 x, y, z 축이 Godot에서 가는 곳
	transform = Transform3D(Basis(Vector3(1, 0, 0), Vector3(0, 0, -1), Vector3(0, 1, 0)), Vector3.ZERO)
	mesh = _mesh
	var sh := Shader.new()
	sh.code = SHADER
	_mat = ShaderMaterial.new()
	_mat.shader = sh
	_mat.set_shader_parameter("z_lo", Z_LO)
	_mat.set_shader_parameter("z_hi", Z_HI)
	material_override = _mat
	cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	visible = false


func set_enabled(on: bool) -> void:
	enabled = on
	visible = enabled and has_data


func set_point_size(px: float) -> void:
	_mat.set_shader_parameter("point_size", px)


func clear() -> void:
	_mesh.clear_surfaces()
	has_data = false
	last_points = 0
	visible = false


## 주행 프레임 하나(상태 메시지 맨 위, 또는 scans[0] 안의 pts3·pts3_new)
func apply_frame(st: Dictionary) -> void:
	var src: Dictionary = st
	if not st.has("pts3"):
		var scans: Array = st.get("scans", [])
		if scans.size() > 0 and scans[0] is Dictionary and (scans[0] as Dictionary).has("pts3"):
			src = scans[0]
	var p = src.get("pts3")
	if not (p is PackedFloat32Array) or (p as PackedFloat32Array).size() < 3:
		if has_data:
			clear()
		return
	has_data = true
	visible = enabled
	if not enabled:
		return
	if src.has("pts3_new") and not bool(src.pts3_new) and last_points > 0:
		return
	set_points(p)


## 점 바꾸기: x, y, z가 이어진 배열(3의 배수만, 많아야 MAX_POINTS점)
func set_points(p: PackedFloat32Array) -> void:
	var n := mini(p.size() / 3, MAX_POINTS)
	_mesh.clear_surfaces()
	last_points = n
	frames += 1
	if n == 0:
		return
	var flat := p if p.size() == n * 3 else p.slice(0, n * 3)
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = flat.to_byte_array().to_vector3_array()
	_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_POINTS, arrays)


## 점 하나의 회색 밝기(셰이더와 같은 식; 시험용)
static func gray_of(z: float) -> float:
	var u := clampf((z - Z_LO) / maxf(Z_HI - Z_LO, 1e-3), 0.0, 1.0)
	return lerpf(0.30, 1.0, u)


func stats() -> Dictionary:
	return {"enabled": enabled, "has_data": has_data, "visible": visible, "points": last_points, "frames": frames}
