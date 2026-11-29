## LiDAR 점: 서버가 보낸 거리 배열(0 = 반환 없음)과 센서 자세로 점을 만든다. 점 크기는 화면 픽셀 고정.
## 색(02_direction.md §3.5): 벽·덕트 = 옅은 청록, 상자 = 흰색, 다른 차 = 분홍.
## 빔 방향(M6-S): 서버 머리(track 메시지의 lidar)의 angle_min · angle_increment를 그대로 쓴다(시뮬 `scan_meta`): 360° 기종은
## −π에서 2π/n 간격, 부채꼴 기종은 −fov/2에서 fov/(n−1) 간격. 옛 서버(angle_increment 없음)만 fov로 다시 셈한다.
## 반환 없음: 0 또는 거리 한계 이상(시뮬의 반환 없음 값 65.533 m, 차체 가림 빔 포함)은 그리지 않는다.
## 센서 시계(10·20 Hz 기종): 서버가 프레임의 자세(끝 = 마지막 빔 pose, 첫 빔 pose0)와 프레임 시각(t_frame)을 보낸다.
## 빔 i는 두 자세 사이 i/(n−1)에서(빔을 쏜 자리) 그리고, 같은 프레임이 다시 오면(40 Hz 상태에 10 Hz 프레임) 다시 만들지 않는다
## -- 유지된 거리를 지금 차 자세에서 그리면 점이 차를 따라 미끄러지다 프레임마다 되돌아간다.
## 3D 기종(머리의 kind "3d"): 거리 배열은 방위 × 고도 빔 표라 한 줄 방위로 그리면 틀린다 -> 그리지 않고 점 구름(cloud_view)이 맡는다.
extends MeshInstance3D

var n_beams := 1081
var angle_min := -2.356194
var increment := 0.004363
var range_max := 1e9
var is_3d := false
var height := 0.110
var _cos := PackedFloat32Array()
var _sin := PackedFloat32Array()
var _ang := PackedFloat32Array()
var _mesh := ArrayMesh.new()
var last_points := 0
var last_rear := 0                   # 마지막 프레임에서 뒤 90°(|방위| > 135°)로 돌아온 점 수(가림 확인용)
var frames := 0                      # 점을 새로 만든 횟수(프레임 수)
var frame_ms: Array = []             # 새 프레임 사이 벽시계 간격 [ms] (최근 120개)
var _t_frame := -1.0
var _last_us := 0


func configure(lidar: Dictionary) -> void:
	n_beams = int(lidar.get("n", 1081))
	var fov := float(lidar.get("fov", 4.712389))
	angle_min = float(lidar.get("angle_min", -fov / 2.0))
	if lidar.has("angle_increment"):
		increment = float(lidar.angle_increment)
	elif fov >= TAU - 1e-6:
		increment = TAU / float(n_beams)                 # 360°: 마지막 빔이 첫 빔과 겹치지 않게
	else:
		increment = fov / float(maxi(n_beams - 1, 1))
	range_max = float(lidar.get("range_max", 1e9))
	is_3d = String(lidar.get("kind", "2d")) == "3d"
	height = float(lidar.get("mount", [0, 0, 0.11])[2])
	_cos.resize(n_beams)
	_sin.resize(n_beams)
	_ang.resize(n_beams)
	for i in n_beams:
		var a := angle_min + i * increment
		_cos[i] = cos(a)
		_sin[i] = sin(a)
		_ang[i] = wrapf(a, -PI, PI)
	mesh = _mesh
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.vertex_color_use_as_albedo = true
	m.use_point_size = true
	m.point_size = 3.0
	material_override = m
	cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	clear()


func clear() -> void:
	_mesh.clear_surfaces()
	_t_frame = -1.0
	last_points = 0


func set_scan(scan: Dictionary) -> void:
	var rng: PackedFloat32Array = scan.get("ranges", PackedFloat32Array())
	var hit: PackedByteArray = scan.get("hit", PackedByteArray())
	if is_3d:
		if last_points > 0:
			clear()
		return
	if rng.size() != n_beams or _cos.size() != n_beams:
		return
	var tf := float(scan.get("t_frame", -1.0))
	if scan.has("t_frame") and tf == _t_frame and last_points > 0:
		return                                           # 같은 프레임(센서가 아직 새로 안 돎)
	_t_frame = tf
	var pose: Array = scan.get("pose", [0, 0, 0])
	var p0: Array = scan.get("pose0", pose)              # 첫 빔을 쏜 자세(없으면 모두 끝 자세)
	var ex := float(pose[0])
	var ey := float(pose[1])
	var eyaw := float(pose[2])
	var bx := float(p0[0])
	var by := float(p0[1])
	var byaw := float(p0[2])
	var dyaw := wrapf(eyaw - byaw, -PI, PI)
	var moving := absf(ex - bx) + absf(ey - by) + absf(dyaw) > 1e-6
	var pts := PackedVector3Array()
	var cols := PackedColorArray()
	pts.resize(n_beams)
	cols.resize(n_beams)
	var k := 0
	var rear := 0
	var c_wall := Tokens.C_ENT_LIDAR
	var c_box := Tokens.C_TEXT
	var c_car := Tokens.C_ENT_RIVAL
	var inv := 1.0 / float(maxi(n_beams - 1, 1))
	var cy := cos(eyaw)
	var sny := sin(eyaw)
	var sx := ex
	var sy := ey
	for i in n_beams:
		var r := rng[i]
		if r <= 0.0 or r >= range_max:
			continue
		if moving:
			var u := float(i) * inv
			var yw := byaw + dyaw * u
			cy = cos(yw)
			sny = sin(yw)
			sx = bx + (ex - bx) * u
			sy = by + (ey - by) * u
		var ca := _cos[i] * cy - _sin[i] * sny
		var sa := _sin[i] * cy + _cos[i] * sny
		pts[k] = Vector3(sx + r * ca, height, -(sy + r * sa))
		var h := hit[i] if i < hit.size() else 1
		cols[k] = c_box if h == 2 else (c_car if h == 4 else c_wall)
		if absf(_ang[i]) > 0.75 * PI:
			rear += 1
		k += 1
	last_points = k
	last_rear = rear
	frames += 1
	var now := Time.get_ticks_usec()
	if _last_us > 0:
		frame_ms.append((now - _last_us) / 1000.0)
		if frame_ms.size() > 120:
			frame_ms.remove_at(0)
	_last_us = now
	_mesh.clear_surfaces()
	if k == 0:
		return
	pts.resize(k)
	cols.resize(k)
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = pts
	arrays[Mesh.ARRAY_COLOR] = cols
	_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_POINTS, arrays)


## 확인용 한 줄(자동 흐름 diag): 빔 수·각도 머리·마지막 프레임의 점 수·뒤 90°의 점 수·새 프레임 간격(중앙값)
func stats() -> Dictionary:
	var med := 0.0
	if not frame_ms.is_empty():
		var b := frame_ms.duplicate()
		b.sort()
		med = float(b[b.size() / 2])
	return {"n": n_beams, "angle_min": angle_min, "increment": increment, "points": last_points, "rear_points": last_rear,
		"frames": frames, "frame_ms_median": med}
