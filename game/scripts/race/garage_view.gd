## 차고 장면(round3 10~12): 코스·호스 없이 바닥과 차만. 센서 갈래에서는 바닥에 LiDAR 시야와 1 m 고리(거리 한계까지, 많아야
## 10개)를 그린다. 시야는 장착 위치(앞뒤)·높이·기울기·방향·시야·거리를 따라 바뀐다: 기울기가 아래로 향하면 빔이 바닥에 닿는
## 거리에서 짧아진다(빔 방향은 lidar.py와 같은 부호: 기울기 + = 앞이 아래).
## M6-S(일반화):
## - 시야 각: 부채꼴 기종은 −fov/2 ~ +fov/2, 360° 기종은 고리 전체. 차체 가림(lidar.occlusion, 센서 틀의 [lo, hi] 구간들)은
##   잘라 내고, 잘린 가장자리는 센서에서 나가는 선으로 닫는다(360°에 뒤 90° 가림 = 뒤가 빈 고리).
## - 3D 기종(type "3d" 또는 상하 시야가 있음): 바닥 그림 = 가장 낮은 빔이 바닥에 닿는 거리부터 거리 한계까지(차 둘레의 보이지
##   않는 원판이 빈다), 상하 시야 원뿔(가장 낮은·높은 고도의 면, 반지름 CONE_R까지 또는 바닥까지) + 앞 방향 세로 단면의 채널 선.
##   회전 기종(pattern "rotating", channels ≥ 2) = 바닥에 닿는 채널마다 바닥 고리(실제 점 구름에 보이는 채널 고리).
##   비반복 기종(pattern "livox"·"mirror", 또는 channels 0) = 센서 둘레 PAT_R 거리의 껍질 위에 0.1 s(밝게)와 1 s(옅게) 동안
##   쌓인 주사 무늬 점(앞을 보는 기종은 로제트, 360°는 회전 + 고도 흔들림).
## - 3D 자료(type/kind, vfov_min·max = fov_v_min·max [rad], channels, pattern)는 서버가 2단계에서 보낸다(garage.gd가 줄에서
##   읽어 넘김). 없으면 2D로 그린다.
## - (M6-S 3단계) 실제 스캔(scan_fast·scan_slow: 시뮬 차 틀 x, y, z [m]가 이어진 배열, 바닥 z = 0)이 오면 위의 그림용 무늬점·
##   바닥 채널 고리 대신 그 점을 그린다(0.1 s = 한 프레임 밝게, 1 s 옅게). 서버가 그 기종의 빔 표로 둥근 방(반지름 PAT_R, 바닥)을
##   추적한 점이다(server/lidar_preview.py): 회전형은 바닥·벽의 채널 고리, 비반복형은 쌓이는 무늬, 최소 거리 사각·몸체 가림 포함.
## 좌표는 시뮬 좌표(차가 원점, x 앞)로 받아 Godot으로 바꾼다. 차는 world.gd가 원점에 세운다. 무채색만.
extends Node3D

const CONE_R := 1.2                  # 상하 시야 원뿔을 그리는 반지름 [m]
const PAT_R := 2.5                   # 비반복 무늬 점을 놓는 껍질 반지름 [m]
const PAT_N_FAST := 1500             # 0.1 s 동안 쌓인 점(그림용 표본 수)
const PAT_N_SLOW := 8000             # 1 s 동안 쌓인 점

var _floor: MeshInstance3D
var _fan: MeshInstance3D
var _rings: MeshInstance3D
var _cone: MeshInstance3D            # 3D: 상하 시야 원뿔 + 채널 선 + 바닥 채널 고리
var _pattern: MeshInstance3D         # 3D 비반복: 주사 무늬 점
var _mat_fan: StandardMaterial3D
var _mat_line: StandardMaterial3D
var _mat_ring: StandardMaterial3D
var _mat_cone: StandardMaterial3D
var _mat_chan: StandardMaterial3D
var _mat_pt_fast: StandardMaterial3D
var _mat_pt_slow: StandardMaterial3D
var lidar := {"mount_x": 0.12555, "mount_z": 0.11, "pitch": 0.0, "yaw": 0.0, "fov": 4.712389, "range_max": 10.0,
	"occlusion": [], "type": "2d", "vfov_min": 0.0, "vfov_max": 0.0, "channels": 1, "pattern": ""}
var show_fan := false
var arcs: Array = []                 # 마지막으로 그린 보이는 방위 구간들(센서 틀) [[a0, a1], ...] -- 시험이 읽는다
var channel_rings := 0               # 마지막으로 그린 바닥 채널 고리 수
var pattern_points := Vector2i.ZERO  # 마지막으로 그린 무늬 점 수(0.1 s, 1 s)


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
	_mat_cone = _unshaded(Color(1, 1, 1, 0.07))
	_mat_chan = _unshaded(Color(1, 1, 1, 0.30))
	_mat_pt_fast = _points(Color(1, 1, 1, 0.9), 2.0)
	_mat_pt_slow = _points(Color(1, 1, 1, 0.14), 1.0)
	_fan = _part()
	_rings = _part()
	_cone = _part()
	_pattern = _part()
	_build_rings()
	set_fan_visible(false)


func _part() -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mi)
	return mi


func _unshaded(c: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	m.albedo_color = c
	return m


func _points(c: Color, px: float) -> StandardMaterial3D:
	var m := _unshaded(c)
	m.use_point_size = true
	m.point_size = px
	return m


func set_fan_visible(on: bool) -> void:
	show_fan = on
	for mi in [_fan, _rings, _cone, _pattern]:
		(mi as MeshInstance3D).visible = on
	if on:
		_rebuild()


## 센서 값(시뮬 단위: m, rad). 숫자 아닌 값(가림 구간 목록, type 글)은 그대로
func set_lidar(p: Dictionary) -> void:
	for k in p:
		var v = p[k]
		lidar[k] = v if (v is Array or v is String or v is PackedFloat32Array) else float(v)
	for k in ["scan_fast", "scan_slow"]:            # 실제 스캔은 그 기종일 때만: 안 왔으면 지난 기종의 점을 지움
		if not p.has(k):
			lidar.erase(k)
	if show_fan:
		_rebuild()


func _rebuild() -> void:
	_build_fan()
	_build_rings()
	_build_3d()


func _f(k: String, dflt: float) -> float:
	var v = lidar.get(k, dflt)
	return float(v) if (v is float or v is int) else dflt


## 3D 기종인가: type이 "3d"이거나 상하 시야 폭이 있음
func is_3d() -> bool:
	var t := String(lidar.get("type", ""))
	if t == "3d":
		return true
	if t == "2d":
		return false
	return _f("vfov_max", 0.0) - _f("vfov_min", 0.0) > 1e-3


## 비반복 주사(같은 자리를 되풀이하지 않음): pattern이 livox·mirror이거나 채널 수 0
func is_nonrepetitive() -> bool:
	var pt := String(lidar.get("pattern", ""))
	return pt in ["livox", "mirror", "rosette", "non_repetitive"] or int(_f("channels", 1.0)) == 0


## 센서 틀의 방위 a · 고도 e 빔 방향(시뮬 차 틀: 기울기 p = 옆 축 회전, + = 앞이 아래; 방향 yaw는 수평으로 더함)
func beam_dir(a: float, e: float) -> Vector3:
	var p := _f("pitch", 0.0)
	var x := cos(e) * cos(a)
	var y := cos(e) * sin(a)
	var z := sin(e)
	var xp := x * cos(p) + z * sin(p)
	var zp := -x * sin(p) + z * cos(p)
	var yw := _f("yaw", 0.0)
	return Vector3(xp * cos(yw) - y * sin(yw), xp * sin(yw) + y * cos(yw), zp)


## 빔(방위 a, 고도 e)이 바닥에 닿는 수평 거리. 닿지 않으면(위·수평이거나 거리 한계 밖) −1
func floor_hit(a: float, e: float) -> float:
	var d := beam_dir(a, e)
	if d.z >= -1e-6:
		return -1.0
	var t := _f("mount_z", 0.11) / -d.z
	if t > _f("range_max", 10.0):
		return -1.0
	return t * Vector2(d.x, d.y).length()


## 빔 방위 a(고도 0)의 바닥 위 끝 거리(수평): 바닥에 닿으면 그 거리, 아니면 최대 거리
func reach(a: float) -> float:
	var h := floor_hit(a, 0.0)
	return h if h >= 0.0 else _f("range_max", 10.0)


## 보이는 방위 구간들(센서 틀, rad): 시야(부채꼴 또는 360°)에서 차체 가림 구간을 뺀 것. 360°에서 뒤(±π)로 이어진 두 조각은
## 하나로 잇는다(a1 > π 가능). [[a0, a1], ...]
func visible_arcs() -> Array:
	var fov := _f("fov", 4.712389)
	var full := fov >= TAU - 1e-4
	var segs: Array = [[-PI, PI]] if full else [[-fov / 2.0, fov / 2.0]]
	var occ = lidar.get("occlusion", [])
	if occ is Array:
		for o in occ:
			if not (o is Array) or (o as Array).size() < 2:
				continue
			var lo := wrapf(float(o[0]), -PI, PI)
			var hi := lo + clampf(float(o[1]) - float(o[0]), 0.0, TAU)
			var pieces: Array = [[lo, minf(hi, PI)]]
			if hi > PI:
				pieces.append([-PI, hi - TAU])
			for pc in pieces:
				segs = _subtract(segs, float(pc[0]), float(pc[1]))
	# 빔 간격보다 좁은 조각은 버림: 부품 자료의 가림 끝 3.14159가 π보다 조금 작아 ±π 옆에 2.7e-6 rad 조각이 남는다
	segs = segs.filter(func(sg): return float(sg[1]) - float(sg[0]) > 1e-3)
	if full and segs.size() >= 2 and float(segs[0][0]) <= -PI + 1e-6 and float(segs[-1][1]) >= PI - 1e-6:
		var a: Array = segs.pop_back()
		var b: Array = segs.pop_front()
		segs.append([float(a[0]), float(b[1]) + TAU])
	return segs


static func _subtract(segs: Array, lo: float, hi: float) -> Array:
	var out: Array = []
	for s in segs:
		var a := float(s[0])
		var b := float(s[1])
		if hi <= a or lo >= b:
			out.append([a, b])
			continue
		if lo > a + 1e-6:
			out.append([a, lo])
		if hi < b - 1e-6:
			out.append([hi, b])
	return out


static func _closed(seg: Array) -> bool:
	return float(seg[1]) - float(seg[0]) >= TAU - 1e-4


func _origin() -> Vector2:
	return Vector2(_f("mount_x", 0.12555), 0.0)


func _g(q: Vector2, z: float) -> Vector3:
	return Geo.to_godot(q.x, q.y, z)


## 바닥 시야: 2D = 센서에서 끝 거리까지의 부채꼴, 3D = 가장 낮은 빔이 바닥에 닿는 거리(안)부터 끝 거리(밖)까지의 띠
func _build_fan() -> void:
	arcs = visible_arcs()
	var im := ImmediateMesh.new()
	var o := _origin()
	var yaw := _f("yaw", 0.0)
	var three := is_3d()
	var e_lo := _f("vfov_min", 0.0)
	var e_hi := _f("vfov_max", 0.0)
	var outlines: Array = []
	for seg in arcs:
		var a0 := float(seg[0])
		var a1 := float(seg[1])
		var n := maxi(8, int(ceil((a1 - a0) / deg_to_rad(1.0))))
		var outer: Array = []
		var inner: Array = []
		for i in n + 1:
			var a := a0 + (a1 - a0) * float(i) / float(n)
			var dir := Vector2(cos(a + yaw), sin(a + yaw))
			var r_out := reach(a)
			var r_in := 0.0
			if three:
				var hh := floor_hit(a, e_hi)
				r_out = _f("range_max", 10.0) if hh < 0.0 else hh
				r_in = maxf(floor_hit(a, e_lo), 0.0)
			outer.append(o + dir * r_out)
			inner.append(o + dir * minf(r_in, r_out))
		if outer.size() < 2:
			continue
		im.surface_begin(Mesh.PRIMITIVE_TRIANGLES, _mat_fan)
		for i in outer.size() - 1:
			for q in [inner[i], outer[i], outer[i + 1], inner[i], outer[i + 1], inner[i + 1]]:
				im.surface_add_vertex(_g(q, 0.004))
		im.surface_end()
		outlines.append([outer, inner, _closed(seg)])
	for ol in outlines:
		var outer: Array = ol[0]
		var inner: Array = ol[1]
		im.surface_begin(Mesh.PRIMITIVE_LINE_STRIP, _mat_line)
		if not bool(ol[2]):
			im.surface_add_vertex(_g(inner[0] if three else o, 0.006))
		for q in outer:
			im.surface_add_vertex(_g(q, 0.006))
		if not bool(ol[2]):
			if three:
				for i in range(inner.size() - 1, -1, -1):
					im.surface_add_vertex(_g(inner[i], 0.006))
			else:
				im.surface_add_vertex(_g(o, 0.006))
		im.surface_end()
		if three and bool(ol[2]):                         # 3D 고리(가림 없음): 안쪽 원도 선으로
			im.surface_begin(Mesh.PRIMITIVE_LINE_STRIP, _mat_line)
			for q in inner:
				im.surface_add_vertex(_g(q, 0.006))
			im.surface_end()
	_fan.mesh = im


func _build_rings() -> void:
	var im := ImmediateMesh.new()
	var o := _origin()
	var kmax := mini(int(ceil(_f("range_max", 10.0))), 10)
	for k in range(1, kmax + 1):
		im.surface_begin(Mesh.PRIMITIVE_LINE_STRIP, _mat_ring)
		for i in 129:
			var a := TAU * float(i) / 128.0
			var q := o + Vector2(cos(a), sin(a)) * float(k)
			im.surface_add_vertex(Geo.to_godot(q.x, q.y, 0.003))
		im.surface_end()
	_rings.mesh = im


## 3D 기종만: 상하 시야 원뿔, 앞 방향 세로 단면의 채널 선, 바닥 채널 고리(회전), 주사 무늬 점(비반복)
func _build_3d() -> void:
	channel_rings = 0
	pattern_points = Vector2i.ZERO
	if not is_3d():
		_cone.mesh = null
		_pattern.mesh = null
		return
	var im := ImmediateMesh.new()
	var e_lo := _f("vfov_min", 0.0)
	var e_hi := _f("vfov_max", 0.0)
	var ch := int(_f("channels", 0.0))
	var nonrep := is_nonrepetitive()
	var real := has_real_scan()
	if nonrep:
		ch = 0                                            # 채널 고리 대신 무늬 점
	var src := Vector3(_f("mount_x", 0.12555), 0.0, _f("mount_z", 0.11))
	var yaw := _f("yaw", 0.0)
	# 원뿔 면 둘(가장 낮은·높은 고도): 보이는 방위마다 센서에서 CONE_R까지(바닥에 먼저 닿으면 거기까지)
	for e in [e_lo, e_hi]:
		for seg in arcs:
			var a0 := float(seg[0])
			var a1 := float(seg[1])
			var n := maxi(8, int(ceil((a1 - a0) / deg_to_rad(3.0))))
			im.surface_begin(Mesh.PRIMITIVE_TRIANGLES, _mat_cone)
			for i in n:
				var pa := _cone_pt(src, a0 + (a1 - a0) * float(i) / float(n), e)
				var pb := _cone_pt(src, a0 + (a1 - a0) * float(i + 1) / float(n), e)
				for q in [src, pa, pb]:
					im.surface_add_vertex(Geo.to_godot(q.x, q.y, q.z))
			im.surface_end()
	# 앞 방향(방위 0) 세로 단면: 채널마다 한 선(채널 수를 모르면 위·아래 끝 둘)
	var elev: Array = []
	if ch >= 2:
		for k in ch:
			elev.append(e_lo + (e_hi - e_lo) * float(k) / float(ch - 1))
	else:
		elev = [e_lo, e_hi]
	_mat_chan.albedo_color.a = clampf(2.4 / float(elev.size()), 0.06, 0.30)   # 채널이 많으면 선마다 옅게(겹쳐 하얗게 뭉치지 않게)
	var front_ok := false
	for seg in arcs:
		if float(seg[0]) <= 0.0 and float(seg[1]) >= 0.0:
			front_ok = true
	if front_ok:
		for e in elev:
			var q := _cone_pt(src, 0.0, float(e))
			im.surface_begin(Mesh.PRIMITIVE_LINES, _mat_chan)
			im.surface_add_vertex(Geo.to_godot(src.x, src.y, src.z))
			im.surface_add_vertex(Geo.to_godot(q.x, q.y, q.z))
			im.surface_end()
	# 회전 기종: 바닥에 닿는 채널마다 바닥 고리(보이는 방위만). 실제 스캔이 있으면 그 점이 고리를 그린다
	if ch >= 2 and not real:
		var o := _origin()
		for e in elev:
			var drew := false
			for seg in arcs:
				var a0 := float(seg[0])
				var a1 := float(seg[1])
				var n := maxi(8, int(ceil((a1 - a0) / deg_to_rad(1.5))))
				var run: Array = []
				for i in n + 1:
					var a := a0 + (a1 - a0) * float(i) / float(n)
					var r := floor_hit(a, float(e))
					if r < 0.0:
						_flush_line(im, run)
						run = []
						continue
					run.append(o + Vector2(cos(a + yaw), sin(a + yaw)) * r)
				drew = drew or run.size() >= 2
				_flush_line(im, run)
			if drew:
				channel_rings += 1
	_cone.mesh = im
	# 실제 스캔(서버가 빔 표로 추적한 점) > 비반복(Livox·거울 주사)의 그림용 무늬 점
	if real:
		_pattern.mesh = _scan_mesh()
	elif nonrep:
		_pattern.mesh = _pattern_mesh(src, e_lo, e_hi)
	else:
		_pattern.mesh = null


## 실제 스캔 점이 왔나(3단계)
func has_real_scan() -> bool:
	var f = lidar.get("scan_fast")
	return (f is PackedFloat32Array or f is Array) and f.size() >= 3


## 실제 스캔 점(시뮬 차 틀 x, y, z): 0.1 s 밝게, 1 s 옅게. 셈은 pattern_points에(시험이 읽음)
func _scan_mesh() -> ArrayMesh:
	var am := ArrayMesh.new()
	var counts := []
	for spec in [["scan_fast", _mat_pt_fast], ["scan_slow", _mat_pt_slow]]:
		var raw = lidar.get(String(spec[0]), PackedFloat32Array())
		var p: PackedFloat32Array = raw if raw is PackedFloat32Array else PackedFloat32Array(raw)
		var n := p.size() / 3
		counts.append(n)
		if n == 0:
			continue
		var pts := PackedVector3Array()
		pts.resize(n)
		for i in n:
			pts[i] = Geo.to_godot(p[3 * i], p[3 * i + 1], p[3 * i + 2])
		var arrays := []
		arrays.resize(Mesh.ARRAY_MAX)
		arrays[Mesh.ARRAY_VERTEX] = pts
		am.add_surface_from_arrays(Mesh.PRIMITIVE_POINTS, arrays)
		am.surface_set_material(am.get_surface_count() - 1, spec[1])
	pattern_points = Vector2i(int(counts[0]), int(counts[1]))
	return am


func _flush_line(im: ImmediateMesh, run: Array) -> void:
	if run.size() < 2:
		return
	im.surface_begin(Mesh.PRIMITIVE_LINE_STRIP, _mat_ring)
	for q in run:
		im.surface_add_vertex(_g(q, 0.005))
	im.surface_end()


## 원뿔 위 한 점: 센서에서 방향 (a, e)로 CONE_R 가되 바닥(z = 0)에 먼저 닿으면 그 점
func _cone_pt(src: Vector3, a: float, e: float) -> Vector3:
	var d := beam_dir(a, e)
	var t := CONE_R
	if d.z < -1e-6:
		t = minf(t, src.z / -d.z)
	return src + d * t


## 주사 무늬 점(0.1 s 밝게 · 1 s 옅게): 앞을 보는 기종(fov < 360°) = 두 프리즘 로제트(서로 반대로 도는 두 원의 합, 단위 원판을
## 방위 ±fov/2 · 고도 범위로 늘림), 360° 기종 = 방위가 돌고 고도가 두 주파수로 흔들림. 주파수는 서로 나뉘지 않는 값이라
## 시간이 지날수록 시야를 채운다(비반복). 그림 모양만: 실제 기종의 주파수·점 속도는 서버 자료가 오면 바꾼다.
func _pattern_mesh(src: Vector3, e_lo: float, e_hi: float) -> ArrayMesh:
	var fov := _f("fov", TAU)
	var full := fov >= TAU - 1e-4
	var am := ArrayMesh.new()
	var counts := []
	for spec in [[0.1, PAT_N_FAST, _mat_pt_fast], [1.0, PAT_N_SLOW, _mat_pt_slow]]:
		var dur := float(spec[0])
		var n := int(spec[1])
		var pts := PackedVector3Array()
		pts.resize(n)
		var k := 0
		for i in n:
			var t := dur * float(i) / float(n)
			var a: float
			var e: float
			if full:
				a = wrapf(TAU * 10.0 * t, -PI, PI)
				var w := 0.5 * sin(TAU * 731.0 * t) + 0.5 * sin(TAU * 419.3 * t + 1.3)
				e = 0.5 * (e_lo + e_hi) + 0.5 * (e_hi - e_lo) * w
			else:
				var px := 0.5 * (cos(TAU * 113.7 * t) + cos(-TAU * 71.3 * t))
				var py := 0.5 * (sin(TAU * 113.7 * t) + sin(-TAU * 71.3 * t))
				a = px * fov / 2.0
				e = 0.5 * (e_lo + e_hi) + py * 0.5 * (e_hi - e_lo)
			if not _azimuth_visible(a):
				continue
			var q := src + beam_dir(a, e) * PAT_R
			pts[k] = Geo.to_godot(q.x, q.y, q.z)
			k += 1
		counts.append(k)
		if k == 0:
			continue
		pts.resize(k)
		var arrays := []
		arrays.resize(Mesh.ARRAY_MAX)
		arrays[Mesh.ARRAY_VERTEX] = pts
		am.add_surface_from_arrays(Mesh.PRIMITIVE_POINTS, arrays)
		am.surface_set_material(am.get_surface_count() - 1, spec[2])
	pattern_points = Vector2i(int(counts[0]), int(counts[1]))
	return am


func _azimuth_visible(a: float) -> bool:
	for seg in arcs:
		var a0 := float(seg[0])
		var a1 := float(seg[1])
		var x := a
		while x < a0:
			x += TAU
		if x <= a1:
			return true
	return false
