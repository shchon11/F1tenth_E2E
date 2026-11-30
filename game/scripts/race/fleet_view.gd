## 학습 중인 차 전부(M5-D → 12-01 입체): 따라가는 차와 같은 모형을 단순하게 줄인 입체(차체 · 위 판 · LiDAR · 바퀴 넷, 정점
## 약 300개)를 한 번에(MultiMesh) 반투명으로 그린다. 12-01 책임자 "평면으로 저렇게 되어 있으니까 징그러워": 바닥에 납작한 윤곽선
## 수십 개가 겹쳐 지저분했다 -> 윤곽선 없이 면만, 바닥에 가까운 차분한 한 톤. 차 모양 유지(책임자): 차 하나하나가 구분되게
## 한 대의 불투명도를 차 전체에 같게(꼭짓점마다 옅어지지 않음 -- 12-01 PM: 차마다 몸통 중간부터 옅어져 겹친 곳이 연기 덩어리로
## 보였다) 하고, 위를 보는 면과 옆면의 밝기를 달리해 면이 갈린다. 깊이를 쓰지 않고 섞기(mix)로 겹치므로 겹친 만큼만 조금 짙어지고
## 아무리 겹쳐도 TINT(중간 회색)를 넘지 않는다(깊이로 앞 차만 보이게 하면 단단한 블록 더미로 보였다). 덩어리로 보이지 않게(set_view):
## 따라가는 차에서 가까운 cap대만 그리고(가장 먼 그 차까지가 반지름 R, 천천히 따라 바뀜) 차 가운데가 R의 60 %를 넘으면 그 차가 통째로
## 옅어져 R에서 없어진다. 따라가는 차 바로 곁(가운데 0.9 m 안)의 차는 통째로 투명하게(진짜 모형을 덮지 않게). 어느 시점이든 그리는
## 차끼리는 겹치지 않는다(_pick). 전체 시점은 겹치지 않는 차 모두를 옅게.
## 시간(12-01 "왜 이렇게 버벅여"): 묶음을 보낸 쪽 시각(wt)과 함께 쌓고(push_at), 재생 시계(PlayClock, 지터 버퍼) 시각의 두 묶음
## 사이를 화면 주기마다 셰이더가 이어 그린다(phase). 받은 때가 아니라 묶음 시각으로 재생하므로 전송이 흔들려도 고르게 흐른다.
## 가장 최근 묶음 뒤로는 시계가 정한 만큼(간격의 40 %)만 같은 빠르기로 앞으로(외삽), 그 뒤로는 선다. 판이 새로 시작해 SNAP_M 넘게
## 뛴 차는 미끄러지지 않고 다음 구간에서 그 자리에. 꼬리(style trail): 차 뒤끝에서 지난 묶음 넷 동안 지나온 길, 끝으로 갈수록 0.
## 무채색, 글자 없음.
class_name FleetView
extends Node3D

const ALPHA_CAR := 0.34
const R_MIN := 2.0                  # 그리는 반지름의 범위 [m]
const R_MAX := 12.0
const SEP_M := 0.5                  # 그리는 차끼리(따라가는 차 포함) 이만큼 떨어진 차만 [m]
const SEP_FULL_M := 1.0             # 전체 시점: 차가 작게 보이므로 더 넓게 [m]
const ALPHA_TRAIL := 0.03
const SEGS := 5                      # 꼬리 토막: 지금 구간 + 지난 4구간
const TRAIL_SEGS := 4.0              # 꼬리 길이 = 묶음 넷
const SNAP_M := 1.5
const TINT := Color(0.26, 0.265, 0.27)  # 상한(선형 값, 화면에선 중간 회색): 바닥(0.075)에 가까운 차분한 한 톤
const KEEP := 8

const CAR_SHADER := """
shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_never, cull_back, shadows_disabled, fog_disabled;
uniform float phase = 0.0;
uniform vec3 tint = vec3(0.5);
uniform vec2 focus = vec2(0.0);      // 따라가는 차(Godot x, z)
uniform float fade_near = 3.0;
uniform float fade_far = 12.0;
uniform float far_alpha = 0.0;
varying float v_a;
varying vec3 v_n;
void vertex() {
	float th = phase * INSTANCE_CUSTOM.z;
	float c = cos(th);
	float s = sin(th);
	vec3 v = VERTEX;
	v.xz = vec2(v.x * c + v.z * s, -v.x * s + v.z * c);
	vec3 n = NORMAL;
	n.xz = vec2(n.x * c + n.z * s, -n.x * s + n.z * c);
	v.xz += phase * INSTANCE_CUSTOM.xy;
	VERTEX = v;
	NORMAL = n;
	v_n = normalize((MODEL_MATRIX * vec4(n, 0.0)).xyz);
	// 차 가운데(이번 구간의 지금 자리)로 잰 거리: 한 차의 불투명도는 차 전체에 같다
	vec3 cp = (MODEL_MATRIX * vec4(phase * INSTANCE_CUSTOM.x, 0.0, phase * INSTANCE_CUSTOM.y, 1.0)).xyz;
	float dn = length(cp.xz - focus);
	// 멀수록 옅게 + 따라가는 차(진짜 모형) 바로 곁(0.9 m 안)의 차는 투명하게: 반투명 차가 따라가는 차를 덮지 않게
	v_a = INSTANCE_CUSTOM.w * mix(1.0, far_alpha, smoothstep(fade_near, fade_far, dn)) * smoothstep(0.35, 0.9, dn);
}
void fragment() {
	float up = clamp(v_n.y, 0.0, 1.0);
	ALBEDO = tint * (0.55 + 0.45 * up);        // 위를 보는 면이 밝고 옆면이 어두워 면이 갈림
	ALPHA = v_a;
}
"""

const TRAIL_SHADER := """
shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_never, cull_disabled, shadows_disabled, fog_disabled;
uniform float phase = 1.0;
uniform float trail_k = 4.0;
uniform float a0 = 0.035;
uniform vec3 tint = vec3(0.86, 0.87, 0.88);
varying float v_k;
varying float v_on;
void vertex() {
	v_k = INSTANCE_CUSTOM.x;
	v_on = INSTANCE_CUSTOM.y;
}
void fragment() {
	// UV.x: 0 = 오래된 끝, 1 = 새 끝. 토막 k의 그 자리 나이(묶음 수) = phase + k - u; 0보다 작으면 차보다 앞(아직 안 감)
	float age = phase + v_k - UV.x;
	float fa = (age < 0.0 || v_on < 0.5) ? 0.0 : clamp(1.0 - age / trail_k, 0.0, 1.0);
	float across = abs(UV.y * 2.0 - 1.0);
	ALBEDO = tint;
	ALPHA = a0 * fa * (1.0 - smoothstep(0.35, 1.0, across));
}
"""

var style := "cars"                  # cars = 입체만, trail = 입체 + 꼬리
var foot := Rect2(-0.29, -0.155, 0.58, 0.31)   # 모형 바닥 외곽(시뮬 차 틀: x 앞, y 왼쪽, 무게중심 원점) [m]
var clock: PlayClock                 # 재생 시계(없으면 받은 때로 재는 자기 시계)
var focus_node: Node3D               # 따라가는 차(멀수록 옅게의 기준)
var _own_clock := PlayClock.new()
var _mmi: MultiMeshInstance3D
var _trail: MultiMeshInstance3D
var _mat: ShaderMaterial
var _tmat: ShaderMaterial
var _frames: Array = []              # [{t, x, y, yaw, idx}] 시각 순
var _seg := Vector2(-1, -1)          # 지금 채운 구간(두 묶음의 시각)
var _hide := -1
var _buf := PackedFloat32Array()
var _tbuf := PackedFloat32Array()
var count := 0
var cost_us: Array = []               # 구간 하나를 버퍼로 채우는 시간 [µs]
var frame_ms: Array = []              # 보는 동안의 화면 한 장 간격 [ms]
var _last_frame_us := 0


func _ready() -> void:
	_ensure()


## 부품을 한 번 만든다(트리 밖에서 불러도 되게: 시험)
func _ensure() -> void:
	if _mmi != null:
		return
	foot = (load("res://scripts/race/car_view.gd") as GDScript).call("model_footprint")
	_mat = _material(CAR_SHADER, -1)
	_tmat = _material(TRAIL_SHADER, -2)
	_trail = _make(_tmat, _ribbon())
	_mmi = _make(_mat, car_mesh())
	_apply_style()


func _material(code: String, prio: int) -> ShaderMaterial:
	var sh := Shader.new()
	sh.code = code
	var m := ShaderMaterial.new()
	m.shader = sh
	# 꼬리(−2), 차(−1)는 계획 궤적(0) 같은 다른 반투명보다 먼저(밑에): 궤적이 옅은 차들 위에 또렷이
	m.render_priority = prio
	m.set_shader_parameter("tint", Vector3(TINT.r, TINT.g, TINT.b))
	return m


func _ribbon() -> Mesh:
	var pm := PlaneMesh.new()
	pm.size = Vector2(1, 1)
	return pm


func _make(mat: Material, mesh: Mesh) -> MultiMeshInstance3D:
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_custom_data = true
	mm.mesh = mesh
	var mi := MultiMeshInstance3D.new()
	mi.multimesh = mm
	mi.material_override = mat
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.custom_aabb = AABB(Vector3(-500, -5, -500), Vector3(1000, 10, 1000))   # 셰이더가 옮기는 자리까지 잘리지 않게
	add_child(mi)
	return mi


## 단순한 차(무게중심 원점, x 앞, y 위, z 오른쪽 [m]): 모형(f1tenth_car.glb)의 부품 외곽을 잰 값 -- 차체(x −0.235 ~ 0.29,
## 높이 0.03 ~ 0.105, 폭 ±0.10) · 위 판(전자 장비, ±0.075, 0.105 ~ 0.135) · LiDAR(지름 0.05, 앞 0.099, 위 0.175까지) ·
## 바퀴 넷(반지름 0.0585, 폭 0.045, 뒤 x −0.1715 / 앞 0.1585, 좌우 ±0.1445). 바퀴와 차체는 겹치지 않는다(겹친 곳만 짙어지지 않게).
static var _car_mesh: ArrayMesh


static func car_mesh() -> ArrayMesh:
	if _car_mesh != null:
		return _car_mesh
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	_box(st, Vector3(-0.235, 0.03, -0.10), Vector3(0.29, 0.105, 0.10))
	_box(st, Vector3(-0.21, 0.105, -0.075), Vector3(0.20, 0.135, 0.075))
	_cyl(st, Vector3(0.099, 0.135, 0.0), 0.025, 0.04, Vector3.UP, 12)
	for wx in [-0.1715, 0.1585]:
		for wz in [-0.1445, 0.1445]:
			_cyl(st, Vector3(wx, 0.0585, wz - 0.0225), 0.0585, 0.045, Vector3(0, 0, 1), 14)
	_car_mesh = st.commit()
	return _car_mesh


static func _quad(st: SurfaceTool, a: Vector3, b: Vector3, c: Vector3, d: Vector3, n: Vector3) -> void:
	# 바깥(n 쪽)에서 볼 때 앞면이 되게(Godot: 시계 방향 = 앞면)
	var v := [a, b, c, a, c, d]
	if (b - a).cross(c - a).dot(n) > 0.0:
		v = [a, c, b, a, d, c]
	for p in v:
		st.set_normal(n)
		st.add_vertex(p)


static func _box(st: SurfaceTool, lo: Vector3, hi: Vector3) -> void:
	var p := func(i: int, j: int, k: int) -> Vector3: return Vector3(lo.x if i == 0 else hi.x, lo.y if j == 0 else hi.y, lo.z if k == 0 else hi.z)
	_quad(st, p.call(0, 1, 0), p.call(1, 1, 0), p.call(1, 1, 1), p.call(0, 1, 1), Vector3.UP)
	_quad(st, p.call(0, 0, 0), p.call(1, 0, 0), p.call(1, 0, 1), p.call(0, 0, 1), Vector3.DOWN)
	_quad(st, p.call(1, 0, 0), p.call(1, 1, 0), p.call(1, 1, 1), p.call(1, 0, 1), Vector3.RIGHT)
	_quad(st, p.call(0, 0, 0), p.call(0, 1, 0), p.call(0, 1, 1), p.call(0, 0, 1), Vector3.LEFT)
	_quad(st, p.call(0, 0, 1), p.call(1, 0, 1), p.call(1, 1, 1), p.call(0, 1, 1), Vector3.BACK)
	_quad(st, p.call(0, 0, 0), p.call(1, 0, 0), p.call(1, 1, 0), p.call(0, 1, 0), Vector3.FORWARD)


## 원기둥: 밑면 가운데 c, 반지름 r, 길이 h, 축 ax(위 또는 z), 둘레 n칸
static func _cyl(st: SurfaceTool, c: Vector3, r: float, h: float, ax: Vector3, n: int) -> void:
	var u := Vector3(1, 0, 0)
	var w := ax.cross(u).normalized()
	var top := c + ax * h
	for i in n:
		var a0 := TAU * float(i) / float(n)
		var a1 := TAU * float(i + 1) / float(n)
		var d0 := u * cos(a0) + w * sin(a0)
		var d1 := u * cos(a1) + w * sin(a1)
		_quad(st, c + d0 * r, c + d1 * r, top + d1 * r, top + d0 * r, (d0 + d1).normalized())
		for cap in [[top, ax], [c, -ax]]:
			var o: Vector3 = cap[0]
			var nn: Vector3 = cap[1]
			var tri := [o, o + d0 * r, o + d1 * r]
			if (tri[1] - tri[0]).cross(tri[2] - tri[0]).dot(nn) > 0.0:
				tri = [o, o + d1 * r, o + d0 * r]
			for q in tri:
				st.set_normal(nn)
				st.add_vertex(q)


func set_style(s: String) -> void:
	style = s if s in ["trail", "cars"] else "cars"
	_ensure()
	_apply_style()


func _apply_style() -> void:
	_trail.visible = style == "trail"
	_tmat.set_shader_parameter("trail_k", TRAIL_SEGS)
	_tmat.set_shader_parameter("a0", ALPHA_TRAIL)
	_mat.set_shader_parameter("far_alpha", 0.0)


## 시점마다: cap = 따라가는 차에서 가까운 몇 대만(0 = 모두, 옅게 하지 않음), alpha_mul = 한 대 불투명도 배율
var cap := 64
var alpha_mul := 1.0
var _r_goal := 8.0
var _r := -1.0


func set_view(p_cap: int, p_alpha_mul: float) -> void:
	_ensure()
	cap = maxi(p_cap, 0)
	alpha_mul = p_alpha_mul
	_r = -1.0
	_seg = Vector2(-1, -1)
	if cap == 0:
		_mat.set_shader_parameter("fade_near", 1e4)
		_mat.set_shader_parameter("fade_far", 2e4)


## 그리는 반지름(가까운 cap대 가운데 가장 먼 차까지)을 천천히 따라가 셰이더의 옅어지는 거리로(R의 60 %부터 R에서 0)
func _update_fade(dt: float) -> void:
	if cap == 0:
		return
	_r = _r_goal if _r < 0.0 else lerpf(_r, _r_goal, 1.0 - exp(-dt / 0.6))
	_mat.set_shader_parameter("fade_near", _r * 0.6)
	_mat.set_shader_parameter("fade_far", _r)


func clear() -> void:
	_ensure()
	count = 0
	_frames.clear()
	_seg = Vector2(-1, -1)
	_own_clock.reset()
	_mmi.multimesh.instance_count = 0
	_trail.multimesh.instance_count = 0


## 묶음 하나(받은 때로 재는 예전 길): 시각 = 받은 벽시계. dt는 쓰지 않음(시계가 간격을 잰다)
func push(x: PackedFloat32Array, y: PackedFloat32Array, yaw: PackedFloat32Array, idx: PackedInt32Array, _dt: float = 0.2,
		hide: int = -1) -> void:
	push_at(Time.get_ticks_usec() / 1e6, x, y, yaw, idx, hide)


## 묶음 하나(보낸 쪽 시각 t). 공유 시계(clock)가 있으면 부르는 쪽이 그 시계에도 넣는다(clock.push). 없으면 자기 시계에
func push_at(t: float, x: PackedFloat32Array, y: PackedFloat32Array, yaw: PackedFloat32Array, idx: PackedInt32Array,
		hide: int = -1) -> void:
	_ensure()
	var brk := false
	if clock == null:
		brk = _own_clock.push(t)
	elif not _frames.is_empty() and (t < float(_frames[-1].t) - 1e-6 or t - float(_frames[-1].t) > maxf(2.0, 6.0 * clock.interval)):
		brk = true
	if brk:
		_frames.clear()
	if not _frames.is_empty() and absf(t - float(_frames[-1].t)) < 1e-9:
		_frames.pop_back()
	_frames.append({"t": t, "x": x, "y": y, "yaw": yaw, "idx": idx})
	while _frames.size() > KEEP:
		_frames.pop_front()
	_hide = hide
	count = x.size()
	_seg = Vector2(-1, -1)               # 다음 주기에 다시 채움(끝 묶음이 새로 왔을 수 있음)
	_draw_at(_clock().sample())


func _clock() -> PlayClock:
	return clock if clock != null else _own_clock


## 실루엣을 그리지 않을 차(진짜 모형으로 그리는 따라가는 차)만 바꿈
func set_hide(h: int) -> void:
	_hide = h
	_seg = Vector2(-1, -1)


func _process(_dt_frame: float) -> void:
	if count == 0 or not visible or _frames.is_empty():
		return
	var t0 := Time.get_ticks_usec()
	if _last_frame_us > 0:
		frame_ms.append((t0 - _last_frame_us) / 1000.0)
		if frame_ms.size() > 4000:
			frame_ms.remove_at(0)
	_last_frame_us = t0
	_draw_at(_clock().sample())
	_update_fade(_dt_frame)


## 재생 시각 T: 그 시각을 사이에 둔 두 묶음(a, b)과 사이 비율. 가장 최근 묶음 뒤면 (끝 앞, 끝)으로 1 넘게(외삽)
func _draw_at(T: float) -> void:
	if _frames.is_empty():
		return
	if focus_node != null and focus_node.is_inside_tree():
		var o := focus_node.global_transform.origin
		_mat.set_shader_parameter("focus", Vector2(o.x, o.z))
	var a := 0
	for i in range(_frames.size() - 1, -1, -1):
		if float(_frames[i].t) <= T + 1e-9:
			a = i
			break
	var b := a + 1
	if b >= _frames.size():
		if a > 0 and T >= float(_frames[a].t):
			b = a
			a = a - 1
		else:
			b = -1
	var ph := 0.0
	if b >= 0:
		var ta := float(_frames[a].t)
		ph = clampf((T - ta) / maxf(float(_frames[b].t) - ta, 1e-6), 0.0, 1.6)
	var key := Vector2(float(_frames[a].t), float(_frames[b].t) if b >= 0 else -1.0)
	if key != _seg:
		_seg = key
		_fill(a, b)
	_mat.set_shader_parameter("phase", ph)
	_tmat.set_shader_parameter("phase", ph)
	# 지난 묶음은 꼬리 몫만 남김(구간 열쇠는 시각이라 그대로)
	if a > SEGS:
		_frames = _frames.slice(a - SEGS)


## 차마다: 묶음 a의 자세(인스턴스 변환) + a에서 b까지의 이동(덧붙임: 앞 · 오른쪽 · 방향 변화 · 불투명도)
func _fill(a: int, b: int) -> void:
	var t0 := Time.get_ticks_usec()
	var fa: Dictionary = _frames[a]
	var xa: PackedFloat32Array = fa.x
	var ya: PackedFloat32Array = fa.y
	var yawa: PackedFloat32Array = fa.yaw
	var ida: PackedInt32Array = fa.idx
	var n := xa.size()
	var jb := _match(a, b)
	var fb: Dictionary = _frames[b] if b >= 0 else fa
	var xb: PackedFloat32Array = fb.x
	var yb: PackedFloat32Array = fb.y
	var yawb: PackedFloat32Array = fb.yaw
	var pick := _pick(xa, ya)
	if _hide >= 0:                       # 따라가는 차(진짜 모형)는 그리지 않음
		var keep := PackedInt32Array()
		for i in pick:
			if ida[i] != _hide:
				keep.append(i)
		pick = keep
	_buf.resize(pick.size() * 16)
	var a_car := ALPHA_CAR * alpha_mul
	for m in pick.size():
		var i: int = pick[m]
		var c := cos(yawa[i])
		var s := sin(yawa[i])
		var dx := 0.0
		var dy := 0.0
		var dyaw := 0.0
		var k: int = jb[i]
		if k >= 0:
			dx = xb[k] - xa[i]
			dy = yb[k] - ya[i]
			if absf(dx) + absf(dy) > SNAP_M:
				dx = 0.0                       # 판이 새로 시작해 뛴 차: 미끄러지지 않음(다음 구간에 그 자리)
				dy = 0.0
			else:
				dyaw = wrapf(yawb[k] - yawa[i], -PI, PI)
		var o := 16 * m
		_buf[o] = c; _buf[o + 1] = 0.0; _buf[o + 2] = s; _buf[o + 3] = xa[i]
		_buf[o + 4] = 0.0; _buf[o + 5] = 1.0; _buf[o + 6] = 0.0; _buf[o + 7] = 0.0
		_buf[o + 8] = -s; _buf[o + 9] = 0.0; _buf[o + 10] = c; _buf[o + 11] = -ya[i]
		_buf[o + 12] = dx * c + dy * s                       # 앞쪽(차 틀 x)
		_buf[o + 13] = dx * s - dy * c                       # 오른쪽(차 틀 z)
		_buf[o + 14] = dyaw
		_buf[o + 15] = 0.0 if (_hide >= 0 and ida[i] == _hide) else a_car
	_mmi.multimesh.instance_count = pick.size()
	_mmi.multimesh.buffer = _buf
	count = n
	if style == "trail":
		_fill_trail(a, b, jb, pick)
	cost_us.append(Time.get_ticks_usec() - t0)
	if cost_us.size() > 2000:
		cost_us.remove_at(0)


## 그릴 차(번호): 따라가는 차에서 가까운 차부터(따라가는 차가 없으면 번호 순), 이미 고른 차(따라가는 차 포함)와 겹치지 않는
## 차만. cap이 있으면 cap대까지(그 반지름을 R 목표로), 없으면(전체 시점) 겹치지 않는 차 모두. 학습 차들은 같은 줄을 거의 같은
## 자리로 달려 여러 대가 몇 cm씩 어긋나 겹치면 가장자리가 번진 연기 덩어리로 보였다(12-01 PM) -> 그리는 차는 하나하나 떨어져
## 차 모양 그대로 구분된다. 전체 시점은 차가 작게 보이므로 더 넓게 띄운다(SEP_FULL_M).
func _pick(xa: PackedFloat32Array, ya: PackedFloat32Array) -> PackedInt32Array:
	var n := xa.size()
	var out := PackedInt32Array()
	var has_focus := focus_node != null
	var fx := 0.0
	var fy := 0.0
	if has_focus:
		var o := focus_node.global_transform.origin if focus_node.is_inside_tree() else focus_node.transform.origin
		fx = o.x
		fy = -o.z
	var d := PackedFloat32Array()
	d.resize(n)
	for i in n:
		d[i] = (xa[i] - fx) * (xa[i] - fx) + (ya[i] - fy) * (ya[i] - fy) if has_focus else 0.0
	var keys := PackedFloat64Array()
	keys.resize(n)
	for i in n:
		keys[i] = floorf(d[i] * 1e4) * 65536.0 + float(i)
	keys.sort()
	var sep := SEP_M if cap > 0 else SEP_FULL_M
	var px := PackedFloat32Array([fx] if has_focus else [])
	var py := PackedFloat32Array([fy] if has_focus else [])
	var last := 0.0
	for kk in keys:
		var i := int(fposmod(kk, 65536.0))
		var ok := true
		for m in px.size():
			if (xa[i] - px[m]) * (xa[i] - px[m]) + (ya[i] - py[m]) * (ya[i] - py[m]) < sep * sep:
				ok = false
				break
		if not ok:
			continue
		out.append(i)
		px.append(xa[i])
		py.append(ya[i])
		last = d[i]
		if cap > 0 and out.size() >= cap:
			break
	if cap > 0:
		_r_goal = clampf(sqrt(last) * 1.1, R_MIN, R_MAX) if has_focus else R_MAX   # 가장 먼 그린 차가 옅어지는 끝 안쪽에
	return out


## 묶음 a의 차 i가 묶음 b에서 몇 번째인가(없으면 −1). 같은 차 목록이면 그대로
func _match(a: int, b: int) -> PackedInt32Array:
	var ida: PackedInt32Array = _frames[a].idx
	var out := PackedInt32Array()
	out.resize(ida.size())
	if b < 0:
		out.fill(-1)
		return out
	var idb: PackedInt32Array = _frames[b].idx
	if idb == ida:
		for i in ida.size():
			out[i] = i
		return out
	var at := {}
	for k in idb.size():
		at[idb[k]] = k
	for i in ida.size():
		out[i] = int(at.get(ida[i], -1))
	return out


## 꼬리 토막 k (차마다 SEGS개): 0 = 이번 구간(a -> b, 셰이더가 차 앞은 지움), k = (a−k -> a−k+1). 끝점은 차 뒤끝.
## 덧붙임 = (k, 켬). 뛴 구간 뒤로는 끔
func _fill_trail(a: int, b: int, jb: PackedInt32Array, pick: PackedInt32Array) -> void:
	var n := pick.size()
	_tbuf.resize(n * SEGS * 16)
	var half := -foot.position.x
	var w := foot.size.y * 0.55
	var chain: Array = []                # 토막 k의 [출발 묶음, 끝 묶음, 출발 -> 끝 짝]
	for k in SEGS:
		if k == 0:
			chain.append([a, b, jb])
		elif a - k >= 0:
			chain.append([a - k, a - k + 1, _match(a - k, a - k + 1)])
		else:
			chain.append(null)
	for pi in n:
		var i: int = pick[pi]
		var cur := i                     # 토막 k의 끝 묶음에서 이 차의 번호(뒤로 거슬러 감)
		var alive := true
		for k in SEGS:
			var o := 16 * (pi * SEGS + k)
			var on := false
			var ax := 0.0
			var ay := 0.0
			var bx := 0.0
			var by := 0.0
			var c: Variant = chain[k]
			if c != null and alive:
				var f0: Dictionary = _frames[int(c[0])]
				var f1: Dictionary = _frames[int(c[1])] if int(c[1]) >= 0 else f0
				var j0 := i
				var j1 := -1
				if k == 0:
					j1 = int((c[2] as PackedInt32Array)[i])
				else:
					# 끝 묶음(a−k+1)의 cur번 차가 출발 묶음(a−k)의 몇 번인가: 짝(출발 -> 끝)에서 거꾸로
					var m: PackedInt32Array = c[2]
					j0 = m.find(cur) if m.size() > cur and m[cur] != cur else cur
					j1 = cur
				if j0 >= 0 and j1 >= 0 and j0 < (f0.x as PackedFloat32Array).size() and j1 < (f1.x as PackedFloat32Array).size():
					ax = (f0.x as PackedFloat32Array)[j0]
					ay = (f0.y as PackedFloat32Array)[j0]
					bx = (f1.x as PackedFloat32Array)[j1]
					by = (f1.y as PackedFloat32Array)[j1]
					var oyaw := (f0.yaw as PackedFloat32Array)[j0]
					var nyaw := (f1.yaw as PackedFloat32Array)[j1]
					on = absf(bx - ax) + absf(by - ay) <= SNAP_M
					ax -= half * cos(oyaw)
					ay -= half * sin(oyaw)
					bx -= half * cos(nyaw)
					by -= half * sin(nyaw)
					if k > 0:
						cur = j0
				if not on:
					alive = false
			var dx := bx - ax
			var dy := by - ay
			var ln := sqrt(dx * dx + dy * dy)
			if ln < 1e-3:
				on = false
				dx = 1.0
				dy = 0.0
				ln = 1.0
			var cs := dx / ln
			var sn := dy / ln
			var sl := ln + 0.01
			var mx := (ax + bx) * 0.5
			var my := (ay + by) * 0.5
			_tbuf[o] = sl * cs; _tbuf[o + 1] = 0.0; _tbuf[o + 2] = w * sn; _tbuf[o + 3] = mx
			_tbuf[o + 4] = 0.0; _tbuf[o + 5] = 1.0; _tbuf[o + 6] = 0.0; _tbuf[o + 7] = 0.02
			_tbuf[o + 8] = -sl * sn; _tbuf[o + 9] = 0.0; _tbuf[o + 10] = w * cs; _tbuf[o + 11] = -my
			_tbuf[o + 12] = float(k); _tbuf[o + 13] = 1.0 if on else 0.0; _tbuf[o + 14] = 0.0; _tbuf[o + 15] = 0.0
	_trail.multimesh.instance_count = n * SEGS
	_trail.multimesh.buffer = _tbuf


## {n, prep_ms_p50, prep_ms_p95 (구간 하나 채우기), frame_ms_p50, frame_ms_p95, fps}: 보는 동안 잰 값
func stats() -> Dictionary:
	var pct := func(arr: Array, q: float) -> float:
		if arr.is_empty():
			return 0.0
		var b := arr.duplicate()
		b.sort()
		return float(b[clampi(int(q * (b.size() - 1)), 0, b.size() - 1)])
	var f50: float = pct.call(frame_ms, 0.5)
	return {"n": count, "prep_ms_p50": pct.call(cost_us, 0.5) / 1000.0, "prep_ms_p95": pct.call(cost_us, 0.95) / 1000.0,
		"frame_ms_p50": f50, "frame_ms_p95": pct.call(frame_ms, 0.95), "fps": 1000.0 / maxf(f50, 0.001)}
