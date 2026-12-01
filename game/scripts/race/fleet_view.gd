## 학습 중인 차 전부(M5-D → 12-01): 따라가는 차와 같은 실제 차 모형(f1tenth_car.glb, Traxxas)을 반투명으로, 한 번에(MultiMesh)
## 그린다. 12-01 책임자: "그 차를 따로 만들지 말고 우리 차를 흐릿하게만 하면 되잖아. 전체 차량 다 보이게끔" -> 단순 모형·가까운
## 몇 대 제한·간격 거르기를 모두 뺐다. 스트림의 차를 전부 그리고, 색은 모형의 정점 색 그대로 흐리게만(ALPHA_CAR).
## 모형은 부품 23개(삼각형 47,748)를 한 메시로 합친 뒤 같은 모양의 단순화 단계(LOD_TRIS 안팎)를 쓴다: 수백 대를 가볍게.
## 겹침이 쌓여 하얗게 뭉치지 않게(이전의 "연기"): 두 번 그린다. 먼저 깊이만(DEPTH, 색 없음, 4 mm 뒤로 민 껍데기), 그다음
## 색(COLOR)은 맨 앞 면만 통과한다 -> 한 차 안의 부품끼리도, 겹친 차끼리도 한 겹만 칠해져 어디서나 같은 옅기.
## 따라가는 차(불투명 진짜 모형) 바로 곁(가운데 0.9 m 안)의 차는 통째로 투명하게(진짜 모형을 덮지 않게).
## 꼴(12-01 PM, 그래픽 품질 설정 Gfx의 '관전 차'): 모형(높음, 약 6천 삼각형) / 단순화 모형(중간, 약 1,500) / 상자(낮음: 차 크기
## 반투명 상자, 더 옅게(BOX_ALPHA) + 윤곽선만 약하게(EDGE_K) -- 담요처럼 덮지 않고 차 하나하나가 구분된다). 화면이 60 fps를 못 지키면
## Gfx(자동)가 단계를 내린다. 잰 값(이 PC 5060 노트북, 1920×1200, ACE p1m1 1,535대): GPU 한 장 3.56 ms(18삼각형 꼴) / 5.27 ms(모형).
## 시간(12-01 "왜 이렇게 버벅여"): 묶음을 보낸 쪽 시각(wt)과 함께 쌓고(push_at), 재생 시계(PlayClock, 지터 버퍼) 시각의 두 묶음
## 사이를 화면 주기마다 셰이더가 이어 그린다(phase). 받은 때가 아니라 묶음 시각으로 재생하므로 전송이 흔들려도 고르게 흐른다.
## 가장 최근 묶음 뒤로는 시계가 정한 만큼(간격의 40 %)만 같은 빠르기로 앞으로(외삽), 그 뒤로는 선다. 판이 새로 시작해 SNAP_M 넘게
## 뛴 차는 미끄러지지 않고 다음 구간에서 그 자리에. 꼬리(style trail): 차 뒤끝에서 지난 묶음 넷 동안 지나온 길, 끝으로 갈수록 0.
## 무채색, 글자 없음.
class_name FleetView
extends Node3D

const ALPHA_CAR := 0.5
const LOD_TRIS := 5000               # 모형: 이 수 위로 가장 가벼운 단순화 단계(약 6천, 오차 약 1 cm)
const LITE_TRIS := 1400              # 단순화 모형(약 1,500)
const BOX_GRAY := 0.42               # 상자 색(sRGB 회색, 빛을 받아 위가 밝음)
const BOX_ALPHA := 0.2               # 상자 면의 불투명도 = ALPHA_CAR × 이것(담요처럼 덮지 않게)
const EDGE_K := 1.4                  # 상자 윤곽선의 불투명도 = 면 × 이것(약하게, 차 하나하나가 구분되게)
const ALPHA_TRAIL := 0.03
const SEGS := 5                      # 꼬리 토막: 지금 구간 + 지난 4구간
const TRAIL_SEGS := 4.0              # 꼬리 길이 = 묶음 넷
const SNAP_M := 1.5
const KEEP := 8

## 두 셰이더가 같은 자리 계산(MOVE): 묶음 a의 자세에서 phase만큼 b 쪽으로(돌림 + 옮김). 불투명도 = 묶음 값 × 따라가는 차 곁에서 0
const MOVE := """
uniform float phase = 0.0;
uniform vec2 focus = vec2(0.0);      // 따라가는 차(Godot x, z)
varying float v_a;
vec3 turn(vec3 v, float th) {
	float c = cos(th);
	float s = sin(th);
	return vec3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}
float car_alpha(mat4 mm, vec4 cu) {
	vec3 cp = (mm * vec4(phase * cu.x, 0.0, phase * cu.y, 1.0)).xyz;     // 차 가운데: 한 차의 불투명도는 차 전체에 같다
	return cu.w * smoothstep(0.35, 0.9, length(cp.xz - focus));
}
"""

## 1) 깊이만: 색은 쓰지 않고(ALPHA 0) 깊이만 쓴다. 보는 쪽에서 4 mm 뒤로 민 껍데기라 같은 차의 맨 앞 면(COLOR)은 통과하고,
## 그 뒤(안쪽 부품·뒤에 겹친 차)는 가려진다
const DEPTH_SHADER := """
shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_always, cull_back, shadows_disabled, fog_disabled;
""" + MOVE + """
void vertex() {
	vec3 v = turn(VERTEX, phase * INSTANCE_CUSTOM.z);
	v.xz += phase * INSTANCE_CUSTOM.xy;
	v_a = car_alpha(MODEL_MATRIX, INSTANCE_CUSTOM);
	vec4 vp = MODELVIEW_MATRIX * vec4(v, 1.0);
	vp.xyz += normalize(vp.xyz) * 0.004;
	POSITION = PROJECTION_MATRIX * vp;
}
void fragment() {
	if (v_a < 0.01) {
		discard;
	}
	ALBEDO = vec3(0.0);
	ALPHA = 0.0;
}
"""

## 3) 상자 윤곽선(선 12개): 빛 없는 옅은 회색, 깊이는 쓰지 않음(1이 쓴 깊이로 뒤에 가린 상자의 선은 안 보임)
const EDGE_SHADER := """
shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_never, cull_disabled, shadows_disabled, fog_disabled;
""" + MOVE + """
uniform float edge_k = 2.0;
void vertex() {
	vec3 v = turn(VERTEX, phase * INSTANCE_CUSTOM.z);
	v.xz += phase * INSTANCE_CUSTOM.xy;
	VERTEX = v;
	v_a = car_alpha(MODEL_MATRIX, INSTANCE_CUSTOM);
}
void fragment() {
	ALBEDO = vec3(0.55);
	ALPHA = clamp(v_a * edge_k, 0.0, 1.0);
}
"""

## 2) 색: 모형의 정점 색(sRGB) 그대로, 빛을 받는 보통 재질, 불투명도만 낮춤. 깊이는 쓰지 않음(1이 쓴 맨 앞 면만 통과)
const COLOR_SHADER := """
shader_type spatial;
render_mode blend_mix, depth_draw_never, cull_back, shadows_disabled;
""" + MOVE + """
varying vec3 v_col;
void vertex() {
	vec3 v = turn(VERTEX, phase * INSTANCE_CUSTOM.z);
	v.xz += phase * INSTANCE_CUSTOM.xy;
	VERTEX = v;
	NORMAL = turn(NORMAL, phase * INSTANCE_CUSTOM.z);
	v_a = car_alpha(MODEL_MATRIX, INSTANCE_CUSTOM);
	v_col = COLOR.rgb;
}
void fragment() {
	vec3 c = v_col;
	ALBEDO = mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c));
	ROUGHNESS = 0.6;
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
var _mmi: MultiMeshInstance3D         # 실제 모형
var _bmi: MultiMeshInstance3D         # 차 크기 상자(화면이 느릴 때·설정)
var _emi: MultiMeshInstance3D         # 상자 윤곽선
var _emat: ShaderMaterial
var _lmi: MultiMeshInstance3D         # 단순화 모형
## 그리는 꼴(그래픽 품질의 '관전 차'): model | lite | box
var mode := "model"
var _trail: MultiMeshInstance3D
var _mat: ShaderMaterial              # 색
var _dmat: ShaderMaterial             # 깊이만
var _tmat: ShaderMaterial
var _frames: Array = []              # [{t, x, y, yaw, idx}] 시각 순
## 지금 채운 구간(두 묶음의 시각, 64비트). 12-01 버그: Vector2(32비트 실수)로 두었더니 학습 PC 벽시계(약 1.8e9 s)는 128 s 단위로
## 뭉개져 다음 구간으로 넘어가도 같은 열쇠 -> 다시 채우지 않아 차들이 앞 묶음으로 되돌아갔다가 다음 묶음이 오면 앞으로 뛰었다
## (0.35 s마다 두 번 튐, 책임자 "툭툭 끊기네")
var _seg: Array = [-1.0, -1.0]
var _hide := -1
var _buf := PackedFloat32Array()
var _tbuf := PackedFloat32Array()
var count := 0
var cost_us: Array = []               # 구간 하나를 버퍼로 채우는 시간 [µs]
var frame_ms: Array = []              # 보는 동안의 화면 한 장 간격 [ms]
var gpu_ms: Array = []                # 보는 동안 화면 한 장을 그리는 GPU 시간 [ms](RenderingServer 잼)
var _last_frame_us := 0


func _ready() -> void:
	_ensure()


## 부품을 한 번 만든다(트리 밖에서 불러도 되게: 시험)
func _ensure() -> void:
	if _mmi != null:
		return
	foot = (load("res://scripts/race/car_view.gd") as GDScript).call("model_footprint")
	# 그리는 차례: 꼬리(−3) -> 깊이(−2) -> 색(−1) -> 계획 궤적 같은 다른 반투명(0). 깊이가 모든 차에 먼저 쓰여야 맨 앞 면만 칠해진다
	_dmat = _material(DEPTH_SHADER, -2)
	_mat = _material(COLOR_SHADER, -1)
	_dmat.next_pass = _mat
	_tmat = _material(TRAIL_SHADER, -3)
	_trail = _make(_tmat, _ribbon())
	_mmi = _make(_dmat, car_mesh())
	_bmi = _make(_dmat, box_mesh())
	_emat = _material(EDGE_SHADER, -1)
	_emat.set_shader_parameter("edge_k", EDGE_K)
	_emi = _make(_emat, edge_mesh())
	_lmi = _make(_dmat, car_mesh(LITE_TRIS))
	mode = String(Gfx.item("fleet"))
	_apply_style()


func _material(code: String, prio: int) -> ShaderMaterial:
	var sh := Shader.new()
	sh.code = code
	var m := ShaderMaterial.new()
	m.shader = sh
	m.render_priority = prio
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


## 다른 차의 메시 = 따라가는 차와 같은 실제 모형(f1tenth_car.glb)의 부품 23개를 CarView가 모형을 놓는 변환(ROS -> Godot, 뒤 차축
## -> 무게중심)으로 옮겨 한 메시(정점 색 포함)로 합친 것. 차 틀: 무게중심 원점, x 앞, y 위, z 오른쪽 [m]. 그다음 같은 모양의
## 단순화 단계(ImporterMesh.generate_lods, 삼각형 LOD_TRIS 안팎) 하나를 쓴다: 47,748 -> 약 6천(오차 약 1 cm). 한 번 만들고 기억
static var _car_mesh := {}                 # 최소 삼각형 수 -> 메시
static var _tris := {}
static var car_mesh_tris := 0              # 모형(LOD_TRIS) 단계의 삼각형 수


static func car_mesh(min_tris: int = LOD_TRIS) -> ArrayMesh:
	if _car_mesh.has(min_tris):
		return _car_mesh[min_tris]
	var scene: PackedScene = load("res://assets/models/f1tenth_car.glb")
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	if scene != null:
		var inst := scene.instantiate()
		var holder := Transform3D(Basis(Vector3.RIGHT, -PI / 2.0), Vector3(-0.17145, 0, 0))   # car_view.gd: LR = 0.17145
		var stack: Array = [[inst, holder]]
		while not stack.is_empty():
			var it: Array = stack.pop_back()
			var n: Node = it[0]
			var tf: Transform3D = it[1]
			if n is MeshInstance3D and (n as MeshInstance3D).mesh != null:
				var m := (n as MeshInstance3D).mesh
				for k in m.get_surface_count():
					st.append_from(m, k, tf)
			for c in n.get_children():
				stack.append([c, tf * (c as Node3D).transform if c is Node3D else tf])
		inst.free()
	else:                                    # 모형이 없으면 차 크기 상자
		var bm := BoxMesh.new()
		bm.size = Vector3(0.556, 0.19, 0.34)
		st.append_from(bm, 0, Transform3D(Basis(), Vector3(0.036, 0.095, 0)))
	var full := st.commit()
	var arr := full.surface_get_arrays(0)
	var im := ImporterMesh.new()
	im.add_surface(Mesh.PRIMITIVE_TRIANGLES, arr)
	im.generate_lods(25.0, 60.0, [])
	var idx: PackedInt32Array = arr[Mesh.ARRAY_INDEX]
	for k in im.get_surface_lod_count(0):
		var li := im.get_surface_lod_indices(0, k)
		if li.size() / 3 < min_tris:
			break
		idx = li
	arr[Mesh.ARRAY_INDEX] = idx
	var am := ArrayMesh.new()
	am.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
	_car_mesh[min_tris] = am
	_tris[min_tris] = idx.size() / 3
	if min_tris == LOD_TRIS:
		car_mesh_tris = idx.size() / 3
	return am


## 차 크기 반투명 상자(모형 외곽: x −0.242 ~ 0.314, 높이 0 ~ 0.19, 폭 ±0.17 [m]), 정점 색 = BOX_GRAY. 화면이 느릴 때·설정
static var _box_mesh: ArrayMesh


static func box_mesh() -> ArrayMesh:
	if _box_mesh != null:
		return _box_mesh
	var bm := BoxMesh.new()
	bm.size = Vector3(0.556, 0.19, 0.34)
	var arr := bm.get_mesh_arrays()
	var v: PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
	for i in v.size():
		v[i] += Vector3(0.036, 0.095, 0.0)
	arr[Mesh.ARRAY_VERTEX] = v
	var col := PackedColorArray()
	col.resize(v.size())
	col.fill(Color(BOX_GRAY, BOX_GRAY, BOX_GRAY))
	arr[Mesh.ARRAY_COLOR] = col
	_box_mesh = ArrayMesh.new()
	_box_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
	return _box_mesh


## 상자 윤곽선: box_mesh와 같은 상자의 모서리 12개(선)
static var _edge_mesh: ArrayMesh


static func edge_mesh() -> ArrayMesh:
	if _edge_mesh != null:
		return _edge_mesh
	var lo := Vector3(-0.242, 0.0, -0.17)
	var hi := Vector3(0.314, 0.19, 0.17)
	var p := func(i: int, j: int, k: int) -> Vector3: return Vector3(lo.x if i == 0 else hi.x, lo.y if j == 0 else hi.y, lo.z if k == 0 else hi.z)
	var v := PackedVector3Array()
	for j in 2:
		v.append_array([p.call(0, j, 0), p.call(1, j, 0), p.call(1, j, 0), p.call(1, j, 1), p.call(1, j, 1), p.call(0, j, 1),
			p.call(0, j, 1), p.call(0, j, 0)])
	for i in 2:
		for k in 2:
			v.append_array([p.call(i, 0, k), p.call(i, 1, k)])
	var arr := []
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX] = v
	_edge_mesh = ArrayMesh.new()
	_edge_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_LINES, arr)
	return _edge_mesh


## 그리는 꼴 바꾸기(Gfx가 부름): model | lite | box
func set_mode(m: String) -> void:
	_ensure()
	if m == mode or not (m in ["model", "lite", "box"]):
		return
	mode = m
	_seg = [-1.0, -1.0]


func set_style(s: String) -> void:
	style = s if s in ["trail", "cars"] else "cars"
	_ensure()
	_apply_style()


func _apply_style() -> void:
	_trail.visible = style == "trail"
	_tmat.set_shader_parameter("trail_k", TRAIL_SEGS)
	_tmat.set_shader_parameter("a0", ALPHA_TRAIL)


## 시점마다 한 대 불투명도 배율(세 시점 모두 스트림의 차 전부를 그린다)
var alpha_mul := 1.0


func set_view(p_alpha_mul: float) -> void:
	_ensure()
	alpha_mul = p_alpha_mul
	_seg = [-1.0, -1.0]


func clear() -> void:
	_ensure()
	count = 0
	_frames.clear()
	_seg = [-1.0, -1.0]
	_own_clock.reset()
	_mmi.multimesh.instance_count = 0
	_bmi.multimesh.instance_count = 0
	_emi.multimesh.instance_count = 0
	_lmi.multimesh.instance_count = 0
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
	_seg = [-1.0, -1.0]               # 다음 주기에 다시 채움(끝 묶음이 새로 왔을 수 있음)
	_draw_at(_clock().sample())


## 보는 동안의 성능(프로브): 그린 차 수, 메시 삼각형, 화면 간격·GPU 시간의 가운데·95 % [ms]
func perf() -> Dictionary:
	var q := func(v: Array, p: float) -> float:
		if v.is_empty():
			return -1.0
		var b := v.duplicate()
		b.sort()
		return snappedf(float(b[mini(int(p * b.size()), b.size() - 1)]), 0.01)
	var mi := _active()
	return {"cars": mi.multimesh.instance_count if mi != null else 0, "mode": mode,
		"tris": 12 if mode == "box" else int(_tris.get(LITE_TRIS if mode == "lite" else LOD_TRIS, 0)),
		"frame_ms_p50": q.call(frame_ms, 0.5), "frame_ms_p95": q.call(frame_ms, 0.95),
		"gpu_ms_p50": q.call(gpu_ms, 0.5), "gpu_ms_p95": q.call(gpu_ms, 0.95)}


func _active() -> MultiMeshInstance3D:
	return {"model": _mmi, "lite": _lmi, "box": _bmi}.get(mode, _mmi)


func _clock() -> PlayClock:
	return clock if clock != null else _own_clock


## 지금 그린 묶음(구간의 출발 묶음)의 차 자리 {x, y, idx}. 그린 차가 없으면 빈 사전(자동 흐름 확인: 그린 차가 그린 코스 위에 있나)
func drawn() -> Dictionary:
	_ensure()
	var mi := _bmi if mode == "box" else _active()
	if mi.multimesh.instance_count == 0:
		return {}
	for f in _frames:
		if absf(float(f.t) - float(_seg[0])) < 1e-9:
			return {"x": f.x, "y": f.y, "idx": f.idx}
	return {}


## 실루엣을 그리지 않을 차(진짜 모형으로 그리는 따라가는 차)만 바꿈
func set_hide(h: int) -> void:
	_hide = h
	_seg = [-1.0, -1.0]


func _process(_dt_frame: float) -> void:
	if count == 0 or not visible or _frames.is_empty():
		return
	var t0 := Time.get_ticks_usec()
	if _last_frame_us > 0:
		frame_ms.append((t0 - _last_frame_us) / 1000.0)
		if frame_ms.size() > 4000:
			frame_ms.remove_at(0)
	_last_frame_us = t0
	var vp := get_viewport().get_viewport_rid()
	RenderingServer.viewport_set_measure_render_time(vp, true)
	var g := RenderingServer.viewport_get_measured_render_time_gpu(vp)
	if g > 0.0:
		gpu_ms.append(g)
		if gpu_ms.size() > 4000:
			gpu_ms.remove_at(0)
	_draw_at(_clock().sample())


## 재생 시각 T: 그 시각을 사이에 둔 두 묶음(a, b)과 사이 비율. 가장 최근 묶음 뒤면 (끝 앞, 끝)으로 1 넘게(외삽)
func _draw_at(T: float) -> void:
	if _frames.is_empty():
		return
	if focus_node != null and focus_node.is_inside_tree():
		var o := focus_node.global_transform.origin
		_mat.set_shader_parameter("focus", Vector2(o.x, o.z))
		_dmat.set_shader_parameter("focus", Vector2(o.x, o.z))
		_emat.set_shader_parameter("focus", Vector2(o.x, o.z))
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
	var key: Array = [float(_frames[a].t), float(_frames[b].t) if b >= 0 else -1.0]
	if key != _seg:
		_seg = key
		_fill(a, b)
	_mat.set_shader_parameter("phase", ph)
	_dmat.set_shader_parameter("phase", ph)
	_emat.set_shader_parameter("phase", ph)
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
	# 상자는 차마다 높이를 16단(5.7 mm 간격)으로 조금씩 달리한다: 같은 높이의 윗면끼리는 깊이로 가려지지 않아(같은 판) 겹친 곳이
	# 쌓여 하얗게 됐다 -> 높은 윗면이 낮은 것을 가려 어디서나 한 겹
	var hy := 1.0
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
		_buf[o + 4] = 0.0; _buf[o + 5] = hy if mode != "box" else 1.0 + float(posmod(ida[i], 16) - 8) * 0.03; _buf[o + 6] = 0.0; _buf[o + 7] = 0.0
		_buf[o + 8] = -s; _buf[o + 9] = 0.0; _buf[o + 10] = c; _buf[o + 11] = -ya[i]
		_buf[o + 12] = dx * c + dy * s                       # 앞쪽(차 틀 x)
		_buf[o + 13] = dx * s - dy * c                       # 오른쪽(차 틀 z)
		_buf[o + 14] = dyaw
		_buf[o + 15] = 0.0 if (_hide >= 0 and ida[i] == _hide) else a_car * (BOX_ALPHA if mode == "box" else 1.0)
	var on: Array = [_bmi, _emi] if mode == "box" else [_active()]
	for mi in [_mmi, _lmi, _bmi, _emi]:
		if not (mi in on):
			mi.multimesh.instance_count = 0
	for mi in on:
		mi.multimesh.instance_count = pick.size()
		mi.multimesh.buffer = _buf
	count = n
	if style == "trail":
		_fill_trail(a, b, jb, pick)
	cost_us.append(Time.get_ticks_usec() - t0)
	if cost_us.size() > 2000:
		cost_us.remove_at(0)


## 그릴 차(번호): 스트림의 차 전부(따라가는 차는 _fill이 뺀다)
func _pick(xa: PackedFloat32Array, _ya: PackedFloat32Array) -> PackedInt32Array:
	var out := PackedInt32Array()
	out.resize(xa.size())
	for i in xa.size():
		out[i] = i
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
