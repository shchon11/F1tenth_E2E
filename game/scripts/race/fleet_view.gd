## 학습 중인 차 전부(M5-D, 11-29 2차, 12-01 차 모양): 차 모형을 바로 위에서 한 번 그린 실루엣(SHAPE_PX 텍스처, 밉맵)을 아주 옅게
## (한 대 불투명도 ALPHA_CAR) 겹쳐 그리고, 그 외곽선(화면 1.5 px)을 EDGE_K배 진하게 그린다 -- 12-01 책임자 "흐리게는 좋은데 차
## 모양은 남겨": 둥근 사각형은 겹치면 띠·얼룩으로만 보였다. 실루엣을 굽지 못하면(헤드리스 시험) 예전 둥근 사각형.
## (이전 설명) 차 크기의 모서리 둥근 실루엣(가장자리 안티에일리어싱)을 아주 옅게(한 대 불투명도
## ALPHA_CAR) 겹쳐 그린다. 실루엣 크기·자리 = 대표 차로 그리는 3D 모형의 바닥 외곽(car_view.model_footprint(): glb 메시 AABB,
## 무게중심 기준 x −0.242 ~ +0.314, y ±0.170) -- 묶음 머리의 0.58 × 0.31(시뮬 충돌 상자, 가운데 = 무게중심)을 쓰면 따라가기
## 화면에서 옆의 실루엣이 모형과 크기·자리가 어긋나 보였다(M6-S 11-29). 섞기는 가산이 아니라 덮어 섞기(mix): 같은 회백색 TINT를 n대 겹치면 밝기 = 바닥 + (TINT − 바닥) ×
## (1 − (1 − a)^n) -- 밀도에서 밝기로 가는 포화 곡선이 따로 화면을 거치지 않고 그대로 나오고(한 대 6 %, 10대 46 %, 20대 71 %),
## 아무리 겹쳐도 TINT(흰색 아님)를 넘지 않으며 색이 하나라 그리는 차례와 상관없다. 빛 번짐 후처리는 보는 화면이 끈다(train.gd).
## 꼬리: 차 뒤끝에서 지난 TRAIL_T초 동안 실제로 지나온 길(묶음 기록)을 따라 차보다 더 옅게, 끝으로 갈수록 0 -- 길이가 곧 속도.
## 묶음 하나 = 학습 결정 하나(STEP_S = 0.1 s). 묶음 사이의 이어 그리기(자리·방향 보간, 꼬리의 나이)는 셰이더가 phase 하나로 하고,
## 스크립트는 묶음이 올 때만 버퍼를 채운다. 판이 새로 시작해 SNAP_M 넘게 뛴 차는 바로 옮기고 꼬리를 지운다. 무채색, 글자 없음.
class_name FleetView
extends Node3D

const ALPHA_CAR := 0.06
const ALPHA_TRAIL := 0.03            # 꼬리 머리(차 뒤끝)의 불투명도, 끝(TRAIL_T초 전)에서 0
const TRAIL_T := 0.4
const STEP_S := 0.1
const SEGS := 5                      # 꼬리 토막: 지금 묶음 구간 + 지난 4구간 (0.4 s를 덮음)
const SNAP_M := 1.5
const TINT := Color(0.45, 0.46, 0.47)   # 상한(선형 값; 화면에선 회색 약 0.70): 겹친 띠 위에서도 계획 궤적·대표 차가 보이게
const PAD := 0.06                    # 실루엣 둘레 여백 [m] (가장자리 안티에일리어싱 자리)
const SHAPE_PX := 320                # 구운 실루엣 텍스처의 가로 [px] (세로는 외곽 비율)
const EDGE_K := 2.5                  # 외곽선 = 속 불투명도의 몇 배

const CAR_SHADER := """
shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_never, cull_disabled, shadows_disabled, fog_disabled;
uniform float phase = 1.0;
uniform vec2 quad = vec2(0.7, 0.43);
uniform vec2 half_car = vec2(0.29, 0.155);
uniform vec2 center = vec2(0.0);     // 외곽 가운데의 자리(인스턴스 원점 = 무게중심 기준, x 앞, z 오른쪽) [m]
uniform float radius = 0.07;
uniform vec3 tint = vec3(0.86, 0.87, 0.88);
uniform sampler2D shape : source_color, filter_linear_mipmap, repeat_disable, hint_default_transparent;
uniform float use_shape = 0.0;
uniform float edge_k = 2.5;
varying float v_a;
varying vec2 v_p;
void vertex() {
	vec2 v = VERTEX.xz * quad;
	v_p = v;
	v += center;
	float th = phase * INSTANCE_CUSTOM.z;
	float c = cos(th);
	float s = sin(th);
	v = vec2(v.x * c + v.y * s, -v.x * s + v.y * c);
	VERTEX.xz = v + phase * INSTANCE_CUSTOM.xy;
	v_a = INSTANCE_CUSTOM.w;
}
void fragment() {
	ALBEDO = tint;
	if (use_shape > 0.5) {
		// 구운 실루엣(위에서 본 차 모형: u = 앞, v = 오른쪽) + 외곽선(화면 1.5 px 안쪽 띠)
		vec2 uv = v_p / quad + 0.5;
		vec2 dd = max(fwidth(uv), vec2(1e-5)) * 1.5;
		float a = texture(shape, uv).a;
		float m = min(min(texture(shape, uv + vec2(dd.x, 0.0)).a, texture(shape, uv - vec2(dd.x, 0.0)).a),
			min(texture(shape, uv + vec2(0.0, dd.y)).a, texture(shape, uv - vec2(0.0, dd.y)).a));
		float edge = clamp(a - m, 0.0, 1.0);
		ALPHA = clamp(a + edge * edge_k, 0.0, 1.0 + edge_k) * v_a;
	} else {
		vec2 q = abs(v_p) - (half_car - vec2(radius));
		float d = length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - radius;
		float w = max(fwidth(d), 1e-5);
		ALPHA = clamp(0.5 - d / w, 0.0, 1.0) * v_a;
	}
}
"""

const TRAIL_SHADER := """
shader_type spatial;
render_mode unshaded, blend_mix, depth_draw_never, cull_disabled, shadows_disabled, fog_disabled;
uniform float phase = 1.0;
uniform float step_s = 0.1;
uniform float trail_t = 0.4;
uniform float a0 = 0.035;
uniform vec3 tint = vec3(0.86, 0.87, 0.88);
varying float v_k;
varying float v_on;
void vertex() {
	v_k = INSTANCE_CUSTOM.x;
	v_on = INSTANCE_CUSTOM.y;
}
void fragment() {
	// UV.x: 0 = 오래된 끝, 1 = 새 끝. 토막 k의 그 자리 나이 = step_s * (phase + k - u); 0보다 작으면 차보다 앞(아직 안 감)
	float age = step_s * (phase + v_k - UV.x);
	float fa = (age < 0.0 || v_on < 0.5) ? 0.0 : clamp(1.0 - age / trail_t, 0.0, 1.0);
	float across = abs(UV.y * 2.0 - 1.0);
	ALBEDO = tint;
	ALPHA = a0 * fa * (1.0 - smoothstep(0.35, 1.0, across));
}
"""

var style := "trail"                 # trail = 실루엣 + 꼬리, cars = 실루엣만
var foot := Rect2(-0.29, -0.155, 0.58, 0.31)   # 실루엣 외곽(시뮬 차 틀: x 앞, y 왼쪽, 무게중심 원점) [m]; _ensure가 모형에서 잼
var _mmi: MultiMeshInstance3D
var _trail: MultiMeshInstance3D
var _mat: ShaderMaterial
var _tmat: ShaderMaterial
var _hx := PackedFloat32Array()      # 다음 묶음(이어 그리는 끝)
var _hy := PackedFloat32Array()
var _hyaw := PackedFloat32Array()
var _sx: Array = []                  # 이어 그리는 출발 자리들: [0] = 이번 구간의 출발, [k] = k구간 전의 출발
var _sy: Array = []
var _syaw: Array = []
var _depth := PackedInt32Array()     # 차마다 뛰지 않고 이어진 구간 수(꼬리를 어디까지 그리나)
var _idx := PackedInt32Array()
var _hide := -1
var _t_cur := 0.0
var _dt := 0.2
var _buf := PackedFloat32Array()
var _tbuf := PackedFloat32Array()
var count := 0
var cost_us: Array = []               # 묶음 하나를 버퍼로 채우는 시간 [µs]
var frame_ms: Array = []              # 보는 동안의 화면 한 장 간격 [ms]
var _last_frame_us := 0


func _ready() -> void:
	_ensure()
	_bake_shape()


## 구운 실루엣(한 번 구워 모든 FleetView가 같이 씀)
static var _shape_tex: Texture2D
static var _baking := false


## 차 모형(대표 차와 같은 car_view)을 바로 위에서 정사영으로 한 번 그려(투명 바탕) 알파를 실루엣으로 쓴다. 그림이 나오지 않으면
## (헤드리스 렌더러) 예전 둥근 사각형 그대로
func _bake_shape() -> void:
	if _shape_tex != null:
		_use_shape()
		return
	if _baking or not is_inside_tree() or DisplayServer.get_name() == "headless":
		return
	_baking = true
	var q := Vector2(foot.size.x + 2.0 * PAD, foot.size.y + 2.0 * PAD)
	var vp := SubViewport.new()
	vp.size = Vector2i(SHAPE_PX, int(round(SHAPE_PX * q.y / q.x)))
	vp.transparent_bg = true
	vp.own_world_3d = true
	vp.msaa_3d = Viewport.MSAA_4X
	vp.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	var car: Node3D = (load("res://scripts/race/car_view.gd") as GDScript).new()
	vp.add_child(car)
	var cam := Camera3D.new()
	cam.projection = Camera3D.PROJECTION_ORTHOGONAL
	cam.keep_aspect = Camera3D.KEEP_HEIGHT
	cam.size = q.y
	cam.near = 0.05
	cam.far = 10.0
	# 아래를 봄: 화면 오른쪽 = 차 앞(+x), 화면 아래 = 차 오른쪽(+z)
	cam.transform = Transform3D(Basis(Vector3(1, 0, 0), Vector3(0, 0, -1), Vector3(0, 1, 0)),
		Vector3(foot.get_center().x, 3.0, -foot.get_center().y))
	vp.add_child(cam)
	var env := WorldEnvironment.new()
	var e := Environment.new()
	e.background_mode = Environment.BG_CLEAR_COLOR
	e.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	e.ambient_light_color = Color.WHITE
	e.ambient_light_energy = 1.0
	env.environment = e
	vp.add_child(env)
	add_child(vp)
	for k in 3:
		await RenderingServer.frame_post_draw
	var img := vp.get_texture().get_image()
	vp.queue_free()
	_baking = false
	if img == null or img.is_empty() or img.get_pixel(img.get_width() / 2, img.get_height() / 2).a < 0.5:
		return                                # 그림이 안 나옴: 둥근 사각형 그대로
	img.convert(Image.FORMAT_RGBA8)
	img.generate_mipmaps()
	_shape_tex = ImageTexture.create_from_image(img)
	if is_inside_tree():
		_use_shape()


func _use_shape() -> void:
	_mat.set_shader_parameter("shape", _shape_tex)
	_mat.set_shader_parameter("use_shape", 1.0)
	_mat.set_shader_parameter("edge_k", EDGE_K)


## 부품을 한 번 만든다(트리 밖에서 불러도 되게: 시험)
func _ensure() -> void:
	if _mmi != null:
		return
	foot = (load("res://scripts/race/car_view.gd") as GDScript).call("model_footprint")
	_mat = _material(CAR_SHADER, 1)
	_tmat = _material(TRAIL_SHADER, 0)
	_trail = _make(_tmat)
	_mmi = _make(_mat)
	_apply_style()


func _material(code: String, prio: int) -> ShaderMaterial:
	var sh := Shader.new()
	sh.code = code
	var m := ShaderMaterial.new()
	m.shader = sh
	m.render_priority = prio - 2           # 계획 궤적·LiDAR 점 같은 다른 반투명보다 먼저(밑에) 그림
	m.set_shader_parameter("tint", Vector3(TINT.r, TINT.g, TINT.b))
	return m


func _make(mat: Material) -> MultiMeshInstance3D:
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.use_custom_data = true
	var pm := PlaneMesh.new()
	pm.size = Vector2(1, 1)
	mm.mesh = pm
	var mi := MultiMeshInstance3D.new()
	mi.multimesh = mm
	mi.material_override = mat
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.custom_aabb = AABB(Vector3(-500, -5, -500), Vector3(1000, 10, 1000))   # 셰이더가 옮기는 자리까지 잘리지 않게
	add_child(mi)
	return mi


func set_style(s: String) -> void:
	style = s if s in ["trail", "cars"] else "trail"
	_ensure()
	_apply_style()


func _apply_style() -> void:
	_trail.visible = style == "trail"
	_mat.set_shader_parameter("quad", Vector2(foot.size.x + 2.0 * PAD, foot.size.y + 2.0 * PAD))
	_mat.set_shader_parameter("half_car", foot.size * 0.5)
	_mat.set_shader_parameter("center", Vector2(foot.get_center().x, -foot.get_center().y))
	_mat.set_shader_parameter("radius", foot.size.y * 0.24)
	_tmat.set_shader_parameter("step_s", STEP_S)
	_tmat.set_shader_parameter("trail_t", TRAIL_T)
	_tmat.set_shader_parameter("a0", ALPHA_TRAIL)


func clear() -> void:
	_ensure()
	count = 0
	_mmi.multimesh.instance_count = 0
	_trail.multimesh.instance_count = 0
	_sx.clear()
	_sy.clear()
	_syaw.clear()
	_idx = PackedInt32Array()


## 묶음 하나: x, y, yaw (PackedFloat32Array), idx (차 번호, 같은 차를 이어 그리려고), 다음 묶음까지 걸릴 시간 dt,
## hide = 실루엣을 그리지 않을 차 번호(진짜 모형으로 그리는 대표 차; 꼬리는 남김)
func push(x: PackedFloat32Array, y: PackedFloat32Array, yaw: PackedFloat32Array, idx: PackedInt32Array, dt: float,
		hide: int = -1) -> void:
	_ensure()
	var t0 := Time.get_ticks_usec()
	var n := x.size()
	var same := idx == _idx and n == _hx.size() and not _sx.is_empty()
	if same:
		var a := _phase()
		var s0x: PackedFloat32Array = _sx[0]
		var s0y: PackedFloat32Array = _sy[0]
		var s0yaw: PackedFloat32Array = _syaw[0]
		var nx := PackedFloat32Array()
		var ny := PackedFloat32Array()
		var nyaw := PackedFloat32Array()
		nx.resize(n)
		ny.resize(n)
		nyaw.resize(n)
		for i in n:
			# 지금 그리고 있는 자리가 새 구간의 출발
			var px := s0x[i] + (_hx[i] - s0x[i]) * a
			var py := s0y[i] + (_hy[i] - s0y[i]) * a
			var pyaw := lerp_angle(s0yaw[i], _hyaw[i], a)
			if absf(x[i] - px) + absf(y[i] - py) > SNAP_M:
				px = x[i]
				py = y[i]
				pyaw = yaw[i]
				_depth[i] = -1                    # 이번 구간도 꼬리 없음
			else:
				_depth[i] = mini(_depth[i] + 1, SEGS - 1)
			nx[i] = px
			ny[i] = py
			nyaw[i] = pyaw
		_sx.push_front(nx)
		_sy.push_front(ny)
		_syaw.push_front(nyaw)
		while _sx.size() > SEGS:
			_sx.pop_back()
			_sy.pop_back()
			_syaw.pop_back()
	else:
		_sx = [x.duplicate()]
		_sy = [y.duplicate()]
		_syaw = [yaw.duplicate()]
		_depth = PackedInt32Array()
		_depth.resize(n)
		_depth.fill(-1)
	_hx = x
	_hy = y
	_hyaw = yaw
	_idx = idx
	_hide = hide
	_t_cur = Time.get_ticks_msec() / 1000.0
	_dt = clampf(dt, 0.05, 1.0)
	count = n
	_fill_cars()
	if style == "trail":
		_fill_trail()
	_set_phase(0.0)
	cost_us.append(Time.get_ticks_usec() - t0)
	if cost_us.size() > 2000:
		cost_us.remove_at(0)


## 실루엣을 그리지 않을 차(진짜 모형으로 그리는 따라가는 차)만 바꿈: 지금 묶음 그대로, 이어 그리기 그대로
func set_hide(h: int) -> void:
	_hide = h
	if count > 0 and not _sx.is_empty():
		_fill_cars()


func _phase() -> float:
	return clampf((Time.get_ticks_msec() / 1000.0 - _t_cur) / maxf(_dt, 1e-3), 0.0, 1.0)


func _set_phase(a: float) -> void:
	_mat.set_shader_parameter("phase", a)
	_tmat.set_shader_parameter("phase", a)


## 실루엣: 인스턴스 = 이번 구간 출발 자세(회전만, 크기는 셰이더), 덧붙임 = (출발에서 끝까지의 이동(차 틀 x, z), 방향 변화, 불투명도)
func _fill_cars() -> void:
	var n := count
	var sx: PackedFloat32Array = _sx[0]
	var sy: PackedFloat32Array = _sy[0]
	var syaw: PackedFloat32Array = _syaw[0]
	_buf.resize(n * 16)
	for i in n:
		var c := cos(syaw[i])
		var s := sin(syaw[i])
		var dx := _hx[i] - sx[i]
		var dy := _hy[i] - sy[i]
		var o := 16 * i
		_buf[o] = c; _buf[o + 1] = 0.0; _buf[o + 2] = s; _buf[o + 3] = sx[i]
		_buf[o + 4] = 0.0; _buf[o + 5] = 1.0; _buf[o + 6] = 0.0; _buf[o + 7] = 0.03
		_buf[o + 8] = -s; _buf[o + 9] = 0.0; _buf[o + 10] = c; _buf[o + 11] = -sy[i]
		_buf[o + 12] = dx * c + dy * s                       # 앞쪽(차 틀 x)
		_buf[o + 13] = dx * s - dy * c                       # 오른쪽(차 틀 z)
		_buf[o + 14] = wrapf(_hyaw[i] - syaw[i], -PI, PI)
		_buf[o + 15] = 0.0 if (_hide >= 0 and _idx.size() > i and _idx[i] == _hide) else ALPHA_CAR
	_mmi.multimesh.instance_count = n
	_mmi.multimesh.buffer = _buf


## 꼬리 토막 k (차마다 SEGS개): 0 = 이번 구간(출발 → 다음 묶음, 셰이더가 차 뒤끝 앞은 지움), k = k구간 전 출발 → k−1구간 전 출발.
## 끝점은 차 뒤끝(모형 외곽의 뒤 끝, 무게중심에서 −foot.position.x 뒤). 덧붙임 = (k, 켬)
func _fill_trail() -> void:
	var n := count
	var m := n * SEGS
	_tbuf.resize(m * 16)
	var half := -foot.position.x
	var w := foot.size.y * 0.55
	var hs := _sx.size()
	for i in n:
		for k in SEGS:
			var o := 16 * (i * SEGS + k)
			var on := k <= _depth[i] + 1 and k < hs and (k > 0 or _depth[i] >= 0)
			var ax := 0.0
			var ay := 0.0
			var bx := 0.0
			var by := 0.0
			if on:
				var oyaw: float
				var nyaw: float
				if k == 0:
					ax = (_sx[0] as PackedFloat32Array)[i]
					ay = (_sy[0] as PackedFloat32Array)[i]
					oyaw = (_syaw[0] as PackedFloat32Array)[i]
					bx = _hx[i]
					by = _hy[i]
					nyaw = _hyaw[i]
				else:
					ax = (_sx[k] as PackedFloat32Array)[i]
					ay = (_sy[k] as PackedFloat32Array)[i]
					oyaw = (_syaw[k] as PackedFloat32Array)[i]
					bx = (_sx[k - 1] as PackedFloat32Array)[i]
					by = (_sy[k - 1] as PackedFloat32Array)[i]
					nyaw = (_syaw[k - 1] as PackedFloat32Array)[i]
				ax -= half * cos(oyaw)
				ay -= half * sin(oyaw)
				bx -= half * cos(nyaw)
				by -= half * sin(nyaw)
			var dx := bx - ax
			var dy := by - ay
			var ln := sqrt(dx * dx + dy * dy)
			if ln < 1e-3:
				on = false
				dx = 1.0
				dy = 0.0
				ln = 1.0
			var c := dx / ln
			var s := dy / ln
			var sl := ln + 0.01
			var mx := (ax + bx) * 0.5
			var my := (ay + by) * 0.5
			_tbuf[o] = sl * c; _tbuf[o + 1] = 0.0; _tbuf[o + 2] = w * s; _tbuf[o + 3] = mx
			_tbuf[o + 4] = 0.0; _tbuf[o + 5] = 1.0; _tbuf[o + 6] = 0.0; _tbuf[o + 7] = 0.02
			_tbuf[o + 8] = -sl * s; _tbuf[o + 9] = 0.0; _tbuf[o + 10] = w * c; _tbuf[o + 11] = -my
			_tbuf[o + 12] = float(k); _tbuf[o + 13] = 1.0 if on else 0.0; _tbuf[o + 14] = 0.0; _tbuf[o + 15] = 0.0
	_trail.multimesh.instance_count = m
	_trail.multimesh.buffer = _tbuf


func _process(_dt_frame: float) -> void:
	if count == 0 or not visible:
		return
	var t0 := Time.get_ticks_usec()
	if _last_frame_us > 0:
		frame_ms.append((t0 - _last_frame_us) / 1000.0)
		if frame_ms.size() > 4000:
			frame_ms.remove_at(0)
	_last_frame_us = t0
	_set_phase(_phase())


## {n, prep_ms_p50, prep_ms_p95 (묶음 하나 채우기), frame_ms_p50, frame_ms_p95, fps}: 보는 동안 잰 값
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
