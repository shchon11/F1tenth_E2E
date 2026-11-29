## 학습 중인 차 전부(M5-D): 실루엣(또는 점)을 반투명 가산 혼합으로 겹쳐 그린다 -- 차가 몰린 곳이 밝아진다.
## 무채색, 글자 없음. MultiMesh 한 번(버퍼 한 번 올림)으로 1536대. 묶음 사이는 자리·방향을 이어 그리고(보간),
## 판이 새로 시작해 1.5 m 넘게 뛴 차는 바로 옮긴다. 시안(style): dots = 부드러운 점, cars = 차 크기 사각 실루엣,
## trail = 실루엣 + 지난 6묶음의 흐린 잔상.
class_name FleetView
extends Node3D

const TRAIL_K := 6
const SNAP_M := 1.5
const SHADER := """
shader_type spatial;
render_mode unshaded, blend_add, depth_draw_never, cull_disabled, shadows_disabled;
uniform float shape = 1.0;
varying float inst_a;
void vertex() {
	inst_a = INSTANCE_CUSTOM.a;
}
void fragment() {
	vec2 q = UV * 2.0 - 1.0;
	float a;
	if (shape < 0.5) {
		a = 1.0 - smoothstep(0.15, 1.0, length(q));
	} else {
		vec2 d = abs(q);
		a = (1.0 - smoothstep(0.78, 1.0, d.x)) * (1.0 - smoothstep(0.66, 1.0, d.y));
	}
	ALBEDO = vec3(0.957, 0.957, 0.945);
	ALPHA = a * inst_a;
}
"""

var style := "cars"
var car_len := 0.58
var car_wid := 0.31
var _mmi: MultiMeshInstance3D
var _trail: MultiMeshInstance3D
var _mat: ShaderMaterial
var _tmat: ShaderMaterial
var _px := PackedFloat32Array()
var _py := PackedFloat32Array()
var _pyaw := PackedFloat32Array()
var _cx := PackedFloat32Array()
var _cy := PackedFloat32Array()
var _cyaw := PackedFloat32Array()
var _idx := PackedInt32Array()
var _t_cur := 0.0
var _dt := 0.2
var _hist: Array = []
var _buf := PackedFloat32Array()
var count := 0
var cost_us: Array = []               # 그리기 준비(이 노드의 _process) 시간 [µs], 화면 빠르기 재기용
var frame_ms: Array = []              # 보는 동안의 화면 한 장 간격 [ms]
var _last_frame_us := 0


func _ready() -> void:
	_ensure()


## 부품을 한 번 만든다(트리 밖에서 불러도 되게: 시험)
func _ensure() -> void:
	if _mmi != null:
		return
	var sh := Shader.new()
	sh.code = SHADER
	_mat = ShaderMaterial.new()
	_mat.shader = sh
	_tmat = ShaderMaterial.new()
	_tmat.shader = sh
	_mmi = _make(_mat)
	_trail = _make(_tmat)
	_trail.visible = false
	_apply_style()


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
	add_child(mi)
	return mi


func set_style(s: String) -> void:
	style = s
	_ensure()
	_apply_style()


func _apply_style() -> void:
	var s := style
	_mat.set_shader_parameter("shape", 0.0 if s == "dots" else 1.0)
	_tmat.set_shader_parameter("shape", 0.0 if s == "dots" else 1.0)
	_trail.visible = s == "trail"
	_hist.clear()


func clear() -> void:
	_ensure()
	count = 0
	_mmi.multimesh.instance_count = 0
	_trail.multimesh.instance_count = 0
	_hist.clear()
	_idx = PackedInt32Array()


## 묶음 하나: x, y, yaw (PackedFloat32Array), idx (차 번호, 같은 차를 이어 그리려고), 다음 묶음까지 걸릴 시간 dt
func push(x: PackedFloat32Array, y: PackedFloat32Array, yaw: PackedFloat32Array, idx: PackedInt32Array, dt: float) -> void:
	_ensure()
	var n := x.size()
	var same := idx.size() == _idx.size() and n == _cx.size()
	if same:
		for i in mini(idx.size(), 8):
			if idx[i] != _idx[i]:
				same = false
				break
	if same:
		# 지금 그리고 있는 자리에서 새 자리로
		var a := _alpha()
		_px = _lerp_arr(_px, _cx, a)
		_py = _lerp_arr(_py, _cy, a)
		_pyaw = _lerp_ang(_pyaw, _cyaw, a)
		for i in n:
			if absf(x[i] - _px[i]) + absf(y[i] - _py[i]) > SNAP_M:
				_px[i] = x[i]
				_py[i] = y[i]
				_pyaw[i] = yaw[i]
	else:
		_px = x.duplicate()
		_py = y.duplicate()
		_pyaw = yaw.duplicate()
		_hist.clear()
	_cx = x
	_cy = y
	_cyaw = yaw
	_idx = idx
	_t_cur = Time.get_ticks_msec() / 1000.0
	_dt = clampf(dt, 0.05, 1.0)
	count = n
	_mmi.multimesh.instance_count = n
	_buf.resize(n * 16)
	if style == "trail":
		_hist.push_front([x, y, yaw])
		while _hist.size() > TRAIL_K:
			_hist.pop_back()
		_fill_trail()


func _alpha() -> float:
	return clampf((Time.get_ticks_msec() / 1000.0 - _t_cur) / maxf(_dt, 1e-3), 0.0, 1.0)


static func _lerp_arr(a: PackedFloat32Array, b: PackedFloat32Array, t: float) -> PackedFloat32Array:
	var o := a.duplicate()
	for i in o.size():
		o[i] = a[i] + (b[i] - a[i]) * t
	return o


static func _lerp_ang(a: PackedFloat32Array, b: PackedFloat32Array, t: float) -> PackedFloat32Array:
	var o := a.duplicate()
	for i in o.size():
		o[i] = lerp_angle(a[i], b[i], t)
	return o


func _write(buf: PackedFloat32Array, k: int, x: float, y: float, yaw: float, sl: float, sw: float, alpha: float) -> void:
	var c := cos(yaw)
	var s := sin(yaw)
	var o := 16 * k
	buf[o] = sl * c; buf[o + 1] = 0.0; buf[o + 2] = sw * s; buf[o + 3] = x
	buf[o + 4] = 0.0; buf[o + 5] = 1.0; buf[o + 6] = 0.0; buf[o + 7] = 0.025
	buf[o + 8] = -sl * s; buf[o + 9] = 0.0; buf[o + 10] = sw * c; buf[o + 11] = -y
	buf[o + 12] = 1.0; buf[o + 13] = 1.0; buf[o + 14] = 1.0; buf[o + 15] = alpha


func _size() -> Vector2:
	return Vector2(0.42, 0.42) if style == "dots" else Vector2(car_len, car_wid)


func _process(_dt_frame: float) -> void:
	if count == 0 or not visible or _buf.size() < count * 16:
		return
	var t0 := Time.get_ticks_usec()
	if _last_frame_us > 0:
		frame_ms.append((t0 - _last_frame_us) / 1000.0)
	_last_frame_us = t0
	var a := _alpha()
	var sz := _size()
	var al := 0.34 if style == "dots" else 0.30
	for i in count:
		var x := _px[i] + (_cx[i] - _px[i]) * a
		var y := _py[i] + (_cy[i] - _py[i]) * a
		_write(_buf, i, x, y, lerp_angle(_pyaw[i], _cyaw[i], a), sz.x, sz.y, al)
	_mmi.multimesh.buffer = _buf
	cost_us.append(Time.get_ticks_usec() - t0)
	if cost_us.size() > 4000:
		cost_us.remove_at(0)
		frame_ms.remove_at(0)


## {n, prep_ms_p50, prep_ms_p95, frame_ms_p50, frame_ms_p95, fps}: 보는 동안 잰 값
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


func _fill_trail() -> void:
	var tot := 0
	for k in range(1, _hist.size()):
		tot += (_hist[k][0] as PackedFloat32Array).size()
	var mm := _trail.multimesh
	mm.instance_count = tot
	if tot == 0:
		return
	var buf := PackedFloat32Array()
	buf.resize(tot * 16)
	var j := 0
	var sz := _size()
	for k in range(1, _hist.size()):
		var hx: PackedFloat32Array = _hist[k][0]
		var hy: PackedFloat32Array = _hist[k][1]
		var hyaw: PackedFloat32Array = _hist[k][2]
		var al := 0.16 * (1.0 - float(k) / float(TRAIL_K))
		for i in hx.size():
			_write(buf, j, hx[i], hy[i], hyaw[i], sz.x * 0.9, sz.y * 0.9, al)
			j += 1
	mm.buffer = buf
