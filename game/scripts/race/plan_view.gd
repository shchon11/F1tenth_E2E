## 드라이버가 낸 궤적: 바닥에 붙은 띠. 굵기 = 계획 속도(4~16 cm), 멀어질수록 조금 흐려진다. 상태 프레임의 plan (k×3: x, y, 속도).
## (12-01) 차와 같은 시각에 그린다: 상태 프레임의 궤적을 시각과 함께 쌓고(queue), 화면 주기마다 차 그림의 재생 시계
## (clock_from.clock_t()) 시각의 궤적을 그린다 -- 양옆 궤적의 점 수가 같으면 점마다 직선 보간, 다르면 지난 것. 전에는 받을
## 때마다 가장 최근 궤적을 바로 그려서(40 Hz 계단) 보간된 차(재생 시계가 60 ms 뒤)보다 앞에서 시작하고 프레임마다 튀었다.
## 시계가 없으면(clock_from 없음) 받은 것을 바로 그린다. set_plan = 쌓인 것을 버리고 바로 그림(미리 보기·끄기).
extends MeshInstance3D

const WIDTH := 0.10
const KEEP := 40
var _im := ImmediateMesh.new()
var points := 0
var clock_from: Node3D               # 재생 시계를 읽는 차 그림(car_view)
var _q: Array = []                   # [[시뮬 t, PackedFloat32Array | null]] 시각 순


func _ready() -> void:
	mesh = _im
	process_priority = 1             # 차 그림(0)이 이번 주기의 재생 시계를 정한 뒤에
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.vertex_color_use_as_albedo = true
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	material_override = m
	cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF


## 바로 그림(쌓인 궤적을 버림). null = 지움
func set_plan(plan: Variant) -> void:
	_q.clear()
	_draw(plan)


## 시뮬 시각 t의 궤적을 쌓는다(차 그림의 재생 시계가 그 시각에 닿으면 그려짐). 시각이 뒤로 가면(처음부터·다시 보기) 새로
func queue(t: float, plan: Variant) -> void:
	var p: Variant = plan if plan is PackedFloat32Array else null
	if not _q.is_empty() and (t < float(_q[-1][0]) - 1e-6 or t > float(_q[-1][0]) + 1.0):
		_q.clear()
	if not _q.is_empty() and absf(t - float(_q[-1][0])) < 1e-6:
		_q[-1] = [t, p]
	else:
		_q.append([t, p])
	while _q.size() > KEEP:
		_q.pop_front()
	if clock_from == null or not clock_from.has_method("clock_t"):
		_draw(p)


func _process(_dt: float) -> void:
	if _q.is_empty() or not visible or clock_from == null or not clock_from.has_method("clock_t"):
		return
	var c := float(clock_from.call("clock_t"))
	if c >= 0.0:
		sample(c)


## 시각 c의 궤적을 그린다(양옆 궤적 보간)
func sample(c: float) -> void:
	var a := 0
	for i in range(_q.size() - 1, -1, -1):
		if float(_q[i][0]) <= c + 1e-9:
			a = i
			break
	var b := a + 1
	var f := 0.0
	var pa: Variant = _q[a][1]
	var out: Variant = pa
	if b < _q.size() and float(_q[a][0]) <= c:
		var pb: Variant = _q[b][1]
		var ta := float(_q[a][0])
		f = clampf((c - ta) / maxf(float(_q[b][0]) - ta, 1e-6), 0.0, 1.0)
		if pa is PackedFloat32Array and pb is PackedFloat32Array and (pa as PackedFloat32Array).size() == (pb as PackedFloat32Array).size():
			var A: PackedFloat32Array = pa
			var B: PackedFloat32Array = pb
			var mix := PackedFloat32Array()
			mix.resize(A.size())
			for k in A.size():
				mix[k] = A[k] + (B[k] - A[k]) * f
			out = mix
	if a > 0:
		_q = _q.slice(a)              # 지난 것은 버림(이 시각 바로 앞 궤적은 남김)
	_draw(out, _car_xy())


## 차 그림의 지금 자리(시뮬 x, y). 드라이버는 0.1 s마다 궤적을 내고 그동안 궤적은 바닥에 그대로라 차가 그 위를 지나간다:
## 이미 지나간 앞부분(차 뒤로 최대 0.9 m)은 그리지 않고 차 자리부터 그린다
func _car_xy() -> Variant:
	if clock_from == null:
		return null
	var o := clock_from.global_transform.origin if clock_from.is_inside_tree() else clock_from.transform.origin
	return Vector2(o.x, -o.z)


## 궤적 앞부분 중 차가 지나간 곳을 잘라 차 자리(궤적 위로 내린 점)부터: 첫 몇 토막에서 차에 가장 가까운 점(0.6 m 안)
static func trim_passed(p: PackedFloat32Array, car: Vector2) -> PackedFloat32Array:
	var n := p.size() / 3
	var best := INF
	var cut := -1
	var at := Vector2.ZERO
	var v_at := 0.0
	for i in mini(n - 1, 4):
		var a := Vector2(p[3 * i], p[3 * i + 1])
		var b := Vector2(p[3 * i + 3], p[3 * i + 4])
		var ab := b - a
		var s := clampf((car - a).dot(ab) / maxf(ab.length_squared(), 1e-9), 0.0, 1.0)
		var q := a + ab * s
		var d := q.distance_to(car)
		if d < best:
			best = d
			cut = i
			at = q
			v_at = lerpf(p[3 * i + 2], p[3 * i + 5], s)
	if cut < 0 or best > 0.6 or (cut == 0 and at.is_equal_approx(Vector2(p[0], p[1]))):
		return p
	var out := PackedFloat32Array([at.x, at.y, v_at])
	out.append_array(p.slice(3 * (cut + 1)))
	return out


func _draw(plan: Variant, car: Variant = null) -> void:
	_im.clear_surfaces()
	points = 0
	if not (plan is PackedFloat32Array):
		return
	var p: PackedFloat32Array = plan
	var n0 := p.size() / 3
	if car is Vector2 and n0 >= 2:
		p = trim_passed(p, car)
	var n := p.size() / 3
	if n < 2:
		return
	points = n0
	_im.surface_begin(Mesh.PRIMITIVE_TRIANGLE_STRIP)
	for i in n:
		var a := Vector2(p[3 * i], p[3 * i + 1])
		var j := mini(i + 1, n - 1)
		var k := maxi(i - 1, 0)
		var t := (Vector2(p[3 * j], p[3 * j + 1]) - Vector2(p[3 * k], p[3 * k + 1])).normalized()
		# 굵기 = 계획 속도(색은 쓰지 않음, A안): 0 m/s 4 cm ~ 8 m/s 16 cm. 밝기는 먼 끝으로 갈수록 조금 흐리게(1초 끝까지 보이게)
		var w := clampf(0.04 + 0.015 * absf(p[3 * i + 2]), 0.04, 0.16)
		var nrm := Vector2(-t.y, t.x) * w * 0.5
		var alpha := lerpf(0.95, 0.40, float(i + n0 - n) / float(n0 - 1))     # 자른 뒤에도 먼 끝의 밝기 그대로
		var c := Color(Look.ENT_PLAN, alpha)
		_im.surface_set_color(c)
		_im.surface_add_vertex(Geo.to_godot(a.x + nrm.x, a.y + nrm.y, 0.012))
		_im.surface_set_color(c)
		_im.surface_add_vertex(Geo.to_godot(a.x - nrm.x, a.y - nrm.y, 0.012))
	_im.surface_end()
