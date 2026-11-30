## 장애물 놓기의 공용 계산·그리기(코스 편집기와 주행 준비의 배치 상태가 함께 쓴다, 12-01).
## 좌표: 시뮬 평면(x 앞, y 왼쪽, m). 화면 <-> 시뮬은 지금 3D 카메라의 광선과 바닥(높이 0)의 만남.
## 문제 표시: 서버 검사(boxes.Checker.check)의 problems[{i, kinds}] -> 붉은 테 + 짧은 낱말(Copy.BOX_WHY).
class_name BoxPlace
extends RefCounted

const STEP_ROT := deg_to_rad(15.0)
const DEFAULT_SIZE := {"w": 0.29, "d": 0.23, "h": 0.30}
const PICK_PAD := 0.06                # 누른 점이 상자 가장자리에서 이만큼 밖이어도 그 상자


## 그 점의 상자(위에 그린 것 = 뒤에 놓은 것 먼저). 없으면 -1
static func box_at(boxes: Array, p: Vector2) -> int:
	for i in range(boxes.size() - 1, -1, -1):
		var b: Dictionary = boxes[i]
		var d := (p - Vector2(float(b.x), float(b.y))).rotated(-float(b.yaw))
		if absf(d.x) <= float(b.w) * 0.5 + PICK_PAD and absf(d.y) <= float(b.d) * 0.5 + PICK_PAD:
			return i
	return -1


## 중심선에서 가장 가까운 점과 그 방향: [점, 방향, 그 점까지 길이, 전체 길이]. 중심선이 없으면 [p, 0, 0]
static func project_cl(cl: Variant, p: Vector2) -> Array:
	if not (cl is PackedFloat32Array) or (cl as PackedFloat32Array).size() < 4:
		return [p, 0.0, 0.0]
	var a: PackedFloat32Array = cl
	var n := a.size() / 2
	var best := INF
	var bp := p
	var by := 0.0
	var s := 0.0
	var bs := 0.0
	for i in n:
		var p0 := Vector2(a[2 * i], a[2 * i + 1])
		var j := (i + 1) % n
		var p1 := Vector2(a[2 * j], a[2 * j + 1])
		var ab := p1 - p0
		var t := clampf((p - p0).dot(ab) / maxf(ab.length_squared(), 1e-9), 0.0, 1.0)
		var q := p0 + ab * t
		var dd := q.distance_squared_to(p)
		if dd < best:
			best = dd
			bp = q
			by = ab.angle()
			bs = s + ab.length() * t
		s += ab.length()
	return [bp, by, bs, s]


## 새 상자: 차로 방향(중심선)으로, 크기는 size({w, d, h})
static func new_box(at: Vector2, cl: Variant, size: Dictionary) -> Dictionary:
	return {"x": at.x, "y": at.y, "yaw": float(project_cl(cl, at)[1]), "w": float(size.get("w", DEFAULT_SIZE.w)),
		"d": float(size.get("d", DEFAULT_SIZE.d)), "h": float(size.get("h", DEFAULT_SIZE.h)), "on": 0.0, "off": "rule"}


## 크기 단계(서버 layouts의 presets): 지금 크기에서 d칸. 바꾼 상자를 돌려준다
static func step_size(b: Dictionary, presets: Array, d: int) -> Dictionary:
	if presets.is_empty():
		return b
	var i := -1
	for k in presets.size():
		var ps: Dictionary = presets[k]
		if absf(float(ps.w) - float(b.w)) < 0.004 and absf(float(ps.d) - float(b.d)) < 0.004 and absf(float(ps.h) - float(b.h)) < 0.004:
			i = k
	i = (i + d + presets.size()) % presets.size() if i >= 0 else (0 if d > 0 else presets.size() - 1)
	b.w = float(presets[i].w)
	b.d = float(presets[i].d)
	b.h = float(presets[i].h)
	return b


## 크기 값 글자(가로 × 세로, 코스 편집기와 같은 꼴)
static func size_text(b: Dictionary) -> String:
	return "%.2f × %.2f m" % [float(b.w), float(b.d)]


## 화면(그 컨트롤 안 좌표) -> 시뮬 바닥 점
static func to_sim(c: Control, local: Vector2) -> Vector2:
	if c == null or c.get_viewport() == null:
		return Vector2.ZERO
	var cam: Camera3D = c.get_viewport().get_camera_3d()
	if cam == null:
		return Vector2.ZERO
	var vp := c.get_global_transform_with_canvas() * local
	var o := cam.project_ray_origin(vp)
	var d := cam.project_ray_normal(vp)
	if absf(d.y) < 1e-6:
		return Vector2.ZERO
	var t := -o.y / d.y
	var g := o + d * t
	return Vector2(g.x, -g.z)


## 시뮬 바닥 점 -> 그 컨트롤 안 좌표
static func to_screen(c: Control, p: Vector2) -> Vector2:
	if c == null or c.get_viewport() == null:
		return Vector2.ZERO
	var cam: Camera3D = c.get_viewport().get_camera_3d()
	if cam == null:
		return Vector2.ZERO
	var vp := cam.unproject_position(Geo.to_godot(p.x, p.y, 0.0))
	return c.get_global_transform_with_canvas().affine_inverse() * vp


## 검사 결과 -> {상자 번호: [문제 종류, ...]}
static func problems(check: Dictionary) -> Dictionary:
	var out := {}
	for p in check.get("problems", []):
		out[int((p as Dictionary).get("i", -1))] = (p as Dictionary).get("kinds", [])
	return out


## 문제 종류 -> 짧은 낱말(여럿이면 · 로)
static func why(kinds: Array) -> String:
	var out: Array = []
	for k in kinds:
		var w := String(Copy.BOX_WHY.get(String(k), ""))
		if w != "" and not out.has(w):
			out.append(w)
	return " · ".join(out)


## 상자 테두리(그 컨트롤 좌표, 닫힌 선)
static func outline(c: Control, b: Dictionary, grow_px: float = 0.0) -> PackedVector2Array:
	var ctr := Vector2(float(b.x), float(b.y))
	var hw := float(b.w) * 0.5
	var hd := float(b.d) * 0.5
	var pts := PackedVector2Array()
	for k in [Vector2(-hw, -hd), Vector2(hw, -hd), Vector2(hw, hd), Vector2(-hw, hd), Vector2(-hw, -hd)]:
		pts.append(to_screen(c, ctr + (k as Vector2).rotated(float(b.yaw))))
	if grow_px > 0.0:
		var sc := to_screen(c, ctr)
		for q in pts.size():
			pts[q] = pts[q] + (pts[q] - sc).normalized() * grow_px
	return pts


## 고른 상자(흰 테)와 문제 있는 상자(붉은 테 + 낱말)를 그린다. words = 낱말도 쓸지
static func draw(c: Control, boxes: Array, sel: int, bad: Dictionary, words: bool = true) -> void:
	var font := Look.font(600)
	var taken: Array = []                    # 이미 그린 낱말 자리: 몰린 상자들의 낱말은 겹치지 않게 하나만
	for i in boxes.size():
		var b: Dictionary = boxes[i]
		if bad.has(i):
			c.draw_polyline(outline(c, b, 6.0), Tokens.C_DANGER, 3.0, true)
			if words:
				var txt := why(bad[i])
				if txt != "":
					var sc := to_screen(c, Vector2(float(b.x), float(b.y)))
					var tw := font.get_string_size(txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 22).x
					var at := sc + Vector2(-tw * 0.5, -30.0)
					var r := Rect2(at + Vector2(-8, -24), Vector2(tw + 16, 32))
					if not taken.any(func(q): return (q as Rect2).intersects(r)):
						taken.append(r)
						c.draw_rect(r, Color(0.035, 0.039, 0.047, 0.82))
						c.draw_string(font, at, txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 22, Tokens.C_DANGER)
		if i == sel:
			c.draw_polyline(outline(c, b, 10.0 if bad.has(i) else 8.0), Look.WHITE, 3.0, true)
