## 호스 선 문서(M4, 코스 편집의 "호스" 도구). 서버 `f1sim/server/hoses.py`와 같은 식:
## 호스 하나 = 누른 점(조절점)을 지나는 구심 Catmull-Rom 곡선, 굽힘 반지름 0.3 m 아래인 곳만 이웃 평균으로 편다.
## 조작(고르기·점 옮기기·넣기·지우기·호스 옮기기·돌리기·끊기·잇기·새 호스·지우기)과 되돌리기·다시 하기.
class_name HoseDoc
extends RefCounted

const STEP := 0.05
const MIN_BEND := 0.30
const D_DEFAULT := 0.10
const UNDO_MAX := 200

var hoses: Array = []          # [{pts: PackedVector2Array, closed: bool, d: float}]
var floor_rect := Rect2(0, 0, 12, 10)
var direction := "ccw"
var start = null               # Vector2 또는 null
var _curves: Array = []        # 곡선 캐시(호스마다), null = 다시 계산
var _undo: Array = []
var _redo: Array = []


# ------------------------------------------------------------------ 주고받기(서버 모양)
static func from_dict(d: Dictionary) -> HoseDoc:
	var h := HoseDoc.new()
	h.load_dict(d)
	return h


func load_dict(d: Dictionary) -> void:
	hoses.clear()
	for it in d.get("hoses", []):
		var pts := PackedVector2Array()
		for p in it.get("pts", []):
			pts.append(Vector2(float(p[0]), float(p[1])))
		hoses.append({"pts": pts, "closed": bool(it.get("closed", false)), "d": float(it.get("d", D_DEFAULT))})
	var f: Array = d.get("floor", [0, 0, 12, 10])
	floor_rect = Rect2(float(f[0]), float(f[1]), float(f[2]) - float(f[0]), float(f[3]) - float(f[1]))
	direction = String(d.get("direction", "ccw"))
	var st = d.get("start")
	start = Vector2(float(st.x), float(st.y)) if st is Dictionary and st.has("x") else null
	_curves.clear()
	_curves.resize(hoses.size())


func to_dict() -> Dictionary:
	var hs := []
	for h in hoses:
		var pts := []
		for p in h.pts:
			pts.append([snappedf(p.x, 0.001), snappedf(p.y, 0.001)])
		hs.append({"pts": pts, "closed": bool(h.closed), "d": float(h.d)})
	var out := {"hoses": hs, "direction": direction,
		"floor": [floor_rect.position.x, floor_rect.position.y, floor_rect.end.x, floor_rect.end.y]}
	if start != null:
		out["start"] = {"x": (start as Vector2).x, "y": (start as Vector2).y}
	return out


# ------------------------------------------------------------------ 곡선
static func catmull_rom(src: PackedVector2Array, closed: bool, step: float = STEP) -> PackedVector2Array:
	var P := PackedVector2Array()
	for p in src:
		if P.is_empty() or p.distance_to(P[P.size() - 1]) > 0.005:
			P.append(p)
	if closed and P.size() > 2 and P[0].distance_to(P[P.size() - 1]) < 0.005:
		P.remove_at(P.size() - 1)
	var n := P.size()
	if n < 2:
		return P
	if n == 2:
		return resample(P, false, step)
	var ext := PackedVector2Array()
	if closed:
		ext.append(P[n - 1])
		ext.append_array(P)
		ext.append(P[0])
		ext.append(P[1])
	else:
		ext.append(P[0] * 2.0 - P[1])
		ext.append_array(P)
		ext.append(P[n - 1] * 2.0 - P[n - 2])
	var segs := n if closed else n - 1
	var out := PackedVector2Array()
	for i in segs:
		var p0 := ext[i]
		var p1 := ext[i + 1]
		var p2 := ext[i + 2]
		var p3 := ext[i + 3]
		var k := maxi(2, int(ceil(p1.distance_to(p2) / step * 1.5)))
		var t0 := 0.0
		var t1 := t0 + maxf(sqrt(p0.distance_to(p1)), 1e-3)
		var t2 := t1 + maxf(sqrt(p1.distance_to(p2)), 1e-3)
		var t3 := t2 + maxf(sqrt(p2.distance_to(p3)), 1e-3)
		for j in k:
			var t := t1 + (t2 - t1) * float(j) / float(k)
			var a1 := p0 * ((t1 - t) / (t1 - t0)) + p1 * ((t - t0) / (t1 - t0))
			var a2 := p1 * ((t2 - t) / (t2 - t1)) + p2 * ((t - t1) / (t2 - t1))
			var a3 := p2 * ((t3 - t) / (t3 - t2)) + p3 * ((t - t2) / (t3 - t2))
			var b1 := a1 * ((t2 - t) / (t2 - t0)) + a2 * ((t - t0) / (t2 - t0))
			var b2 := a2 * ((t3 - t) / (t3 - t1)) + a3 * ((t - t1) / (t3 - t1))
			out.append(b1 * ((t2 - t) / (t2 - t1)) + b2 * ((t - t1) / (t2 - t1)))
	if not closed:
		out.append(P[n - 1])
	return resample(out, closed, step)


static func resample(xy: PackedVector2Array, closed: bool, step: float) -> PackedVector2Array:
	var pts := xy.duplicate()
	if closed and pts.size() > 0:
		pts.append(pts[0])
	var s := PackedFloat32Array([0.0])
	for i in range(1, pts.size()):
		s.append(s[i - 1] + pts[i].distance_to(pts[i - 1]))
	var L := s[s.size() - 1] if s.size() > 0 else 0.0
	if L < 1e-6:
		return xy.duplicate()
	var n := maxi(2, int(round(L / step)) + (0 if closed else 1))
	var out := PackedVector2Array()
	var j := 0
	for k in n:
		var q := L * float(k) / float(n if closed else n - 1)
		while j < s.size() - 2 and s[j + 1] < q:
			j += 1
		var f := (q - s[j]) / maxf(s[j + 1] - s[j], 1e-9)
		out.append(pts[j].lerp(pts[j + 1], clampf(f, 0.0, 1.0)))
	return out


static func curvature_at(a: Vector2, b: Vector2, c: Vector2) -> float:
	var cross := absf((b - a).cross(c - a))
	return 2.0 * cross / maxf(a.distance_to(b) * b.distance_to(c) * c.distance_to(a), 1e-12)


## 굽힘 반지름이 MIN_BEND 아래인 곳(둘레 5점까지)만 이웃 평균으로 편다. 열린 호스의 두 끝은 그대로.
static func bend_limit(src: PackedVector2Array, closed: bool) -> PackedVector2Array:
	var xy := src.duplicate()
	var n := xy.size()
	if n < 5:
		return xy
	var kmax := 1.0 / MIN_BEND * 1.02
	for _it in 400:
		var bad := PackedByteArray()
		bad.resize(n)
		var any := false
		for i in n:
			if not closed and (i == 0 or i == n - 1):
				continue
			var a := xy[(i - 1 + n) % n]
			var c := xy[(i + 1) % n]
			if curvature_at(a, xy[i], c) > kmax:
				any = true
				for k in range(-5, 6):
					var q := i + k
					if closed:
						bad[(q + n) % n] = 1
					elif q > 0 and q < n - 1:
						bad[q] = 1
		if not any:
			break
		var nx := xy.duplicate()
		for i in n:
			if bad[i] == 1:
				var a := xy[(i - 1 + n) % n]
				var c := xy[(i + 1) % n]
				nx[i] = xy[i] + ((a + c) * 0.5 - xy[i]) * 0.5
		xy = nx
	return xy


func curve(i: int) -> PackedVector2Array:
	if _curves.size() != hoses.size():
		_curves.resize(hoses.size())
	if _curves[i] == null:
		var h: Dictionary = hoses[i]
		_curves[i] = bend_limit(catmull_rom(h.pts, bool(h.closed)), bool(h.closed))
	return _curves[i]


func touched(i: int) -> void:
	if _curves.size() != hoses.size():
		_curves.resize(hoses.size())
	if i >= 0 and i < _curves.size():
		_curves[i] = null


func touched_all() -> void:
	_curves.clear()
	_curves.resize(hoses.size())


func curve_length(i: int) -> float:
	var c := curve(i)
	var L := 0.0
	for k in range(1, c.size()):
		L += c[k].distance_to(c[k - 1])
	if bool(hoses[i].closed) and c.size() > 1:
		L += c[0].distance_to(c[c.size() - 1])
	return L


# ------------------------------------------------------------------ 찾기
## 조절점: [호스, 점] 또는 [-1, -1]. 고른 호스의 점을 먼저 찾는다.
func point_at(p: Vector2, r: float, prefer: int = -1) -> Array:
	var best := [-1, -1]
	var bd := r
	var order: Array = range(hoses.size())
	if prefer >= 0 and prefer < hoses.size():
		order.erase(prefer)
		order.push_front(prefer)
	for hi in order:
		var pts: PackedVector2Array = hoses[hi].pts
		for k in pts.size():
			var d := pts[k].distance_to(p)
			if d < bd - (0.0 if hi == prefer else 1e-6):
				bd = d
				best = [hi, k]
		if hi == prefer and best[0] == prefer:
			return best
	return best


## 곡선 위: [호스, 거리, 가장 가까운 곡선 점] (없으면 [-1, INF, p])
func hose_at(p: Vector2, r: float) -> Array:
	var best := [-1, INF, p]
	for hi in hoses.size():
		var c := curve(hi)
		var lim := r + float(hoses[hi].d) * 0.5
		var segs := c.size() if bool(hoses[hi].closed) else c.size() - 1
		for k in segs:
			var a := c[k]
			var b := c[(k + 1) % c.size()]
			var q := Geometry2D.get_closest_point_to_segment(p, a, b)
			var d := q.distance_to(p)
			if d < lim and d < float(best[1]):
				best = [hi, d, q]
	return best


## 곡선 위의 점 q를 조절점 사이에 넣을 자리(넣은 뒤의 점 번호)
func insert_index(hi: int, q: Vector2) -> int:
	var pts: PackedVector2Array = hoses[hi].pts
	var closed := bool(hoses[hi].closed)
	var n := pts.size()
	var best := 1
	var bd := INF
	var segs := n if closed else n - 1
	for k in segs:
		var a := pts[k]
		var b := pts[(k + 1) % n]
		var d := Geometry2D.get_closest_point_to_segment(q, a, b).distance_to(q)
		if d < bd:
			bd = d
			best = k + 1
	return best


func is_end(hi: int, k: int) -> bool:
	if hi < 0 or hi >= hoses.size() or bool(hoses[hi].closed):
		return false
	return k == 0 or k == (hoses[hi].pts as PackedVector2Array).size() - 1


func centroid(hi: int) -> Vector2:
	var c := Vector2.ZERO
	var pts: PackedVector2Array = hoses[hi].pts
	for p in pts:
		c += p
	return c / maxf(float(pts.size()), 1.0)


# ------------------------------------------------------------------ 되돌리기
func snapshot() -> void:
	_undo.append(to_dict())
	if _undo.size() > UNDO_MAX:
		_undo.remove_at(0)
	_redo.clear()


func can_undo() -> bool:
	return not _undo.is_empty()


func can_redo() -> bool:
	return not _redo.is_empty()


func undo() -> bool:
	if _undo.is_empty():
		return false
	_redo.append(to_dict())
	load_dict(_undo.pop_back())
	return true


func redo() -> bool:
	if _redo.is_empty():
		return false
	_undo.append(to_dict())
	load_dict(_redo.pop_back())
	return true


# ------------------------------------------------------------------ 조작(부르는 쪽이 먼저 snapshot)
func move_point(hi: int, k: int, to: Vector2) -> void:
	var pts: PackedVector2Array = hoses[hi].pts
	pts[k] = to
	hoses[hi].pts = pts
	touched(hi)


func insert_point(hi: int, at: int, p: Vector2) -> int:
	var pts: PackedVector2Array = hoses[hi].pts
	pts.insert(at, p)
	hoses[hi].pts = pts
	touched(hi)
	return at


## 열린 호스의 끝(k = 0 또는 마지막)에 점을 하나 더 잇는다. 돌려주는 것: 새 끝점 번호.
func extend(hi: int, k: int, p: Vector2) -> int:
	var pts: PackedVector2Array = hoses[hi].pts
	if k == 0 and pts.size() > 1:
		pts.insert(0, p)
		hoses[hi].pts = pts
		touched(hi)
		return 0
	pts.append(p)
	hoses[hi].pts = pts
	touched(hi)
	return pts.size() - 1


## 점 지우기. 남은 점이 둘보다 적으면 호스를 지우고 true.
func delete_point(hi: int, k: int) -> bool:
	var pts: PackedVector2Array = hoses[hi].pts
	pts.remove_at(k)
	hoses[hi].pts = pts
	if bool(hoses[hi].closed) and pts.size() < 3:
		hoses[hi].closed = false
	if pts.size() < 2:
		delete_hose(hi)
		return true
	touched(hi)
	return false


func delete_hose(hi: int) -> void:
	hoses.remove_at(hi)
	if hi < _curves.size():
		_curves.remove_at(hi)


func new_hose(p: Vector2, d: float = D_DEFAULT) -> int:
	hoses.append({"pts": PackedVector2Array([p]), "closed": false, "d": d})
	_curves.append(null)
	return hoses.size() - 1


func move_hose(hi: int, dv: Vector2) -> void:
	var pts: PackedVector2Array = hoses[hi].pts
	for k in pts.size():
		pts[k] += dv
	hoses[hi].pts = pts
	touched(hi)


func rotate_hose(hi: int, ang: float, about = null) -> void:
	var c: Vector2 = about if about != null else centroid(hi)
	var pts: PackedVector2Array = hoses[hi].pts
	for k in pts.size():
		pts[k] = c + (pts[k] - c).rotated(ang)
	hoses[hi].pts = pts
	touched(hi)


## 끊기: 닫힌 호스는 그 점에서 열린 호스가 되고(두 끝이 그 점), 열린 호스는 그 점에서 둘로. 돌려주는 것: [호스, 점]
func split(hi: int, k: int) -> Array:
	var pts: PackedVector2Array = hoses[hi].pts
	var n := pts.size()
	if bool(hoses[hi].closed):
		var out := PackedVector2Array()
		for j in n + 1:
			out.append(pts[(k + j) % n])
		hoses[hi].pts = out
		hoses[hi].closed = false
		touched(hi)
		return [hi, 0]
	if k <= 0 or k >= n - 1:
		return [hi, k]
	var a := pts.slice(0, k + 1)
	var b := pts.slice(k, n)
	hoses[hi].pts = a
	touched(hi)
	hoses.append({"pts": b, "closed": false, "d": float(hoses[hi].d)})
	_curves.append(null)
	return [hoses.size() - 1, 0]


## 잇기: 열린 호스의 끝 (hi, k)를 가장 가까운 다른 끝(같은 호스의 다른 끝이면 고리로 닫음)에 잇는다. reach 안에 없으면 false.
func join(hi: int, k: int, reach: float = 1.5) -> bool:
	if not is_end(hi, k):
		return false
	var me: Vector2 = (hoses[hi].pts as PackedVector2Array)[k]
	var best := [-1, -1]
	var bd := reach
	for oj in hoses.size():
		if bool(hoses[oj].closed):
			continue
		var pts: PackedVector2Array = hoses[oj].pts
		for e in [0, pts.size() - 1]:
			if oj == hi and e == k:
				continue
			var d := pts[e].distance_to(me)
			if d < bd:
				bd = d
				best = [oj, e]
	if best[0] < 0:
		return false
	var oj: int = best[0]
	var oe: int = best[1]
	if oj == hi:
		var pts: PackedVector2Array = hoses[hi].pts
		if pts[0].distance_to(pts[pts.size() - 1]) < 0.05 and pts.size() > 3:
			pts.remove_at(pts.size() - 1)
		hoses[hi].pts = pts
		hoses[hi].closed = pts.size() >= 3
		touched(hi)
		return true
	var a: PackedVector2Array = hoses[hi].pts
	var b: PackedVector2Array = hoses[oj].pts
	if k == 0:
		a.reverse()                         # a는 이을 끝에서 끝나게
	if oe != 0:
		b.reverse()                         # b는 이을 끝에서 시작하게
	if a[a.size() - 1].distance_to(b[0]) < 0.05:
		b.remove_at(0)
	a.append_array(b)
	hoses[hi].pts = a
	touched(hi)
	delete_hose(oj)
	return true
