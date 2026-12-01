extends TestCase
## 여러 지도에서 학습하는 실행의 관전(12-01, p2m2 10개 지도): 오른쪽 위 '코스' = 지금 지도 이름(+ 몇 번째 / 모두),
## ↑↓ = 지도 바꾸기(한 지도 실행은 시점), 바꾼 지도를 서버에 물음(그 지도의 차만 옴).

const T := preload("res://scripts/screens/train.gd")


func _msg(cur: String) -> Dictionary:
	return {"course": cur, "courses": [{"id": "icra2022", "name": "ICRA 2022", "n": 165},
		{"id": "iv2026", "name": "IV 2026", "n": 152}, {"id": "icra2026-classic", "name": "ICRA 2026 Classic", "n": 164}]}


func test_course_text() -> void:
	eq(T.watch_course_text(_msg("icra2026-classic")), "ICRA 2026 Classic  3 / 3", "여러 지도: 이름 + 몇 번째 / 모두")
	eq(T.watch_course_text({"course": "kr26-hall", "courses": [{"id": "kr26-hall", "name": "IFAC 2026", "n": 1536}]}), "IFAC 2026",
		"한 지도: 이름만")
	eq(T.watch_course_text({}), "—", "아직 묶음 없음")


func test_up_down_changes_map() -> void:
	var sent: Array = []
	var on_req := func(op: String, f: Dictionary): sent.append([op, f.duplicate(true)])
	SimLink.requested.connect(on_req)
	var t := Control.new()
	t.set_script(load("res://scripts/screens/train.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(t)
	t._build()
	t.visible = true
	t.page = "watch"
	t.watch = {"source": "NEO", "name": "p2m2", "rep": 5, "course": "icra2022"}
	t.fleet_last = _msg("icra2022")
	var ev := InputEventAction.new()
	ev.action = "ui_down"
	ev.pressed = true
	t._unhandled_input(ev)
	eq(String(t.watch.course), "iv2026", "↓ = 다음 지도")
	eq(int(t.watch.rep), -1, "지도를 바꾸면 그 지도의 차를 새로 고름")
	var w: Array = sent.filter(func(s): return s[0] == "train_watch")
	check(not w.is_empty() and String(w[w.size() - 1][1].course) == "iv2026", "서버에 그 지도를 물음(그 지도의 차만 옴)")
	ev.action = "ui_up"
	t._unhandled_input(ev)
	t._unhandled_input(ev)
	eq(String(t.watch.course), "icra2026-classic", "↑ = 앞 지도(처음에서 끝으로 돎)")
	SimLink.requested.disconnect(on_req)
	t.free()


## 관전 시험용 장면(렌더러 없이): train.gd가 쓰는 world의 부품만 기록
func _fake_world() -> Node3D:
	var gs := GDScript.new()
	gs.source_code = """extends Node3D
class Rec:
	extends RefCounted
	var visible := true
	var calls: Array = []
	func set_plan(p): calls.append(["plan", p])
	func setup(b): calls.append(["setup", b])
	func set_poses(a, b, c = []): calls.append(["poses", a])
	func set_state(d): calls.append(["state", d])
	func push(d, t, s): calls.append(["push", d, t])
var plan_view := Rec.new()
var boxes_view := Rec.new()
var car_view := Rec.new()
var fx: Array = []
func contact_fx(x, y, hard): fx.append([x, y, hard])
"""
	gs.reload()
	var w := Node3D.new()
	w.set_script(gs)
	return w


## 한 지도의 묶음: 차 셋(번호 i0.., 자리 x0..), 모두 바탕 지도(bit2)
func _batch(course: String, seq: int, i0: int, x0: float) -> Dictionary:
	var m := _msg(course)
	var n := 3
	var x := PackedFloat32Array()
	var idx := PackedInt32Array()
	for k in n:
		x.append(x0 + k)
		idx.append(i0 + k)
	var z := PackedFloat32Array()
	z.resize(n)
	m.merge({"source": "NEO", "name": "p2m2", "seq": seq, "update": 203, "wt": 1000.0 + 0.35 * seq, "idx": idx, "x": x, "y": z,
		"yaw": z, "spd": PackedFloat32Array([1.0, 2.0, 3.0]), "flags": PackedByteArray([4, 4, 4])})
	return m


## (12-01 책임자 화면) 지도를 바꾸면 그 순간 앞 지도의 차가 사라지고, 늦게 온 앞 지도의 묶음은 버리며(빠르게 여러 번 바꿔도),
## 차 n / m · 따라가는 차는 그 지도의 첫 묶음부터
func test_switch_drops_previous_map() -> void:
	var t := Control.new()
	t.set_script(load("res://scripts/screens/train.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(t)
	t._build()
	t.visible = true
	t.page = "watch"
	t.world = _fake_world()
	t.fleet = FleetView.new()
	t.watch = {"source": "NEO", "name": "p2m2", "rep": -1, "course": "icra2022"}
	t._on_fleet(_batch("icra2022", 1, 0, 0.0))
	eq(float(t.fleet.drawn().x[0]), 0.0, "첫 지도의 차를 그림")
	eq(t._w_vals.car.text, "3 / 3", "차 n / m = 첫 지도")
	var ev := InputEventAction.new()
	ev.action = "ui_down"
	ev.pressed = true
	t._unhandled_input(ev)
	eq(String(t.watch.course), "iv2026", "↓ = 다음 지도")
	check(t.fleet.drawn().is_empty(), "바꾼 순간 앞 지도의 차가 사라짐")
	check(not t.world.car_view.visible, "따라가던 차(앞 지도)도 사라짐")
	check(t.fleet_last.get("x") == null and (t.fleet_last.courses as Array).size() == 3, "앞 지도의 차 자리는 버리고 지도 목록만 남김")
	eq(t._w_vals.course.text, "IV 2026  2 / 3", "코스 = 바꾼 지도")
	eq(t._w_vals.car.text, "—", "차 n / m = 그 지도의 첫 묶음까지 비움")
	check(t.watch_wait.is_waiting() and String(t.watch_wait.word) == Copy.LOADING, "그동안 '불러오는 중'")
	t._on_fleet(_batch("icra2022", 2, 0, 0.0))
	check(t.fleet.drawn().is_empty(), "늦게 온 앞 지도의 묶음은 그리지 않음")
	eq(String(t.fleet_last.course), "iv2026", "늦게 온 앞 지도의 묶음은 버림")
	eq(t._w_vals.car.text, "—", "늦게 온 묶음이 차 n / m를 앞 지도로 되돌리지 않음")
	t._unhandled_input(ev)                                  # 빠르게 한 번 더: 가운데 지도의 묶음도 늦게 옴
	t._on_fleet(_batch("iv2026", 3, 100, 50.0))
	t._on_fleet(_batch("icra2022", 4, 0, 0.0))
	check(t.fleet.drawn().is_empty(), "빠르게 바꾼 사이 지도들의 늦은 묶음도 버림")
	eq(int(t.watch.rep), -1, "따라갈 차도 아직 고르지 않음")
	t._on_fleet(_batch("icra2026-classic", 5, 200, 80.0))
	eq(float(t.fleet.drawn().x[0]), 80.0, "지금 지도의 첫 묶음: 그 지도의 차만 그림")
	check(int(t.watch.rep) >= 200 and int(t.watch.rep) < 203, "따라가는 차 = 지금 지도의 차")
	check(t.world.car_view.visible, "따라가는 차가 다시 보임")
	eq(t._w_vals.car.text, "%d / 3" % (int(t.watch.rep) - 199), "차 n / m = 지금 지도")
	eq(t._w_vals.course.text, "ICRA 2026 Classic  3 / 3", "코스 = 지금 지도")
	check(not t.watch_wait.is_waiting(), "첫 묶음이 오면 '불러오는 중'이 끝남")
	t._on_fleet(_batch("iv2026", 6, 100, 50.0))
	eq(float(t.fleet.drawn().x[0]), 80.0, "그 뒤에 온 앞 지도의 묶음도 버림")
	eq(t.scene_course_id(), "icra2026-classic", "그려 달라고 한 코스 = 지금 지도")
	t.fleet.free()
	t.world.free()
	t.free()


class StubTrain:
	extends Control
	var cid := ""
	func scene_course_id() -> String:
		return cid
	func scene_camera() -> String:
		return "full"


class StubWorld:
	extends Node3D
	var built: Array = []
	func build_preview(pv: Dictionary) -> void:
		built.append(String(pv.get("course", "")))
	func set_camera(_m: String, _snap: bool = false) -> void:
		pass


## 빠르게 바꾸면 사이 지도의 코스(미리 보기)가 늦게 온다: 훈련 화면은 지금 지도의 코스만 그린다
func test_scene_only_current_map() -> void:
	var m := Node.new()
	m.set_script(load("res://scripts/main.gd"))
	var ui := CanvasLayer.new()
	ui.name = "UI"
	m.add_child(ui)
	m.menu = Control.new()
	ui.add_child(m.menu)
	m._build_waits()
	var w := StubWorld.new()
	var tr := StubTrain.new()
	m.world = w
	m.train = tr
	m.screen = "train"
	tr.cid = "icra2026-classic"
	m._on_preview({"course": "iv2026"})
	m._on_preview({"course": "icra2026-classic"})
	eq(w.built, ["icra2026-classic"], "사이 지도의 코스는 그리지 않고 지금 지도의 코스만")
	tr.cid = ""
	m._on_preview({"course": "iv2026"})
	eq(w.built.size(), 2, "고른 코스가 없으면(목록) 온 대로 그림")
	w.free()
	tr.free()
	m.free()
