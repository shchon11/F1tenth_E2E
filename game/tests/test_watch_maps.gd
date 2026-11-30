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
