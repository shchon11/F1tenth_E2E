extends TestCase
## M4 화면 시험(서버 없이): 호스 선 문서(곡선이 누른 점을 지남·굽힘 한계·끊기·잇기·되돌리기), 코스 편집의 호스 도구
## (새 호스 그리기·고리 닫기·고르기·점 넣기·끝에서 잇기·지우기), 코스 목록의 "만든 코스" 묶음과 새 메뉴.


func _mount_script(path: String) -> Control:
	var c := Control.new()
	c.set_script(load(path))
	(Engine.get_main_loop() as SceneTree).root.add_child(c)
	if c.has_method("_build"):
		c._build()
	return c


func _square_doc() -> Dictionary:
	return {"floor": [0, 0, 10, 8], "direction": "ccw", "hoses": [
		{"pts": [[1, 1], [9, 1], [9, 7], [1, 7]], "closed": true, "d": 0.10},
		{"pts": [[3, 3.5], [7, 3.5], [7, 4.5], [3, 4.5]], "closed": true, "d": 0.10}]}


func test_curve_passes_points_and_bend_limit() -> void:
	var pts := PackedVector2Array([Vector2(0, 0), Vector2(2, 0), Vector2(2, 2), Vector2(4, 2)])
	var c := HoseDoc.catmull_rom(pts, false)
	for p in pts:
		var best := INF
		for q in c:
			best = minf(best, q.distance_to(p))
		check(best < 0.03, "곡선이 누른 점 %s를 지난다(%.3f)" % [str(p), best])
	var b := HoseDoc.bend_limit(c, false)
	var kmax := 0.0
	for i in range(1, b.size() - 1):
		kmax = maxf(kmax, HoseDoc.curvature_at(b[i - 1], b[i], b[i + 1]))
	check(kmax <= 1.0 / HoseDoc.MIN_BEND * 1.08, "굽힘 반지름 0.3 m 지킴(최대 곡률 %.2f)" % kmax)
	check(b[0].distance_to(pts[0]) < 1e-6 and b[b.size() - 1].distance_to(pts[3]) < 1e-6, "열린 호스의 끝은 그대로")


func test_hose_doc_split_join_undo() -> void:
	var h := HoseDoc.from_dict(_square_doc())
	eq(h.hoses.size(), 2, "호스 둘")
	h.snapshot()
	var r: Array = h.split(0, 2)
	check(not bool(h.hoses[0].closed), "닫힌 호스를 끊으면 열린 호스")
	eq((h.hoses[0].pts as PackedVector2Array).size(), 5, "끊은 점이 두 끝(같은 자리)")
	eq(int(r[1]), 0, "끊은 자리가 첫 점")
	check(h.is_end(0, 0) and h.is_end(0, 4), "두 끝")
	h.snapshot()
	check(h.join(0, 0), "끝을 가장 가까운 끝(같은 호스의 다른 끝)에 이으면 고리")
	check(bool(h.hoses[0].closed), "다시 닫힘")
	eq((h.hoses[0].pts as PackedVector2Array).size(), 4, "겹친 끝점 하나 뺌")
	check(h.undo(), "되돌리기")
	check(not bool(h.hoses[0].closed), "되돌리면 열린 호스")
	check(h.undo() and bool(h.hoses[0].closed), "한 번 더 되돌리면 처음")
	check(h.redo() and not bool(h.hoses[0].closed), "다시 하기")
	# 열린 호스 가운데에서 끊으면 둘
	var o := HoseDoc.from_dict({"floor": [0, 0, 10, 10], "hoses": [{"pts": [[0, 0], [1, 0], [2, 0], [3, 0]], "closed": false, "d": 0.1}]})
	o.split(0, 1)
	eq(o.hoses.size(), 2, "열린 호스를 가운데서 끊으면 둘")
	check(o.join(1, 0), "두 호스의 맞닿은 끝을 잇기")
	eq(o.hoses.size(), 1, "다시 하나")
	eq((o.hoses[0].pts as PackedVector2Array).size(), 4, "점 수 그대로")


func test_hose_doc_move_rotate_insert_roundtrip() -> void:
	var h := HoseDoc.from_dict(_square_doc())
	var c0 := h.centroid(1)
	h.move_hose(1, Vector2(0.0, 0.5))
	check(h.centroid(1).distance_to(c0 + Vector2(0, 0.5)) < 1e-5, "호스 통째 옮기기")
	h.rotate_hose(1, PI / 2.0)
	var pts: PackedVector2Array = h.hoses[1].pts
	check(absf(pts[0].x - h.centroid(1).x - 0.5) < 1e-4, "가운데를 축으로 돌리기")
	var k := h.insert_index(0, Vector2(5, 1.0))
	eq(k, 1, "아래 변 가운데는 0번과 1번 사이")
	var d := h.to_dict()
	var h2 := HoseDoc.from_dict(d)
	eq(JSON.stringify(h2.to_dict()), JSON.stringify(d), "서버 모양으로 주고받기")


func test_course_edit_draws_new_hose_and_closes() -> void:
	var e := _mount_script("res://scripts/screens/course_edit.gd")
	e.course = {"id": "u-x", "name": "시험", "user": true}
	e.hd = HoseDoc.from_dict({"floor": [0, 0, 10, 8], "hoses": []})
	e.tool = "hose"
	e.hose_press(Vector2(1, 1))
	eq(e.drawing, 0, "빈 곳 = 새 호스 시작")
	e.hose_press(Vector2(5, 1))
	e.hose_press(Vector2(5, 5))
	e.hose_press(Vector2(1, 5))
	eq((e.hd.hoses[0].pts as PackedVector2Array).size(), 4, "누를 때마다 점")
	e.hose_press(Vector2(1.01, 1.01))
	check(bool(e.hd.hoses[0].closed), "첫 점을 누르면 고리로 닫힘")
	eq(e.drawing, -1, "그리기 끝")
	check(e.hdirty, "고침 표시")
	# 고른 호스의 곡선 위를 누르면 점을 넣는다
	e.hose_select(0, -1)
	var n0: int = (e.hd.hoses[0].pts as PackedVector2Array).size()
	var cv: PackedVector2Array = e.hd.curve(0)
	e.hose_press(cv[cv.size() / 8])
	eq((e.hd.hoses[0].pts as PackedVector2Array).size(), n0 + 1, "곡선 위 = 점 넣기")
	e.hose_delete_point()
	eq((e.hd.hoses[0].pts as PackedVector2Array).size(), n0, "Delete = 고른 점 지우기")
	e.hose_undo()
	eq((e.hd.hoses[0].pts as PackedVector2Array).size(), n0 + 1, "되돌리기")
	# 끊고 끝에서 잇기
	e.hose_select(0, 1)
	e.hose_split()
	check(not bool(e.hd.hoses[0].closed), "끊기")
	e.hose_select(0, 0)
	e.hose_press(Vector2(3, -0.5))
	check(e.hd.is_end(0, 0), "고른 끝 + 빈 곳 = 그 끝에서 잇기(새 끝)")
	e.hose_delete()
	eq(e.hd.hoses.size(), 0, "호스 지우기")
	e.queue_free()


func test_course_list_groups_user_courses_and_enables_new() -> void:
	var l := _mount_script("res://scripts/screens/course_list.gd")
	l.bind([{"id": "kr26-hall", "name": "IFAC 2026"}, {"id": "u-a", "name": "내가 그린 고리", "user": true},
		{"id": "icra2022", "name": "ICRA 2022"}], "kr26-hall")
	var names: Array = l.courses.map(func(c): return String(c.name))
	eq(names, ["IFAC 2026", "ICRA 2022", "내가 그린 고리"], "대회 코스(연도 내림차순) 다음에 만든 코스")
	var grp: Node = l._list.get_node_or_null("UserGroup")
	check(grp != null, "만든 코스 묶음 이름표")
	var words: Control = l._words
	check(not Kit.word_button(words, "새로 만들기").disabled, "새로 만들기 켜짐")
	check(not Kit.word_button(words, "bag에서 가져오기").disabled, "bag에서 가져오기 켜짐")
	l.queue_free()
