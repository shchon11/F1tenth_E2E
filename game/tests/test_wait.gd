extends TestCase
## 기다림 표시(WaitMark, 4차 SPEC §1.1·§1.5): 한 가지 모양·한 가지 규칙.
## 1) 부품: 0.3 s 문턱 · 나타나면 0.6 s · 아는 양(값과 찬 선) / 모르는 양(움직이는 선) · 실패 = 까닭 + 다시 · 서버 오류는 그 요청에만 ·
##    끊김 = 서버 응답 없음 · 오래 답이 없음 · 버튼 자리 · 서버 일 단계(n / 전체).
## 2) 화면마다 가짜 서버(요청을 받아 두고 정한 시각에 답함 = 느린 연결)로: 요청 뒤 0.3 s 전에는 보이지 않고, 넘으면 제자리에 낱말이
##    보이고, 답이 오면 0.6 s를 채우고 사라지는지. 메인(연결 중 · 장면 읽는 중) · 기록 · 차고 · 코스 자동 생성 · 코스 편집 · bag 가져오기 ·
##    훈련(목록 · 허브 묶음 · 추이 · 달려 보기 · 관전 연결 · 계획) · 주행 끝(저장 중) · 결과(다시 보기).


func _root() -> Window:
	return (Engine.get_main_loop() as SceneTree).root


## 화면 하나를 띄운다. 시험 실행기에는 장면 트리가 돌지 않아 _ready가 불리지 않으므로 직접 부른다(서버 메시지 연결).
## 테마도 앱처럼(제목 글 폭으로 자리를 재는 표시가 있음)
func _mount(path: String) -> Control:
	var c := Control.new()
	c.set_script(load(path))
	c.theme = Look.theme()
	_root().add_child(c)
	if not c.is_inside_tree():
		c._ready()
	elif c.has_method("_build"):
		c._build()
	c.visible = true
	return c


## 느린 연결의 가짜 서버: 앱이 보낸 요청을 받아 두고(SimLink.requested), 답은 시험이 정한 때에 앱 입구(SimLink._handle)로 넣는다
class FakeServer:
	extends RefCounted
	var reqs: Array = []

	func _init() -> void:
		SimLink.requested.connect(_on_req)

	func _on_req(op: String, fields: Dictionary) -> void:
		reqs.append([op, fields.duplicate(true)])

	func ops() -> Array:
		return reqs.map(func(r): return String(r[0]))

	func reply(k: String, fields: Dictionary = {}) -> void:
		var m := fields.duplicate(true)
		m["k"] = k
		m["v"] = SimLink.SCHEMA_VERSION
		SimLink._handle(MsgPack.encode(m))

	func error(op: String, text: String) -> void:
		reply("error", {"note": text, "op": op})

	func close() -> void:
		SimLink.requested.disconnect(_on_req)


## 답이 늦는 한 번: 요청 -> 0.29 s 안 보임 -> 0.35 s 보임(낱말) -> 답(at) -> 0.6 s 채우고 사라짐
func _slow(w: WaitMark, word: String, answer: Callable, at: float = 0.5, msg: String = "") -> void:
	var t0 := w.t0
	check(w.is_waiting(), "%s: 기다림 시작" % msg)
	w.tick(t0 + 0.29)
	check(not w.is_shown(), "%s: 0.3 s 전에는 아무것도 보이지 않음" % msg)
	w.tick(t0 + 0.35)
	check(w.is_shown(), "%s: 0.3 s 넘으면 보임" % msg)
	eq(w.shown_word(), word, "%s: 낱말" % msg)
	answer.call()
	check(w.is_shown(), "%s: 답이 와도 0.6 s를 채움" % msg)
	w.tick(w.shown_at + WaitMark.MIN_S - 0.05)
	check(w.is_shown(), "%s: 나타난 뒤 0.6 s 안에는 남음" % msg)
	w.tick(maxf(w.shown_at + WaitMark.MIN_S, App.elapsed_s()) + 0.01)
	check(not w.is_shown() and w.phase == "idle", "%s: 0.6 s 뒤 사라짐" % msg)


# ------------------------------------------------------------------ 부품
func test_threshold_and_minimum() -> void:
	var w := WaitMark.make("t", Vector2(96, 200))
	_root().add_child(w)
	w.begin(Copy.LOADING, [], 10.0)
	w.tick(10.29)
	check(not w.visible, "0.29 s: 보이지 않음")
	w.tick(10.30)
	check(w.visible and w.is_shown(), "0.3 s: 나타남")
	near(w.done(10.5), 0.4, 1e-6, "0.5 s에 끝: 0.4 s 더(나타난 뒤 0.6 s)")
	w.tick(10.89)
	check(w.visible, "0.89 s: 아직")
	w.tick(10.91)
	check(not w.visible and w.phase == "idle", "0.9 s 뒤 사라짐")
	# 0.3 s 안에 끝남 = 아무것도 보이지 않음
	w.begin(Copy.LOADING, [], 20.0)
	w.tick(20.2)
	near(w.done(20.25), 0.0, 1e-6, "빨리 끝남: 더 보일 시간 없음")
	check(not w.visible and w.phase == "idle", "빨리 끝나면 표시 없음")
	w.free()


func test_known_and_unknown_amounts() -> void:
	var w := WaitMark.make("t", Vector2.ZERO)
	_root().add_child(w)
	w.begin("받는 중", [], 0.0)
	eq(w.values_text(), "", "모르는 양: 값 없음")
	near(w.ratio, -1.0, 1e-6, "모르는 양: 움직이는 선")
	w.progress(12.0, 107.0, "MB", 0.1)
	eq(w.values_text(), "12.0 / 107.0 MB", "받은 바이트 / 전체")
	near(w.ratio, 12.0 / 107.0, 1e-6, "선 = 받은 만큼")
	w.progress(3.2, -1.0, "MB", 0.2)
	eq(w.values_text(), "3.2 MB", "전체를 모르면 받은 만큼만")
	near(w.ratio, -1.0, 1e-6, "전체를 모르면 선은 움직임(지어내지 않음)")
	w.steps(3, 18, -1.0, 0.3)
	eq(w.values_text(), "3 / 18", "단계 n / 전체")
	near(w.ratio, 2.0 / 18.0, 1e-6, "선 = 끝난 단계만큼")
	w.free()


func test_failure_reason_retry_and_routing() -> void:
	var w := WaitMark.make("t", Vector2.ZERO)
	_root().add_child(w)
	var retried := [0]
	w.retry_pressed.connect(func(): retried[0] += 1)
	w.begin(Copy.LOADING, ["records"], 0.0)
	SimLink.request_error.emit("layouts", "다른 요청의 오류")
	check(w.is_waiting(), "다른 요청의 서버 오류는 이 기다림과 상관없음")
	SimLink.request_error.emit("records", "기록 폴더를 읽지 못했습니다")
	check(w.failed() and w.visible, "그 요청의 서버 오류 = 실패, 곧바로 보임(0.3 s를 기다리지 않음)")
	eq(w.reason, "기록 폴더를 읽지 못했습니다", "까닭 한 줄 = 서버 글 그대로")
	check(w._fail.visible and w._again.visible and w._again.text == Copy.RETRY, "그 자리에 '다시 시도'")
	w._again.emit_signal("pressed")
	check(retried[0] == 1 and w.is_waiting() and w.visible, "다시 = 요청을 다시(보이는 채로, 깜빡이지 않음)")
	# 끊김 = 서버 응답 없음
	SimLink.disconnected.emit("서버와 연결이 끊겼습니다")
	check(w.failed() and w.reason == WaitMark.NOREPLY, "끊김 = '서버 응답 없음'")
	# 오래 답이 없음
	w.begin(Copy.LOADING, [], 100.0, 5.0)
	w.tick(105.1)
	check(w.failed() and w.reason == WaitMark.LATE, "정한 시간 동안 답이 없음 = '응답 없음'")
	w.clear()
	check(not w.visible and w.phase == "idle", "화면을 떠나면 곧바로 지움")
	w.free()


func test_button_place_covers_button() -> void:
	var host := Control.new()
	host.size = Vector2(1920, 1200)
	_root().add_child(host)
	var col := Kit.column(host, 500, 0)
	var b := Kit.primary("저장")
	col.add_child(b)
	var w := WaitMark.make("t", Vector2.ZERO).attach(b)
	host.add_child(w)
	w.begin("저장 중", [], 0.0)
	w.tick(0.35)
	check(w.is_shown() and b.modulate.a < 0.01, "버튼 자리: 버튼을 가림")
	near(w.position.y, b.get_global_rect().position.y, 0.5, "버튼과 같은 자리")
	near(w.size.x, b.size.x, 0.5, "버튼과 같은 폭(받는 중인 주 버튼)")
	check(w._box.visible, "주 버튼: 채움 없는 t4 테 3px 상자")
	w.done(0.4)
	w.tick(1.0)
	check(not w.visible and b.modulate.a > 0.99, "끝나면 버튼이 돌아옴")
	host.free()


func test_server_job_steps() -> void:
	var w := WaitMark.make("t", Vector2.ZERO)
	_root().add_child(w)
	w.begin("만드는 중", [], 0.0)
	w.job_stage({"job": "course_gen", "id": 4, "code": "job", "state": "start",
		"expect": [{"code": "generate"}, {"code": "turn_check"}, {"code": "check"}]}, 0.0)
	w.job_stage({"job": "course_gen", "id": 4, "code": "generate", "state": "start"}, 0.1)
	eq(w.values_text(), "1 / 3", "첫 단계")
	w.job_stage({"job": "course_gen", "id": 4, "code": "turn_check", "state": "start"}, 2.0)
	eq(w.values_text(), "2 / 3", "둘째 단계")
	w.job_stage({"job": "course_gen", "id": 9, "code": "check", "state": "start"}, 2.1)
	eq(w.values_text(), "2 / 3", "다른 일의 단계는 무시")
	w.job_stage({"job": "course_gen", "id": 4, "code": "job", "state": "end", "ok": false, "error": "트랙을 찾지 못했습니다"}, 3.0)
	check(w.failed() and w.reason == "트랙을 찾지 못했습니다", "일이 실패로 끝남 = 까닭 + 다시")
	# 지난번 기록이 없음: 단계 수를 모름 -> 값 없이 움직이는 선
	w.begin("만드는 중", [], 10.0)
	w.job_stage({"job": "course_gen", "id": 5, "code": "job", "state": "start", "expect": []}, 10.0)
	w.job_stage({"job": "course_gen", "id": 5, "code": "generate", "state": "start"}, 10.1)
	eq(w.values_text(), "", "단계 수를 모르면 값 없음")
	near(w.ratio, -1.0, 1e-6, "움직이는 선")
	w.free()


func test_simlink_slow_link_and_queue() -> void:
	var got := [0]
	var cb := func(_c): got[0] += 1
	SimLink.catalog_received.connect(cb)
	var keep := SimLink.net_delay
	SimLink.net_delay = 0.5
	SimLink._on_payload(MsgPack.encode({"k": "catalog", "v": SimLink.SCHEMA_VERSION, "courses": []}))
	eq(got[0], 0, "느린 연결 흉내: 받은 메시지를 곧바로 처리하지 않음")
	SimLink._delayed[0][0] = 0                       # 그 시각이 지남
	SimLink._process(0.0)
	eq(got[0], 1, "늦춘 시간이 지나면 처리")
	SimLink.net_delay = keep
	SimLink.catalog_received.disconnect(cb)
	var errs := []
	var ecb := func(op, t): errs.append([op, t])
	SimLink.request_error.connect(ecb)
	SimLink._handle(MsgPack.encode({"k": "error", "v": SimLink.SCHEMA_VERSION, "note": "코스가 없습니다", "op": "layouts"}))
	SimLink._handle(MsgPack.encode({"k": "error", "v": SimLink.SCHEMA_VERSION, "note": "명령 오류"}))
	SimLink.request_error.disconnect(ecb)
	eq(errs, [["layouts", "코스가 없습니다"]], "서버 오류에 op가 있으면 그 요청의 오류로(없으면 아님)")
	# 붙는 중에 보낸 요청은 모았다가 붙으면 보낸다
	var st := SimLink.status
	var tr := SimLink.transport
	SimLink.status = "connecting"
	SimLink.transport = "tcp"
	SimLink._outbox.clear()
	SimLink.request("records", {"limit": 1})
	eq(SimLink._outbox.size(), 1, "붙는 중의 요청을 모음")
	SimLink._outbox.clear()
	SimLink.status = st
	SimLink.transport = tr


# ------------------------------------------------------------------ 화면마다(가짜 서버 + 늦은 답)
func test_records_list_and_replay() -> void:
	var fs := FakeServer.new()
	var r := _mount("res://scripts/screens/records.gd")
	r.open()
	check("records" in fs.ops(), "목록을 물음")
	var lw: WaitMark = r.list_wait
	_slow(lw, Copy.LOADING, func(): fs.reply("records", {"items": [{"id": "s1", "when": "11-30 10:00", "driver": "ftg",
		"best_lap": 8.1, "course_id": "kr26-hall", "course": "IFAC 2026", "replay": true}], "courses": [], "drivers": []}), 0.5, "기록 목록")
	check(lw.anchor_label == r._title and lw.position.x > Kit.TEXT_X and absf(lw.position.y - 150.0) < 40.0,
		"자리 = 제목 '기록' 옆: %s" % lw.position)
	eq(r._btns.size(), 1, "답이 오면 줄")
	# 다시 보기(주 버튼 자리, 서버 replay 일의 단계 1 / 2)
	var rw: WaitMark = r.replay_wait
	rw.begin(Copy.LOADING, ["replay"])
	rw.job_stage({"job": "replay", "id": 3, "code": "job", "state": "start", "expect": [{"code": "read"}, {"code": "send"}]})
	rw.job_stage({"job": "replay", "id": 3, "code": "read", "state": "start"})
	rw.tick(rw.t0 + 0.35)
	check(rw.is_shown() and r._replay_btn.modulate.a < 0.01, "다시 보기: 주 버튼 자리")
	eq(rw.values_text(), "1 / 2", "단계 1 / 2")
	fs.error("replay", "다시 볼 기록이 없습니다")
	check(rw.failed() and rw.reason == "다시 볼 기록이 없습니다", "실패: 그 자리에 까닭 + 다시")
	rw.clear()
	fs.close()
	r.free()


func test_garage_parts_and_save() -> void:
	var fs := FakeServer.new()
	var g := _mount("res://scripts/screens/garage.gd")
	g.open([{"id": "c1", "name": "차 1"}, {"id": "c2", "name": "차 2"}], "c1")
	check("car_get" in fs.ops(), "차 값을 물음")
	var car := {"id": "c1", "name": "차 1", "builtin": false, "parts": {"chassis": "Traxxas"}, "branches": [
		{"id": "chassis", "rows": [{"key": "chassis.mass", "label": "무게", "kind": "num", "v": 3.5, "text": "3.50 kg", "unit": "kg",
			"scale": 1.0, "step": 0.1, "dec": 2, "lo": 1.0, "hi": 9.0, "readonly": false, "detail": []}]}]}
	_slow(g.car_wait, Copy.LOADING, func(): fs.reply("car", {"car": car, "compat": {}}), 0.6, "차고 부품")
	eq(g._parts.chassis.text, "Traxxas", "답이 오면 부품 값")
	g.open_branch("chassis")
	g.step("chassis.mass", 1)
	g._on_save()
	check("car_save" in fs.ops(), "저장을 보냄")
	var sw: WaitMark = g.save_wait
	check(sw.target == g._save_btn, "저장 중 = 저장 단추 자리")
	_slow(sw, "저장 중", func(): fs.reply("car", {"car": car, "compat": {}, "saved": true}), 0.5, "차 저장")
	fs.close()
	g.free()


func test_course_gen_steps_and_failure() -> void:
	var fs := FakeServer.new()
	var n := _mount("res://scripts/screens/course_new.gd")
	n.open()
	check("course_gen" in fs.ops(), "자동 생성을 물음")
	var w: WaitMark = n.gen_wait
	check(w.target == n._go, "만드는 중 = 주 버튼(편집) 자리")
	fs.reply("stage", {"job": "course_gen", "id": 11, "code": "job", "state": "start", "expect": [{"code": "generate"},
		{"code": "turn_check"}, {"code": "check"}]})
	fs.reply("stage", {"job": "course_gen", "id": 11, "code": "generate", "state": "start", "ratio": 0.0})
	fs.reply("stage", {"job": "course_gen", "id": 11, "code": "generate", "state": "progress", "ratio": 0.4, "note": "8/20"})
	eq(w.values_text(), "1 / 3", "단계 1 / 3")
	near(w.ratio, 0.0, 1e-6, "시도 수 비율은 끝까지의 몫이 아니라 선에 쓰지 않음")
	_slow(w, "만드는 중", func(): fs.reply("course_gen", {"seed": n.seed, "doc": {"floor": [0, 0, 16, 12], "hoses": []},
		"check": {}, "stats": {"length_m": 50.0, "min_width_m": 1.4, "hairpins": 2}}), 0.5, "코스 자동 생성")
	check(not n._go.disabled, "다 만들면 편집을 누를 수 있음")
	n.reroll()
	fs.error("course_gen", "조건에 맞는 트랙을 찾지 못했습니다")
	check(w.failed() and w.reason.begins_with("조건에 맞는"), "실패: 주 버튼 자리에 까닭 + 다시")
	var k := fs.reqs.size()
	w._again.emit_signal("pressed")
	check(fs.reqs.size() == k + 1 and fs.reqs[-1][0] == "course_gen", "다시 = 다시 뽑기 요청")
	w.clear()
	fs.close()
	n.free()


func test_course_edit_open_and_save() -> void:
	var fs := FakeServer.new()
	var e := _mount("res://scripts/screens/course_edit.gd")
	e.open({"id": "kr26-hall", "name": "IFAC 2026"}, 50.0)
	check("layouts" in fs.ops(), "배치 목록을 물음")
	_slow(e.edit_wait, Copy.LOADING, func(): fs.reply("layouts", {"course": "kr26-hall", "items": []}), 0.5, "코스 열기")
	e.save_as("배치 1")
	check("layout_save" in fs.ops(), "저장을 보냄")
	_slow(e.save_wait, "저장 중", func(): fs.reply("layout", {"course": "kr26-hall", "saved": true,
		"layout": {"id": "l1", "name": "배치 1", "boxes": []}, "check": {}}), 0.5, "배치 저장")
	fs.close()
	e.free()


func test_bag_import_uses_prep_display() -> void:
	var fs := FakeServer.new()
	var b := _mount("res://scripts/screens/bag_import.gd")
	b.open([])
	_slow(b.list_wait, Copy.LOADING, func(): fs.reply("bag_list", {"items": [{"path": "/x/0928_2"}]}), 0.5, "bag 목록")
	b.choose("/x/0928_2")
	b._on_start()
	check("bag_start" in fs.ops(), "가져오기를 보냄")
	eq(b.page, "pick", "0.3 s 전에는 화면을 바꾸지 않음")
	b._bag_t0 -= 0.31                                # 0.31 s가 지남
	b._process(0.0)
	eq(b.page, "running", "0.3 s 뒤 가져오는 중")
	check(b.prep.visible, "세션 준비와 같은 준비 표시")
	eq(b.prep.model.rows.map(func(x): return String(x.row)), [Copy.BAG_STEP_READ, Copy.BAG_STEP_CAR, Copy.BAG_STEP_TIRES,
		Copy.BAG_STEP_LIDAR, Copy.BAG_STEP_MAP, Copy.BAG_STEP_WRITE], "여섯 단계 줄")
	eq(b.prep._clock_label.text, "가져오기", "시계 이름")
	fs.reply("bag_status", {"state": "running", "stage": "타이어", "seconds": 40.0, "name": "0928_2"})
	eq(String(b.prep.model.cur_row), "타이어", "지금 줄 = 서버 단계")
	eq(String(b.prep.model.rows[0].state), "done", "앞 줄은 끝남")
	fs.reply("bag_status", {"state": "failed", "stage": "타이어", "error": "타이어 식별이 수렴하지 않았습니다", "name": "0928_2"})
	check(b.prep.failed() and b.prep._retry.visible, "실패: 그 줄에 사유 + 다시 · 뒤로")
	eq(b.prep.model.error, "타이어 식별이 수렴하지 않았습니다", "까닭 = 서버 글")
	var ev := InputEventAction.new()
	ev.action = "ui_cancel"
	ev.pressed = true
	b._unhandled_input(ev)
	eq(b.page, "pick", "Esc = 뒤로(실패 뒤)")
	fs.close()
	b.free()


func _train_list(pending: Array, runs: Array) -> Dictionary:
	return {"sources": [{"id": "local", "name": "이 PC", "kind": "local", "reachable": true, "runs": runs}], "pending": pending}


func _run(name: String) -> Dictionary:
	return {"name": name, "status": "running", "update": 60, "updates": 1000, "courses": ["kr26-hall"],
		"course_names": ["IFAC 2026"], "checkpoints": [50], "score_rows": [{"update": 50.0, "condition": "real", "best_lap_s": 9.5}]}


func test_train_list_hub_trend_and_go() -> void:
	var fs := FakeServer.new()
	var t := _mount("res://scripts/screens/train.gd")
	t.cond = "real"
	t.open()
	check("train_list" in fs.ops(), "목록을 물음")
	var lw: WaitMark = t.list_wait
	_slow(lw, Copy.LOADING, func(): fs.reply("train_list", _train_list(["허브"], [_run("p1a8")])), 0.5, "훈련 목록")
	# 허브를 처음 읽는 중: 아직 목록에 없는 '허브' 묶음 이름 + 읽는 중
	check(t._list.has_node("Group_허브"), "처음 읽는 허브: 그 묶음 이름을 먼저")
	var hw: WaitMark = t._group_waits.get("허브")
	check(hw != null and hw.is_waiting(), "허브 묶음 옆 기다림")
	_slow(hw, Copy.LOADING, func(): fs.reply("train_list", {"sources": [
		{"id": "local", "name": "이 PC", "kind": "local", "reachable": true, "runs": [_run("p1a8")]},
		{"id": "ACE", "name": "ACE", "kind": "remote", "via": "hub", "reachable": true, "runs": [_run("p1c")]}], "pending": []}),
		0.5, "허브 묶음")
	# 고른 실행의 추이: 그림 자리
	t._on_focus("local", "p1a8")
	check("train_trend" in fs.ops(), "추이를 물음")
	var tw: WaitMark = t.trend_wait
	_slow(tw, Copy.LOADING, func(): fs.reply("train_trend", {"source": "local", "name": "p1a8",
		"trend": {"update": [1, 2], "laps_per_min": [0.1, 0.2]}}), 0.5, "추이")
	near(tw.position.x, t.SIDE_X, 0.5, "자리 = 그림 자리")
	t._on_focus("ACE", "p1c")
	fs.reply("train_trend", {"source": "ACE", "name": "p1c", "error": "허브에 닿지 않음(http://100.64.0.1:47900)"})
	check(tw.failed() and tw.reason.begins_with("허브에 닿지 않음"), "추이를 못 읽음: 그 자리에 까닭 + 다시")
	# 달려 보기(원격 = 받는 중, 받은 바이트)
	t._on_focus("ACE", "p1c")
	t.busy = ""
	t._on_go()
	var gw: WaitMark = t.go_wait
	eq(gw.word, "받는 중", "원격: 받는 중")
	t._on_stage({"job": "download", "code": "fetch", "state": "progress", "ratio": 0.5, "note": "2.6 / 5.1 MB"})
	gw.tick(gw.t0 + 0.35)
	check(gw.is_shown(), "받는 중이 '달려 보기' 자리에")
	eq(gw.values_text(), "2.6 / 5.1 MB", "받은 / 전체 MB")
	t._on_data("train_status", {"state": "download_failed", "error": "허브에서 받다 끊김(2.6 / 5.1 MB)"})
	check(gw.failed() and gw.reason.begins_with("허브에서 받다 끊김"), "받지 못함: 까닭 + 다시")
	gw.clear()
	fs.close()
	t.free()


## 관전: 학습 차가 올 때까지 '연결 중', 따라갈 차를 바꾼 뒤 그 차의 계획이 올 때까지 '받는 중'(가짜 장면)
class StubCar:
	extends Node3D
	func set_state(_c: Dictionary) -> void:
		pass
	func push(_c: Dictionary, _t: float, _s: String) -> void:
		pass


class StubPlan:
	extends Node3D
	func set_plan(_p: Variant) -> void:
		pass


class StubBoxes:
	extends Node3D
	func setup(_b: Array) -> void:
		pass
	func set_poses(_p: Array, _i: bool) -> void:
		pass


class StubWorld:
	extends Node3D
	var car_view := StubCar.new()
	var plan_view := StubPlan.new()
	var boxes_view := StubBoxes.new()
	var cam := Camera3D.new()
	func contact_fx(_x: float, _y: float, _h: bool) -> void:
		pass


func _fleet(rep: Variant) -> Dictionary:
	var m := {"name": "p1a8", "course": "kr26-hall", "seq": 1, "update": 60, "rate": 5.0,
		"idx": PackedInt32Array([0, 1, 2]), "x": PackedFloat32Array([0.0, 1.0, 2.0]), "y": PackedFloat32Array([0.0, 0.0, 0.0]),
		"yaw": PackedFloat32Array([0.0, 0.0, 0.0]), "spd": PackedFloat32Array([3.0, 2.0, 1.0]),
		"flags": PackedByteArray([4, 4, 4])}
	if rep != null:
		m["rep"] = {"i": int(rep), "plan": null, "boxes": []}
	return m


func test_train_spectate_connect_and_plan() -> void:
	var fs := FakeServer.new()
	var t := _mount("res://scripts/screens/train.gd")
	var w := StubWorld.new()
	_root().add_child(w)
	t.world = w
	t.cond = "real"
	t._on_data("train_list", _train_list([], [_run("p1a8")]))
	t._on_focus("local", "p1a8")
	t._open_spectate()
	check("train_watch" in fs.ops(), "학습 차를 물음")
	var ww: WaitMark = t.watch_wait
	_slow(ww, "연결 중", func(): t._on_data("train_fleet", _fleet(0)), 0.6, "관전 연결")
	near(ww.position.x, 1920.0 - Kit.TEXT_X, 0.5, "자리 = 오른쪽 아래(장면)")
	t._step_rep(1)                                   # 다음 차: 그 차의 계획은 학습의 다음 갱신에서
	_slow(ww, "받는 중", func(): t._on_data("train_fleet", _fleet(int(t.watch.rep))), 3.0, "바꾼 차의 계획")
	t._watch_stop()
	w.free()
	fs.close()
	t.free()


func test_live_end_and_result_replay() -> void:
	var h := _mount("res://scripts/screens/live_hud.gd")
	h.input_enabled = true
	h.on_state({"status": "running", "t_left": 0.0, "duration_s": 60.0, "cars": []})
	var ew: WaitMark = h.end_wait
	check(ew.is_waiting(), "시간이 다 됨: 결과를 기다림")
	_slow(ew, "저장 중", func(): ew.done(), 0.5, "주행 끝 -> 결과")
	near(ew.position.x, 960.0, 0.5, "자리 = 알림 자리 아래 가운데")
	h.free()
	var r := _mount("res://scripts/screens/result.gd")
	var rw: WaitMark = r.replay_wait
	rw.begin(Copy.LOADING, ["replay"])
	rw.tick(rw.t0 + 0.35)
	check(rw.is_shown() and Kit.word_button(r._words, Copy.RESULT_REPLAY).modulate.a < 0.01, "다시 보기 낱말 자리")
	rw.clear()
	r.free()


## 메인 화면 대역(main.gd가 부르는 것만)
class StubMenu:
	extends Control
	var msg := ""
	func set_message(t: String) -> void:
		msg = t


class StubSetup:
	extends Control
	var pick := {"course": ""}
	var applied: Array = []
	func choose(cid: String) -> void:
		pick["course"] = cid
	func apply_spec(d: Dictionary) -> void:
		applied.append(d)
		for k in d:
			pick[k] = d[k]
	func set_connected(_on: bool) -> void:
		pass
	func set_message(_t: String) -> void:
		pass
	func bind_catalog(_c: Dictionary) -> void:
		pass


func _main() -> Node:
	var m := Node.new()
	m.set_script(load("res://scripts/main.gd"))
	var ui := CanvasLayer.new()
	ui.name = "UI"
	m.add_child(ui)
	m.menu = StubMenu.new()
	m.setup = StubSetup.new()
	ui.add_child(m.menu)
	m._build_waits()
	return m


func test_main_connect_and_scene() -> void:
	var main := _main()
	var cw: WaitMark = main.conn_wait
	check(cw.get_parent() == main.menu, "연결 = 메인 화면 아래 왼쪽")
	near(cw.position.x, Kit.TEXT_X, 0.5, "글 시작선")
	cw.begin("연결 중", [], -1.0, 20.0)                # 앱을 켤 때(main._ready)
	_slow(cw, "연결 중", func(): main._on_catalog({"courses": []}), 0.8, "서버에 붙기(목록까지)")
	# 끊김: 연결 자리에 까닭 + 다시(메인 화면의 알림 줄은 비움)
	main._on_disconnected("서버와 연결이 끊겼습니다")
	check(cw.failed() and cw.visible and cw.reason == "서버와 연결이 끊겼습니다", "끊김: 연결 자리에 까닭 + 다시")
	check(cw._again.text == Copy.RETRY, "'다시 시도'")
	eq((main.menu as StubMenu).msg, "", "같은 글을 두 번 쓰지 않음")
	cw.clear()
	# 장면 읽기(미리 보기): 오른쪽 아래, 여럿이면 다 올 때까지
	var sw: WaitMark = main.scene_wait
	near(sw.position.x, 1920.0 - Kit.TEXT_X, 0.5, "장면 = 오른쪽 아래")
	main._on_requested("preview", {"course": "kr26-hall"})
	main._on_requested("preview", {"course": "kr22-hall"})
	_slow(sw, Copy.LOADING, func():
		main._on_preview({"course": "kr26-hall"})
		check(sw.is_waiting(), "둘째 답이 아직이면 그대로")
		main._on_preview({"course": "kr22-hall"}), 0.5, "미리 보기 둘")
	main._on_requested("preview", {"course": "kr26-hall"})
	SimLink.request_error.emit("preview", "미리 보기를 만들지 못했습니다: 지도 없음")
	main._on_request_error("preview", "")
	check(sw.failed() and sw.reason.contains("지도 없음"), "미리 보기 실패: 장면 자리에 까닭 + 다시")
	eq(main._preview_out, 0, "기다리는 수를 비움")
	sw.set_muted(true)
	check(not sw.visible, "장면이 없는 화면에서는 보이지 않음")
	sw.clear()
	main.free()


func test_main_thresholds_are_shared() -> void:
	var c := (load("res://scripts/main.gd") as GDScript).get_script_constant_map()
	near(float(c["PREP_SHOW_S"]), WaitMark.SHOW_S, 1e-9, "세션 준비 문턱 = 모든 기다림의 문턱")
	near(float(c["PREP_MIN_S"]), WaitMark.MIN_S, 1e-9, "세션 준비 최소 시간 = 모든 기다림")
	near(WaitMark.SHOW_S, 0.3, 1e-9, "4차 SPEC §1.1: 0.3 s")
	near(WaitMark.MIN_S, 0.6, 1e-9, "4차 SPEC §1.1: 0.6 s")



## (12-01 책임자) 훈련 '달려 보기' = 달리기 준비 화면을 연다(바로 달리지 않음): 드라이버 = 고른 지점, 코스 = 그 실행의 코스,
## 뒤로는 훈련 화면으로
func test_training_run_opens_setup_not_race() -> void:
	var main := _main()
	main.run_from_training("p1m1-u100", "kr26-hall")
	var st: StubSetup = main.setup
	eq(String(st.pick.get("driver", "")), "p1m1-u100", "드라이버 = 그 실행의 고른 지점")
	eq(String(st.pick.get("course", "")), "kr26-hall", "코스 = 그 실행의 코스")
	eq(st.applied, [{"driver": "p1m1-u100"}], "준비 값은 드라이버만 바꿈(나머지는 마지막 값)")
	eq(String(main._setup_back), "train", "뒤로 = 훈련 화면")
	eq(int(main._sess_reqs), 0, "세션(주행)을 보내지 않음")
	main.free()
