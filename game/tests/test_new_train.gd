extends TestCase
## 새 훈련(12-01): 실행 위치 줄(사용량·쓰는 사람·끊긴 경로), 예상 메모리(실측 / 어림), 학습 시작 잠금, 띄우기 진행(첫 update에만 시작됨),
## 명령 원문은 '상세 정보'에서만.

const T := preload("res://scripts/screens/train.gd")


func _screen() -> Control:
	var t := Control.new()
	t.set_script(load("res://scripts/screens/train.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(t)
	t._build()
	t.page = "new"
	t.opts = {"recipes": [{"id": "p1_a3"}, {"id": "p1_m1"}], "recipe_default": "p1_m1", "inits": [{"id": "", "name": "없음"}],
		"courses": [{"id": "kr26-hall", "name": "IFAC 2026"}]}
	return t


func test_where_text_and_expect() -> void:
	var w := {"name": "ACE GPU 0", "used_mib": 41192, "total_mib": 49140, "users": ["p1m1"]}
	eq(T.where_text(w), "ACE GPU 0 · " + Copy.NEW_GPU_USE % ["40", "48"] + " · p1m1", "사용량 + 쓰는 사람(우리 것이면 실행 이름)")
	eq(T.where_text({"name": "ACE", "down": true, "at": "연구실 PC"}), "ACE · " + Copy.NEW_DOWN % "연구실 PC", "끊긴 칸")
	var mem := [{"name": "p1m1", "recipe": "p1_m1", "envs": 1536, "max_mib": 41186}]
	eq(T.expect_mem(mem, "p1_m1", 1536), {"mib": 41186, "from": "p1m1", "rough": false}, "같은 구성 실측")
	var e: Dictionary = T.expect_mem(mem, "p1_a10", 768)
	check(bool(e.rough) and int(e.mib) == 20593, "기록 없는 구성 = 어림(환경 수 비례): %s" % e)
	eq(T.expect_mem([], "p1_m1", 1536), {}, "기록 없음")


func test_rows_lock_and_launch_progress() -> void:
	var sent: Array = []
	var on_req := func(op: String, f: Dictionary): sent.append([op, f.duplicate(true)])
	SimLink.requested.connect(on_req)
	var t := _screen()
	t._new_refresh()
	eq(String(t.nw.recipe), "p1_m1", "구성 기본값 = 가장 최근에 쓴 구성")
	t._on_data("train_gpus", {"wheres": [
		{"id": "ACE:0", "name": "ACE GPU 0", "kind": "remote", "source": "ACE", "gpu": 0, "used_mib": 41192, "total_mib": 49140,
			"users": ["p1m1"], "envs": 1536},
		{"id": "ACE:1", "name": "ACE GPU 1", "kind": "remote", "source": "ACE", "gpu": 1, "used_mib": 1, "total_mib": 49140,
			"users": [], "envs": 1536}],
		"mem": [{"name": "p1m1", "recipe": "p1_m1", "envs": 1536, "max_mib": 41186, "live": true}], "down": []})
	check(String(t._new_rows.mem.value_text()).begins_with("40 GB"), "예상 메모리 = p1m1 실측: %s" % t._new_rows.mem.value_text())
	check(t._new_rows.where.value_text().contains("p1m1"), "GPU 0: 쓰는 학습 이름")
	t._on_data("train_command", {"launchable": true, "display": "ssh ... bash launch_run.sh", "world": "w.json", "mode": "특화"})
	check(not t._cmd_label.visible, "명령 원문은 기본 화면에 없음")
	Kit.word_button(t._launch.get_parent().get_child(t._launch.get_parent().get_child_count() - 1), Copy.NEW_DETAILS).pressed.emit()
	check(t._cmd_label.visible, "상세 정보 = 명령 원문")
	check(not t._launch.disabled, "닿는 GPU + 빠진 값 없음 = 학습 시작")
	t._new_step("where", 1)
	check(sent.any(func(s): return s[0] == "train_gpus"), "실행 위치를 바꿀 때마다 GPU 상태를 새로 읽음")
	t._on_launch()
	var lr: Array = sent.filter(func(s): return s[0] == "train_launch")
	eq(int(lr[lr.size() - 1][1].where.gpu), 1, "고른 GPU로 띄움")
	check(t._launch.disabled and t.launch_wait.is_waiting(), "시작 중: 단추 잠김 + 기다림")
	t._on_data("train_launch", {"name": "x", "state": "starting", "pid": 5, "note": "첫 update를 기다림", "tail": ["[plan_rl] 시작"]})
	check(t.launch_wait.is_waiting(), "첫 update 전에는 시작됨이 아님")
	t._on_data("train_launch", {"name": "x", "state": "started", "pid": 5, "update": 1})
	check(not t.launch_wait.is_waiting() and t._launch_note.text.begins_with(Copy.NEW_STARTED), "첫 update = 시작됨")
	t._on_data("train_launch", {"name": "y", "state": "failed", "note": "첫 update 전에 끝남", "tail": ["Traceback", "boom"]})
	check(t.launch_wait.failed() and t._launch_note.text.contains("boom"), "실패 = 까닭 + 로그 끝 줄")
	# 경로가 끊기면 그 줄은 연결 안 됨 + 학습 시작 잠금
	t._on_data("train_gpus", {"wheres": [], "mem": [], "down": [{"source": "ACE", "at": "연구실 PC"}]})
	t.nw.where = 0
	t._new_refresh()
	check(t._new_rows.where.value_text().contains(Copy.NEW_DOWN % "연구실 PC") and t._launch.disabled, "끊긴 경로: 표시 + 잠금")
	SimLink.requested.disconnect(on_req)
	t.free()


func test_two_servers_down_text() -> void:
	eq(T.where_text({"name": "NEO GPU 2", "used_mib": 1, "total_mib": 49140, "users": []}), "NEO GPU 2 · " + Copy.NEW_GPU_USE % ["0", "48"],
		"서버 목록의 둘째 서버 줄")
	eq(T.where_text({"name": "NEO", "down": true, "at": "NEO"}), Copy.NEW_DOWN % "NEO", "그 서버 칸에서 끊김 = 'NEO 연결 안 됨'")
	eq(T.where_text({"name": "NEO", "down": true, "at": "연구실 PC"}), "NEO · " + Copy.NEW_DOWN % "연구실 PC", "앞 칸에서 끊김")
