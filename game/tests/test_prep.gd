extends TestCase
## 준비 표시(4차 SPEC §1): 서버 단계 메시지 -> 단계 줄(차례·상태·값)과 준비 시계(칸·채움), 실패(사유·까닭·파일),
## 출발 숫자(3·2·1, 건너뛰기, 끄기). 서버 없이.


func _root() -> Window:
	return (Engine.get_main_loop() as SceneTree).root


const EXPECT := [
	{"code": "release", "stage": "앞 세션 정리", "row": "", "dt": 0.2},
	{"code": "spec", "stage": "구성 확인", "row": "", "dt": 0.03},
	{"code": "course", "stage": "코스 지도 읽기", "row": "코스", "dt": 0.0},
	{"code": "boxes", "stage": "상자 배치", "row": "상자", "dt": 0.02},
	{"code": "car", "stage": "차 자료 읽기", "row": "차", "dt": 0.0},
	{"code": "import", "stage": "시뮬 코드 불러오기", "row": "시뮬", "dt": 0.0},
	{"code": "driver_file", "stage": "드라이버 저장 파일 읽기", "row": "드라이버", "dt": 0.01},
	{"code": "sim", "stage": "시뮬레이터 만들기", "row": "시뮬", "dt": 0.8},
	{"code": "graph", "stage": "CUDA 그래프 캡처", "row": "시뮬", "dt": 1.8},
	{"code": "geometry", "stage": "코스 기하 만들기", "row": "코스", "dt": 0.06},
	{"code": "send", "stage": "보내기", "row": "", "dt": 0.0},
]


func _start(m: PrepModel, expect: Array = EXPECT, total: Variant = 2.92) -> void:
	var s := {"job": "session", "id": 7, "gen": 3, "code": "job", "stage": "세션 준비", "state": "start", "t": 0.0,
		"expect": expect, "values": {"코스": "IFAC 2026", "차": "Traxxas Slash 4x4", "드라이버": "scan31b u475", "시뮬": "실차 방식"}}
	if total != null:
		s["expect_total"] = total
	m.on_msg(s, 0.0)


func _st(m: PrepModel, code: String, row: String, now: float, state: String = "start", extra: Dictionary = {}) -> void:
	var d := {"job": "session", "id": 7, "gen": 3, "code": code, "stage": code, "row": row, "state": state, "t": now}
	d.merge(extra)
	m.on_msg(d, now)


func _names(m: PrepModel) -> Array:
	return m.rows.map(func(r): return String(r.row))


func _states(m: PrepModel) -> Array:
	return m.rows.map(func(r): return String(r.state))


func test_rows_follow_server_order_from_expect() -> void:
	var m := PrepModel.new()
	_start(m)
	eq(_names(m), ["코스", "상자", "차", "시뮬", "드라이버"], "줄 = 서버 단계의 대상, 처음 나온 차례")
	eq(_states(m), ["todo", "todo", "todo", "todo", "todo"], "처음엔 모두 남은 줄")
	eq(String(m.rows[0].value), "IFAC 2026", "일 시작의 값(아직 오지 않은 줄도)")
	eq(String(m.rows[1].value), "", "상자 수는 상자 배치 단계에서 알게 됨")
	_st(m, "release", "", 0.0)
	eq(_states(m), ["todo", "todo", "todo", "todo", "todo"], "줄 없는 단계: 바꾸지 않음")
	_st(m, "course", "코스", 0.1)
	eq(_states(m)[0], "cur", "코스 단계 = 코스 줄이 지금")
	_st(m, "boxes", "상자", 0.2, "start", {"last_dt": 0.02})
	_st(m, "boxes", "상자", 0.21, "progress", {"value": "3개"})
	eq(_states(m).slice(0, 2), ["done", "cur"], "다음 줄이 오면 앞 줄은 끝남")
	eq(String(m.rows[1].value), "3개", "줄 값은 서버가 알려 준 대로")
	_st(m, "geometry", "코스", 3.0)
	eq(_states(m).slice(0, 2), ["cur", "done"], "같은 줄이 다시 오면 다시 지금(서버가 실제로 그 일을 함)")
	_st(m, "send", "", 3.1)
	eq(_states(m)[0], "cur", "줄 없는 단계는 앞 줄이 이어짐")
	m.on_msg({"job": "session", "id": 7, "code": "job", "state": "end", "ok": true}, 3.2)
	eq(m.phase, "ok", "일 끝")
	eq(_states(m), ["done", "done", "done", "done", "done"], "끝나면 모두 끝난 줄")


func test_rows_without_record_appear_as_they_come_and_no_fill() -> void:
	var m := PrepModel.new()
	_start(m, [], null)
	eq(m.rows.size(), 0, "지난번 기록이 없으면 줄은 단계가 올 때")
	_st(m, "course", "코스", 0.1)
	_st(m, "boxes", "상자", 0.2)
	eq(_names(m), ["코스", "상자"], "온 차례대로")
	eq(m.cells().size(), 0, "칸 없음")
	near(m.fill(1.0), -1.0, 1e-6, "채움 없음(지어낸 진행률 없음)")
	near(m.expected_s(), 20.0, 1e-6, "카메라 시간: 기록이 없으면 20 s")
	check(not m.overdue(59.0) and m.overdue(60.0), "기록이 없으면 60 s에서 오래 걸림")


func test_clock_cells_follow_last_times() -> void:
	var m := PrepModel.new()
	_start(m)
	var cs := m.cells()
	eq(cs.size(), EXPECT.size(), "칸 = 단계 수")
	var s := 0.0
	for c in cs:
		s += c
	near(s, 1.0, 1e-4, "칸 폭 합 1")
	check(cs[8] > cs[7] and cs[7] > cs[3], "칸 폭은 지난번 시간에 비례(그래프 캡처 > 시뮬레이터 > 상자)")
	check(cs[2] > 0.0, "0.00 s 단계도 칸이 있음")
	near(m.fill(0.0), 0.0, 1e-6, "아직 단계 없음")
	for e in EXPECT.slice(0, 8):
		_st(m, String(e.code), String(e.row), 1.0, "start", {"last_dt": e.dt})
	var before := 0.0
	for k in 7:
		before += cs[k]
	near(m.fill(1.4), before + cs[7] * 0.5, 1e-4, "지금 칸 = 지난 시간 ÷ 지난번 시간")
	near(m.fill(9.0), before + cs[7] * 0.95, 1e-4, "0.95에서 멈춤")
	near(m.expected_s(), 2.92, 1e-6, "카메라 시간 = 지난번 준비 시간")
	check(not m.overdue(5.8) and m.overdue(5.9), "지난번 시간의 2배에서 오래 걸림")


func test_failure_names_row_reason_and_file() -> void:
	var m := PrepModel.new()
	_start(m)
	_st(m, "driver_file", "드라이버", 0.5)
	m.on_msg({"job": "session", "id": 7, "code": "job", "state": "end", "ok": false,
		"error": "[Errno 2] No such file or directory: '/home/u/f1sim_runs/p1a8/plan_u250.pt'",
		"failed": {"code": "driver_file", "stage": "드라이버 저장 파일 읽기", "row": "드라이버", "dt": 0.1}}, 0.7)
	eq(m.phase, "failed", "실패")
	eq(m.fail_word(), Copy.PREP_LOAD_FAIL, "파일을 읽는 단계 = 불러오지 못함")
	eq(m.fail_file(), "p1a8/plan_u250.pt", "까닭 안의 파일: 폴더/이름")
	eq(m.cur_row, "드라이버", "실패한 줄이 지금 줄로 남음")
	var m2 := PrepModel.new()
	_start(m2)
	_st(m2, "graph", "시뮬", 0.5)
	m2.on_msg({"job": "session", "id": 7, "code": "job", "state": "end", "ok": false, "error": "CUDA error",
		"failed": {"code": "graph", "stage": "CUDA 그래프 캡처", "row": "시뮬"}}, 0.7)
	eq(m2.fail_word(), Copy.PREP_MAKE_FAIL, "만드는 단계 = 만들지 못함")
	eq(m2.fail_file(), "", "파일 없음")
	var m3 := PrepModel.new()
	_start(m3)
	_st(m3, "sim", "시뮬", 0.5)
	m3.fail_outside("서버와 연결이 끊겼습니다", "_noreply")
	eq(m3.fail_word(), "서버 응답 없음", "연결이 끊김")


func test_other_jobs_are_ignored() -> void:
	var m := PrepModel.new()
	_start(m)
	check(not m.on_msg({"job": "download", "id": 9, "code": "fetch", "state": "start", "row": "파일"}, 0.1), "다른 일 종류")
	check(not m.on_msg({"job": "session", "id": 99, "code": "sim", "state": "start", "row": "시뮬"}, 0.1), "다른 일 번호")
	eq(m.n_started, 0, "반영 안 함")


func test_prep_view_rows_and_words() -> void:
	var v := PrepView.new()
	_root().add_child(v)
	v._build()
	v.begin(0.0)
	v.on_stage({"job": "session", "id": 1, "gen": 1, "code": "job", "state": "start", "expect": EXPECT,
		"expect_total": 2.9, "values": {"코스": "IFAC 2026"}}, 0.0)
	v.on_stage({"job": "session", "id": 1, "code": "course", "stage": "코스 지도 읽기", "row": "코스", "state": "start",
		"last_dt": 0.0}, 0.1)
	eq(v._rows_box.get_child_count(), 5, "단계 줄 다섯")
	check(v._stop.is_visible_in_tree() or v._words_wait.visible, "준비 중 낱말 '그만'")
	check(not v._retry.visible, "준비 중 주 버튼 없음")
	eq(v.focus_target(), null, "준비 중 초점 없음")
	eq(v._line_label.text, "코스 지도 읽기", "지금 칸 아래 = 서버 단계 이름")
	v.on_stage({"job": "session", "id": 1, "code": "job", "state": "end", "ok": false, "error": "파일 없음",
		"failed": {"code": "course", "stage": "코스 지도 읽기", "row": "코스"}}, 0.5)
	check(v._retry.visible and v._words_fail.visible and not v._words_wait.visible, "실패: 다시 + 뒤로")
	eq(v.focus_target(), v._retry, "실패: 초점 = 다시")
	var p: Panel = v._row_nodes["코스"]
	eq((p.get_node("H/Value") as Label).text, Copy.PREP_LOAD_FAIL, "실패 줄의 값 = 사유")
	check((p.get_node("Detail") as Control).visible, "실패 줄이 열려 까닭")
	v.queue_free()


func test_countdown_counts_skips_and_can_be_off() -> void:
	var h := Control.new()
	h.set_script(load("res://scripts/screens/live_hud.gd"))
	_root().add_child(h)
	h._build()
	var done := [0]
	h.countdown_done.connect(func(): done[0] += 1)
	Prefs.set_value("countdown", true)
	h.begin_countdown()
	check(h.counting(), "숫자를 센다")
	eq((h._count as Label).text, "3", "3부터")
	h._process(1.2)
	eq((h._count as Label).text, "2", "1 s 뒤 2")
	h._process(2.0)
	check(not h.counting() and done[0] == 1, "0에서 출발")
	check(not (h._count as Label).visible, "0에서 숫자가 사라짐")
	h.begin_countdown()
	h._go_now()                                   # Enter·Ⓐ·Space = 건너뛰기
	eq(done[0], 2, "건너뛰면 바로 출발")
	h.set_countdown_enabled(false)
	h.begin_countdown()
	check(not h.counting() and done[0] == 3, "꺼 두면 숫자 없이 출발")
	eq((h._settings_rows["countdown"] as ValueRow).value_text(), "끔", "설정 줄 값")
	Prefs.set_value("countdown", true)
	h.queue_free()
