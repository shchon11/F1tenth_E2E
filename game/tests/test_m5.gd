extends TestCase
## M5 · 4차 설계(05~10) 훈련 화면 시험(서버 없이): 목록(묶음·네 목표·도는 중/update/남은 시간·닿지 않음·지난 실행 접기·
## 비어 있음), 실행 하나(지점·조건·점수·채점 전·자세히·받는 중), 비교(켬/끔·기준), 새 훈련(띄우기 꺼짐), 메인 메뉴의 "훈련"이 켜짐.


func _mount() -> Control:
	var c := Control.new()
	c.set_script(load("res://scripts/screens/train.gd"))
	(Engine.get_main_loop() as SceneTree).root.add_child(c)
	c._build()
	return c


func _list_msg() -> Dictionary:
	return {"sources": [
		{"id": "local", "name": "이 PC", "kind": "local", "reachable": true, "runs": [
			{"name": "p1a3cr", "status": "running", "update": 60, "updates": 1000, "speed": 0.71, "stopped": 0.33, "laps_per_min": 0.11,
			 "speed_5": 0.7, "laps_per_min_5": 0.12, "eta_s": 4.0 * 3600 + 20 * 60, "envs": 768, "recipe": "p1_a3", "gpu": 0,
			 "courses": ["kr26-hall"], "course_names": ["IFAC 2026"], "checkpoints": [50],
			 "score_rows": [{"update": "scan31b_u475", "condition": "real", "clean_streak_laps": 11.09},
				{"update": 50.0, "condition": "real", "clean_streak_laps": 1.5, "best_lap_s": 9.5}],
			 "rules_rows": [{"update": "scan31b_u475", "q2_box_contacts": 4.56},
				{"update": 50.0, "sessions": 128.0, "autonomy_pct": 92.0, "q2_box_contacts": 1.58, "q3_best_lap_med_s": 8.63},
				{"update": 50.0, "car": "comp_car_map08x23", "sessions": 128.0, "autonomy_pct": 95.0, "q2_box_contacts": 0.9,
				 "q3_best_lap_med_s": 8.21}],
			 "rehit": {"50": {"rate": 0.227, "pairs": 203, "sessions": 1024}}, "lpm_trend": [[1, 0.1], [60, 0.12]]},
			{"name": "p1old", "status": "finished", "update": 100, "updates": 100, "courses": [], "course_names": [], "checkpoints": []}]},
		{"id": "ACE", "name": "ACE", "kind": "remote", "reachable": false, "read_at": 1795983724.0, "runs": [
			{"name": "p1a3", "status": "running", "update": 300, "updates": 1000, "courses": ["kr26-hall"], "course_names": ["IFAC 2026"],
			 "checkpoints": [50, 100, 150], "parent": {"name": "p1a3cr", "update": 50}, "envs": 1536,
			 "score_rows": [{"update": 100.0, "map": "ifac", "clean_streak_laps": 6.9, "best_lap_s": 8.9},
				{"update": 100.0, "map": "ifac+sensors", "clean_streak_laps": 6.5}]}]}], "pending": [],
		"baselines": [{"name": "scan31b u475", "condition": "real", "map": "kr26-hall", "clean_streak_laps": 11.09, "best_lap_s": 7.785}]}


## 4차 설계 05 + 12-01 정리: 묶음(도는 실행이 있는 묶음 먼저) · 실행 줄 = 이름 + 네 목표의 최신 값(점수가 없으면 '채점 전'
## 한 칸) / 도는 중 · update · 남은 시간 · 오른쪽 위는 코스만(닿지 않으면 + 읽음) · 닿지 않음(10). 분당 바퀴·속도·구성·자리·차 없음
func test_list_rows_values_and_unreachable_group() -> void:
	var t := _mount()
	t.visible = true
	t.cond = "rules"
	t._on_data("train_list", _list_msg())
	eq(t._btns.size(), 3, "실행 둘 + 접은 줄(점수 없는 끝난 실행 p1old)")
	var b0: Button = t._btns[0]
	eq(String((b0.get_node("Name") as Label).text), "p1a3cr", "실행 이름 그대로")
	eq(String((b0.get_node("Box") as Label).text), "1.58", "상자 접촉 = 최근 규칙 시험(기준선 줄은 뺌)")
	eq(String((b0.get_node("Rehit") as Label).text), "23 %", "또 닿음 = 1,024세션 합산 판")
	eq(String((b0.get_node("Stall") as Label).text), "8 %", "5초 넘게 멈춘 세션 = 100 - 완전 자율")
	eq(String((b0.get_node("Best") as Label).text), "8.63", "최고 랩 = Q3 최고 랩 중앙값")
	eq(String((b0.get_node("Sub") as Label).text), "도는 중  ·  u60 / 1000  ·  남은 4시간 20분", "도는 중 · update · 남은 시간")
	eq(String((t._btns[1] as Button).text), "지난 실행 1개", "고른 조건의 점수가 없는 끝난 실행은 지난 실행으로 접힘")
	var b2: Button = t._btns[2]
	eq(String((b2.get_node("Goals") as Label).text), "채점 전", "도는 실행, 점수 없음: '—' 넷 대신 한 칸")
	check(not b2.has_node("Box"), "점수 없는 줄에 빈 칸 없음")
	var group: Control = t._list.get_node("Group_ACE")
	eq(String((group.get_node("State") as Label).text), "닿지 않음", "닿지 않는 원격: 묶음 이름 옆")
	eq(t._vals.keys(), ["course", "read"], "목록 오른쪽 위 = 코스(+ 닿지 않으면 읽음)")
	t._on_focus("local", "p1a3cr")
	eq(t._vals.course.text, "IFAC 2026", "오른쪽 위 코스")
	check(not (t._vals.read.get_meta("box") as Control).visible, "닿는 묶음: 읽음 칸 없음")
	t._on_focus("ACE", "p1a3")
	check((t._vals.read.get_meta("box") as Control).visible, "닿지 않음: 오른쪽 위 읽음 시:분")
	check(not String((t._btns[2].get_node("Sub") as Label).text).contains("남은"), "닿지 않는 원격: 남은 시간 없음")
	check(Kit.word_button(t._list_words, "다시 읽기").visible, "닿지 않음: 다시 읽기")
	# 대회 차 조건(기본): car가 있는 규칙 시험 줄
	t.cond = "comp"
	t._rebuild()
	eq(String((t._btns[0].get_node("Box") as Label).text), "0.90", "대회 차: 대회 차 물리로 잰 상자 접촉")
	eq(String((t._btns[0].get_node("Rehit") as Label).text), "—", "대회 차 재접촉 판이 없으면 그 칸만 —")
	t.queue_free()


## 4차 설계 08: 실행이 하나도 없으면 묶음마다 값 줄 하나(t4) + 주 버튼 새 훈련 + 다시 읽기 · 뒤로
func test_empty_state_rows_and_primary() -> void:
	var t := _mount()
	t.visible = true
	t._show("list")
	t._on_data("train_list", {"sources": [
		{"id": "local", "name": "이 PC", "kind": "local", "reachable": true, "runs": []},
		{"id": "ACE", "name": "ACE", "kind": "remote", "reachable": false, "runs": []}], "pending": []})
	eq(t._btns.size(), 0, "실행 없음")
	check(t._empty_box.visible and not t._scroll.visible, "비어 있음 상자")
	eq((t._empty_rows["local"] as InfoRow).value_text(), "실행 없음", "이 PC 실행 없음")
	eq((t._empty_rows["ACE"] as InfoRow).value_text(), "닿지 않음", "ACE 닿지 않음")
	eq((t._empty_rows["ACE"] as InfoRow).focus_mode, Control.FOCUS_NONE, "값 줄에 초점 없음")
	eq(t.primary_button(), t._empty_new, "주 버튼 = 새 훈련")
	t._on_data("train_list", _list_msg())
	check(not t._empty_box.visible and t._scroll.visible, "실행이 오면 목록")
	t.queue_free()


## (12-01) 지난 실행(서버의 past: 짧은 시험·죽은 실행·점수 없는 실행·부모로만 쓰인 실행)은 묶음 끝의 "지난 실행 N개" 한 줄로
## 접히고, 누르면 펼침
func test_trial_runs_fold_and_expand() -> void:
	var t := _mount()
	t.visible = true
	t._show("list")
	t.cond = "rules"
	var msg := _list_msg()
	var ace: Array = msg.sources[1].runs
	ace.append({"name": "t7_next_full", "status": "stopped", "update": 235, "updates": 260, "trial": true, "past": true})
	ace.append({"name": "p1a3_keep", "status": "stopped", "update": 160, "updates": 400, "past": true})
	ace.append({"name": "bis4_curr_safe", "status": "stopped", "update": 33, "updates": 40, "past": true})
	ace.append({"name": "p1a4", "status": "stopped", "update": 190, "updates": 1000, "past": false})
	t._on_data("train_list", msg)
	var nm := func(b): return String((b.get_node("Name") as Label).text) if b.has_node("Name") else String(b.text)
	var names: Array = t._btns.map(nm)
	eq(names, ["p1a3cr", "지난 실행 1개", "p1a3", "지난 실행 4개"], "지난 실행(서버 past + 고른 조건 점수 없는 끝난 실행)은 묶음 끝 한 줄")
	t.toggle_fold("ACE")
	names = t._btns.map(nm)
	eq(names, ["p1a3cr", "지난 실행 1개", "p1a3", "지난 실행 4개", "t7_next_full", "p1a3_keep", "bis4_curr_safe", "p1a4"], "누르면 그 아래에 펼침")
	eq(t.focused, {"source": "ACE", "name": "", "fold": true}, "펼친 뒤에도 접은 줄에 머묾")
	eq(t._vals.course.text, "—", "접은 줄은 실행 값 없음")
	t.toggle_fold("ACE")
	eq(t._btns.size(), 4, "다시 누르면 접힘")
	t.queue_free()


func test_eta_format() -> void:
	var T: GDScript = load("res://scripts/screens/train.gd")
	eq(T.fmt_eta(19.4 * 3600), "19시간", "10시간 이상: 시간만")
	eq(T.fmt_eta(4 * 3600 + 20 * 60), "4시간 20분", "그 아래: 시간 분")
	eq(T.fmt_eta(35 * 60), "35분", "1시간 아래: 분")
	eq(T.fmt_eta(null), "—", "모름")
	eq(T.cond_key({"map": "ifac"}), "real", "ifac = 실차 방식")
	eq(T.cond_key({"map": "ifac+sensors"}), "real+sensors", "ifac+sensors = 실차 방식 + 센서")
	eq(T.CONDS.keys()[0], "comp", "조건 첫째(기본) = 대회 차")
	eq(T.CONDS["rules"], "규칙 시험 · 기본 차", "기본 차로 잰 예전 점수는 따로")


## 4차 설계 06 + 규칙 기준(11-30 PM): 지점·조건·점수 넷(상자 접촉 · 닿은 뒤 다음 만남에 또 닿음 · 5초 넘게 멈춘 세션 · 최고 랩;
## 채점이 없으면 —), 달려 보기 = 등록 요청, 받는 중(09)
func test_run_page_checkpoint_scores_and_fetch() -> void:
	var t := _mount()
	t.visible = true
	t.cond = "rules"
	t._on_data("train_list", _list_msg())
	t._open_run("local", "p1a3cr")
	eq(t.page, "run", "실행 하나")
	var ser := {"update": [], "speed": [], "laps_per_min": [], "stopped": []}
	for u in range(1, 121):
		ser.update.append(u); ser.speed.append(0.5 + u * 0.01); ser.laps_per_min.append(u * 0.02); ser.stopped.append(0.3)
	t._on_data("train_run", {"source": "local", "run": {"name": "p1a3cr", "question": "질문: 덜 박는가", "update": 120,
		"updates": 1000, "status": "running", "series": ser, "checkpoint_files": [{"update": 50}, {"update": 100}, {"update": 150}],
		"scores": {"columns": ["update", "condition", "clean_streak_laps"], "rows": [
			{"update": 100.0, "condition": "real", "clean_streak_laps": 4.25, "best_lap_s": 7.91}]},
		"rules_rows": [{"update": 100.0, "sessions": 128.0, "autonomy_pct": 91.0, "q2_box_contacts": 2.41, "q3_best_lap_med_s": 8.54}],
		"rehit": {"100": {"rate": 0.283, "pairs": 53, "sessions": 1024}, "50": {"rate": 0.3, "pairs": 400, "sessions": 128}},
		"extra_rows": [{"update": 100.0, "map": "ifac", "box_contacts": 0.84, "stall5_pct": 10.2}]},
		"baselines": [{"name": "scan31b u475", "condition": "rules", "box": 4.56, "stall": 2.0, "best": 7.72}]})
	check(t._q.text.contains("자리 이 PC") and t._q.text.ends_with("질문  덜 박는가"), "자세히 = 자리 · 질문(로그 첫 줄)")
	check(not t._q.visible, "자세히는 누르기 전에는 숨김")
	Kit.word_button(t._run_words, "자세히").pressed.emit()
	check(t._q.visible, "자세히: 누르면 보임")
	eq(t._run_vals.keys(), ["course", "eta"], "오른쪽 위 = 코스 · 남은 시간만")
	eq(t._run_rows.ck.value_text(), "u100", "지점 = 고른 조건의 가장 최근 채점 지점(u150은 채점 전): 왼쪽과 그래프가 같은 값")
	eq(t._run_rows.cond.value_text(), "규칙 시험 · 기본 차", "조건 = 규칙 시험 · 기본 차")
	eq(t._run_rows.box.value_text(), "2.41", "상자 접촉 = Q2 세션당")
	eq(t._run_rows.rehit.value_text(), "28.3 %", "재접촉 = 1,024세션 합산 판")
	check(t._run_rows.rehit._value.has_theme_color_override("font_color"), "쌍이 적으면(53) 흐리게")
	eq(t._run_rows.stall.value_text(), "9 %", "5초 넘게 멈춘 세션 = 100 - 완전 자율")
	eq(t._run_rows.best.value_text(), "8.54 s", "최고 랩 = Q3 최고 랩 중앙값")
	t._run_step("cond", 1)
	eq(t._run_rows.cond.value_text(), "평소 시험 · 기본 차", "조건 바꿈")
	eq(t._run_rows.box.value_text(), "0.84", "120 s: 덧붙임 표의 상자 접촉")
	eq(t._run_rows.stall.value_text(), "10 %", "120 s: 5초 넘게 멈춘 세션")
	eq(t._run_rows.best.value_text(), "7.91 s", "120 s: 최고 랩")
	t._step_ck(-1)
	eq(t._run_rows.ck.value_text(), "u50", "지점 옮기기")
	check(t._run_rows.none.visible and not t._run_rows.box.visible, "채점 없는 지점: '—' 넷 대신 흐린 '채점 전' 한 줄")
	check(not t._go.disabled, "채점 없는 지점도 달려 보기")
	t._run_step("cond", -1)
	t._run_step("cond", -1)
	eq(t._run_rows.cond.value_text(), "규칙 시험 · 대회 차", "대회 차")
	eq(t._run_rows.ck.value_text(), "u150", "그 조건의 채점이 없으면 가장 최근 지점")
	check(t._run_rows.none.visible, "대회 차 물리 점수가 없는 실행: 채점 전")
	t._run_step("cond", 1)
	check(Kit.word_button(t._run_words, "멈춤").visible, "이 PC의 도는 실행: 멈춤")
	t._on_stop()
	check(Kit.word_button(t._run_words, "멈춤").text.contains("p1a3cr"), "멈춤 확인: 실행 이름을 보임")
	# 원격(닿지 않음): 받아 둔 지점만 달려 보기
	t._open_run("ACE", "p1a3")
	check(t._go.disabled, "닿지 않고 받아 둔 것 없음: 꺼짐")
	check(not Kit.word_button(t._run_words, "멈춤").visible, "원격 실행: 멈춤 없음")
	t.sources[1].reachable = true
	t._on_go()
	check(t._wait_box.visible, "받는 중: 버튼이 진행 표시로")
	t._on_stage({"job": "download", "code": "fetch", "state": "progress", "ratio": 0.62, "note": "3.2 / 5.1 MB"})
	eq(t._wait_r.text, "3.2 / 5.1 MB", "받은 바이트")
	near(float(t.fetch.ratio), 0.62, 1e-6, "아래 변 흰 선 비율")
	t._back()
	check(not t._wait_box.visible and t.page == "run", "Esc = 받기를 그만둠(화면은 그대로)")
	t.queue_free()


## 4차 설계 07: 처음 켜진 실행 = 온 실행과 그 부모(같은 코스), 켬 / 끔, 기준 바꾸기는 설정에 남음
func test_compare_rows_and_toggle() -> void:
	var t := _mount()
	t.visible = true
	t._on_data("train_list", _list_msg())
	t.cond = "real"
	t._open_compare("ACE", "p1a3")
	eq(t.page, "compare", "비교")
	check(t.compare_on.has("ACE:p1a3") and t.compare_on.has("local:p1a3cr"), "온 실행과 그 부모가 켜짐")
	eq((t._cmp_list.get_child_count()), 2, "채점이 있는 실행 둘")
	t._toggle_compare("local:p1a3cr")
	check(not t.compare_on.has("local:p1a3cr"), "끔")
	var before: String = t.base_name
	t._cmp_step("base", 1)
	check(t.base_name != before and String(Prefs.get_value("train_baseline", "")) == t.base_name, "기준은 설정에 남음")
	t._cmp_step("base", -1)
	t._back()
	eq(t.page, "list", "뒤로")
	t.queue_free()


func test_new_run_launch_disabled() -> void:
	var t := _mount()
	t.visible = true
	t._open_new()
	t._on_data("train_new", {"courses": [{"id": "kr26-hall", "name": "IFAC 2026"}, {"id": "iv2024", "name": "IV 2024"}],
		"recipes": [{"id": "p1_base"}, {"id": "p1_a3"}], "inits": [{"id": "", "name": "없음"}, {"id": "local:p1a3cr:50", "name": "p1a3cr u50"}],
		"wheres": [{"id": "local:0", "name": "이 PC GPU 0", "kind": "local", "source": "local", "gpu": 0}]})
	check(t._launch.disabled, "띄우기는 꺼져 있음(명령만)")
	eq(t._new_rows.recipe.value_text(), "p1_a3", "구성 기본")
	t._new_step("init", 1)
	eq(t._new_rows.init.value_text(), "p1a3cr u50", "이어 받을 체크포인트")
	t._open_courses()
	eq(t.page, "new_courses", "코스 고르기")
	t._toggle_course("kr26-hall", t._course_rows.get_child(0))
	t._toggle_course("iv2024", t._course_rows.get_child(1))
	t._back()
	eq(t._new_rows.courses.value_text(), "2개", "여러 코스 = 기반")
	t._on_data("train_command", {"command": "echo x", "display": "echo x", "mode": "기반", "world": "새로 만듦"})
	eq(t._new_vals.mode.text, "기반", "방식")
	eq(t._cmd_label.text, "echo x", "명령을 보여 줌")
	t.queue_free()


func test_menu_training_enabled() -> void:
	var m: Control = load("res://scenes/screens/main_menu.tscn").instantiate()
	(Engine.get_main_loop() as SceneTree).root.add_child(m)
	check(not (m.get_node("Menu/Training") as Button).disabled, "메인 메뉴의 훈련이 켜짐")
	m.queue_free()


func test_fleet_view_instances_and_styles() -> void:
	var f := FleetView.new()
	(Engine.get_main_loop() as SceneTree).root.add_child(f)
	var x := PackedFloat32Array([0.0, 1.0, 2.0])
	var y := PackedFloat32Array([0.0, 0.0, 0.0])
	var yaw := PackedFloat32Array([0.0, 0.5, 1.0])
	var ids := PackedInt32Array([0, 1, 2])
	f.push(x, y, yaw, ids, 0.1)
	eq(f.count, 3, "차 셋")
	eq(f._mmi.multimesh.instance_count, 3, "인스턴스 셋(한 번에 그림)")
	eq(f._mmi.multimesh.buffer.size(), 3 * 16, "변환 12 + 값 4")
	eq(f._trail.multimesh.instance_count, 3 * FleetView.SEGS, "꼬리 토막: 차마다 SEGS개")
	f._t_cur -= 10.0                      # 묶음 사이 시간이 다 지난 것으로(이어 그리기 끝 = 다음 묶음의 출발)
	f.push(PackedFloat32Array([0.1, 1.1, 2.1]), y, yaw, ids, 0.1, 1)
	var b := f._mmi.multimesh.buffer
	check(absf(b[12] - 0.1) < 1e-5 and absf(b[13]) < 1e-5, "차 0: 다음 묶음까지 앞으로 0.1 m(차 틀)")
	eq(b[16 + 15], 0.0, "대표 차(1)는 실루엣을 그리지 않음(진짜 모형)")
	check(absf(b[15] - FleetView.ALPHA_CAR) < 1e-6, "다른 차는 아주 옅게")
	f._t_cur -= 10.0
	f.push(PackedFloat32Array([0.2, 1.2, 2.2]), y, yaw, ids, 0.1)
	var tb := f._trail.multimesh.buffer
	eq(tb[16 * 0 + 13], 1.0, "꼬리 0(이번 구간) 켬")
	eq(tb[16 * 1 + 13], 1.0, "꼬리 1(지난 구간) 켬")
	eq(tb[16 * 3 + 13], 0.0, "아직 없는 구간은 끔")
	# 판이 새로 시작해 크게 뛴 차는 이어 그리지 않고 바로 옮기고 꼬리를 지움
	f._t_cur -= 10.0
	f.push(PackedFloat32Array([0.3, 9.0, 2.3]), y, yaw, ids, 0.1)
	eq((f._sx[0] as PackedFloat32Array)[1], 9.0, "1.5 m 넘게 뛴 차는 바로 그 자리")
	tb = f._trail.multimesh.buffer
	var off := 0
	for k in FleetView.SEGS:
		off += int(tb[16 * (FleetView.SEGS + k) + 13])
	eq(off, 0, "뛴 차의 꼬리는 모두 끔")
	f.set_style("cars")
	check(not f._trail.visible, "실루엣만")
	f.queue_free()


## (M6-S) 실루엣 = 대표 차 3D 모형의 바닥 외곽: 모형 메시를 직접 재서 맞추고, 셰이더의 크기·가운데가 그 값
func test_fleet_silhouette_matches_model() -> void:
	var cv: Node3D = load("res://scripts/race/car_view.gd").new()
	cv._ready()                               # 대표 차를 그리는 그 노드(모형 + 바퀴 + 차체 나눔)를 만든다
	cv.set_state({"x": 0.0, "y": 0.0, "yaw": 0.0, "steer": 0.0})
	# 차(CarView 원점 = 무게중심) 아래 보이는 메시 전부의 외곽: 부모에서 내려오며 변환을 곱함(트리 밖이라 global 없이)
	var lo := Vector2(INF, INF)
	var hi := Vector2(-INF, -INF)
	var stack: Array = [[cv, Transform3D()]]
	var meshes := 0
	while not stack.is_empty():
		var it: Array = stack.pop_back()
		var n: Node = it[0]
		var tf: Transform3D = it[1]
		if n is Node3D and not (n as Node3D).visible:
			continue                            # 숨은 바퀴 흐림 사본
		if n is MeshInstance3D:
			meshes += 1
			var a := (n as MeshInstance3D).mesh.get_aabb()
			for i in 8:
				var p := tf * a.get_endpoint(i)
				lo = lo.min(Vector2(p.x, -p.z))
				hi = hi.max(Vector2(p.x, -p.z))
		for c in n.get_children():
			stack.append([c, tf * (c as Node3D).transform if c is Node3D else tf])
	check(meshes > 10, "모형 메시를 읽음 (%d개)" % meshes)
	var f := FleetView.new()
	f._ensure()
	var ft: Rect2 = f.foot
	check(ft.position.distance_to(lo) < 0.002 and ft.end.distance_to(hi) < 0.002,
		"실루엣 외곽 = 모형 외곽 (%s vs %s ~ %s)" % [ft, lo, hi])
	check(absf(ft.size.x - 0.556) < 0.01 and absf(ft.size.y - 0.341) < 0.01, "길이 0.556 · 폭 0.341 m (%s)" % ft.size)
	check(absf(ft.size.x - 0.58) > 0.02, "묶음 머리의 0.58 × 0.31(충돌 상자)이 아님")
	var hc: Vector2 = f._mat.get_shader_parameter("half_car")
	var cc: Vector2 = f._mat.get_shader_parameter("center")
	check(hc.distance_to(ft.size * 0.5) < 1e-5, "셰이더 반 크기 = 외곽 절반")
	check(absf(cc.x - ft.get_center().x) < 1e-5 and cc.x > 0.02, "외곽 가운데는 무게중심보다 앞(%.3f m)" % cc.x)
	var q: Vector2 = f._mat.get_shader_parameter("quad")
	check(q.x > ft.size.x and q.y > ft.size.y, "그리는 사각형은 외곽 + 여백(안티에일리어싱 자리)")
	check(float(f._mat.get_shader_parameter("radius")) > 0.0, "모서리 둥긂 유지")
	f.free()
	cv.free()
