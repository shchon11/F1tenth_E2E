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
	eq(String((b0.get_node("Sub") as Label).text), "%s  ·  u60 / 1000  ·  %s" % [Copy.RUN_RUNNING, Copy.TRAIN_LEFT % "4시간 20분"], "도는 중 · update · 남은 시간")
	eq(String((t._btns[2] as Button).text), Copy.TRAIN_OLDER_N % 1, "고른 조건의 점수가 없는 끝난 실행은 이전 학습으로 접힘(맨 아래)")
	var b2: Button = t._btns[1]
	eq(String((b2.get_node("Goals") as Label).text), Copy.TRAIN_UNSCORED, "도는 실행, 점수 없음: '—' 넷 대신 한 칸")
	check(not b2.has_node("Box"), "점수 없는 줄에 빈 칸 없음")
	var group: Control = t._list.get_node("Group_ACE")
	eq(String((group.get_node("State") as Label).text), Copy.TRAIN_UNREACHABLE, "닿지 않는 원격: 묶음 이름 옆")
	eq(t._vals.keys(), ["course", "read"], "목록 오른쪽 위 = 코스(+ 닿지 않으면 읽음)")
	t._on_focus("local", "p1a3cr")
	eq(t._vals.course.text, "IFAC 2026", "오른쪽 위 코스")
	check(not (t._vals.read.get_meta("box") as Control).visible, "닿는 묶음: 읽음 칸 없음")
	t._on_focus("ACE", "p1a3")
	check((t._vals.read.get_meta("box") as Control).visible, "닿지 않음: 오른쪽 위 읽음 시:분")
	check(not String((t._btns[1].get_node("Sub") as Label).text).contains(Copy.TRAIN_LEFT % ""), "닿지 않는 원격: 남은 시간 없음")
	check(Kit.word_button(t._list_words, Copy.TRAIN_REFRESH).visible, "닿지 않음: 다시 읽기")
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
	eq((t._empty_rows["local"] as InfoRow).value_text(), Copy.TRAIN_NO_RUNS, "이 PC 학습 없음")
	eq((t._empty_rows["ACE"] as InfoRow).value_text(), Copy.TRAIN_UNREACHABLE, "ACE 연결 안 됨")
	eq((t._empty_rows["ACE"] as InfoRow).focus_mode, Control.FOCUS_NONE, "값 줄에 초점 없음")
	eq(t.primary_button(), t._empty_new, "주 버튼 = 새 훈련")
	t._on_data("train_list", _list_msg())
	check(not t._empty_box.visible and t._scroll.visible, "실행이 오면 목록")
	t.queue_free()


## (12-01) 지난 실행(서버의 past: 짧은 시험·죽은 실행·점수 없는 실행·부모로만 쓰인 실행)은 모든 묶음을 합쳐 목록 맨 아래
## "이전 학습 N개" 한 줄로 접히고(서버 묶음이 모두 위, 책임자 12-01), 누르면 그 아래에 묶음별로 펼침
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
	eq(names, ["p1a3cr", "p1a3", Copy.TRAIN_OLDER_N % 5], "도는 묶음 실행이 모두 위, 이전 학습(모든 묶음 합쳐)은 맨 아래 한 줄")
	var kids: Array = t._list.get_children().map(func(c): return String(c.name))
	check(kids.find("Fold_" + t.PAST) == kids.size() - 1, "이전 학습 줄이 목록의 마지막: %s" % [kids])
	check(t._btns[0] == t.get_viewport().gui_get_focus_owner() or t.focused.get("name", "") == "p1a3cr", "처음 초점 = 맨 위 실행")
	t.toggle_fold()
	names = t._btns.map(nm)
	eq(names.slice(0, 3), ["p1a3cr", "p1a3", Copy.TRAIN_OLDER_N % 5], "펼쳐도 위는 그대로")
	eq(names.slice(3).size(), 5, "그 아래에 지난 실행 다섯")
	check(names.slice(3).has("t7_next_full") and names.slice(3).has("p1a4"), "ACE의 지난 실행이 펼침 아래에: %s" % [names])
	check(t._list.has_node("Past_ACE"), "펼침 안은 묶음 이름 아래")
	t.toggle_fold()
	eq(t._btns.size(), 3, "다시 누르면 접힘")
	t.queue_free()


## (12-01 책임자) 이전 학습 줄을 눌러 펼치고 접어도 고른 학습·오른쪽 그래프·겹친 선은 그대로(마우스 누름 = pressed, Enter = ui_accept)
func test_fold_keeps_selection_and_graph() -> void:
	var t := _mount()
	t.visible = true
	t._show("list")
	t.cond = "rules"
	var msg := _list_msg()
	(msg.sources[1].runs as Array).append({"name": "t7_old", "status": "stopped", "update": 235, "updates": 260, "past": true})
	t._on_data("train_list", msg)
	t._on_focus("ACE", "p1a3")
	var sel: Dictionary = t.focused.duplicate()
	var course_txt: String = t._vals.course.text
	t.toggle_overlay("ACE", "p1a3cr")
	var ov: Array = t.overlay_keys.duplicate()
	check(not ov.is_empty(), "겹친 선 하나")
	var fold: Button = t._list.get_node("Fold_" + t.PAST)
	fold.focus_entered.emit()                      # 마우스로 누르면 초점이 먼저 옴
	fold.pressed.emit()
	eq(t.focused, sel, "펼침(마우스): 고른 학습 그대로")
	eq(t._vals.course.text, course_txt, "오른쪽 값 그대로")
	check(t._key() == "ACE:p1a3", "오른쪽 그래프의 열쇠 그대로")
	eq(t.overlay_keys, ov, "겹친 선 그대로")
	fold = t._list.get_node("Fold_" + t.PAST)
	eq(t._btns.size(), 5, "펼쳐짐(이 PC p1old + ACE t7_old)")
	# Enter: 초점이 이전 학습 줄에 있을 때 ui_accept -> pressed(접힘), 고른 학습은 그대로
	fold.pressed.emit()
	eq(t._btns.size(), 3, "Enter로 접힘")
	eq(t.focused, sel, "접음(Enter): 고른 학습 그대로")
	check(t._key() == "ACE:p1a3", "그래프 그대로")
	eq(t.overlay_keys, ov, "겹친 선 그대로(접음)")
	check(t._fold_has_focus, "초점은 이전 학습 줄에 머묾")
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
	eq(T.CONDS["rules"], Copy.COND_RULES, "기본 차로 잰 예전 점수는 따로")


## (12-01) 대회 차 열: 고친 저속 조향 판(차 표시 _lowv..)이 있으면 그 판만, 없으면 대회 차 판 모두. 기본 차 열은 그대로
func test_comp_prefers_fixed_low_speed_rows() -> void:
	var T: GDScript = load("res://scripts/screens/train.gd")
	var rows := [{"update": 200.0, "car": "", "q2_box_contacts": 3.3, "autonomy_pct": 88.0},
		{"update": 250.0, "car": "comp_car_map08x23", "q2_box_contacts": 3.51, "autonomy_pct": 88.0, "q3_best_lap_med_s": 8.35},
		{"update": 300.0, "car": "comp_car_map08x23_lowv05", "q2_box_contacts": 1.49, "autonomy_pct": 98.0, "q3_best_lap_med_s": 8.05},
		{"update": "p1n1_u300", "car": "comp_car_map08x23_lowv05", "q2_box_contacts": 9.9}]
	var s: Array = T.scores_of({"rules_rows": rows}, "comp")
	eq(s.size(), 1, "저속 조향 판만")
	eq(int(s[0].u), 300, "그 지점")
	eq(String(s[0].car), "comp_car_map08x23_lowv05", "차 표시")
	eq(float(T.latest({"rules_rows": rows}, "comp").box), 1.49, "열 값 = 저속 조향 판")
	var old: Array = T.scores_of({"rules_rows": rows.slice(0, 2)}, "comp")
	eq(old.size(), 1, "저속 조향 판이 없으면 대회 차 판")
	eq(int(old[0].u), 250, "그 지점")
	eq((T.scores_of({"rules_rows": rows}, "rules") as Array).size(), 1, "기본 차 열은 그대로")


## (12-01 밤) 대회 차 열: 한 추종기의 판만 -- 시험 기본(MAP + 고친 저속 조향, _lowv..) 판이 있으면 그 판만, 없으면 계획 추종 판(_track),
## 그것도 없으면 대회 차 판 모두
func test_comp_one_follower_rows() -> void:
	var T: GDScript = load("res://scripts/screens/train.gd")
	var rows := [{"update": 250.0, "car": "comp_car_map08x23", "q2_box_contacts": 3.51, "autonomy_pct": 88.0},
		{"update": 300.0, "car": "comp_car_map08x23_lowv05", "q2_box_contacts": 1.49, "autonomy_pct": 98.0, "q3_best_lap_med_s": 8.05},
		{"update": 300.0, "car": "comp_car_map08x23_track", "q2_box_contacts": 0.8, "autonomy_pct": 99.0, "q3_best_lap_med_s": 7.9},
		{"update": 350.0, "car": "comp_car_map08x23_track", "q2_box_contacts": 0.6, "autonomy_pct": 99.0, "q3_best_lap_med_s": 7.8}]
	var s: Array = T.scores_of({"rules_rows": rows}, "comp")
	eq(s.size(), 1, "시험 기본(MAP 저속 조향) 판만")
	eq(String(s[0].car), "comp_car_map08x23_lowv05", "차 표시")
	var tr: Array = T.scores_of({"rules_rows": [rows[0], rows[2], rows[3]]}, "comp")
	eq(tr.size(), 2, "저속 조향 MAP 판이 없으면 계획 추종 판만")
	for x in tr:
		eq(String(x.car), "comp_car_map08x23_track", "차 표시")
	eq(float(T.latest({"rules_rows": [rows[0], rows[2], rows[3]]}, "comp").box), 0.6, "열 값 = 그 판의 가장 최근")


## (12-01) 오른쪽(고른 실행): 지점(기본 = 고른 조건의 가장 최근 채점 지점) + 그 지점의 점수 넷(없으면 '채점 전'), ←/→·‹ ›·그래프
## 누름으로 지점, 자세히 = 그림 자리에 구성 · 자리 · 질문, 달려 보기 = 고른 지점을 등록(원격은 받는 중), Esc = 받기를 그만둠
func test_list_side_scores_checkpoint_and_fetch() -> void:
	var t := _mount()
	t.visible = true
	t.cond = "rules"
	t._on_data("train_list", _list_msg())
	t._on_focus("local", "p1a3cr")
	check(t._side.visible, "실행을 고르면 오른쪽에 그 실행")
	t._on_data("train_run", {"source": "local", "run": {"name": "p1a3cr", "question": "질문: 덜 박는가", "update": 120,
		"updates": 1000, "status": "running", "recipe": "p1_a3", "checkpoint_files": [{"update": 50}, {"update": 100}, {"update": 150}],
		"rules_rows": [{"update": 100.0, "sessions": 128.0, "autonomy_pct": 91.0, "q2_box_contacts": 2.41, "q3_best_lap_med_s": 8.54}]}})
	eq(t._ck_val.text, "u50", "지점 = 고른 조건의 가장 최근 채점 지점(목록 값의 규칙 시험 u50; u150은 채점 전)")
	eq(t._stat_vals[0].text, "1.58", "상자 접촉 = 그 지점의 Q2 세션당")
	eq(t._stat_vals[2].text, "8 %", "5초 넘게 멈춘 세션 = 100 - 완전 자율")
	eq(t._stat_vals[3].text, "8.63 s", "최고 랩 = Q3 최고 랩 중앙값")
	t._step_ck(1)
	eq(t._ck_val.text, "u100", "→ = 다음 지점")
	check(t._none.visible and not (t._stat_boxes[0] as Control).visible, "그 조건의 점수가 없는 지점: 흐린 '채점 전' 한 칸")
	t._pick_ck(150)
	eq(t.ck_u, 150, "그래프를 누름 = 그 지점")
	t._pick_ck(77)
	eq(t.ck_u, 150, "지점이 아닌 업데이트는 고르지 않음")
	t._on_data("train_list", _list_msg())
	eq(t.ck_u, 150, "30 s마다 목록을 다시 읽어도 고른 지점 그대로")
	check(not t._more.visible and t.graphs.visible, "자세히는 누르기 전에는 숨김")
	Kit.word_button(t._side_words, Copy.TRAIN_DETAILS).pressed.emit()
	check(t._more.visible and not t.graphs.visible, "자세히 = 그림 자리에")
	check(t._more.text.contains(Copy.DETAIL_RECIPE + " p1_a3") and t._more.text.contains(Copy.DETAIL_PLACE + " 이 PC")
		and t._more.text.ends_with(Copy.DETAIL_QUESTION + "  덜 박는가"),
		"상세 정보 = 구성 · 위치 · 질문: %s" % t._more.text)
	check(Kit.word_button(t._side_words, Copy.TRAIN_STOP).visible, "이 PC의 도는 실행: 멈춤")
	t._on_stop()
	check(Kit.word_button(t._side_words, Copy.TRAIN_STOP).text.contains("p1a3cr"), "멈춤 확인: 실행 이름을 보임")
	check(not t._watch_btn.disabled, "도는 실행: 관전")
	# 원격(닿지 않음): 관전 꺼짐, 받아 둔 지점만 달려 보기
	t._on_focus("ACE", "p1a3")
	check(not t._more.visible, "다른 실행: 자세히 접힘")
	check(t._watch_btn.disabled, "닿지 않는 원격: 관전 꺼짐")
	check(Kit.word_button(t._side_words, Copy.TRAIN_TRY).disabled, "닿지 않고 받아 둔 것 없음: 달려 보기 꺼짐")
	check(not Kit.word_button(t._side_words, Copy.TRAIN_STOP).visible, "원격 실행: 멈춤 없음")
	t.sources[1].reachable = true
	t._refresh_side()
	t._on_go()
	var gw: WaitMark = t.go_wait
	eq(gw.word, "받는 중", "받는 중: 낱말 자리의 기다림 표시(WaitMark)")
	check(gw.is_waiting() and not gw.is_shown(), "0.3 s 전에는 보이지 않음")
	gw.tick(gw.t0 + 0.35)
	check(gw.is_shown() and Kit.word_button(t._side_words, Copy.TRAIN_TRY).modulate.a < 0.01, "0.3 s 뒤 낱말 자리에 나타남(낱말은 가림)")
	t._on_stage({"job": "download", "code": "fetch", "state": "progress", "ratio": 0.62, "note": "3.2 / 5.1 MB"})
	eq(gw.values_text(), "3.2 / 5.1 MB", "받은 바이트(서버 값 그대로)")
	near(gw.ratio, 3.2 / 5.1, 1e-4, "선 = 받은 바이트 ÷ 전체")
	near(float(t.fetch.ratio), 0.62, 1e-6, "서버 비율")
	check(t.handle_cancel() and t.page == "list" and t.fetch.is_empty(), "Esc = 받기를 그만둠(화면은 그대로)")
	check(not gw.is_shown() and Kit.word_button(t._side_words, Copy.TRAIN_TRY).modulate.a > 0.99, "그만두면 표시가 곧바로 사라짐")
	eq(Kit.word_button(t._side_words, Copy.TRAIN_TRY).text, Copy.TRAIN_TRY, "그만둔 뒤 낱말 그대로")
	t._cond_step(-1)
	eq(t.cond, "comp", "조건 줄: 목록 아래")
	eq(t._cond_row.value_text(), Copy.COND_COMP, "조건 이름")
	t.queue_free()


## (12-01) 추이 그림: 업데이트마다 학습 값(최근 5 업데이트 평균 선), 랩 시간 보상 실행이면 깨끗한 랩 시간(굵은 선) + 분당 바퀴 /
## 분당 접촉 + 깨끗한 랩 %(옅은 선), 채점 최고 랩 = 같은 s 축의 점. 올림 = 그 업데이트 값만 보임, 누름 = 가장 가까운 지점
func test_trend_graphs_series_hover_and_pick() -> void:
	var g := TrendGraphs.new()
	(Engine.get_main_loop() as SceneTree).root.add_child(g)
	g.size = Vector2(1100, 760)
	var tr := {"update": [], "laps_per_min": [], "speed": [], "contacts_per_min": [], "stopped": []}
	for u in range(301, 321):
		tr.update.append(u); tr.laps_per_min.append(3.0 + u * 0.001); tr.speed.append(2.5); tr.contacts_per_min.append(null if u == 305 else 0.9)
		tr.stopped.append(0.01)
	var par := {"update": [1, 2, 300, 301], "laps_per_min": [1.0, 1.0, 2.0, 9.0], "speed": [1.0, 1.0, 2.0, 9.0],
		"contacts_per_min": [1.0, 1.0, 1.0, 1.0], "stopped": [0.1, 0.1, 0.1, 0.1]}
	g.set_run(tr, par, 300, [], [150, 300, 320], 300, 320, 1000, true)
	eq(String(g.specs()[0][0]), Copy.G_LAPS_PER_MIN, "예전 보상 실행: 분당 바퀴")
	eq(g.specs().size(), 4, "그림 넷")
	var pp := TrendGraphs.points(par, "laps_per_min", 1.0, 300)
	eq(pp.size(), 3, "부모 구간 = 갈라진 지점(u300)까지")
	var op := TrendGraphs.points(tr, "contacts_per_min", 1.0)
	check(op[4] == null and op[5] != null, "빈 값(u305)은 선을 끊음")
	near((TrendGraphs.points(tr, "laps_per_min", 1.0)[4] as Vector2).y, (3.301 + 3.302 + 3.303 + 3.304 + 3.305) / 5.0, 1e-6,
		"선 = 최근 5 업데이트 평균")
	tr["lap_clean_time_med"] = []
	tr["lap_clean_share"] = []
	for u in range(301, 321):
		tr.lap_clean_time_med.append(null if u < 304 else 15.0 - u * 0.01)
		tr.lap_clean_share.append(null if u < 304 else 0.95)
	g.set_run(tr, par, 300, [{"u": 320, "best": 8.3}], [150, 300, 320], 300, 320, 1000, false)
	var sp: Array = g.specs()
	eq(String(sp[0][0]), Copy.G_CLEAN_TIME, "랩 시간 보상 실행: 깨끗한 랩 시간 + 분당 바퀴")
	check(bool(sp[0][2]) and not bool(sp[0][1][0][3]), "첫 그림의 점 = 채점 최고 랩(같은 s 축), 모두 아래가 작은 값(12-01)")
	eq(String(sp[2][1][1][0]), "lap_clean_share", "접촉 그림에 깨끗한 랩 몫")
	eq(TrendGraphs.raw_at(tr, "speed", 310), 2.5, "올려 둔 자리의 값 = 그 업데이트 그대로")
	# 올림: 값만 보임(고른 지점 그대로), 누름: 가장 가까운 지점
	var picks: Array = []
	g.picked.connect(func(u): picks.append(u))
	var mm := InputEventMouseMotion.new()
	mm.position = Vector2(g.x_of(200.0), 100)
	g._gui_input(mm)
	eq(g.hover_u, 200, "올린 자리의 업데이트")
	eq(g.sel_u, 300, "올림만으로 고른 지점 그대로")
	eq(picks.size(), 0, "올림만으로 고르지 않음")
	var mb := InputEventMouseButton.new()
	mb.button_index = MOUSE_BUTTON_LEFT
	mb.pressed = true
	mb.position = Vector2(g.x_of(140.0), 100)
	g._gui_input(mb)
	eq(picks, [150], "누름 = 가장 가까운 지점(u150)")
	g.queue_free()


## 관전 시험용 장면(서버·렌더러 없이): train.gd가 쓰는 world의 부품만 기록
func _fake_world() -> Node3D:
	var gs := GDScript.new()
	gs.source_code = """extends Node3D
class Rec:
	extends RefCounted
	var visible := false
	var calls: Array = []
	func set_plan(p): calls.append(["plan", p])
	func setup(b): calls.append(["setup", b])
	func set_poses(a, b, c = []): calls.append(["poses", a])
	func set_state(d): calls.append(["state", d])
	func push(d, t, s): calls.append(["push", d, t])
var plan_view := Rec.new()
var boxes_view := Rec.new()
var car_view := Rec.new()
var cam := Camera3D.new()
var fx: Array = []
func contact_fx(x, y, hard): fx.append([x, y, hard])
"""
	gs.reload()
	var w := Node3D.new()
	w.set_script(gs)
	return w


func _fleet_msg(rep: int, seq: int, flags: Array, xs: Array = []) -> Dictionary:
	var n := flags.size()
	var x := PackedFloat32Array()
	var y := PackedFloat32Array()
	var idx := PackedInt32Array()
	for i in n:
		x.append(float(xs[i]) if i < xs.size() else float(i))
		y.append(0.0)
		idx.append(i)
	var m := {"name": "p1a3cr", "seq": seq, "update": 61, "course": "kr26-hall", "courses": [{"id": "kr26-hall", "name": "IFAC 2026", "n": n}],
		"rate": 5.0, "wt": 1000.0 + 0.35 * seq, "idx": idx, "x": x, "y": y, "yaw": PackedFloat32Array(Array(x).map(func(_v): return 0.0)),
		"spd": PackedFloat32Array(Array(x).map(func(v): return 1.0 + float(v))), "flags": PackedByteArray(flags)}
	if rep >= 0:
		m["rep"] = {"i": rep, "x": x[rep], "y": 0.0, "yaw": 0.0, "v": 1.0, "plan": PackedFloat32Array([0, 0, 3, 1, 0, 3]), "boxes": []}
	return m


## (12-01) 관전: Enter·두 번 누름·관전 = 들어감, 처음 따라가는 차 = 가장 빠른 차(바탕 지도), ←/→·‹ › = 다음 / 앞 차(바탕 지도의
## 차만, 차 n / 전체), 계획은 학습이 그 차의 것을 내보낼 때만, 접촉 표시, ↑/↓ = 시점(따라가기 → 위 → 전체), Esc = 목록
func test_spectate_follow_switch_views_and_back() -> void:
	var t := _mount()
	t.visible = true
	t.world = _fake_world()
	t._on_data("train_list", _list_msg())
	t._on_focus("local", "p1a3cr")
	t.primary_button().pressed.emit()
	eq(t.page, "watch", "주 버튼 관전 = 관전")
	eq(t._w_vals.run.text, "p1a3cr", "오른쪽 위 실행 이름")
	# 차 다섯: 0·1·3은 바탕 지도(bit2), 2는 변형 지도, 4는 바탕 지도 + 닿음. 처음 = 가장 빠른 바탕 지도 차(4)
	t._on_data("train_fleet", _fleet_msg(-1, 10, [4, 4, 0, 4, 5]))
	eq(int(t.watch.rep), 4, "처음 따라가는 차 = 가장 빠른 차")
	eq(t._w_vals.car.text, "4 / 4", "차 n / 전체(바탕 지도의 차)")
	eq(t._w_vals.upd.text, "u61", "update")
	eq(t._w_speed.text, "5.0", "속도 = 그 차의 속도")
	check(t.world.fx.size() == 1, "닿은 결정: 바닥에 고리")
	check(t._contact_until > App.elapsed_s(), "접촉 표시가 켜짐")
	var pushes: Array = t.world.car_view.calls.filter(func(c): return c[0] == "push")
	eq(pushes.size(), 1, "따라가는 차 = 진짜 모형(재생 시계로 보간)")
	near(float(pushes[0][2]), 1003.5, 1e-6, "시각 = 학습 쪽이 묶음을 쓴 시각(wt, 12-01)")
	check(t.world.plan_view.calls.filter(func(c): return c[0] == "plan" and c[1] != null).is_empty(), "학습이 내보내는 계획이 다른 차: 그리지 않음")
	t._on_data("train_fleet", _fleet_msg(4, 11, [4, 4, 0, 4, 4]))
	check(t.world.plan_view.visible and t._plan_on, "따라가는 차의 계획이 오면 그림")
	check(t.world.fx.size() == 1, "닿음이 이어지지 않으면 고리 하나")
	t._unhandled_input(_key_action("ui_right"))
	eq(int(t.watch.rep), 0, "→ = 다음 차(끝에서 처음으로, 변형 지도 차 2는 건너뜀)")
	var last_state: Array = t.world.car_view.calls.filter(func(c): return c[0] == "state").back()
	near(float(last_state[1].x), 0.0, 1e-6, "바꾼 차의 마지막 자리로 곧바로(묶음이 끊긴 동안에도)")
	eq(t._w_vals.car.text, "1 / 4", "차 n / 전체도 곧바로")
	check(not t._plan_on, "차를 바꾸면 그 차의 계획이 올 때까지 계획 없음")
	t._unhandled_input(_key_action("ui_left"))
	eq(int(t.watch.rep), 4, "← = 앞 차")
	t._w_prev.pressed.emit()
	eq(int(t.watch.rep), 3, "화면의 ‹ = 앞 차(2는 건너뜀)")
	eq(t.nearest_car(Vector2(1.2, 0.1), 0.9), 1, "누른 자리에서 가장 가까운 바탕 지도 차")
	eq(t.nearest_car(Vector2(2.0, 0.0), 0.5), -1, "변형 지도 차(2)는 고르지 않음")
	eq(t.watch_cam, "follow", "시점 기본 = 따라가기")
	t._unhandled_input(_key_action("ui_down"))
	eq(t.watch_cam, "bev", "↓ = 위")
	t._unhandled_input(_key_action("ui_down"))
	eq(t.watch_cam, "full", "↓ = 전체")
	t._unhandled_input(_key_action("ui_up"))
	eq(t.watch_cam, "bev", "↑ = 앞 시점")
	t._step_view(-1)
	t._unhandled_input(_key_action("ui_cancel"))
	eq(t.page, "list", "Esc = 목록")
	check(t.watch.is_empty(), "목록으로 오면 보기를 멈춤")
	# 끝난 실행: 관전 꺼짐, Enter로도 들어가지 않음
	t._on_focus("local", "p1old")
	t._activate("local", "p1old")
	eq(t.page, "list", "끝난 실행은 관전하지 않음")
	t.world.free()
	t.queue_free()


func _key_action(a: String) -> InputEventAction:
	var e := InputEventAction.new()
	e.action = a
	e.pressed = true
	return e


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
	# (12-01) 입체 실루엣 + 묶음 시각(wt) 재생: 공유 시계(PlayClock)의 시각을 사이에 둔 두 묶음을 셰이더가 이어 그린다
	var f := FleetView.new()
	(Engine.get_main_loop() as SceneTree).root.add_child(f)
	var clk := PlayClock.new()
	clk.fake_wall = 50.0
	f.clock = clk
	var x := PackedFloat32Array([0.0, 1.0, 2.0])
	var y := PackedFloat32Array([0.0, 0.0, 0.0])
	var yaw := PackedFloat32Array([0.0, 0.5, 1.0])
	var ids := PackedInt32Array([0, 1, 2])
	clk.push(10.0)
	f.push_at(10.0, x, y, yaw, ids)
	eq(f.count, 3, "차 셋")
	eq(f._mmi.multimesh.instance_count, 3, "인스턴스 셋(한 번에 그림)")
	eq(f._mmi.multimesh.buffer.size(), 3 * 16, "변환 12 + 값 4")
	check((f._mmi.multimesh.mesh as ArrayMesh).get_surface_count() == 1, "입체 차 하나(면만)")
	clk.fake_wall = 50.35
	clk.push(10.35)
	f.push_at(10.35, PackedFloat32Array([0.1, 1.1, 2.1]), y, yaw, ids, 1)
	f._draw_at(10.0)
	var b := f._mmi.multimesh.buffer
	check(absf(b[12] - 0.1) < 1e-5 and absf(b[13]) < 1e-5, "차 0: 다음 묶음까지 앞으로 0.1 m(차 틀)")
	eq(f._mmi.multimesh.instance_count, 2, "대표 차(1)는 그리지 않음(진짜 모형; 깊이도 쓰지 않게 뺌)")
	check(absf(b[3]) < 1e-6 and absf(b[16 + 3] - 2.0) < 1e-6, "남은 차 = 0과 2")
	check(absf(b[15] - FleetView.ALPHA_CAR) < 1e-6, "다른 차는 옅게")
	f._draw_at(10.175)
	near(float(f._mat.get_shader_parameter("phase")), 0.5, 1e-4, "두 묶음 시각 사이 = 그 비율")
	f._draw_at(10.42)
	near(float(f._mat.get_shader_parameter("phase")), 1.2, 1e-4, "가장 최근 묶음 뒤 = 같은 빠르기로 앞으로(외삽)")
	# 판이 새로 시작해 크게 뛴 차는 미끄러지지 않음(다음 구간에서 그 자리)
	clk.fake_wall = 50.7
	clk.push(10.7)
	f.push_at(10.7, PackedFloat32Array([0.2, 1.2, 9.0]), y, yaw, ids, 1)
	f._draw_at(10.5)
	b = f._mmi.multimesh.buffer
	check(absf(b[16 + 12]) < 1e-6 and absf(b[16 + 13]) < 1e-6, "1.5 m 넘게 뛴 차(2)는 이어 그리지 않음")
	f.set_style("trail")
	f._seg = [-1.0, -1.0]
	f._draw_at(10.5)
	eq(f._trail.multimesh.instance_count, 2 * FleetView.SEGS, "꼬리 토막: 그리는 차마다 SEGS개")
	var tb := f._trail.multimesh.buffer
	eq(tb[16 * 0 + 13], 1.0, "꼬리 0(이번 구간) 켬")
	eq(tb[16 * 1 + 13], 1.0, "꼬리 1(지난 구간) 켬")
	eq(tb[16 * 4 + 13], 0.0, "아직 없는 구간은 끔")
	f.set_style("cars")
	check(not f._trail.visible, "입체만")
	f.queue_free()


## (12-01 책임자 "툭툭 끊기네") 학습 PC 벽시계(약 1.8e9 s)로 재생해도 구간이 바뀌면 다시 채운다: 예전엔 구간 열쇠가 32비트라
## 다음 구간으로 넘어가도 같은 열쇠 -> 차가 앞 묶음 자리로 되돌아갔다가(0.35 s마다) 다음 묶음이 오면 뛰었다
func test_fleet_segments_with_wall_clock_times() -> void:
	var f := FleetView.new()
	(Engine.get_main_loop() as SceneTree).root.add_child(f)
	var clk := PlayClock.new()
	clk.fake_wall = 50.0
	f.clock = clk
	var t0 := 1796045012.649
	var y := PackedFloat32Array([0.0])
	var yaw := PackedFloat32Array([0.0])
	var ids := PackedInt32Array([0])
	for k in 4:
		clk.push(t0 + 0.35 * k)
		f.push_at(t0 + 0.35 * k, PackedFloat32Array([1.0 * k]), y, yaw, ids)
	var last := -1.0
	for j in 60:                                   # 묶음 0 -> 3 사이를 고르게
		var T := t0 + 0.0175 * j
		f._draw_at(T)
		var b := f._mmi.multimesh.buffer
		var x := b[3] + float(f._mat.get_shader_parameter("phase")) * b[12]
		near(x, (T - t0) / 0.35, 1e-3, "그린 자리 = 시각 비례(%.3f s)" % (T - t0))
		check(x >= last - 1e-6, "되돌아가지 않음")
		last = x
	f.queue_free()


## (12-01 책임자 "전체 차량 다 보이게") 시점과 상관없이 스트림의 차 전부를 그린다(따라가는 차만 뺌)
func test_fleet_draws_every_car() -> void:
	var f := FleetView.new()
	(Engine.get_main_loop() as SceneTree).root.add_child(f)
	var x := PackedFloat32Array()
	var y := PackedFloat32Array()
	for k in 40:
		x.append(0.1 * k)                     # 같은 줄 위에 0.1 m 간격(겹친 꼴)
		y.append(0.0)
	for mul in [1.0, 0.6]:
		f.set_view(mul)
		eq(f._pick(x, y).size(), 40, "40대 모두(%.1f)" % mul)
	# 그리기: 그래픽 품질의 '관전 차' = 모형 / 단순화 모형 / 상자(같은 자리 + 윤곽선)
	var ids := PackedInt32Array()
	var yaw := PackedFloat32Array()
	for k in 40:
		ids.append(k)
		yaw.append(0.0)
	f.push_at(1.0, x, y, yaw, ids)
	f._draw_at(1.0)
	f.set_mode("model")
	f._draw_at(1.0)
	check(f._mmi.multimesh.instance_count == 40 and f._bmi.multimesh.instance_count == 0, "모형 40대")
	f.set_mode("box")
	f._draw_at(1.0)
	check(f._bmi.multimesh.instance_count == 40 and f._emi.multimesh.instance_count == 40 and f._mmi.multimesh.instance_count == 0,
		"설정 box: 상자 40대 + 윤곽선")
	check(absf(f._bmi.multimesh.buffer[15] - FleetView.ALPHA_CAR * f.alpha_mul * FleetView.BOX_ALPHA) < 1e-6, "상자는 더 옅게")
	eq(f.perf()["mode"], "box", "프로브: 상자")
	f.set_mode("lite")
	f._draw_at(1.0)
	check(f._lmi.multimesh.instance_count == 40 and f._bmi.multimesh.instance_count == 0 and f._mmi.multimesh.instance_count == 0,
		"단순화 모형 40대")
	check(FleetView.car_mesh(FleetView.LITE_TRIS).get_faces().size() / 3 < FleetView.car_mesh_tris, "단순화 모형이 더 가벼움")
	f.set_mode("model")
	f._draw_at(1.0)
	check(f._mmi.multimesh.instance_count == 40 and f._bmi.multimesh.instance_count == 0, "다시 모형")
	f.queue_free()


## (12-01) 다른 차 = 따라가는 차와 같은 실제 모형(정점 색 그대로)의 단순화 단계: 외곽이 모형과 같고, 삼각형은 LOD_TRIS 안팎
func test_fleet_mesh_is_the_real_model() -> void:
	var f := FleetView.new()
	f._ensure()
	var ft: Rect2 = f.foot
	var mesh := FleetView.car_mesh()
	var ab := mesh.get_aabb()
	# 메시: x 앞, y 위, z 오른쪽(무게중심 원점). 모형 외곽(foot: x 앞, y 왼쪽)과 같다
	check(absf(ab.position.x - ft.position.x) < 0.01 and absf(ab.end.x - ft.end.x) < 0.01, "길이 = 모형 (%s vs %s)" % [ab, ft])
	check(absf(ab.size.z - ft.size.y) < 0.01, "폭 = 모형 %.3f vs %.3f" % [ab.size.z, ft.size.y])
	var arr := mesh.surface_get_arrays(0)
	check(arr[Mesh.ARRAY_COLOR] != null and (arr[Mesh.ARRAY_COLOR] as PackedColorArray).size() > 0, "모형의 정점 색 그대로")
	var tris := FleetView.car_mesh_tris
	check(tris >= FleetView.LOD_TRIS and tris < 20000, "단순화 단계 삼각형 %d(모형 47,748)" % tris)
	check(f._dmat.next_pass == f._mat and f._dmat.render_priority < f._mat.render_priority, "깊이 먼저, 그다음 색(맨 앞 면만)")
	eq(FleetView.edge_mesh().surface_get_array_len(0), 24, "상자 윤곽선 12개")
	f.free()
