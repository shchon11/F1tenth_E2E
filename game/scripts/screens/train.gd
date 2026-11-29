## 훈련(M5, round3 16·17): 학습 실행 목록 -> 실행 하나(질문·진행 곡선·채점 표·체크포인트) -> 체크포인트를 드라이버로 등록해
## 달려 보기. "새 훈련"은 코스·구성·이어 받을 체크포인트·어디서를 골라 띄울 명령을 만든다(이번 단계는 띄우지 않음).
## 실행은 실제 이름 그대로, 드라이버 이름 = 실행 이름 u번호(서버가 정함). 원격(ACE)이 닿지 않으면 묶음 이름표 옆에 "닿지 않음"만
## 두고 마지막으로 읽은 값을 보인다. 글은 이름표와 값뿐.
## (12-01 사용성) 목록: 한 번 누름 = 고르기(오른쪽 위 값·장면), 두 번 누름·Enter = 실행 하나 열기. 마우스를 올리기만 하면 아무것도
## 바뀌지 않는다. 목록·코스 고르기 = ListScroll(휠로 굴림, 오른쪽 가는 막대). 보기(글자 없음): 왼쪽 누름 = 다음 차, 오른쪽 누름 =
## 카메라, 휠 = 코스, 마우스 뒤로 단추·Esc = 돌아감.
extends Control

signal back_pressed
signal scene_course(course_id: String)
signal run_driver(driver_id: String)
signal camera(mode: String)

const ROW_H := 92.0
const WINDOW_ROWS := 6
const STATUS := {"running": "도는 중", "finished": "끝남", "stopped": "멈춤"}
const CURVES := [["speed", "속도"], ["laps_per_min", "분당 바퀴"], ["contacts", "분당 접촉"]]
const SCORE_COLS := [["update", "update"], ["condition", "조건"], ["clean_streak_laps", "무충돌 연속"],
	["no_hard_session_share", "세게 안 닿음"], ["rehit_ratio", "재접촉 비"], ["best_lap_s", "최고 랩"],
	["lap_empty_s", "빈 구간 랩"], ["lap_after_removal_s", "치운 뒤 랩"], ["dnf_share", "완주 실패"]]

var page := "list"                   # list | run | scores | new | new_courses
var sources: Array = []
var pending: Array = []
var focused := {}                    # {source, name} 또는 시험 실행 접은 줄이면 {source, name: "", fold: true}
var folds_open := {}                 # 묶음(source id) -> true: 그 묶음의 "시험 실행 N개"를 펼침(M7-B)
var run: Dictionary = {}             # train_run 메시지의 run
var run_src := ""
var baselines: Array = []
var ck_idx := -1
var _ck_user := false               # 지점을 사람이 옮겼으면 새 자료가 와도 그 지점을 지킨다(아니면 가장 최근)
var busy := ""                       # 등록 중이면 그 드라이버 이름
var opts: Dictionary = {}            # train_new
var nw := {"name": "", "question": "", "courses": [], "recipe": "", "init": 0, "where": 0}
var cmd: Dictionary = {}
var _built := false
var _title: Label
var _pages := {}
var _scroll: ListScroll
var _list: VBoxContainer
var _btns: Array = []
var _empty: Label
var _empty_row: MarginContainer     # "실행 없음" 줄: 목록 흐름의 마지막(원격 묶음 이름표 아래로 쌓임, 겹치지 않음)
var _vals := {}
var _list_words: MarginContainer
var _q: Label
var _run_rows := {}
var _go: Button
var _run_words: MarginContainer
var _curves: Control
var _table: GridContainer
var _new_rows := {}
var _launch: Button
var _cmd_label: Label
var _cmd_name: Label
var _new_vals := {}
var _course_rows: VBoxContainer
var _course_scroll: ListScroll
var _watch_input: Control
var _edit: LineEdit
var _editing := ""
# 학습 중인 차 전부 보기(M5-D): 글자 없는 전체 화면. 좌우 = 대표 차 바꾸기, 위아래 = 코스(여러 지도 학습), Esc = 돌아감
var world: Node3D
var _veil: Control
var _band: Control
var fleet: FleetView
var fleet_style := "trail"
var watch_cam := "full"                # 보기의 카메라: full = 코스 전체, follow = 대표 차 따라가기 (C로 바꿈)
var watch := {}                      # {source, name, course, rep}
var fleet_last: Dictionary = {}
var _watch_alive := 0.0
var _rep_prev := {}
var _rep_cur := {}
var _rep_t := 0.0
var _rep_dt := 0.2
var _rep_boxes_key := ""


func _ready() -> void:
	_build()
	SimLink.data_received.connect(_on_data)
	SimLink.preview_received.connect(_on_preview)


## 보기에서 코스를 바꾸면(위아래) 새 코스 미리 보기가 오고, 앱은 훈련 화면이면 카메라를 목록용 "overview"(코스를 오른쪽에 둔
## 자리)로 둔다 -> 코스가 화면 오른쪽으로 치우쳤다(11-30 흐름). 그 처리 뒤에 보기 카메라로 되돌린다(이 화면이 먼저 받으므로 뒤로 미룸).
func _on_preview(_pv: Dictionary) -> void:
	if page == "watch" and visible:
		call_deferred("_restore_watch_camera")


func _restore_watch_camera() -> void:
	if page == "watch":
		camera.emit(watch_cam)
		_quiet_fx()


# ------------------------------------------------------------------ 부품
func _page(name: String) -> Control:
	var c := Control.new()
	c.name = name
	c.set_anchors_preset(Control.PRESET_FULL_RECT)
	c.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(c)
	_pages[name] = c
	return c


func _build() -> void:
	if _built:
		return
	_built = true
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	_veil = Kit.veil(self, 0.5)
	_band = Kit.band(self, true, 300.0, 0.9)
	_title = Kit.title(self, "훈련")
	# --- 목록(16)
	var pl := _page("list")
	_scroll = Kit.list_scroll(pl, Vector2(Kit.COL_X, 270), Vector2(Kit.COL_W, ROW_H * WINDOW_ROWS))
	_list = VBoxContainer.new()
	_list.add_theme_constant_override("separation", 0)
	_list.custom_minimum_size = Vector2(Kit.COL_W, 0)
	_list.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_scroll.add_child(_list)
	# "실행 없음"은 목록 안의 줄로 둔다. 예전에는 목록 위 고정 자리(y 290)라 첫 원격 묶음 이름표("ACE   닿지 않음", 목록 맨 위 +22)와
	# 같은 자리에 겹쳐 그려졌다(11-29 연구실 PC). 목록 흐름 안이면 묶음 이름표 아래로 쌓인다.
	_empty_row = MarginContainer.new()
	_empty_row.name = "Empty"
	_empty_row.add_theme_constant_override("margin_left", int(Kit.TEXT_X - Kit.COL_X))
	_empty_row.add_theme_constant_override("margin_top", 20)
	_empty_row.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_empty = Kit.label("실행 없음", &"Row26", Look.DIM)
	_empty_row.add_child(_empty)
	_empty_row.visible = false
	_list.add_child(_empty_row)
	var lc := Kit.column(pl, 270 + ROW_H * WINDOW_ROWS + 42, 0)
	lc.name = "Words"
	_list_words = Kit.words(["새 훈련", "뒤로"])
	lc.add_child(_list_words)
	Kit.word_button(_list_words, "새 훈련").pressed.connect(func(): _open_new())
	Kit.word_button(_list_words, "뒤로").pressed.connect(func(): back_pressed.emit())
	_vals = Kit.top_right(pl, [["코스", "course"], ["상태", "status"], ["속도", "speed"], ["멈춤", "stopped"],
		["분당 바퀴", "lpm"], ["채점", "score"]])
	# --- 실행 하나(17)
	var pr := _page("run")
	_q = Kit.label("", &"Label22")
	_q.position = Vector2(Kit.TEXT_X, 222)
	_q.size = Vector2(Kit.COL_W - 36, 56)
	_q.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_q.max_lines_visible = 2
	pr.add_child(_q)
	var rc := Kit.column(pr, 300, 6)
	for kv in [["ck", "지점"], ["streak", "무충돌 연속"], ["clean", "세게 안 닿음"], ["rehit", "재접촉 비"], ["best", "최고 랩"]]:
		var r := Kit.value_row(String(kv[0]), String(kv[1]))
		r.focus_mode = Control.FOCUS_ALL if kv[0] == "ck" else Control.FOCUS_NONE
		rc.add_child(r)
		_run_rows[kv[0]] = r
	_run_rows.ck.stepped.connect(func(_k, d): _step_ck(d))
	rc.add_child(Kit.gap(38))
	_go = Kit.primary("달려 보기")
	_go.pressed.connect(_on_go)
	rc.add_child(_go)
	rc.add_child(Kit.gap(42))
	_run_words = Kit.words(["채점 표", "보기", "뒤로"])
	rc.add_child(_run_words)
	Kit.word_button(_run_words, "채점 표").pressed.connect(func(): _show("scores" if page == "run" else "run"))
	Kit.word_button(_run_words, "보기").pressed.connect(func(): _open_watch())
	Kit.word_button(_run_words, "뒤로").pressed.connect(func(): _back())
	_curves = Control.new()
	_curves.name = "Curves"
	_curves.position = Vector2(780, 230)
	_curves.size = Vector2(1060, 560)
	_curves.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_curves.draw.connect(_draw_curves)
	pr.add_child(_curves)
	# --- 채점 표(실행 하나의 안쪽 쪽)
	var ps := _page("scores")
	var film := ColorRect.new()
	film.color = Color(Look.VEIL, 0.72)
	film.position = Vector2(740, 220)
	film.size = Vector2(1140, 900)
	film.mouse_filter = Control.MOUSE_FILTER_IGNORE
	ps.add_child(film)
	_table = GridContainer.new()
	_table.columns = SCORE_COLS.size()
	_table.position = Vector2(764, 250)
	_table.add_theme_constant_override("h_separation", 22)
	_table.add_theme_constant_override("v_separation", 10)
	_table.mouse_filter = Control.MOUSE_FILTER_IGNORE
	ps.add_child(_table)
	# --- 보기(글자 없음). 마우스: 왼쪽 누름 = 다음 차, 오른쪽 누름 = 카메라, 휠 = 코스(키보드의 좌우·C·위아래와 같음)
	var pw := _page("watch")
	_watch_input = Control.new()
	_watch_input.set_anchors_preset(Control.PRESET_FULL_RECT)
	_watch_input.mouse_filter = Control.MOUSE_FILTER_STOP
	_watch_input.gui_input.connect(_watch_mouse)
	pw.add_child(_watch_input)
	# --- 새 훈련
	var pn := _page("new")
	var nc := Kit.column(pn, 270, 6)
	for kv in [["name", "이름"], ["question", "질문"], ["courses", "코스"], ["recipe", "구성"], ["init", "이어 받기"],
			["where", "어디서"]]:
		var r := Kit.value_row(String(kv[0]), String(kv[1]))
		nc.add_child(r)
		_new_rows[kv[0]] = r
		r.stepped.connect(func(k, d): _new_step(k, d))
		if kv[0] in ["name", "question", "courses"]:
			r.click_acts = true                    # 글 입력 줄·코스 고르기: 누르면 바로 입력 창 / 코스 고르기
			r.pressed.connect(func(): _new_press(String(kv[0])))
	nc.add_child(Kit.gap(38))
	_launch = Kit.primary("띄우기")
	_launch.disabled = true                     # 이번 단계: 명령만 만든다(학습을 띄우는 권한·진행 중인 실행 보호)
	nc.add_child(_launch)
	nc.add_child(Kit.gap(42))
	var nw_words := Kit.words(["뒤로"])
	nc.add_child(nw_words)
	Kit.word_button(nw_words, "뒤로").pressed.connect(func(): _back())
	var cfilm := ColorRect.new()                   # 명령 글 뒤의 막(장면의 코스와 겹쳐 읽히지 않게)
	cfilm.color = Color(Look.VEIL, 0.72)
	cfilm.position = Vector2(740, 230)
	cfilm.size = Vector2(1140, 640)
	cfilm.mouse_filter = Control.MOUSE_FILTER_IGNORE
	pn.add_child(cfilm)
	_new_vals = Kit.top_right(pn, [["방식", "mode"], ["세계", "world"]])
	_cmd_name = Kit.label("명령", &"Label22")
	_cmd_name.position = Vector2(780, 262)
	pn.add_child(_cmd_name)
	_cmd_label = Kit.label("", &"Small", Look.WHITE)
	_cmd_label.position = Vector2(780, 296)
	_cmd_label.size = Vector2(1060, 820)
	_cmd_label.autowrap_mode = TextServer.AUTOWRAP_ARBITRARY
	pn.add_child(_cmd_label)
	# --- 새 훈련: 코스 고르기
	var pc := _page("new_courses")
	_course_scroll = Kit.list_scroll(pc, Vector2(Kit.COL_X, 250), Vector2(Kit.COL_W, 816))
	var cbw := Kit.column(pc, 1100, 0)
	var cb_words := Kit.words(["뒤로"])                # 마우스만으로도 돌아가게(Esc와 같음)
	cbw.add_child(cb_words)
	Kit.word_button(cb_words, "뒤로").pressed.connect(func(): _back())
	_course_rows = VBoxContainer.new()
	_course_rows.add_theme_constant_override("separation", 2)
	_course_rows.custom_minimum_size = Vector2(Kit.COL_W, 0)
	_course_rows.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_course_scroll.add_child(_course_rows)
	_edit = LineEdit.new()
	_edit.position = Vector2(Kit.TEXT_X - 12, Kit.TITLE_Y)
	_edit.size = Vector2(1500, 90)
	_edit.add_theme_font_override("font", Look.font(800))
	_edit.add_theme_font_size_override("font_size", 48)
	_edit.max_length = 200
	var ne := StyleBoxEmpty.new()
	for k in ["normal", "focus", "read_only"]:
		_edit.add_theme_stylebox_override(k, ne)
	_edit.add_theme_color_override("font_color", Look.WHITE)
	_edit.visible = false
	_edit.text_submitted.connect(func(t): _finish_edit(t))
	add_child(_edit)
	_show("list")


func _show(p: String) -> void:
	page = p
	for k in _pages:
		(_pages[k] as Control).visible = (k == p) or (k == "run" and p == "scores")
	_curves.visible = p == "run"
	camera.emit(watch_cam if p == "watch" else ("low" if p in ["run", "scores"] else "overview"))
	if p == "watch":
		_quiet_fx()
	match p:
		"list":
			_title.text = "훈련"
		"run", "scores":
			_title.text = String(run.get("name", focused.get("name", "")))
			if p == "scores":
				_fill_table()
		"new":
			_title.text = "새 훈련"
		"new_courses":
			_title.text = "코스"
	_title.visible = not _edit.visible and p != "watch"
	_veil.visible = p != "watch"                 # 보기는 장면만(막·글자 없음)
	_band.visible = p != "watch"


func is_naming() -> bool:
	return _edit.visible


# ------------------------------------------------------------------ 열기·자료
func open() -> void:
	_build()
	_show("list")
	SimLink.request("train_list", {})


func _on_data(kind: String, m: Dictionary) -> void:
	match kind:
		"train_list":
			sources = m.get("sources", [])
			pending = m.get("pending", [])
			_rebuild()
		"train_run":
			if String(m.get("run", {}).get("name", "")) == String(focused.get("name", "")) and \
					String(m.get("source", "")) == String(focused.get("source", "")):
				var keep := _ck_update()
				run = m.get("run", {})
				run_src = String(m.get("source", ""))
				baselines = m.get("baselines", [])
				var cks := _cks()
				ck_idx = cks.find(keep) if (_ck_user and keep >= 0) else cks.size() - 1
				if ck_idx < 0:
					ck_idx = cks.size() - 1
				_refresh_run()
				if page == "scores":
					_fill_table()
		"train_registered":
			busy = ""
			_refresh_run()
			run_driver.emit(String(m.get("driver", "")))
		"train_status":
			var st := String(m.get("state", ""))
			if st in ["download_failed", "unreachable"]:
				busy = ""
				_go.text = "닿지 않음"
				_go.disabled = true
			elif st == "downloading":
				_go.text = "내려받는 중"
				_go.disabled = true
		"train_fleet":
			if page == "watch":
				_on_fleet(m)
		"train_new":
			opts = m
			_new_refresh()
			_request_command()
		"train_command":
			cmd = m
			_cmd_label.text = String(m.get("display", m.get("command", "")))
			_new_vals.mode.text = String(m.get("mode", "—")) if not (nw.courses as Array).is_empty() else "—"
			var w := String(m.get("world", "—"))
			_new_vals.world.text = w.get_file() if w.contains("/") else w


func _rebuild() -> void:
	var keep := focused.duplicate()
	var sv := _scroll.scroll_vertical
	for c in _list.get_children():
		_list.remove_child(c)
		if c != _empty_row:                       # "실행 없음" 줄은 다시 씀(맨 끝에 다시 붙임)
			c.queue_free()
	_btns.clear()
	for s in sources:
		var runs: Array = s.get("runs", [])
		if String(s.get("kind", "")) == "remote":
			var gl := Kit.label(String(s.get("name", "")) + ("   닿지 않음" if s.get("reachable") == false else
				("   읽는 중" if String(s.get("name", "")) in pending and runs.is_empty() else "")), &"Label22")
			var m := MarginContainer.new()
			m.name = "Group_" + String(s.get("id", ""))
			m.add_theme_constant_override("margin_left", int(Kit.TEXT_X - Kit.COL_X))
			m.add_theme_constant_override("margin_top", 22)
			m.add_theme_constant_override("margin_bottom", 6)
			m.mouse_filter = Control.MOUSE_FILTER_IGNORE
			m.add_child(gl)
			_list.add_child(m)
		# 차례는 서버가 정함(도는 것 먼저 -> 최근 것부터). 시험 실행(서버가 trial로 표시)은 묶음 끝의 한 줄로 접고, 펼치면 그 아래에
		var src := String(s.get("id", ""))
		var trial: Array = []
		for r in runs:
			if bool(r.get("trial", false)):
				trial.append(r)
				continue
			var b := _row(src, r)
			_list.add_child(b)
			_btns.append(b)
		if not trial.is_empty():
			var fb := _fold_row(src, trial)
			_list.add_child(fb)
			_btns.append(fb)
			if folds_open.get(src, false):
				for r in trial:
					var b := _row(src, r)
					_list.add_child(b)
					_btns.append(b)
	_empty_row.visible = _btns.is_empty()
	_list.add_child(_empty_row)                  # 마지막 줄: 묶음 이름표들 아래
	var target: Button = null
	for b in _btns:
		if _is_focused(b, keep):
			target = b
	if target == null and not _btns.is_empty():
		target = _btns[0]
	if target != null and is_visible_in_tree() and page == "list":
		target.grab_focus()
		_focus_row(target)
	_mark()
	_keep_scroll(sv, target)


## 다시 지은 목록의 스크롤 자리: 줄을 다 바꿔 끼운 직후에는 배치가 비어 스크롤이 맨 위로 가고, 고른 줄을 따라가는 것(follow_focus)도
## 빈 배치로 자리를 재서 고른 줄이 화면 밖에 남았다(11-30 흐름: "시험 실행 N개"를 누르면 목록이 맨 위로 튐; 원격 목록이 30 s마다
## 다시 올 때도 같음). 배치가 끝난 뒤(같은 프레임의 뒤 호출 두 번 + 다음 프레임 한 번) 전 자리로 돌리고 고른 줄이 보이게 한다.
func _keep_scroll(sv: int, target) -> void:
	_fix_scroll(sv, target)
	call_deferred("_fix_scroll_soon", sv, target)
	if is_inside_tree():
		get_tree().process_frame.connect(_fix_scroll.bind(sv, target), CONNECT_ONE_SHOT)


func _fix_scroll_soon(sv: int, target) -> void:
	call_deferred("_fix_scroll", sv, target)


func _fix_scroll(sv: int, target) -> void:
	_scroll.scroll_vertical = sv
	if is_instance_valid(target) and (target as Control).is_inside_tree() and (target as Control).has_focus():
		_scroll.ensure_control_visible(target)


## 그 줄이 f(focused 꼴)가 가리키는 줄인가: 실행 줄은 묶음 + 이름, 접은 줄은 묶음
func _is_focused(b: Button, f: Dictionary) -> bool:
	if String(b.get_meta("source")) != String(f.get("source", "")):
		return false
	if bool(f.get("fold", false)):
		return bool(b.get_meta("fold", false))
	return not bool(b.get_meta("fold", false)) and String(b.get_meta("name")) == String(f.get("name", ""))


func _focus_row(b: Button) -> void:
	if bool(b.get_meta("fold", false)):
		_on_fold_focus(String(b.get_meta("source")))
	else:
		_on_focus(String(b.get_meta("source")), String(b.get_meta("name")))


## 시험 실행 N개(접은 줄): 누르면 펼치고 다시 누르면 접는다. 오른쪽 값 = 그 가운데 도는 실행 수(없으면 비움)
func _fold_row(src: String, trial: Array) -> Button:
	var b := Kit.word("시험 실행 %d개" % trial.size(), ROW_H)
	b.name = "Fold_" + src
	b.add_theme_font_size_override("font_size", 40)
	b.add_theme_color_override("font_color", Look.DIM)
	b.custom_minimum_size = Vector2(Kit.COL_W, ROW_H)
	b.size_flags_horizontal = Control.SIZE_FILL
	b.set_meta("name", "")
	b.set_meta("source", src)
	b.set_meta("fold", true)
	var n_run := 0
	for r in trial:
		if String(r.get("status", "")) == "running":
			n_run += 1
	var u := Kit.label(("도는 중 %d" % n_run) if n_run > 0 else "", &"Cell30", Look.DIM)
	u.name = "Upd"
	u.set_anchors_preset(Control.PRESET_RIGHT_WIDE)
	u.offset_left = -300
	u.offset_right = -36
	u.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	u.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	b.add_child(u)
	b.focus_entered.connect(func(): _on_fold_focus(src))
	b.set_meta("upd", u)
	b.set_meta("upd_color", Look.DIM)
	b.focus_exited.connect(func(): _paint_upd(b))
	b.pressed.connect(func(): toggle_fold(src))     # 접은 줄: 누르면 펼침·접음(누름 = 그 일)
	return b


func toggle_fold(src: String) -> void:
	folds_open[src] = not folds_open.get(src, false)
	focused = {"source": src, "name": "", "fold": true}
	_rebuild()


func _on_fold_focus(src: String) -> void:
	focused = {"source": src, "name": "", "fold": true}
	_mark()
	for k in _vals:
		(_vals[k] as Label).text = "—"


func _row(src: String, r: Dictionary) -> Button:
	var b := Kit.word(String(r.name), ROW_H)
	b.add_theme_font_size_override("font_size", 52)
	b.custom_minimum_size = Vector2(Kit.COL_W, ROW_H)
	b.size_flags_horizontal = Control.SIZE_FILL
	b.set_meta("name", String(r.name))
	b.set_meta("source", src)
	var done := String(r.get("status", "")) == "finished"
	if done:
		b.add_theme_color_override("font_color", Color(Look.WHITE, 0.30))
	var u := Kit.label("%d / %d" % [int(r.get("update", 0)), int(r.get("updates", 0))] if int(r.get("updates", 0)) > 0 else
		str(int(r.get("update", 0))), &"Cell30", Color(Look.WHITE, 0.30) if done else Look.DIM)
	u.name = "Upd"
	u.set_anchors_preset(Control.PRESET_RIGHT_WIDE)
	u.offset_left = -300
	u.offset_right = -36
	u.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	u.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	b.add_child(u)
	b.focus_entered.connect(func(): _on_focus(src, String(r.name)))
	b.set_meta("upd", u)
	b.set_meta("upd_color", Color(Look.WHITE, 0.30) if done else Look.DIM)
	b.focus_exited.connect(func(): _paint_upd(b))
	Kit.pickable(b, func(): _open_run(src, String(r.name)), func(): _on_focus(src, String(r.name)))
	return b


## 고른 줄만 흰 띠(초점이 보조 낱말로 가도 남음). 오른쪽 숫자 글 색도 띠에 맞춤
func _mark() -> void:
	var chosen: Button = null
	for b in _btns:
		if is_instance_valid(b) and _is_focused(b, focused):
			chosen = b
	Kit.set_selected(_btns, chosen)
	for b in _btns:
		if is_instance_valid(b):
			_paint_upd(b)


func _paint_upd(b: Button) -> void:
	var u: Label = b.get_meta("upd", null)
	if u == null:
		return
	var lit := bool(b.get_meta("selected", false))        # 고른 줄 = 흰 띠(마우스로 얻은 초점은 띠를 그리지 않음)
	u.add_theme_color_override("font_color", Look.INK if lit else (b.get_meta("upd_color") as Color))


func _find(src: String, name: String) -> Dictionary:
	for s in sources:
		if String(s.get("id", "")) == src:
			for r in s.get("runs", []):
				if String(r.name) == name:
					return r
	return {}


func _on_focus(src: String, name: String) -> void:
	focused = {"source": src, "name": name}
	_mark()
	var r := _find(src, name)
	var names: Array = r.get("course_names", [])
	_vals.course.text = (String(names[0]) if names.size() == 1 else ("%d개" % names.size())) if not names.is_empty() else "—"
	_vals.status.text = String(STATUS.get(String(r.get("status", "")), "—"))
	_vals.speed.text = ("%.2f m/s" % float(r.speed)) if r.get("speed") != null else "—"
	_vals.stopped.text = ("%d %%" % int(round(100.0 * float(r.stopped)))) if r.get("stopped") != null else "—"
	_vals.lpm.text = ("%.2f" % float(r.laps_per_min)) if r.get("laps_per_min") != null else "—"
	var ls = r.get("last_score")
	_vals.score.text = ("u%d  %.1f바퀴" % [int(ls.get("update", 0)), float(ls.get("clean_streak_laps", 0.0))]) \
		if ls is Dictionary and ls.get("clean_streak_laps") is float else "—"
	var cs: Array = r.get("courses", [])
	if not cs.is_empty():
		scene_course.emit(String(cs[0]))


func focus_default() -> void:
	if not is_inside_tree():
		return
	match page:
		"list":
			for b in _btns:
				if _is_focused(b, focused):
					b.grab_focus()
					return
			if not _btns.is_empty():
				_btns[0].grab_focus()
			else:
				Kit.word_button(_list_words, "새 훈련").grab_focus()
		"run", "scores":
			_run_rows.ck.grab_focus()
		"new":
			_new_rows.name.grab_focus()
		"new_courses":
			if _course_rows.get_child_count() > 0:
				(_course_rows.get_child(0) as Control).grab_focus()


func primary_button() -> Button:
	if page in ["run", "scores"]:
		return _go
	if page == "new":
		return _launch
	return null


func _back() -> void:
	if _edit.visible:
		_cancel_edit()
		return
	match page:
		"watch":
			_close_watch()
			_show("run")
			focus_default()
		"run", "scores", "new":
			_show("list")
			SimLink.request("train_list", {})
		"new_courses":
			_show("new")
			_new_refresh()
			_request_command()
			focus_default()
		_:
			back_pressed.emit()


func handle_cancel() -> bool:
	if page == "list" and not _edit.visible:
		return false
	_back()
	return true


# ------------------------------------------------------------------ 실행 하나
func _open_run(src: String, name: String) -> void:
	focused = {"source": src, "name": name}
	run = _find(src, name).duplicate(true)       # 요약으로 먼저(원격이면 자세한 값이 늦게 온다)
	run_src = src
	baselines = []
	ck_idx = _cks().size() - 1
	_ck_user = false
	_show("run")
	_refresh_run()
	focus_default()
	SimLink.request("train_run", {"source": src, "name": name})


func _cks() -> Array:
	var out: Array = []
	if run.has("checkpoint_files"):
		for c in run.checkpoint_files:
			out.append(int(c.update))
	else:
		for u in run.get("checkpoints", []):
			out.append(int(u))
	return out


func _ck_update() -> int:
	var cks := _cks()
	return int(cks[ck_idx]) if ck_idx >= 0 and ck_idx < cks.size() else -1


func _step_ck(d: int) -> void:
	var cks := _cks()
	if cks.is_empty():
		return
	ck_idx = clampi(ck_idx + d, 0, cks.size() - 1)
	_ck_user = true
	_refresh_run()


func _score_at(u: int) -> Dictionary:
	var rows: Array = (run.get("scores", {}) as Dictionary).get("rows", []) if run.get("scores") is Dictionary else []
	var best := {}
	for r in rows:
		if int(float(r.get("update", -1))) == u:
			if best.is_empty() or String(r.get("condition", r.get("map", ""))) == "real":
				best = r
	return best


func _refresh_run() -> void:
	var cks := _cks()
	var u := _ck_update()
	_q.text = String(run.get("question", "")).trim_prefix("질문:").strip_edges()
	_run_rows.ck.set_value(("u%d" % u) if u >= 0 else "—", cks.size() > 1)
	var sc := _score_at(u) if u >= 0 else {}
	var num := func(k: String, f: String, scale: float = 1.0) -> String:
		var v = sc.get(k)
		return (f % (float(v) * scale)) if (v is float or v is int) else "—"
	_run_rows.streak.set_value(num.call("clean_streak_laps", "%.1f바퀴"), false)
	_run_rows.clean.set_value(num.call("no_hard_session_share", "%.0f %%", 100.0), false)
	_run_rows.rehit.set_value(num.call("rehit_ratio", "%.1f"), false)
	_run_rows.best.set_value(num.call("best_lap_s", "%.2f s"), false)
	if busy == "":
		_go.text = "달려 보기"
		_go.disabled = u < 0
	_curves.queue_redraw()


func _on_go() -> void:
	var u := _ck_update()
	if u < 0 or busy != "":
		return
	busy = "%s u%d" % [String(run.get("name", "")), u]
	_go.disabled = true
	SimLink.request("train_register", {"source": run_src, "name": String(run.get("name", "")), "update": u})


## 진행 곡선 셋(축·눈금·범례 없음): 이름표, 끝 값, 양 끝 update. 15 update 이동 평균. 체크포인트 = 위 곡선의 빈 점,
## 고른 지점 = 세로줄 + 채운 점.
func _draw_curves() -> void:
	var ser: Dictionary = run.get("series", {})
	var ups: Array = ser.get("update", [])
	var c := _curves
	var font := Look.font(500)
	var fb := Look.font(700)
	if ups.size() < 2:
		c.draw_string(font, Vector2(0, 40), "update %d" % int(run.get("update", 0)), HORIZONTAL_ALIGNMENT_LEFT, -1, 22, Look.DIM)
		return
	var u0 := float(ups[0])
	var u1 := float(ups[ups.size() - 1])
	var W := 900.0
	var H := 96.0
	var gap := 36.0
	var xs := func(u: float) -> float: return W * (u - u0) / maxf(u1 - u0, 1.0)
	var sel := float(_ck_update())
	var cks := _cks()
	for i in CURVES.size():
		var key := String(CURVES[i][0])
		var raw: Array = []
		if key == "contacts":
			var a: Array = ser.get("contacts_wall_per_min", [])
			var b: Array = ser.get("contacts_prop_per_min", [])
			var cc: Array = ser.get("contacts_car_per_min", [])
			for j in ups.size():
				var s := 0.0
				for arr in [a, b, cc]:
					if j < arr.size() and arr[j] != null:
						s += float(arr[j])
				raw.append(s)
		else:
			raw = ser.get(key, [])
		var ys: Array = []
		var acc := 0.0
		var win: Array = []
		for j in raw.size():
			var v := float(raw[j]) if raw[j] != null else 0.0
			win.append(v)
			acc += v
			if win.size() > 15:
				acc -= float(win.pop_front())
			ys.append(acc / win.size())
		var lo := 1e9
		var hi := -1e9
		for v in ys:
			lo = minf(lo, v)
			hi = maxf(hi, v)
		if hi - lo < 1e-6:
			hi = lo + 1.0
		var top := 30.0 + i * (H + gap + 30.0)
		c.draw_string(font, Vector2(0, top - 8), String(CURVES[i][1]), HORIZONTAL_ALIGNMENT_LEFT, -1, 22, Look.DIM)
		var yof := func(v: float) -> float: return top + 10.0 + H * (1.0 - (v - lo) / (hi - lo))
		var pts := PackedVector2Array()
		for j in ys.size():
			pts.append(Vector2(xs.call(float(ups[j])), yof.call(float(ys[j]))))
		c.draw_polyline(pts, Look.WHITE, 2.5, true)
		var last := float(ys[ys.size() - 1])
		var fmt := "%.2f" if absf(last) < 100.0 else "%.0f"
		c.draw_string(fb, Vector2(W + 24, yof.call(last) + 10), fmt % last, HORIZONTAL_ALIGNMENT_LEFT, -1, 30, Look.WHITE)
		for u in cks:
			var j := ups.find(int(u))
			if j < 0:
				continue
			var p := Vector2(xs.call(float(u)), yof.call(float(ys[j])))
			if float(u) == sel:
				c.draw_circle(p, 9.0, Look.WHITE)
			elif i == 0:
				c.draw_circle(p, 6.5, Look.VEIL)
				c.draw_arc(p, 6.5, 0, TAU, 20, Look.WHITE, 2.0, true)
	var yb := 30.0 + CURVES.size() * (H + gap + 30.0) - 10.0
	if sel >= u0:
		var xsel: float = xs.call(sel)
		c.draw_line(Vector2(xsel, 0), Vector2(xsel, yb - 30), Color(Look.WHITE, 0.5), 2.0)
		c.draw_string(fb, Vector2(xsel - 40, -6), "u%d" % int(sel), HORIZONTAL_ALIGNMENT_LEFT, -1, 28, Look.WHITE)
	c.draw_string(font, Vector2(0, yb), "u%d" % int(u0), HORIZONTAL_ALIGNMENT_LEFT, -1, 22, Look.DIM)
	var right := "u%d" % int(u1) + ((" / %d" % int(run.get("updates", 0))) if int(run.get("updates", 0)) > 0 else "")
	c.draw_string(font, Vector2(W - 160, yb), right, HORIZONTAL_ALIGNMENT_RIGHT, 160, 22, Look.DIM)


func _cell(text: String, head: bool = false, dim: bool = false) -> Label:
	var l := Kit.label(text, &"Label22" if head else &"Cell", Look.DIM if (head or dim) else Look.WHITE)
	l.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	return l


func _fill_table() -> void:
	for ch in _table.get_children():
		_table.remove_child(ch)
		ch.queue_free()
	var sc: Dictionary = run.get("scores", {}) if run.get("scores") is Dictionary else {}
	var has_map: bool = (sc.get("columns", []) as Array).has("map")
	for col in SCORE_COLS:
		_table.add_child(_cell("지도" if (col[0] == "condition" and has_map) else String(col[1]), true))
	var fmtv := func(k: String, v) -> String:
		if v == null or (v is String and String(v) == ""):
			return "—"
		if v is String:
			return {"real": "실차 방식", "response": "차의 응답"}.get(String(v), String(v))
		match k:
			"update": return "u%d" % int(v)
			"no_hard_session_share", "dnf_share": return "%.0f %%" % (100.0 * float(v))
			"best_lap_s", "lap_empty_s", "lap_after_removal_s": return "%.2f" % float(v)
			_: return "%.1f" % float(v)
	for b in baselines:
		for col in SCORE_COLS:
			var k := String(col[0])
			var t: String = String(b.get("name", "")) if k == "update" else (fmtv.call("condition", b.get("condition")) if k == "condition"
				else fmtv.call(k, b.get(k)))
			_table.add_child(_cell(t, false, true))
	for r in sc.get("rows", []):
		for col in SCORE_COLS:
			var k := String(col[0])
			var v = r.get("map", r.get("condition")) if k == "condition" else r.get(k)
			_table.add_child(_cell(fmtv.call(k, v)))
	if (sc.get("rows", []) as Array).is_empty():
		for i in SCORE_COLS.size():
			_table.add_child(_cell("—" if i > 0 else "채점 없음", false, true))


# ------------------------------------------------------------------ 새 훈련(명령만)
func _open_new() -> void:
	_show("new")
	_new_refresh()
	focus_default()
	SimLink.request("train_new", {})


func _course_name(cid: String) -> String:
	for c in opts.get("courses", []):
		if String(c.id) == cid:
			return String(c.name)
	return cid


func _new_refresh() -> void:
	_new_rows.name.set_value(String(nw.name) if String(nw.name) != "" else "—", false)       # 글 줄: 좌우 없음, 누르면 입력
	var q := String(nw.question)
	_new_rows.question.set_value("—" if q == "" else (q if q.length() <= 12 else q.substr(0, 11) + "…"), false)
	var cs: Array = nw.courses
	_new_rows.courses.set_value("—" if cs.is_empty() else (_course_name(String(cs[0])) if cs.size() == 1 else "%d개" % cs.size()), false)
	var recs: Array = opts.get("recipes", [])
	if String(nw.recipe) == "" and not recs.is_empty():
		var ids := recs.map(func(r): return String(r.id))
		nw.recipe = "p1_a3" if "p1_a3" in ids else String(recs[recs.size() - 1].id)
	_new_rows.recipe.set_value(String(nw.recipe) if String(nw.recipe) != "" else "—", recs.size() > 1)
	var inits: Array = opts.get("inits", [])
	_new_rows.init.set_value(String(inits[int(nw.init)].name) if int(nw.init) < inits.size() else "없음", inits.size() > 1)
	var ws: Array = opts.get("wheres", [])
	_new_rows.where.set_value(String(ws[int(nw.where)].name) if int(nw.where) < ws.size() else "빈 GPU 없음", ws.size() > 1)


func _new_step(k: String, d: int) -> void:
	if k in ["name", "question", "courses"]:          # 글·코스 줄: 화살표도 누른 것과 같게(입력 창 / 코스 고르기)
		_new_press(k)
		return
	match k:
		"recipe":
			var ids: Array = (opts.get("recipes", []) as Array).map(func(r): return String(r.id))
			if not ids.is_empty():
				nw.recipe = ids[posmod(ids.find(String(nw.recipe)) + d, ids.size())]
		"init":
			var n: int = (opts.get("inits", []) as Array).size()
			if n > 0:
				nw.init = posmod(int(nw.init) + d, n)
		"where":
			var n: int = (opts.get("wheres", []) as Array).size()
			if n > 0:
				nw.where = posmod(int(nw.where) + d, n)
		_:
			return
	_new_refresh()
	_request_command()


func _new_press(k: String) -> void:
	match k:
		"name", "question":
			_start_edit(k)
		"courses":
			_open_courses()
		"recipe", "init", "where":
			_new_step(k, 1)


func _start_edit(k: String) -> void:
	_editing = k
	_edit.text = String(nw[k])
	_edit.placeholder_text = ""
	_edit.visible = true
	_title.visible = false
	_edit.call_deferred("grab_focus")
	_edit.call_deferred("edit")


func _finish_edit(t: String) -> void:
	if _editing != "":
		nw[_editing] = t.strip_edges()
	var k := _editing
	_cancel_edit()
	_new_refresh()
	_request_command()
	if _new_rows.has(k):
		(_new_rows[k] as Control).grab_focus()


func _cancel_edit() -> void:
	_editing = ""
	_edit.visible = false
	_title.visible = true


func type_into(k: String, t: String) -> void:
	nw[k] = t
	_new_refresh()
	_request_command()


func _open_courses() -> void:
	for ch in _course_rows.get_children():
		_course_rows.remove_child(ch)
		ch.queue_free()
	for c in opts.get("courses", []):
		var r := Kit.value_row(String(c.id), String(c.name))
		r.set_value("넣음" if String(c.id) in nw.courses else "—")
		r.custom_minimum_size.y = 66                   # 대회 코스 13개가 한 화면에(긴 이름은 글자를 줄여 줄 안에)
		var nl := r.get_node("H/Name") as Label
		var fs := 26
		var fnt: Font = nl.get_theme_font(&"font")
		while fnt != null and fs > 18 and fnt.get_string_size(nl.text, HORIZONTAL_ALIGNMENT_LEFT, -1, fs).x > 400.0:
			fs -= 1
		nl.add_theme_font_size_override("font_size", fs)
		(r.get_node("H/Value") as Label).add_theme_font_size_override("font_size", 28)
		r.click_acts = true                          # 켜고 끄는 줄: 누르면 넣음 / 뺌
		r.stepped.connect(func(key, _d): _toggle_course(key, r))
		r.pressed.connect(func(): _toggle_course(String(c.id), r))
		_course_rows.add_child(r)
	_show("new_courses")
	focus_default()


func _toggle_course(cid: String, r: ValueRow) -> void:
	var cs: Array = nw.courses
	if cid in cs:
		cs.erase(cid)
	else:
		cs.append(cid)
	r.set_value("넣음" if cid in cs else "—")


func _request_command() -> void:
	if page not in ["new", "new_courses"]:
		return
	var inits: Array = opts.get("inits", [])
	var ws: Array = opts.get("wheres", [])
	var init = null
	if int(nw.init) > 0 and int(nw.init) < inits.size():
		init = inits[int(nw.init)]
	var where := {}
	if int(nw.where) < ws.size():
		var w: Dictionary = ws[int(nw.where)]
		where = {"kind": w.get("kind", "local"), "source": w.get("source", "local"), "gpu": w.get("gpu", 0)}
	SimLink.request("train_command", {"name": nw.name, "question": nw.question, "courses": nw.courses, "recipe": nw.recipe,
		"init": init, "where": where})


func _unhandled_input(ev: InputEvent) -> void:
	if not visible:
		return
	if page == "watch":
		if ev.is_action_pressed("ui_left") or ev.is_action_pressed("ui_right"):
			_step_rep(-1 if ev.is_action_pressed("ui_left") else 1)
			get_viewport().set_input_as_handled()
			return
		if ev.is_action_pressed("ui_up") or ev.is_action_pressed("ui_down"):
			_step_course(-1 if ev.is_action_pressed("ui_up") else 1)
			get_viewport().set_input_as_handled()
			return
		if ev.is_action_pressed("camera_next"):     # 레이스의 카메라 순환과 같은 키: 전체 <-> 대표 차 따라가기
			set_watch_camera("follow" if watch_cam == "full" else "full")
			get_viewport().set_input_as_handled()
			return
	if ev.is_action_pressed("ui_cancel"):
		_back()
		get_viewport().set_input_as_handled()


# ------------------------------------------------------------------ 학습 중인 차 전부 보기(M5-D)
func _open_watch() -> void:
	if world == null:
		return
	if fleet == null:
		fleet = FleetView.new()
		fleet.name = "Fleet"
		world.add_child(fleet)
	fleet.set_style(fleet_style)
	fleet.visible = true
	watch = {"source": run_src, "name": String(run.get("name", "")), "course": "", "rep": -1}
	_rep_cur = {}
	_rep_prev = {}
	_rep_boxes_key = ""
	_show("watch")
	_send_watch()


func set_watch_camera(m: String) -> void:
	watch_cam = m if m in ["full", "follow"] else "full"
	if page == "watch":
		camera.emit(watch_cam)
		_quiet_fx()


## 보기에서는 빛 번짐(글로우)을 끈다: 옅은 실루엣이 겹친 곳이 번져 덩어리로 보였다(11-29 PM). 다른 쪽으로 가면 set_camera가 되돌림
func _quiet_fx() -> void:
	if world != null and world.has_node("WorldEnvironment"):
		(world.get_node("WorldEnvironment") as WorldEnvironment).environment.glow_enabled = false


func set_fleet_style(st: String) -> void:
	fleet_style = st
	if fleet != null:
		fleet.set_style(st)


func _send_watch() -> void:
	_watch_alive = Time.get_ticks_msec() / 1000.0
	SimLink.request("train_watch", {"source": watch.get("source", "local"), "name": watch.get("name", ""),
		"rep": int(watch.get("rep", -1)), "course": String(watch.get("course", ""))})


func _close_watch() -> void:
	SimLink.request("train_unwatch", {})
	if fleet != null:
		var st := fleet.stats()
		print("TENTH_FLEET_STATS ", JSON.stringify(st))
		if App.args.has("capture-dir"):              # 자동 흐름: 보는 동안 잰 그리기 시간을 캡처 폴더에
			var fn := String(App.args["capture-dir"]).path_join("fleet_stats_%s.json" % String(watch.get("name", "")))
			var f := FileAccess.open(fn, FileAccess.WRITE)
			if f != null:
				f.store_string(JSON.stringify(st, " "))
		fleet.clear()
		fleet.visible = false
	if world != null:
		world.plan_view.set_plan(null)
		world.plan_view.visible = false
		world.boxes_view.setup([])
	watch = {}
	var cs: Array = run.get("courses", [])
	if not cs.is_empty():
		scene_course.emit(String(cs[0]))          # 장면을 코스 미리 보기로 되돌림(차는 출발 자리에)


func _on_fleet(m: Dictionary) -> void:
	fleet_last = m
	var x = m.get("x")
	if not (x is PackedFloat32Array):
		fleet.clear()
		return
	if String(watch.get("course", "")) == "":
		watch.course = String(m.get("course", ""))
	var rate := maxf(float(m.get("rate", 5.0)), 0.5)
	var idx: PackedInt32Array = m.get("idx", PackedInt32Array())
	# 실루엣 크기는 묶음 머리의 "car"(시뮬 충돌 상자 0.58 × 0.31)가 아니라 대표 차 3D 모형의 외곽(FleetView가 모형에서 잼)
	var r = m.get("rep")
	fleet.push(x, m.get("y"), m.get("yaw"), idx, 1.0 / rate, int(r.i) if r is Dictionary else -1)
	if r is Dictionary:
		_rep_prev = _rep_now() if not _rep_cur.is_empty() and int(_rep_cur.get("i", -1)) == int(r.i) else r
		_rep_cur = r
		_rep_t = Time.get_ticks_msec() / 1000.0
		_rep_dt = 1.0 / rate
		var key := str(int(r.i)) + ":" + str((r.get("boxes", []) as Array).size())
		if key != _rep_boxes_key:
			_rep_boxes_key = key
			world.boxes_view.setup(r.get("boxes", []))
			world.boxes_view.set_poses([], true)
		world.plan_view.visible = true
		world.plan_view.set_plan(r.get("plan"))
	elif int(watch.get("rep", -1)) < 0 or _rep_cur.is_empty():
		_step_rep(0)                              # 대표 차가 아직 없음: 바탕 지도 위의 첫 차로


func _rep_now() -> Dictionary:
	if _rep_cur.is_empty():
		return {}
	if _rep_prev.is_empty():
		return _rep_cur
	var a := clampf((Time.get_ticks_msec() / 1000.0 - _rep_t) / maxf(_rep_dt, 1e-3), 0.0, 1.0)
	var jump := absf(float(_rep_cur.x) - float(_rep_prev.x)) + absf(float(_rep_cur.y) - float(_rep_prev.y)) > 1.5
	if jump:
		return _rep_cur
	return {"i": _rep_cur.i, "x": lerpf(float(_rep_prev.x), float(_rep_cur.x), a), "y": lerpf(float(_rep_prev.y), float(_rep_cur.y), a),
		"yaw": lerp_angle(float(_rep_prev.yaw), float(_rep_cur.yaw), a)}


## 대표 차: 바탕 지도 위를 달리는 차(표시 bit 2) 가운데에서 차례로
func _step_rep(d: int) -> void:
	var idx: PackedInt32Array = fleet_last.get("idx", PackedInt32Array())
	var fl: PackedByteArray = fleet_last.get("flags", PackedByteArray())
	var cand: Array = []
	for k in idx.size():
		if k < fl.size() and (fl[k] & 4) != 0:
			cand.append(int(idx[k]))
	if cand.is_empty():
		return
	var cur := int(watch.get("rep", -1))
	var j := cand.find(cur)
	if j < 0:
		# 처음 고를 때: 바탕 지도 위에서 가장 빠른 차(계획 궤적이 잘 보이게)
		var spd: PackedFloat32Array = fleet_last.get("spd", PackedFloat32Array())
		var best := -1.0
		j = 0
		for k in idx.size():
			if k < fl.size() and (fl[k] & 4) != 0 and k < spd.size() and absf(spd[k]) > best:
				best = absf(spd[k])
				j = cand.find(int(idx[k]))
	else:
		j = posmod(j + d, cand.size())
	watch.rep = int(cand[j])
	_rep_cur = {}
	_rep_boxes_key = ""
	_send_watch()


## 보기의 마우스(글자 없는 화면): 왼쪽 누름 = 다음 차, 오른쪽 누름 = 카메라(전체 <-> 따라가기), 휠 = 코스
func _watch_mouse(ev: InputEvent) -> void:
	if page != "watch" or not (ev is InputEventMouseButton) or not (ev as InputEventMouseButton).pressed:
		return
	match (ev as InputEventMouseButton).button_index:
		MOUSE_BUTTON_LEFT:
			_step_rep(1)
		MOUSE_BUTTON_RIGHT:
			set_watch_camera("follow" if watch_cam == "full" else "full")
		MOUSE_BUTTON_WHEEL_UP:
			_step_course(-1)
		MOUSE_BUTTON_WHEEL_DOWN:
			_step_course(1)
		_:
			return
	_watch_input.accept_event()


func _step_course(d: int) -> void:
	var cs: Array = fleet_last.get("courses", [])
	if cs.size() < 2:
		return
	var ids := cs.map(func(c): return String(c.id))
	var j := ids.find(String(watch.get("course", "")))
	watch.course = String(ids[posmod(j + d, ids.size())])
	watch.rep = -1
	_rep_cur = {}
	scene_course.emit(String(watch.course))
	_send_watch()


func _process(_dt: float) -> void:
	if page != "watch" or not visible:
		return
	if Time.get_ticks_msec() / 1000.0 - _watch_alive > 2.0:
		_send_watch()                             # 살려 둠(서버는 8 s 끊기면 멈춤)
	var r := _rep_now()
	if not r.is_empty() and world != null:
		world.car_view.set_state({"x": float(r.x), "y": float(r.y), "yaw": float(r.yaw), "steer": 0.0})
