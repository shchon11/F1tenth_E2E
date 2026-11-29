## 훈련(4차 설계 05~10, docs/pm/sim-design-2026-11-30/SPEC.md §2~§5): 학습 실행 목록 -> 실행 하나 -> 비교.
## 한눈에 보여야 하는 것: 무엇이 돌고 있고, 어디까지 왔고, 가장 최근 점수가 얼마인가. 값은 서버가 읽은 실행 기록 그대로
## (progress.jsonl·scores.tsv·args.json·<실행>.log, f1sim/server/train_scan.py) — 지어낸 값 없음.
## - 목록(05): 묶음(ACE / 이 PC)마다 실행 줄(이름 + 최근 채점의 상자 접촉 + 지금 / 목표 업데이트). 고른 줄 아래에 값 넷
##   (분당 바퀴 · 속도 = 최근 5 업데이트 평균, 최고 랩 = 최근 채점, 남은 시간 = 남은 업데이트 × 최근 20 업데이트 평균 시간).
##   오른쪽 위 코스 · 구성 · 자리 · 차, 오른쪽 아래 분당 바퀴의 작은 추이(갈라져 나온 실행은 부모 구간을 45 %로). 장면 = 고른
##   실행의 학습 차 전부(도는 실행만, 닿지 않거나 멈춘 실행은 코스만). 주 버튼 없음: Enter·두 번 누름 = 실행 하나.
## - 실행 하나(06): 지점 · 조건(규칙 시험 / 실차 방식 / + 센서) · 점수 넷(IFAC 2026 규칙 차례: 상자 접촉 · 닿은 뒤 다음 만남에 또 닿음 ·
##   5초 넘게 멈춘 세션 · 최고 랩) · 달려 보기 · 차 보기 / 비교 / 질문 / 멈춤(이 PC의 도는 실행, 이름을 보인 뒤 한 번 더) / 뒤로.
##   그래프 셋(상자 접촉 · 멈춘 세션 · 최고 랩, 모두 위가 좋음), 기준선 가로선, 고른 지점 세로선. 달려 보기 = 체크포인트를 드라이버로
##   등록(원격은 받은 뒤) -> 곧바로 달리기 준비.
## - 받는 중(09): 주 버튼이 그 자리에서 '받는 중  3.2 / 5.1 MB' + 아래 변의 흰 선(서버 단계 메시지 download의 받은 바이트).
##   Esc = 받기를 그만둠(앱이 기다리지 않음), 실패 = '받지 못함' 2 s.
## - 비교(07): 장면 없이 바탕색. 조건 · 기준 · 실행마다 켬 / 끔(같은 코스만, 여섯까지). 그림 셋, 선 끝 이름표.
## - 비어 있음(08) · 닿지 않음(10): 실행이 하나도 없으면 묶음마다 값 줄 하나 + 주 버튼 새 훈련. 원격이 닿지 않으면 읽어 둔 목록을
##   t4로, 묶음 이름 옆 '닿지 않음', 오른쪽 위 마지막 칸 '읽음 시:분', 남은 시간 —, 학습 차 없음, 낱말 맨 앞 '다시 읽기'.
## (12-01 사용성) 목록: 한 번 누름 = 고르기, 두 번 누름·Enter = 열기. 올리기만 하면 아무것도 바뀌지 않는다. 휠 = 목록 굴림.
## 보기(차 보기, 글자 없음): 왼쪽 누름 = 다음 차, 오른쪽 누름 = 카메라, 휠 = 코스, Esc = 돌아감. 새 훈련은 명령만 만든다.
extends Control

signal back_pressed
signal scene_course(course_id: String)
signal run_driver(driver_id: String, course_id: String)
signal camera(mode: String)

const ROW_H := 92.0
const ROW_LOW := 72.0
const LIST_TOP := 262.0
const LIST_BOTTOM := 1020.0
const RIGHT_STREAK := 410.0           # 줄 안에서 무충돌 연속 값의 오른쪽 끝(화면 x 470)
const RIGHT_UPD := 600.0              # 업데이트 값의 오른쪽 끝(화면 x 660)
const T4 := Color(0.957, 0.957, 0.945, 0.30)
const STATUS := {"running": "도는 중", "finished": "끝남", "stopped": "멈춤"}
## 채점 조건: 규칙 시험 = IFAC 2026 예선 규칙 그대로의 시험(원격 규칙 채점기의 rules.tsv: Q1 -> Q2 -> Q3), 실차 방식 = 120 s 채점
const CONDS := {"rules": "규칙 시험(Q1→Q2→Q3)", "real": "실차 방식", "real+sensors": "실차 방식 + 센서"}
## 재접촉: 1,024세션을 합친 값만 보이고, 쌍이 이보다 적으면 흐리게
const REHIT_SESSIONS := 1024
const REHIT_FEW_PAIRS := 100
const BASE_CHOICES := ["scan31b u475", "hs43b u900", ""]
const COMPARE_MAX := 6
const REREAD_S := 30.0
const DRAW_IN_S := 0.4

var page := "list"                   # list | run | compare | watch | new | new_courses
var sources: Array = []
var pending: Array = []
var baselines: Array = []            # train_list의 기준선(코스마다): 목록 추이·비교
var run_baselines: Array = []        # train_run의 기준선(그 실행의 코스)
var focused := {}                    # {source, name} 또는 시험 실행 접은 줄이면 {source, name: "", fold: true}
var folds_open := {}
var run: Dictionary = {}             # train_run 메시지의 run
var run_src := ""
var run_stale := false
var parents := {}                    # "원천:이름" -> 부모 실행 자세히(분당 바퀴 곡선의 앞부분)
var ck_idx := -1
var _ck_user := false
var cond := "rules"
var base_name := "scan31b u475"
var busy := ""                       # 등록 중이면 그 드라이버 이름
var fetch := {}                      # 받는 중: {name, update, got, total, ratio, note}
var _fetch_fail_until := -1.0
var _ignore_reg := {}                # 그만둔 받기: 그 드라이버 등록이 와도 달리기로 넘어가지 않음
var _stop_armed := false
var compare_on := {}                 # "원천:이름" -> true
var compare_focus := ""
var opts: Dictionary = {}
var nw := {"name": "", "question": "", "courses": [], "recipe": "", "init": 0, "where": 0}
var cmd: Dictionary = {}
var _built := false
var _title: Label
var _pages := {}
var _veil: Control
var _band: Control
var _ink: ColorRect
# 목록
var _scroll: ListScroll
var _list: VBoxContainer
var _btns: Array = []
var _detail: MarginContainer
var _detail_vals := {}
var _list_words: MarginContainer
var _vals := {}
var _trend: Control
var _empty_box: VBoxContainer
var _empty_rows := {}
var _empty_new: Button
var _empty_words: MarginContainer
var _last_read := 0.0
var _scene_cid := ""                 # 장면에 올린 코스(같은 코스를 다시 미리 보기로 부르지 않게: 30 s마다 목록이 다시 와도 장면 그대로)
# 실행 하나
var _q: Label
var _run_rows := {}
var _go: Button
var _wait_box: Control
var _wait_l: Label
var _wait_r: Label
var _run_words: MarginContainer
var _run_vals := {}
var _graph: Control
var _anim_t0 := 0.0
var _sel_x := -1.0
# 비교
var _cmp_rows := {}
var _cmp_list: VBoxContainer
var _cmp_scroll: ListScroll
var _cmp_graph: Control
var _cmp_vals := {}
# 새 훈련(명령만)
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
# 학습 중인 차 전부(M5-D): 목록·실행 화면의 장면과 '차 보기'(글자 없는 전체 화면)가 같은 흐름을 쓴다
var world: Node3D
var fleet: FleetView
var fleet_style := "trail"
var watch_cam := "full"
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
	SimLink.stage_received.connect(_on_stage)
	visibility_changed.connect(func():
		if not visible:
			_watch_stop())


func _on_preview(_pv: Dictionary) -> void:
	if visible:
		call_deferred("_restore_camera")


## 미리 보기가 오면 앱이 카메라를 정하므로 그 뒤에 이 화면의 구도로 되돌린다(이 화면이 먼저 받으므로 뒤로 미룸)
func _restore_camera() -> void:
	if visible:
		camera.emit(scene_camera())
		if page == "watch":
			_quiet_fx()


## 지금 쪽의 장면 구도: 목록 = 위(x 740~1880, y 300~680), 실행 = 아래(그래프 밑), 보기 = 전체/따라가기
func scene_camera() -> String:
	match page:
		"watch": return watch_cam
		"run": return "low"
		"list": return "upper"
	return "overview"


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
	cond = String(Prefs.get_value("train_condition", "rules"))
	if not CONDS.has(cond):
		cond = "rules"
	base_name = String(Prefs.get_value("train_baseline", "scan31b u475"))
	# 비교: 장면 없이 바탕색(ink). 실행 <-> 비교 = 0.3 s에 나타남 / 사라짐
	_ink = ColorRect.new()
	_ink.color = Color(0.055, 0.059, 0.067)
	_ink.set_anchors_preset(Control.PRESET_FULL_RECT)
	_ink.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_ink.visible = false
	add_child(_ink)
	_veil = Kit.veil(self, 0.5)
	_band = Kit.band(self, true, 300.0, 0.9)
	_title = Kit.title(self, "훈련")
	_build_list()
	_build_run()
	_build_compare()
	_build_watch()
	_build_new()
	_show("list")


func _build_list() -> void:
	var pl := _page("list")
	_scroll = Kit.list_scroll(pl, Vector2(Kit.COL_X, LIST_TOP), Vector2(Kit.COL_W, LIST_BOTTOM - LIST_TOP))
	_list = VBoxContainer.new()
	_list.add_theme_constant_override("separation", 0)
	_list.custom_minimum_size = Vector2(Kit.COL_W, 0)
	_list.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_scroll.add_child(_list)
	# 고른 줄 아래의 값 넷(이름 22/500 t2, 값 28/700, 간격 44, 위 16 아래 22)
	_detail = MarginContainer.new()
	_detail.name = "Detail"
	_detail.add_theme_constant_override("margin_left", int(Kit.TEXT_X - Kit.COL_X))
	_detail.add_theme_constant_override("margin_top", 16)
	_detail.add_theme_constant_override("margin_bottom", 22)
	_detail.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var dh := HBoxContainer.new()
	dh.add_theme_constant_override("separation", 44)
	dh.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_detail.add_child(dh)
	for kv in [["lpm", "분당 바퀴"], ["speed", "속도"], ["best", "최고 랩"], ["eta", "남은 시간"]]:
		var v := VBoxContainer.new()
		v.mouse_filter = Control.MOUSE_FILTER_IGNORE
		v.add_theme_constant_override("separation", 2)
		v.add_child(Kit.label(String(kv[1]), &"Label22"))
		var val := Kit.label("—", &"Value28")
		val.add_theme_font_override("font", Look.font(700, true))
		v.add_child(val)
		dh.add_child(v)
		_detail_vals[kv[0]] = val
	var lc := Kit.column(pl, LIST_BOTTOM + 28, 0)
	lc.name = "Words"
	_list_words = Kit.words(["다시 읽기", "새 훈련", "비교", "뒤로"])
	lc.add_child(_list_words)
	Kit.word_button(_list_words, "다시 읽기").pressed.connect(func(): reread(true))
	Kit.word_button(_list_words, "새 훈련").pressed.connect(func(): _open_new())
	Kit.word_button(_list_words, "비교").pressed.connect(func(): _open_compare(String(focused.get("source", "")),
		String(focused.get("name", ""))))
	Kit.word_button(_list_words, "뒤로").pressed.connect(func(): back_pressed.emit())
	_vals = Kit.top_right(pl, [["코스", "course"], ["구성", "recipe"], ["자리", "place"], ["차", "cars"]])
	# 오른쪽 아래 작은 추이(x 1180~1600, y 936~1126)
	_trend = Control.new()
	_trend.name = "Trend"
	_trend.position = Vector2(1180, 900)
	_trend.size = Vector2(660, 240)
	_trend.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_trend.draw.connect(_draw_trend)
	pl.add_child(_trend)
	# 비어 있음(08): 묶음마다 값 줄 하나(t4, 초점 없음) + 주 버튼 새 훈련 + 다시 읽기 · 뒤로
	_empty_box = Kit.column(pl, Kit.CONTENT_Y, 6)
	_empty_box.name = "Empty"
	_empty_box.visible = false
	_empty_new = Kit.primary("새 훈련")
	_empty_new.pressed.connect(func(): _open_new())
	_empty_words = Kit.words(["다시 읽기", "뒤로"])
	Kit.word_button(_empty_words, "다시 읽기").pressed.connect(func(): reread(true))
	Kit.word_button(_empty_words, "뒤로").pressed.connect(func(): back_pressed.emit())


func _build_run() -> void:
	var pr := _page("run")
	_q = Kit.label("", &"Label22")
	_q.position = Vector2(Kit.TEXT_X, 232)
	_q.size = Vector2(Kit.COL_W - 36, 56)
	_q.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_q.max_lines_visible = 2
	_q.visible = false
	pr.add_child(_q)
	var rc := Kit.column(pr, Kit.CONTENT_Y, 6)
	for kv in [["ck", "지점"], ["cond", "조건"]]:
		var r := Kit.value_row(String(kv[0]), String(kv[1]))
		r.stepped.connect(func(k, d): _run_step(String(k), d))
		rc.add_child(r)
		_run_rows[kv[0]] = r
	# 점수 넷: 낮은 줄(72), 바꿀 수 없음(값은 기둥 안쪽 오른쪽 선에)
	# 점수 넷(IFAC 2026 규칙의 판정 차례에 맞춤): 상자 접촉(세션당, 가볍게 닿은 것 포함) · 닿은 뒤 다음 만남에 또 닿음 % ·
	# 5초 넘게 멈춘 세션 % · 최고 랩
	for kv in [["box", "상자 접촉"], ["rehit", "닿은 뒤 다음 만남에 또 닿음"], ["stall", "5초 넘게 멈춘 세션"], ["best", "최고 랩"]]:
		var ir := InfoRow.make(String(kv[0]), String(kv[1]), ROW_LOW)
		rc.add_child(ir)
		_run_rows[kv[0]] = ir
	rc.add_child(Kit.gap(38))
	_go = Kit.primary("달려 보기")
	_go.pressed.connect(_on_go)
	rc.add_child(_go)
	# 받는 중(09): 같은 크기, 채움 없음, 테두리 3px t4(비활성 모양), 왼쪽 '받는 중', 오른쪽 바이트, 아래 변 6px 흰 선
	_wait_box = Control.new()
	_wait_box.set_anchors_preset(Control.PRESET_FULL_RECT)
	_wait_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_wait_box.visible = false
	_wait_box.draw.connect(_draw_wait)
	_go.add_child(_wait_box)
	_wait_l = Kit.label("받는 중", &"Unit")
	_wait_l.position = Vector2(36, 0)
	_wait_l.size = Vector2(300, 112)
	_wait_l.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	_wait_box.add_child(_wait_l)
	_wait_r = Kit.label("", &"Unit")
	_wait_r.add_theme_font_override("font", Look.font(700, true))
	_wait_r.position = Vector2(Kit.COL_W - 336, 0)
	_wait_r.size = Vector2(300, 112)
	_wait_r.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	_wait_r.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	_wait_box.add_child(_wait_r)
	rc.add_child(Kit.gap(42))
	_run_words = Kit.words(["차 보기", "비교", "질문", "멈춤", "뒤로"])
	rc.add_child(_run_words)
	Kit.word_button(_run_words, "차 보기").pressed.connect(func(): _open_watch())
	Kit.word_button(_run_words, "비교").pressed.connect(func(): _open_compare(run_src, String(run.get("name", ""))))
	var qb := Kit.word_button(_run_words, "질문")
	qb.focus_entered.connect(func(): _q.visible = _q.text != "")
	qb.focus_exited.connect(func(): _q.visible = false)
	Kit.word_button(_run_words, "멈춤").pressed.connect(_on_stop)
	Kit.word_button(_run_words, "멈춤").focus_exited.connect(func():
		_stop_armed = false
		Kit.word_button(_run_words, "멈춤").text = "멈춤")
	Kit.word_button(_run_words, "뒤로").pressed.connect(func(): _back())
	_run_vals = Kit.top_right(pr, [["코스", "course"], ["구성", "recipe"], ["자리", "place"], ["업데이트당", "per"], ["남은 시간", "eta"]])
	_graph = Control.new()
	_graph.name = "Graph"
	_graph.position = Vector2(0, 0)
	_graph.size = Vector2(1920, 780)
	_graph.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_graph.draw.connect(_draw_run_graphs)
	pr.add_child(_graph)


func _build_compare() -> void:
	var pc := _page("compare")
	var rc := Kit.column(pc, Kit.CONTENT_Y, 6)
	for kv in [["cond", "조건"], ["base", "기준"]]:
		var r := Kit.value_row(String(kv[0]), String(kv[1]))
		r.stepped.connect(func(k, d): _cmp_step(String(k), d))
		rc.add_child(r)
		_cmp_rows[kv[0]] = r
	_cmp_scroll = Kit.list_scroll(pc, Vector2(Kit.COL_X, Kit.CONTENT_Y + 2 * (ROW_H + 6)), Vector2(Kit.COL_W, 6 * (ROW_LOW + 6)))
	_cmp_list = VBoxContainer.new()
	_cmp_list.add_theme_constant_override("separation", 6)
	_cmp_list.custom_minimum_size = Vector2(Kit.COL_W, 0)
	_cmp_list.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_cmp_scroll.add_child(_cmp_list)
	var wc := Kit.column(pc, Kit.CONTENT_Y + 2 * (ROW_H + 6) + 6 * (ROW_LOW + 6) + 30, 0)
	var w := Kit.words(["뒤로"])
	wc.add_child(w)
	Kit.word_button(w, "뒤로").pressed.connect(func(): _back())
	_cmp_vals = Kit.top_right(pc, [["코스", "course"], ["세션", "sessions"]])
	_cmp_graph = Control.new()
	_cmp_graph.name = "CompareGraph"
	_cmp_graph.position = Vector2.ZERO
	_cmp_graph.size = Vector2(1920, 1200)
	_cmp_graph.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_cmp_graph.draw.connect(_draw_compare)
	pc.add_child(_cmp_graph)


func _build_watch() -> void:
	var pw := _page("watch")
	_watch_input = Control.new()
	_watch_input.set_anchors_preset(Control.PRESET_FULL_RECT)
	_watch_input.mouse_filter = Control.MOUSE_FILTER_STOP
	_watch_input.gui_input.connect(_watch_mouse)
	pw.add_child(_watch_input)


func _build_new() -> void:
	var pn := _page("new")
	var nc := Kit.column(pn, 270, 6)
	for kv in [["name", "이름"], ["question", "질문"], ["courses", "코스"], ["recipe", "구성"], ["init", "이어 받기"],
			["where", "어디서"]]:
		var r := Kit.value_row(String(kv[0]), String(kv[1]))
		nc.add_child(r)
		_new_rows[kv[0]] = r
		r.stepped.connect(func(k, d): _new_step(k, d))
		if kv[0] in ["name", "question", "courses"]:
			r.click_acts = true
			r.pressed.connect(func(): _new_press(String(kv[0])))
	nc.add_child(Kit.gap(38))
	_launch = Kit.primary("띄우기")
	_launch.disabled = true                     # 이번 단계: 명령만 만든다(학습을 띄우는 권한·진행 중인 실행 보호)
	nc.add_child(_launch)
	nc.add_child(Kit.gap(42))
	var nw_words := Kit.words(["뒤로"])
	nc.add_child(nw_words)
	Kit.word_button(nw_words, "뒤로").pressed.connect(func(): _back())
	var cfilm := ColorRect.new()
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
	var pc := _page("new_courses")
	_course_scroll = Kit.list_scroll(pc, Vector2(Kit.COL_X, 250), Vector2(Kit.COL_W, 816))
	var cbw := Kit.column(pc, 1100, 0)
	var cb_words := Kit.words(["뒤로"])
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


func _show(p: String) -> void:
	var prev := page
	page = p
	for k in _pages:
		(_pages[k] as Control).visible = k == p
	if p != "list" and p != "run" and p != "watch":
		_watch_stop()
	camera.emit(scene_camera())
	if p == "watch":
		_quiet_fx()
	match p:
		"list":
			_title.text = "훈련"
		"run":
			_title.text = String(run.get("name", focused.get("name", "")))
		"compare":
			_title.text = "비교"
		"new":
			_title.text = "새 훈련"
		"new_courses":
			_title.text = "코스"
	_title.visible = not _edit.visible and p != "watch"
	_veil.visible = p != "watch" and p != "compare"
	_band.visible = p != "watch" and p != "compare"
	# 실행 <-> 비교: 장면이 0.3 s에 사라짐 / 나타남
	if p == "compare":
		_ink.visible = true
		_ink.modulate.a = 0.0
		create_tween().tween_property(_ink, "modulate:a", 1.0, 0.3)
	elif _ink.visible:
		if prev == "compare":
			var tw := create_tween()
			tw.tween_property(_ink, "modulate:a", 0.0, 0.3)
			tw.tween_callback(func(): _ink.visible = page == "compare")
		else:
			_ink.visible = false
	if p in ["run", "compare"]:
		_anim_t0 = App.elapsed_s()             # 들어올 때 선이 왼쪽에서 오른쪽으로 0.4 s에


func is_naming() -> bool:
	return _edit.visible


# ------------------------------------------------------------------ 열기·자료
func open() -> void:
	_build()
	_scene_cid = ""
	_show("list")
	reread(false)
	_refresh_list_scene()


## 목록을 다시 읽는다(원격은 서버가 30 s보다 자주 읽지 않음; force = '다시 읽기')
func reread(force: bool) -> void:
	_last_read = App.elapsed_s()
	SimLink.request("train_list", {"force": force} if force else {})


func _on_data(kind: String, m: Dictionary) -> void:
	match kind:
		"train_list":
			sources = m.get("sources", [])
			pending = m.get("pending", [])
			if m.has("baselines"):
				baselines = m.get("baselines", [])
			_rebuild()
			if page == "compare":
				_fill_compare()
		"train_run":
			var src := String(m.get("source", ""))
			var r: Dictionary = m.get("run", {})
			var nm := String(r.get("name", ""))
			if nm == String(run.get("name", "")) and src == run_src and page in ["run", "watch", "compare"]:
				var keep := _ck_update()
				run = r
				run_stale = bool(m.get("stale", false))
				run_baselines = m.get("baselines", [])
				var cks := _cks()
				ck_idx = cks.find(keep) if (_ck_user and keep >= 0) else cks.size() - 1
				if ck_idx < 0:
					ck_idx = cks.size() - 1
				_need_parent()
				_refresh_run()
			else:
				parents[src + ":" + nm] = r
				_graph.queue_redraw()
		"train_registered":
			var did := String(m.get("driver", ""))
			var dname := String(m.get("name", ""))
			busy = ""
			fetch = {}
			if _ignore_reg.has(dname):
				_ignore_reg.erase(dname)
				_refresh_run()
				return
			_refresh_run()
			var cs: Array = run.get("courses", [])
			run_driver.emit(did, String(cs[0]) if not cs.is_empty() else "")
		"train_status":
			var st := String(m.get("state", ""))
			if st in ["download_failed", "unreachable"] and busy != "":
				_fetch_failed()
			elif st == "stopped":
				_stop_armed = false
				reread(false)
		"train_fleet":
			if not watch.is_empty():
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


## 서버 단계 메시지: 체크포인트 받기(download)의 받은 바이트(4차 설계 09)
func _on_stage(m: Dictionary) -> void:
	if String(m.get("job", "")) != "download" or fetch.is_empty():
		return
	var st := String(m.get("state", ""))
	if String(m.get("code", "")) == "job" and st == "end":
		if not bool(m.get("ok", true)):
			_fetch_failed()
		return
	if m.get("ratio") != null:
		fetch["ratio"] = float(m.ratio)
	if String(m.get("note", "")) != "":
		fetch["note"] = String(m.note)
	_paint_go()


# ------------------------------------------------------------------ 값
## 채점 조건의 열쇠: ifac·real = 실차 방식, ifac+sensors·real+sensors = 실차 방식 + 센서(train_scan의 map / condition 열)
static func cond_key(row: Dictionary) -> String:
	var c := String(row.get("map", row.get("condition", "")))
	if c in ["ifac", "real", ""]:
		return "real"
	if c in ["ifac+sensors", "real+sensors", "sensors"]:
		return "real+sensors"
	return c


static func cond_name(c: String) -> String:
	return String(CONDS.get(c, c))


## 실행의 채점(그 조건, 업데이트 순): [{u, box, stall, best, sessions, rehit, rehit_pairs, rehit_sessions}]. 숫자 업데이트만
## (기준선 줄은 뺌). 규칙 시험 = rules.tsv(상자 접촉 = Q2 세션당, 멈춘 세션 = 100 - 완전 자율 %, 최고 랩 = Q3 최고 랩 중앙값),
## 실차 방식 = 120 s 채점(scores.tsv의 최고 랩 + scores_extra.tsv의 가벼운 것 포함 상자 접촉·5초 넘게 멈춘 세션).
## 재접촉은 조건과 상관없이 그 지점의 1,024세션 합산 판(<실행>.rehit/<u>.json)
static func scores_of(r: Dictionary, c: String) -> Array:
	var out: Array = []
	var rh: Dictionary = r.get("rehit", {}) if r.get("rehit") is Dictionary else {}
	if c == "rules":
		for x in r.get("rules_rows", []):
			var d: Dictionary = x
			var u = d.get("update")
			if not (u is float or u is int):
				continue
			var a = d.get("autonomy_pct")
			out.append({"u": int(u), "box": d.get("q2_box_contacts"), "stall": (100.0 - float(a)) if a != null else null,
				"best": d.get("q3_best_lap_med_s"), "sessions": d.get("sessions")})
	else:
		var rows: Array = r.get("score_rows", [])
		if rows.is_empty() and r.get("scores") is Dictionary:
			rows = (r.scores as Dictionary).get("rows", [])
		if rows.is_empty() and r.get("last_score") is Dictionary:
			rows = [r.last_score]                     # 옛 캐시(채점 줄 이전): 마지막 채점 하나
		var extra := {}
		for x in r.get("extra_rows", []):
			var e: Dictionary = x
			if e.get("update") != null and cond_key(e) == c:
				extra[int(e.update)] = e
		for x in rows:
			var d: Dictionary = x
			var u = d.get("update")
			if not (u is float or u is int) or cond_key(d) != c:
				continue
			var e: Dictionary = extra.get(int(u), {})
			out.append({"u": int(u), "box": e.get("box_contacts"), "stall": e.get("stall5_pct"), "best": d.get("best_lap_s"),
				"sessions": d.get("sessions")})
	for o in out:
		var k := str(int(o.u))
		if rh.has(k) and rh[k] is Dictionary and float((rh[k] as Dictionary).get("sessions", 0) if (rh[k] as Dictionary).get("sessions") != null else 0) >= REHIT_SESSIONS:
			o["rehit"] = (rh[k] as Dictionary).get("rate")
			o["rehit_pairs"] = (rh[k] as Dictionary).get("pairs")
	out.sort_custom(func(a, b): return int(a.u) < int(b.u))
	return out


static func latest(r: Dictionary, c: String) -> Dictionary:
	var s := scores_of(r, c)
	return s[s.size() - 1] if not s.is_empty() else {}


## 남은 시간 표기(단위 둘까지): 10시간 이상 '19시간', 그 아래 '4시간 20분', 1시간 아래 '35분'
static func fmt_eta(s: Variant) -> String:
	if s == null:
		return "—"
	var m := int(round(float(s) / 60.0))
	if m >= 600:
		return "%d시간" % int(round(float(m) / 60.0))
	if m >= 60:
		return "%d시간 %d분" % [m / 60, m % 60] if m % 60 != 0 else "%d시간" % (m / 60)
	return "%d분" % maxi(m, 1) if float(s) > 0.0 else "0분"


static func _num(v: Variant, f: String, scale: float = 1.0) -> String:
	return (f % (float(v) * scale)) if (v is float or v is int) else "—"


func _source(src: String) -> Dictionary:
	for s in sources:
		if String(s.get("id", "")) == src:
			return s
	return {}


func _reachable(src: String) -> bool:
	return _source(src).get("reachable") != false


func _find(src: String, name: String) -> Dictionary:
	for r in _source(src).get("runs", []):
		if String(r.name) == name:
			return r
	return {}


func _place(src: String, r: Dictionary) -> String:
	var sn := String(_source(src).get("name", src))
	return sn + (" GPU %d" % int(r.gpu) if r.get("gpu") != null else "")


func _course_text(r: Dictionary) -> String:
	var names: Array = r.get("course_names", [])
	return (String(names[0]) if names.size() == 1 else ("%d개" % names.size())) if not names.is_empty() else "—"


## 기준선(코스·조건이 맞는 것, 고른 이름). 없음이면 {}
func _baseline_for(courses: Array, c: String, from: Array = []) -> Dictionary:
	if base_name == "":
		return {}
	var list: Array = from if not from.is_empty() else baselines
	for b in list:
		if String(b.get("name", "")) != base_name or String(b.get("condition", "real")) != c:
			continue
		var bc := String(b.get("map", ""))
		if bc != "" and not courses.is_empty() and not courses.has(bc):
			continue
		return b
	return {}


# ------------------------------------------------------------------ 목록
func _rebuild() -> void:
	var keep := focused.duplicate()
	var sv := _scroll.scroll_vertical
	for c in _list.get_children():
		_list.remove_child(c)
		if c != _detail:
			c.queue_free()
	_btns.clear()
	var any_run := false
	for s in sources:
		if not (s.get("runs", []) as Array).is_empty():
			any_run = true
	_empty_box.visible = not any_run and page == "list"
	_scroll.visible = any_run
	_scroll.bar.visible = any_run
	_list_words.get_parent().visible = any_run
	_trend.visible = any_run
	((_vals.course as Label).get_meta("box") as Control).get_parent().visible = any_run      # 비어 있음(08): 오른쪽 위 줄 없음
	if not any_run:
		_fill_empty()
		for k in _vals:
			(_vals[k] as Label).text = "—"
		return
	# 묶음 차례: 도는 실행이 있는 묶음 먼저(그 안은 서버 차례)
	var groups: Array = sources.duplicate()
	groups.sort_custom(func(a, b):
		var ra := (a.get("runs", []) as Array).any(func(r): return String(r.get("status", "")) == "running")
		var rb := (b.get("runs", []) as Array).any(func(r): return String(r.get("status", "")) == "running")
		if ra != rb:
			return ra
		return sources.find(a) < sources.find(b))
	var first := true
	for s in groups:
		var runs: Array = s.get("runs", [])
		var src := String(s.get("id", ""))
		_list.add_child(_group_row(s, first))
		first = false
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
	var target: Button = null
	for b in _btns:
		if _is_focused(b, keep):
			target = b
	if target == null and not _btns.is_empty():
		target = _btns[0]
	if target != null:
		_focus_row(target)
		if is_visible_in_tree() and page == "list":
			target.grab_focus()
	_mark()
	_keep_scroll(sv, target)
	# 원격 묶음 이름 옆: 닿지 않음 / 읽는 중. 닿지 않으면 다시 읽기를 낱말 맨 앞에
	var any_unreach := sources.any(func(x): return x.get("reachable") == false)
	Kit.word_button(_list_words, "다시 읽기").visible = any_unreach


## 묶음 이름 줄(22/500 t2): 왼쪽 이름(+ 닿지 않음 / 읽는 중, 22/600 흰색), 첫 묶음은 오른쪽에 두 열의 이름
func _group_row(s: Dictionary, first: bool) -> Control:
	var c := Control.new()
	c.name = "Group_" + String(s.get("id", ""))
	c.custom_minimum_size = Vector2(Kit.COL_W, 30 + (0 if first else 26))
	c.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var y := 0.0 if first else 26.0
	var nm := Kit.label(String(s.get("name", "")), &"Label22")
	nm.position = Vector2(Kit.TEXT_X - Kit.COL_X, y)
	c.add_child(nm)
	var state := ""
	if s.get("reachable") == false:
		state = "닿지 않음"
	elif String(s.get("name", "")) in pending:
		state = "읽는 중"
	if state != "":
		var st := Kit.label(state, &"HudName", Look.WHITE)
		st.name = "State"
		var fw: Font = nm.get_theme_font(&"font")
		var w := fw.get_string_size(nm.text, HORIZONTAL_ALIGNMENT_LEFT, -1, 22).x if fw != null else 40.0
		st.position = Vector2(Kit.TEXT_X - Kit.COL_X + w + 14, y)
		c.add_child(st)
	if first:
		for kv in [["상자 접촉", RIGHT_STREAK], ["업데이트", RIGHT_UPD]]:
			var l := Kit.label(String(kv[0]), &"Label22")
			l.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
			l.position = Vector2(float(kv[1]) - 200, y)
			l.size = Vector2(200, 28)
			c.add_child(l)
	return c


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
	var u := _cell(("도는 중 %d" % n_run) if n_run > 0 else "", RIGHT_UPD, Look.DIM)
	u.name = "Upd"
	b.add_child(u)
	b.set_meta("cells", [u])
	b.set_meta("cell_color", Look.DIM)
	b.focus_entered.connect(func(): _on_fold_focus(src))
	b.focus_exited.connect(func(): _paint_cells(b))
	b.pressed.connect(func(): toggle_fold(src))
	return b


func toggle_fold(src: String) -> void:
	folds_open[src] = not folds_open.get(src, false)
	focused = {"source": src, "name": "", "fold": true}
	_rebuild()


func _on_fold_focus(src: String) -> void:
	focused = {"source": src, "name": "", "fold": true}
	_mark()
	_place_detail(null)
	for k in _vals:
		(_vals[k] as Label).text = "—"
	_trend.queue_redraw()
	_watch_stop()


## 줄 오른쪽의 값 한 칸(28/600 고정폭 숫자, 오른쪽 끝 right)
func _cell(text: String, right: float, col: Color) -> Label:
	var l := Kit.label(text, &"Value28", col)
	l.add_theme_font_override("font", Look.font(600, true))
	l.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	l.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	l.position = Vector2(right - 220, 0)
	l.size = Vector2(220, ROW_H)
	return l


func _row(src: String, r: Dictionary) -> Button:
	var b := Kit.word(String(r.name), ROW_H)
	b.add_theme_font_size_override("font_size", 52)
	b.custom_minimum_size = Vector2(Kit.COL_W, ROW_H)
	b.size_flags_horizontal = Control.SIZE_FILL
	b.set_meta("name", String(r.name))
	b.set_meta("source", src)
	# 멈춘 실행(끝난 실행 포함)·닿지 않는 원격의 줄은 t4
	var off := String(r.get("status", "")) != "running" or not _reachable(src)
	if off:
		b.add_theme_color_override("font_color", T4)
	var col := T4 if off else Look.DIM
	var ls := latest(r, cond)
	var st := _cell(_num(ls.get("box"), "%.2f"), RIGHT_STREAK, col)
	st.name = "Streak"
	b.add_child(st)
	var u := _cell("%d / %d" % [int(r.get("update", 0)), int(r.get("updates", 0))] if int(r.get("updates", 0)) > 0 else
		str(int(r.get("update", 0))), RIGHT_UPD, col)
	u.name = "Upd"
	b.add_child(u)
	b.set_meta("cells", [st, u])
	b.set_meta("cell_color", col)
	b.focus_entered.connect(func(): _on_focus(src, String(r.name)))
	b.focus_exited.connect(func(): _paint_cells(b))
	Kit.pickable(b, func(): _open_run(src, String(r.name)), func(): _on_focus(src, String(r.name)))
	return b


## 고른 줄만 흰 띠(초점이 낱말로 가도 남음). 오른쪽 숫자 글 색도 띠에 맞춤
func _mark() -> void:
	var chosen: Button = null
	for b in _btns:
		if is_instance_valid(b) and _is_focused(b, focused):
			chosen = b
	Kit.set_selected(_btns, chosen)
	for b in _btns:
		if is_instance_valid(b):
			_paint_cells(b)


func _paint_cells(b: Button) -> void:
	var lit := bool(b.get_meta("selected", false))
	for l in b.get_meta("cells", []):
		(l as Label).add_theme_color_override("font_color", Look.INK if lit else (b.get_meta("cell_color") as Color))


## 고른 실행 줄 바로 아래에 값 넷
func _place_detail(after: Button) -> void:
	if _detail.get_parent() != null:
		_detail.get_parent().remove_child(_detail)
	if after == null or not is_instance_valid(after) or after.get_parent() != _list:
		return
	_list.add_child(_detail)
	_list.move_child(_detail, after.get_index() + 1)


func _on_focus(src: String, name: String) -> void:
	focused = {"source": src, "name": name}
	_mark()
	var r := _find(src, name)
	var reach := _reachable(src)
	for b in _btns:
		if is_instance_valid(b) and _is_focused(b, focused):
			_place_detail(b)
	var ls := latest(r, cond)
	var lpm = r.get("laps_per_min_5", r.get("laps_per_min"))
	var spd = r.get("speed_5", r.get("speed"))
	_detail_vals.lpm.text = _num(lpm, "%.2f")
	_detail_vals.speed.text = _num(spd, "%.2f m/s")
	_detail_vals.best.text = _num(ls.get("best"), "%.2f s")
	var running := String(r.get("status", "")) == "running"
	_detail_vals.eta.text = fmt_eta(r.get("eta_s")) if (running and reach) else "—"
	_vals.course.text = _course_text(r)
	_vals.recipe.text = String(r.get("recipe", "")) if String(r.get("recipe", "")) != "" else "—"
	_vals.place.text = _place(src, r)
	_set_top_last(src, r)
	_trend.queue_redraw()
	var cs: Array = r.get("courses", [])
	if not cs.is_empty() and page == "list":
		_emit_scene(String(cs[0]))
	_refresh_list_scene()


func _emit_scene(cid: String) -> void:
	if cid == "" or cid == _scene_cid:
		return
	_scene_cid = cid
	scene_course.emit(cid)


## 오른쪽 위 마지막 칸: 차(학습 차 수), 원격이 닿지 않으면 '읽음 시:분'(마지막으로 읽은 시각)
func _set_top_last(src: String, r: Dictionary) -> void:
	var lab: Label = (_vals.cars.get_meta("box") as Control).get_child(0)
	var s := _source(src)
	if s.get("reachable") == false and s.get("read_at") != null:
		lab.text = "읽음"
		var t := Time.get_datetime_dict_from_unix_time(int(float(s.read_at)) + _tz_bias())
		_vals.cars.text = "%02d:%02d" % [int(t.hour), int(t.minute)]
	else:
		lab.text = "차"
		_vals.cars.text = str(int(r.envs)) if r.get("envs") != null else "—"


static func _tz_bias() -> int:
	return int(Time.get_time_zone_from_system().get("bias", 0)) * 60


## 목록의 장면: 고른 실행이 돌고 원격이 닿으면 학습 차 전부, 아니면 코스만
func _refresh_list_scene() -> void:
	if page != "list" or not visible:
		return
	var src := String(focused.get("source", ""))
	var nm := String(focused.get("name", ""))
	var r := _find(src, nm)
	if nm != "" and String(r.get("status", "")) == "running" and _reachable(src):
		_watch_start(src, nm)
	else:
		_watch_stop()


func _fill_empty() -> void:
	for c in _empty_box.get_children():
		_empty_box.remove_child(c)
		if not (c in [_empty_new, _empty_words]):
			c.queue_free()
	_empty_rows.clear()
	for s in sources:
		var r := InfoRow.make(String(s.get("id", "")), String(s.get("name", "")))
		var txt := "실행 없음"
		if s.get("reachable") == false:
			txt = "닿지 않음"
		elif String(s.get("name", "")) in pending:
			txt = "읽는 중"
		r.set_value(txt)
		r.set_faint(true)
		_empty_box.add_child(r)
		_empty_rows[String(s.get("id", ""))] = r
	_empty_box.add_child(Kit.gap(30))
	_empty_box.add_child(_empty_new)
	_empty_box.add_child(Kit.gap(30))
	_empty_box.add_child(_empty_words)
	if is_visible_in_tree() and page == "list":
		_empty_new.grab_focus()


## 작은 추이(05): 고른 실행의 분당 바퀴(진행 기록, 5 업데이트 평균; 업데이트 1 ~ 목표). 마지막 점만 채움 + 값,
## 갈라져 나온 실행은 부모의 갈라진 지점까지를 45 %로
func _draw_trend() -> void:
	var src := String(focused.get("source", ""))
	var r := _find(src, String(focused.get("name", "")))
	var own: Array = (r.get("lpm_trend", []) as Array).map(func(q): return {"u": int(q[0]), "lpm": float(q[1])})
	var par: Array = []
	var p = r.get("parent")
	if p is Dictionary:
		for q in _find(src, String(p.get("name", ""))).get("lpm_trend", []):
			if int(q[0]) <= int(p.get("update", 0)) and (own.is_empty() or int(q[0]) < int(own[0].u)):
				par.append({"u": int(q[0]), "lpm": float(q[1])})
	if own.is_empty():
		return
	var c := _trend
	var font := Look.font(500)
	var fb := Look.font(700, true)
	var x0 := 0.0
	var x1 := 420.0
	var y0 := 60.0
	var y1 := 180.0
	var umax := maxf(float(r.get("updates", 0)), float(own[own.size() - 1].u))
	var hi := 1.0
	for q in own + par:
		hi = maxf(hi, float(q.lpm) * 1.1)
	var xf := func(u: float) -> float: return x0 + (x1 - x0) * clampf((u - 1.0) / maxf(umax - 1.0, 1.0), 0.0, 1.0)
	var yf := func(v: float) -> float: return y1 - (y1 - y0) * clampf(v / hi, 0.0, 1.0)
	c.draw_string(font, Vector2(0, 34), "분당 바퀴", HORIZONTAL_ALIGNMENT_LEFT, -1, 22, Look.DIM)
	var tr := func(arr: Array) -> Array: return arr.map(func(q): return {"u": q.u, "v": q.lpm})
	_line_series(c, tr.call(par), xf, yf, 0.45, 1.0)
	_line_series(c, tr.call((par.slice(par.size() - 1) if not par.is_empty() else []) + own), xf, yf, 1.0, 1.0)
	var lp: Dictionary = own[own.size() - 1]
	var pt := Vector2(xf.call(float(lp.u)), yf.call(float(lp.lpm)))
	c.draw_circle(pt, 7.0, Look.WHITE)
	c.draw_string(fb, pt + Vector2(18, 44), "%.2f" % float(lp.lpm), HORIZONTAL_ALIGNMENT_LEFT, -1, 30, Look.WHITE)
	c.draw_string(font, Vector2(x0, y1 + 46), "u1", HORIZONTAL_ALIGNMENT_LEFT, -1, 22, Color(Look.WHITE, 0.60))
	c.draw_string(font, Vector2(x1 - 160, y1 + 46), "u%d" % int(umax), HORIZONTAL_ALIGNMENT_RIGHT, 160, 22, Color(Look.WHITE, 0.60))


## 점과 선: alpha(부모 45 %), last_filled = 마지막 점만 채운 점(반지름 7). join = 앞 묶음의 마지막 점에서 이어 그림
func _plot_points(c: Control, pts: Array, xf: Callable, yf: Callable, key: String, alpha: float, last_filled: bool, col: Color,
		width: float, r: float, join: Array = [], frac: float = 1.0) -> void:
	var line := PackedVector2Array()
	if not join.is_empty():
		var jp: Dictionary = join[join.size() - 1]
		if jp.get(key) != null:
			line.append(Vector2(xf.call(float(jp.u)), yf.call(float(jp[key]))))
	var dots: Array = []
	for p in pts:
		if p.get(key) == null:
			continue
		var v := Vector2(xf.call(float(p.u)), yf.call(float(p[key])))
		line.append(v)
		dots.append(v)
	var xmax := -INF
	if frac < 1.0 and line.size() > 0:
		var xa := line[0].x
		var xb := line[line.size() - 1].x
		xmax = lerpf(xa, xb, frac)
	var cc := Color(col, col.a * alpha)
	if line.size() >= 2:
		var clipped := PackedVector2Array()
		for i in line.size():
			if xmax > -INF and line[i].x > xmax:
				if i > 0:
					var a := line[i - 1]
					var t := (xmax - a.x) / maxf(line[i].x - a.x, 1e-6)
					clipped.append(a.lerp(line[i], t))
				break
			clipped.append(line[i])
		if clipped.size() >= 2:
			c.draw_polyline(clipped, cc, width, true)
	for i in dots.size():
		var v: Vector2 = dots[i]
		if xmax > -INF and v.x > xmax + 0.5:
			continue
		if last_filled and i == dots.size() - 1:
			c.draw_circle(v, r + 2.0, cc)
		else:
			c.draw_circle(v, r, Color(Look.INK, alpha))
			c.draw_arc(v, r, 0, TAU, 20, cc, 2.0, true)


## 부모 실행의 채점(갈라진 지점까지): 같은 원천의 목록에서
func _parent_scores(src: String, r: Dictionary) -> Array:
	var p = r.get("parent")
	if not (p is Dictionary):
		return []
	var pr := _find(src, String(p.get("name", "")))
	var out: Array = []
	for x in scores_of(pr, cond):
		if int(x.u) <= int(p.get("update", 0)):
			out.append(x)
	return out


# ------------------------------------------------------------------ 실행 하나(06)
func _open_run(src: String, name: String) -> void:
	focused = {"source": src, "name": name}
	run = _find(src, name).duplicate(true)
	run_src = src
	run_stale = not _reachable(src)
	run_baselines = []
	ck_idx = _cks().size() - 1
	_ck_user = false
	_stop_armed = false
	fetch = {}
	busy = ""
	_show("run")
	_refresh_run()
	focus_default()
	SimLink.request("train_run", {"source": src, "name": name})
	_need_parent()
	if String(run.get("status", "")) == "running" and _reachable(src):
		_watch_start(src, name)
	else:
		_watch_stop()
	var cs: Array = run.get("courses", [])
	if not cs.is_empty():
		_emit_scene(String(cs[0]))


## 갈라져 나온 실행: 부모의 진행 기록(분당 바퀴 곡선 앞부분)을 한 번 읽는다
func _need_parent() -> void:
	var p = run.get("parent")
	if not (p is Dictionary):
		return
	var key := run_src + ":" + String(p.get("name", ""))
	if parents.has(key) or _find(run_src, String(p.get("name", ""))).is_empty():
		return
	parents[key] = {}
	SimLink.request("train_run", {"source": run_src, "name": String(p.get("name", ""))})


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


func _run_step(k: String, d: int) -> void:
	if k == "ck":
		_step_ck(d)
	elif k == "cond":
		_cycle_cond(d)
		_refresh_run()


func _conds() -> Array:
	var out: Array = ["rules", "real", "real+sensors"]
	for s in sources:
		for r in s.get("runs", []):
			for x in r.get("score_rows", []):
				var k := cond_key(x)
				if not out.has(k):
					out.append(k)
	return out


func _cycle_cond(d: int) -> void:
	var cs := _conds()
	cond = String(cs[posmod(cs.find(cond) + d, cs.size())])
	Prefs.set_value("train_condition", cond)


func _score_at(u: int) -> Dictionary:
	for x in scores_of(run, cond):
		if int(x.u) == u:
			return x
	return {}


## '달려 보기'를 쓸 수 있나: 이 PC 실행은 체크포인트가 있으면, 원격은 닿거나 이미 받아 둔 지점이면
func _can_run(u: int) -> bool:
	if u < 0:
		return false
	if run_src == "local" or _reachable(run_src):
		return true
	return (run.get("downloaded", []) as Array).has(u)


func _refresh_run() -> void:
	var cks := _cks()
	var u := _ck_update()
	_q.text = String(run.get("question", "")).trim_prefix("질문:").strip_edges()
	_run_rows.ck.set_value(("u%d" % u) if u >= 0 else "—", cks.size() > 1)
	_run_rows.cond.set_value(cond_name(cond), _conds().size() > 1)
	var sc := _score_at(u) if u >= 0 else {}
	_run_rows.box.set_value(_num(sc.get("box"), "%.2f"), false)
	_run_rows.rehit.set_value(_num(sc.get("rehit"), "%.1f %%", 100.0), false)
	(_run_rows.rehit as InfoRow).set_faint(sc.get("rehit") != null and float(sc.get("rehit_pairs", 0) if sc.get("rehit_pairs") != null else 0) < REHIT_FEW_PAIRS)
	_run_rows.stall.set_value(_num(sc.get("stall"), "%.0f %%"), false)
	_run_rows.best.set_value(_num(sc.get("best"), "%.2f s"), false)
	var running := String(run.get("status", "")) == "running"
	Kit.word_button(_run_words, "멈춤").visible = run_src == "local" and running
	# 오른쪽 위: 코스 · 구성 · 자리 · 업데이트당 · 남은 시간(끝난 실행은 끝남 + 날짜)
	_run_vals.course.text = _course_text(run)
	_run_vals.recipe.text = String(run.get("recipe", "")) if String(run.get("recipe", "")) != "" else "—"
	_run_vals.place.text = _place(run_src, run)
	var per_lab: Label = (_run_vals.per.get_meta("box") as Control).get_child(0)
	var eta_lab: Label = (_run_vals.eta.get_meta("box") as Control).get_child(0)
	if String(run.get("status", "")) == "finished":
		per_lab.text = "끝남"
		var t := Time.get_datetime_dict_from_unix_time(int(float(run.get("updated_at", 0.0))) + _tz_bias())
		_run_vals.per.text = "%02d-%02d" % [int(t.month), int(t.day)]
		(_run_vals.eta.get_meta("box") as Control).visible = false
	else:
		per_lab.text = "업데이트당"
		eta_lab.text = "남은 시간"
		(_run_vals.eta.get_meta("box") as Control).visible = true
		_run_vals.per.text = _num(run.get("sec_per_update"), "%.0f s")
		_run_vals.eta.text = fmt_eta(run.get("eta_s")) if (running and _reachable(run_src)) else "—"
	_paint_go()
	_graph.queue_redraw()


## 주 버튼: 달려 보기 / 받는 중(09) / 받지 못함(2 s) / 꺼짐(닿지 않고 받아 둔 것도 없음)
func _paint_go() -> void:
	var u := _ck_update()
	var waiting := not fetch.is_empty()
	_wait_box.visible = waiting
	if waiting:
		_go.text = ""
		_go.disabled = true
		var note := String(fetch.get("note", ""))
		_wait_r.text = note
		_wait_box.queue_redraw()
		return
	if _fetch_fail_until > App.elapsed_s():
		_go.text = "받지 못함"
		_go.disabled = true
		return
	_go.text = "달려 보기"
	_go.disabled = busy != "" or not _can_run(u)


func _draw_wait() -> void:
	var w := _wait_box.size.x
	var h := _wait_box.size.y
	var r := clampf(float(fetch.get("ratio", 0.0)), 0.0, 1.0)
	if r > 0.0:
		_wait_box.draw_rect(Rect2(0, h - 6, w * r, 6), Look.WHITE)


func _on_go() -> void:
	var u := _ck_update()
	if not _can_run(u) or busy != "" or not fetch.is_empty():
		return
	busy = "%s u%d" % [String(run.get("name", "")), u]
	var remote := run_src != "local" and not (run.get("downloaded", []) as Array).has(u)
	if remote:
		fetch = {"name": busy, "update": u, "ratio": 0.0, "note": ""}
	_paint_go()
	SimLink.request("train_register", {"source": run_src, "name": String(run.get("name", "")), "update": u})


## 받기를 그만둠(Esc): 앱이 기다리지 않는다(서버는 받던 파일을 마저 받아 드라이버로 등록해 둘 수 있다)
func _fetch_cancel() -> void:
	if fetch.is_empty():
		return
	_ignore_reg[String(fetch.get("name", ""))] = true
	fetch = {}
	busy = ""
	_paint_go()


func _fetch_failed() -> void:
	fetch = {}
	busy = ""
	_fetch_fail_until = App.elapsed_s() + 2.0
	_paint_go()


## 멈춤(이 PC의 도는 실행): 한 번 더 눌러야 멈춘다(학습 프로세스를 끝냄)
func _on_stop() -> void:
	var b := Kit.word_button(_run_words, "멈춤")
	if not _stop_armed:
		_stop_armed = true
		b.text = "%s 학습을 멈춤: 한 번 더" % String(run.get("name", ""))      # 확인: 실행 이름을 보이고 한 번 더 눌러야 멈춘다
		return
	_stop_armed = false
	b.text = "멈춤"
	SimLink.request("train_stop", {"source": run_src, "name": String(run.get("name", ""))})


## 그래프 셋(06): x 800~1740, 가로축 업데이트 1 ~ 지금. 축 상자·눈금·범례 없음
func _draw_run_graphs() -> void:
	if page != "run":
		return
	var c := _graph
	var font := Look.font(500)
	var fb := Look.font(700, true)
	var X0 := 800.0
	var X1 := 1740.0
	var now_u := maxf(float(run.get("update", 0)), 2.0)
	var xf := func(u: float) -> float: return X0 + (X1 - X0) * clampf((u - 1.0) / maxf(now_u - 1.0, 1.0), 0.0, 1.0)
	var frac := clampf((App.elapsed_s() - _anim_t0) / DRAW_IN_S, 0.0, 1.0)
	var sel := float(_ck_update())
	var own := scores_of(run, cond)
	var par := _parent_scores(run_src, run)
	var bl := _baseline_for(run.get("courses", []), cond, run_baselines)
	# 그래프 셋 = 점수 ① ③ ④(모두 작을수록 좋음 -> 위가 좋음). 분당 바퀴는 목록의 작은 추이
	var specs := [["box", "상자 접촉", 206.0, 250.0, 340.0, true, "%.2f", "box"],
		["stall", "5초 넘게 멈춘 세션", 392.0, 436.0, 526.0, true, "%.0f %%", "stall"],
		["best", "최고 랩", 578.0, 600.0, 690.0, true, "%.2f", "best"]]
	for sp in specs:
		var key := String(sp[0])
		c.draw_string(font, Vector2(X0, float(sp[2])), String(sp[1]), HORIZONTAL_ALIGNMENT_LEFT, -1, 22, Look.DIM)
		var vals: Array = []
		for p in own + par:
			if p.get(key) != null:
				vals.append(float(p[key]))
		var bv = bl.get(String(sp[7])) if not bl.is_empty() else null
		if bv != null:
			vals.append(float(bv))
		if vals.is_empty():
			continue
		var lo: float = vals.min()
		var hi: float = vals.max()
		var pad := maxf((hi - lo) * 0.1, 0.05 if key == "best" else (2.0 if key == "stall" else 0.2))
		lo -= pad
		hi += pad
		var ya := float(sp[3])
		var yb := float(sp[4])
		var inv := bool(sp[5])
		var yf := func(v: float) -> float:
			var k := (v - lo) / maxf(hi - lo, 1e-6)
			return (ya + (yb - ya) * k) if inv else (yb - (yb - ya) * k)
		if bv != null:
			var y: float = yf.call(float(bv))
			c.draw_line(Vector2(X0, y), Vector2(X1, y), Color(Look.WHITE, 0.30), 2.0)
			# 기준 이름·값: 선 위 왼쪽 끝. 선이 그림 맨 위에 붙으면(위가 좋음 = 기준이 가장 좋을 때) 그림 이름과 겹치지 않게 선 아래에
			var ty := y - 10.0 if y - ya > 30.0 else y + 26.0
			c.draw_string(font, Vector2(X0, ty), "%s  %s" % [String(bl.name), String(sp[6]) % float(bv)],
				HORIZONTAL_ALIGNMENT_LEFT, -1, 22, Color(Look.WHITE, 0.60))
		_plot_points(c, par, xf, yf, key, 0.45, false, Look.WHITE, 3.5, 6.0, [], frac)
		_plot_points(c, own, xf, yf, key, 1.0, false, Look.WHITE, 3.5, 6.0, par, frac)
		for p in own:
			if int(p.u) == int(sel) and p.get(key) != null and frac >= 1.0:
				c.draw_circle(Vector2(xf.call(sel), yf.call(float(p[key]))), 9.0, Look.WHITE)
		if not own.is_empty() and own[own.size() - 1].get(key) != null:
			var lv := float(own[own.size() - 1][key])
			c.draw_string(fb, Vector2(X1 + 18, yf.call(lv) + 10), String(sp[6]) % lv, HORIZONTAL_ALIGNMENT_LEFT, -1, 30, Look.WHITE)
	# 고른 지점: 세로선(2px, 45 %, y 222~700) + 위의 u번호(28/700), 0.15 s에 따라감
	if sel >= 1.0:
		var want: float = xf.call(sel)
		_sel_x = want if _sel_x < 0.0 else _sel_x
		c.draw_line(Vector2(_sel_x, 222), Vector2(_sel_x, 700), Color(Look.WHITE, 0.45), 2.0)
		c.draw_string(fb, Vector2(_sel_x - 80, 206), "u%d" % int(sel), HORIZONTAL_ALIGNMENT_CENTER, 160, 28, Look.WHITE)
	c.draw_string(font, Vector2(X0, 734), "u1", HORIZONTAL_ALIGNMENT_LEFT, -1, 22, Color(Look.WHITE, 0.60))
	var right := "u%d" % int(run.get("update", 0)) + ((" / %d" % int(run.get("updates", 0))) if int(run.get("updates", 0)) > 0 else "")
	c.draw_string(font, Vector2(X1 - 300, 734), right, HORIZONTAL_ALIGNMENT_RIGHT, 300, 22, Color(Look.WHITE, 0.60))


## 진행 기록의 분당 바퀴를 n 업데이트 이동 평균으로: [{u, v}]
static func _smooth(ser: Dictionary, n: int) -> Array:
	var ups: Array = ser.get("update", [])
	var raw: Array = ser.get("laps_per_min", [])
	var out: Array = []
	var win: Array = []
	var acc := 0.0
	for j in mini(ups.size(), raw.size()):
		var v := float(raw[j]) if raw[j] != null else 0.0
		win.append(v)
		acc += v
		if win.size() > n:
			acc -= float(win.pop_front())
		out.append({"u": int(ups[j]), "v": acc / win.size()})
	return out


func _line_series(c: Control, pts: Array, xf: Callable, yf: Callable, alpha: float, frac: float) -> void:
	if pts.size() < 2:
		return
	var line := PackedVector2Array()
	var xa: float = xf.call(float(pts[0].u))
	var xb: float = xf.call(float(pts[pts.size() - 1].u))
	var xmax := lerpf(xa, xb, frac) if frac < 1.0 else INF
	for q in pts:
		var v := Vector2(xf.call(float(q.u)), yf.call(float(q.v)))
		if v.x > xmax:
			break
		line.append(v)
	if line.size() >= 2:
		c.draw_polyline(line, Color(Look.WHITE, alpha), 2.5, true)


# ------------------------------------------------------------------ 비교(07)
func _open_compare(src: String, name: String) -> void:
	var r := _find(src, name)
	if r.is_empty() and name != "" and String(run.get("name", "")) == name:
		r = run
	compare_on.clear()
	compare_focus = src + ":" + name if name != "" else ""
	var cs: Array = r.get("courses", [])
	if name != "":
		compare_on[src + ":" + name] = true
		var p = r.get("parent")
		if p is Dictionary and not _find(src, String(p.get("name", ""))).is_empty():
			compare_on[src + ":" + String(p.get("name", ""))] = true
	# 같은 코스의 도는 실행(여섯까지)
	for s in sources:
		for x in s.get("runs", []):
			if compare_on.size() >= COMPARE_MAX:
				break
			if String(x.get("status", "")) == "running" and _same_course(x, cs) and not scores_of(x, cond).is_empty():
				compare_on[String(s.get("id", "")) + ":" + String(x.name)] = true
	_watch_stop()
	_show("compare")
	_fill_compare()
	focus_default()


func _same_course(x: Dictionary, cs: Array) -> bool:
	if cs.is_empty():
		return true
	var xc: Array = x.get("courses", [])
	return not xc.is_empty() and String(xc[0]) == String(cs[0])


## 비교에 올릴 수 있는 실행: 채점이 있는 실행(그 조건). 고른 실행과 코스가 다르면 켤 수 없음(t4)
func _compare_runs() -> Array:
	var out: Array = []
	for s in sources:
		for x in s.get("runs", []):
			if scores_of(x, cond).is_empty():
				continue
			out.append({"key": String(s.get("id", "")) + ":" + String(x.name), "src": String(s.get("id", "")), "run": x})
	out.sort_custom(func(a, b): return bool(compare_on.get(a.key, false)) and not bool(compare_on.get(b.key, false)))
	return out


func _compare_course() -> Array:
	var k := compare_focus if compare_focus != "" else (String(compare_on.keys()[0]) if not compare_on.is_empty() else "")
	if k == "":
		return []
	var p := k.split(":", true, 1)
	return _find(p[0], p[1]).get("courses", [])


func _fill_compare() -> void:
	_cmp_rows.cond.set_value(cond_name(cond), _conds().size() > 1)
	_cmp_rows.base.set_value(base_name if base_name != "" else "없음")
	var keep := ""
	var fo := get_viewport().gui_get_focus_owner() if is_inside_tree() else null
	if fo is ValueRow and _cmp_list.is_ancestor_of(fo):
		keep = String((fo as ValueRow).key)
	for c in _cmp_list.get_children():
		_cmp_list.remove_child(c)
		c.queue_free()
	var cs := _compare_course()
	for e in _compare_runs():
		var ok := _same_course(e.run, cs)
		var r := Kit.value_row(String(e.key), String(e.run.name))
		r.custom_minimum_size.y = ROW_LOW
		r.click_acts = true
		var on := bool(compare_on.get(e.key, false)) and ok
		r.set_value("켬" if on else "끔", ok)
		if not on:
			(r.get_node("H/Name") as Label).add_theme_color_override("font_color", T4)
			r.set_value_color(T4)
		if ok:
			r.stepped.connect(func(k, _d): _toggle_compare(String(k)))
			r.pressed.connect(func(): _toggle_compare(String(e.key)))
		r.focus_entered.connect(func():
			compare_focus = String(e.key)
			_cmp_graph.queue_redraw())
		_cmp_list.add_child(r)
		if String(e.key) == keep:
			r.call_deferred("grab_focus")
	var c0: Array = cs
	var names: Array = []
	for s in sources:
		for x in s.get("runs", []):
			if not (x.get("courses", []) as Array).is_empty() and String((x.courses as Array)[0]) == (String(c0[0]) if not c0.is_empty() else ""):
				names = x.get("course_names", [])
				break
		if not names.is_empty():
			break
	_cmp_vals.course.text = String(names[0]) if not names.is_empty() else "—"
	var sess := "—"
	for k in compare_on:
		var p := String(k).split(":", true, 1)
		var l := latest(_find(p[0], p[1]), cond)
		if l.get("sessions") != null:
			sess = str(int(l.sessions))
			break
	_cmp_vals.sessions.text = sess
	_cmp_graph.queue_redraw()


func _toggle_compare(key: String) -> void:
	if compare_on.get(key, false):
		compare_on.erase(key)
	elif compare_on.size() < COMPARE_MAX:
		compare_on[key] = true
	compare_focus = key
	_fill_compare()


func _cmp_step(k: String, d: int) -> void:
	if k == "cond":
		_cycle_cond(d)
	elif k == "base":
		var i := BASE_CHOICES.find(base_name)
		base_name = String(BASE_CHOICES[posmod(i + d, BASE_CHOICES.size())])
		Prefs.set_value("train_baseline", base_name)
	_fill_compare()


## 그림 셋(07): x 800~1540, 상자 접촉 · 5초 넘게 멈춘 세션 · 최고 랩(모두 위가 좋음). 색 없음: 초점 실행만 흰색 4px + 채운 점, 나머지 50 %
## 2.5px + 빈 점. 선 끝 이름표(x 1568~1824): 실행 이름 + 마지막 값, 값 순서대로, 겹치면 30씩 밀어 냄. 기준도 같은 열에
func _draw_compare() -> void:
	if page != "compare":
		return
	var c := _cmp_graph
	var font := Look.font(500)
	var fb := Look.font(700)
	var X0 := 800.0
	var X1 := 1540.0
	var frac := clampf((App.elapsed_s() - _anim_t0) / DRAW_IN_S, 0.0, 1.0)
	var lines: Array = []                    # [{key, name, pts, focus}]
	var umax := 50.0
	for k in compare_on:
		var p := String(k).split(":", true, 1)
		var r := _find(p[0], p[1])
		if r.is_empty():
			continue
		var pts := _parent_scores(p[0], r) + scores_of(r, cond)
		for q in pts:
			umax = maxf(umax, float(q.u))
		lines.append({"key": k, "name": String(r.name), "pts": pts, "focus": String(k) == compare_focus})
	umax = ceilf(umax / 50.0) * 50.0
	var xf := func(u: float) -> float: return X0 + (X1 - X0) * clampf((u - 1.0) / maxf(umax - 1.0, 1.0), 0.0, 1.0)
	var bl := _baseline_for(_compare_course(), cond)
	var specs := [["box", "상자 접촉", 168.0, 200.0, 440.0, true, "%.2f", "box"],
		["stall", "5초 넘게 멈춘 세션", 488.0, 520.0, 730.0, true, "%.0f %%", "stall"],
		["best", "최고 랩", 778.0, 810.0, 1040.0, true, "%.2f s", "best"]]
	for sp in specs:
		var key := String(sp[0])
		c.draw_string(font, Vector2(X0, float(sp[2])), String(sp[1]), HORIZONTAL_ALIGNMENT_LEFT, -1, 22, Look.DIM)
		var scale := 1.0
		var vals: Array = []
		for ln in lines:
			for q in ln.pts:
				if q.get(key) != null:
					vals.append(float(q[key]) * scale)
		var bv = bl.get(String(sp[7])) if not bl.is_empty() else null
		if bv != null:
			vals.append(float(bv) * scale)
		if vals.is_empty():
			continue
		var lo: float = vals.min()
		var hi: float = vals.max()
		var pad := maxf((hi - lo) * 0.1, 0.05)
		lo -= pad
		hi += pad
		var ya := float(sp[3])
		var yb := float(sp[4])
		var inv := bool(sp[5])
		var yf := func(v: float) -> float:
			var kk := (v * scale - lo) / maxf(hi - lo, 1e-6)
			return (ya + (yb - ya) * kk) if inv else (yb - (yb - ya) * kk)
		var labels: Array = []               # [y, name, value text, focus]
		if bv != null:
			var y: float = yf.call(float(bv))
			c.draw_line(Vector2(X0, y), Vector2(X1, y), Color(Look.WHITE, 0.30), 2.0)
			labels.append([y, String(bl.name), String(sp[6]) % (float(bv) * scale), false])
		for pass_focus in [false, true]:
			for ln in lines:
				if bool(ln.focus) != pass_focus:
					continue
				var col := Look.WHITE if ln.focus else Color(Look.WHITE, 0.50)
				_plot_points(c, ln.pts, xf, yf, key, 1.0, ln.focus, col, 4.0 if ln.focus else 2.5, 6.0, [], frac)
				var last := {}
				for q in ln.pts:
					if q.get(key) != null:
						last = q
				if not last.is_empty():
					labels.append([yf.call(float(last[key])), String(ln.name), String(sp[6]) % (float(last[key]) * scale), ln.focus])
		labels.sort_custom(func(a, b): return float(a[0]) < float(b[0]))
		var yprev := -INF
		for lb in labels:
			var y := maxf(float(lb[0]), yprev + 30.0)
			yprev = y
			var col2 := Look.WHITE if bool(lb[3]) else Color(Look.WHITE, 0.60)
			var f2: Font = fb if bool(lb[3]) else font
			c.draw_string(f2, Vector2(1568, y + 8), String(lb[1]), HORIZONTAL_ALIGNMENT_LEFT, 180, 22, col2)
			c.draw_string(f2, Vector2(1824 - 120, y + 8), String(lb[2]), HORIZONTAL_ALIGNMENT_RIGHT, 120, 22, col2)
	c.draw_string(font, Vector2(X0, 1090), "u1", HORIZONTAL_ALIGNMENT_LEFT, -1, 22, Color(Look.WHITE, 0.60))
	c.draw_string(font, Vector2(X1 - 160, 1090), "u%d" % int(umax), HORIZONTAL_ALIGNMENT_RIGHT, 160, 22, Color(Look.WHITE, 0.60))


# ------------------------------------------------------------------ 초점·뒤로
func focus_default() -> void:
	if not is_inside_tree():
		return
	match page:
		"list":
			if _empty_box.visible:
				_empty_new.grab_focus()
				return
			for b in _btns:
				if _is_focused(b, focused):
					b.grab_focus()
					return
			if not _btns.is_empty():
				_btns[0].grab_focus()
			else:
				Kit.word_button(_list_words, "새 훈련").grab_focus()
		"run":
			_run_rows.ck.grab_focus()
		"compare":
			_cmp_rows.cond.grab_focus()
		"new":
			_new_rows.name.grab_focus()
		"new_courses":
			if _course_rows.get_child_count() > 0:
				(_course_rows.get_child(0) as Control).grab_focus()


func primary_button() -> Button:
	if page == "run":
		return _go
	if page == "new":
		return _launch
	if page == "list" and _empty_box.visible:
		return _empty_new
	return null


func _back() -> void:
	if _edit.visible:
		_cancel_edit()
		return
	match page:
		"watch":
			_show("run")
			if String(run.get("status", "")) != "running" or not _reachable(run_src):
				_watch_stop()
			camera.emit(scene_camera())
			focus_default()
		"run":
			if not fetch.is_empty():
				_fetch_cancel()                 # 받는 중 Esc = 받기를 그만둠
				return
			_show("list")
			reread(false)
			_refresh_list_scene()
			focus_default()
		"compare":
			if String(run.get("name", "")) != "" and focused.get("name", "") == run.get("name", ""):
				_show("run")
				if String(run.get("status", "")) == "running" and _reachable(run_src):
					_watch_start(run_src, String(run.get("name", "")))
			else:
				_show("list")
				_refresh_list_scene()
			focus_default()
		"new":
			_show("list")
			reread(false)
			_refresh_list_scene()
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


# ------------------------------------------------------------------ 새 훈련(명령만)
func _open_new() -> void:
	_watch_stop()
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
	_new_rows.name.set_value(String(nw.name) if String(nw.name) != "" else "—", false)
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
	if k in ["name", "question", "courses"]:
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
		r.custom_minimum_size.y = 66
		var nl := r.get_node("H/Name") as Label
		var fs := 26
		var fnt: Font = nl.get_theme_font(&"font")
		while fnt != null and fs > 18 and fnt.get_string_size(nl.text, HORIZONTAL_ALIGNMENT_LEFT, -1, fs).x > 400.0:
			fs -= 1
		nl.add_theme_font_size_override("font_size", fs)
		(r.get_node("H/Value") as Label).add_theme_font_size_override("font_size", 28)
		r.click_acts = true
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
		if ev.is_action_pressed("camera_next"):
			set_watch_camera("follow" if watch_cam == "full" else "full")
			get_viewport().set_input_as_handled()
			return
	if ev.is_action_pressed("ui_cancel"):
		_back()
		get_viewport().set_input_as_handled()


# ------------------------------------------------------------------ 학습 중인 차 전부(M5-D)
## 목록·실행 화면의 장면에서 그 실행의 학습 차를 그리기 시작(같은 실행이면 그대로)
func _watch_start(src: String, name: String) -> void:
	if world == null:
		return
	if fleet == null:
		fleet = FleetView.new()
		fleet.name = "Fleet"
		world.add_child(fleet)
	if String(watch.get("source", "")) == src and String(watch.get("name", "")) == name:
		return
	if not watch.is_empty():
		_watch_stop()
	fleet.set_style(fleet_style)
	fleet.visible = true
	watch = {"source": src, "name": name, "course": "", "rep": -1}
	_rep_cur = {}
	_rep_prev = {}
	_rep_boxes_key = ""
	_send_watch()


func _watch_stop() -> void:
	if watch.is_empty():
		return
	SimLink.request("train_unwatch", {})
	if fleet != null:
		var st := fleet.stats()
		print("TENTH_FLEET_STATS ", JSON.stringify(st))
		if App.args.has("capture-dir"):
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
	# 차(대표 차가 있던 자리)를 출발 자리로 되돌리게 코스 미리 보기를 다시
	var c0 := _scene_cid
	_scene_cid = ""
	if visible and page in ["list", "run"]:
		_emit_scene(c0)


## 차 보기(글자 없는 전체 화면): 같은 흐름을 전체 / 따라가기 카메라로
func _open_watch() -> void:
	if world == null:
		return
	_watch_start(run_src, String(run.get("name", "")))
	_show("watch")


func set_watch_camera(m: String) -> void:
	watch_cam = m if m in ["full", "follow"] else "full"
	if page == "watch":
		camera.emit(watch_cam)
		_quiet_fx()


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


func _on_fleet(m: Dictionary) -> void:
	if String(m.get("name", "")) != String(watch.get("name", "")):
		return
	fleet_last = m
	var x = m.get("x")
	if not (x is PackedFloat32Array):
		fleet.clear()
		return
	if String(watch.get("course", "")) == "":
		watch.course = String(m.get("course", ""))
	var rate := maxf(float(m.get("rate", 5.0)), 0.5)
	var idx: PackedInt32Array = m.get("idx", PackedInt32Array())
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
		_step_rep(0)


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
	_emit_scene(String(watch.course))
	_send_watch()


func _process(dt: float) -> void:
	if not visible:
		return
	var now := App.elapsed_s()
	# 그래프: 들어올 때 0.4 s에 그려지고, 고른 지점 세로선이 0.15 s에 따라감
	if page == "run":
		var want := -1.0
		var u := float(_ck_update())
		if u >= 1.0:
			var now_u := maxf(float(run.get("update", 0)), 2.0)
			want = 800.0 + 940.0 * clampf((u - 1.0) / maxf(now_u - 1.0, 1.0), 0.0, 1.0)
		if want >= 0.0 and absf(want - _sel_x) > 0.5:
			_sel_x = want if _sel_x < 0.0 else lerpf(_sel_x, want, 1.0 - exp(-dt / 0.05))
			_graph.queue_redraw()
		if now - _anim_t0 < DRAW_IN_S + 0.05:
			_graph.queue_redraw()
		if _fetch_fail_until > 0.0 and now >= _fetch_fail_until:
			_fetch_fail_until = -1.0
			_paint_go()
	elif page == "compare" and now - _anim_t0 < DRAW_IN_S + 0.05:
		_cmp_graph.queue_redraw()
	# 목록을 30 s마다 조용히 다시 읽는다(원격이 닿지 않은 뒤에도)
	if page in ["list", "run"] and now - _last_read > REREAD_S:
		reread(false)
	if watch.is_empty():
		return
	if Time.get_ticks_msec() / 1000.0 - _watch_alive > 2.0:
		_send_watch()                             # 살려 둠(서버는 8 s 끊기면 멈춤)
	var r := _rep_now()
	if not r.is_empty() and world != null:
		world.car_view.set_state({"x": float(r.x), "y": float(r.y), "yaw": float(r.yaw), "steer": 0.0})
