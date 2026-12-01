## 훈련(4차 설계 05~10 + 12-01 다시 짬): 학습 실행 목록(오른쪽 = 고른 실행의 학습 추이) -> 관전(학습 차를 주행 화면처럼) / 비교.
## 값은 서버가 읽은 실행 기록 그대로(progress.jsonl·scores.tsv·rules.tsv·args.json·<실행>.log, f1sim/server/train_scan.py) -- 지어낸 값 없음.
## - 목록(왼쪽): 묶음(허브 PC / 서버 ACE·NEO / 이 PC)마다 실행 줄 = 윗줄 이름 + 네 목표의 최신 값(상자 접촉 · 또 닿음 · 5초 넘는 멈춤 ·
##   최고 랩, 그 조건의 점수가 없으면 '채점 전' 한 칸), 아랫줄 도는 중/끝남 · update 지금/목표 · 남은 시간. 보이는 실행 = 도는 것 +
##   고른 조건의 점수가 있는 끝난 실행, 나머지는 묶음 끝 '지난 실행 n개' 한 줄로 접음(누르면 펼침). 그 아래 조건 줄 · 주 버튼 관전 ·
##   낱말(다시 읽기 · 새 훈련 · 뒤로).
## - 오른쪽(고른 실행): 위 = 지점(체크포인트, ‹ ›·←/→·그래프 누름) + 그 지점·조건의 점수 넷(없으면 흐린 '채점 전'),
##   가운데 = 학습 추이 그림 넷(TrendGraphs: 업데이트마다, 부모 구간은 흐리게, 채점의 최고 랩 = 점), 아래 낱말 = 달려 보기 · 비교 ·
##   자세히(누르면 그림 자리에 구성 · 자리 · 업데이트당 · 질문) · 멈춤(이 PC의 도는 실행). 오른쪽 위는 코스(닿지 않으면 + 읽음 시:분).
##   장면 없음(바탕색). 그래프에 마우스를 올리면 그 업데이트의 값을 보일 뿐 아무것도 바뀌지 않는다.
## - 관전(Enter · 두 번 누름 · 관전): 학습 차 전부를 주행 화면처럼. 따라가는 차 = 진짜 모형 + 계획 궤적(그 차가 학습이 계획을
##   내보내는 차일 때) + 상자, 다른 차 = 차 모형의 흐린 실루엣(FleetView). 차 바꾸기 = ←/→ · 화면의 ‹ › · 차를 누름, 시점 = ↑/↓ ·
##   시점 키 · 오른쪽 누름(따라가기 → 위 → 전체). HUD: 속도, 이번 랩 · 최고 랩(학습 묶음에 없으면 —), 접촉 표시, 오른쪽 위
##   실행 · update · 차 n / 전체(바탕 지도를 달리는 차). Esc · 뒤로 = 목록.
##   (12-02) 그래프 판(오른쪽, G · '그래프'로 켜고 끔): 오른쪽 그림(TrendGraphs) 그대로 + 비교 목록(보는 지도를 달리는 학습,
##   누르면 그 학습의 선을 겹침·뺌). 겹친 학습·색은 목록 그래프와 같은 것(코스마다 하나, Prefs "trend_overlays").
## - 받는 중(09): '달려 보기' 낱말이 그 자리에서 '받는 중  3.2 / 5.1 MB' + 받은 만큼 찬 선(WaitMark). 이 PC 실행은 드라이버로
##   등록하는 동안 '만드는 중'. Esc = 받기를 그만둠, 실패 = 그 자리에 까닭 + 다시.
## - 기다림(WaitMark, 0.3 s 문턱 · 0.6 s 최소 · 실패 = 까닭 + 다시): 목록을 처음 읽을 때·다시 읽기 = 제목 옆 '읽는 중', 원격 묶음을
##   읽는 동안 그 묶음 이름 옆 '읽는 중'(처음 읽는 허브는 '허브' 묶음 이름을 먼저), 고른 실행의 추이를 처음 읽는 동안 그림 자리
##   '읽는 중', 관전에 들어가 학습 차가 올 때까지 오른쪽 아래 '연결 중', 따라갈 차를 바꾼 뒤 그 차의 계획이 올 때까지 '받는 중'.
## - 비교(07): 장면 없이 바탕색. 조건 · 기준 · 실행마다 켬 / 끔(같은 코스만, 여섯까지). 그림 셋, 선 끝 이름표(이름만).
## - 비어 있음(08) · 닿지 않음(10): 실행이 하나도 없으면 묶음마다 값 줄 하나 + 주 버튼 새 훈련. 원격이 닿지 않으면 읽어 둔 목록을
##   t4로, 묶음 이름 옆 '닿지 않음', 오른쪽 위 마지막 칸 '읽음 시:분', 남은 시간 —, 관전 꺼짐, 낱말 맨 앞 '다시 읽기'.
## (12-01 사용성) 목록: 한 번 누름 = 고르기, 두 번 누름·Enter·주 버튼 = 관전. 올리기만 하면 아무것도 바뀌지 않는다. 휠 = 목록 굴림.
extends Control

signal back_pressed
signal scene_course(course_id: String)
signal run_driver(driver_id: String, course_id: String)
signal camera(mode: String)

const ROW_H := 92.0
const ROW_LOW := 72.0
const RUN_ROW_H := 104.0              # 실행 줄(두 줄: 이름 + 네 목표 / 도는 중 · update · 남은 시간)
## 네 목표 칸의 오른쪽 끝(줄 안 x): 상자 접촉 · 또 닿음 · 5초 넘는 멈춤 · 최고 랩
const GOAL_RIGHT := [348.0, 438.0, 528.0, 624.0]     # (12-01) 머리 "5초 정지"·"베스트 랩"이 겹치지 않게 간격 90~96
const GOAL_HEAD := [Copy.GOAL_BOX, Copy.GOAL_REHIT, Copy.GOAL_STALL, Copy.GOAL_BEST]
const LIST_TOP := 262.0
const LIST_BOTTOM := 830.0
const T4 := Color(0.957, 0.957, 0.945, 0.30)
const STATUS := {"running": Copy.RUN_RUNNING, "finished": Copy.RUN_DONE, "stopped": Copy.RUN_DONE}
## 조건 한 줄 = 시험(규칙 시험 / 평소 시험 = 120 s 실차 방식) × 차 물리(대회 차 / 기본 차). 목록·점수·그래프·비교가 모두 이것 하나를
## 따른다. 기본 = 대회 차 물리로 잰 규칙 시험(시험 도구 F1SIM_EXAM_CAR=comp_car_..., 결과 폴더 이름 끝 _comp_car_...)
const CONDS := {"comp": Copy.COND_COMP, "rules": Copy.COND_RULES, "real": Copy.COND_REAL,
	"real+sensors": Copy.COND_REAL_SENSORS}
## 재접촉: 1,024세션을 합친 값만 보이고, 쌍이 이보다 적으면 흐리게
const REHIT_SESSIONS := 1024
const REHIT_FEW_PAIRS := 100
const BASE_CHOICES := ["scan31b u475", "hs43b u900", ""]
const COMPARE_MAX := 6
const REREAD_S := 30.0
const TREND_EVERY_S := 30.0          # 고른 실행의 추이를 다시 묻는 간격(도는 실행의 그림이 자람)
const DETAIL_EVERY_S := 60.0
const DRAW_IN_S := 0.4
const SIDE_X := 800.0                # 오른쪽 글 시작선(그림의 x 시작과 같음)
const STRIP_Y := 168.0
const GRAPH_Y := 290.0
const SIDE_WORDS_Y := 1086.0
const STAT_X := [1040.0, 1230.0, 1420.0, 1610.0]
## 관전
const VIEWS := ["follow", "bev", "full"]       # 주행 화면의 시점: 따라가기 · 위(차를 가운데, 바로 위) · 전체
const STEP_S := 0.1                  # 학습 결정 하나 = 시뮬 0.1 s (live_fleet 묶음 하나)
const SNAP_M := 1.5
const PICK_M := 0.9                  # 차를 누름: 이 거리 안의 가장 가까운 차(전체 시점은 2배)
## (12-02) 관전 그래프 판(오른쪽): 오른쪽 위 띠(코스 · 학습 · 업데이트 · 차) 아래부터 속도 줄 위까지. 그림(u1 ~ 끝) x 1180~1680,
## 눈금 값은 그 왼쪽, 선 끝 글은 오른쪽 띠 끝(1824)까지. 비교 목록은 그림 아래(줄 넷이 보이고 휠로 굴림). 따라가기 · 위 시점의
## 차(화면 가운데)는 판 왼쪽에 남고, 전체 시점은 판이 켜진 동안 코스를 판 왼쪽(W_FULL_REGION)에 맞춘다
const W_VEIL_X := 1030.0             # 막이 시작하는 곳(여기서 0 -> 판 왼쪽에서 진함). 따라가는 차(화면 가운데 960 ± 60)는 막 밖
const W_PANEL_X := 1110.0
const W_PANEL_R := 1824.0
const W_GRAPH_X := 1180.0
const W_GRAPH_W := 500.0
const W_GRAPH_Y := 176.0
const W_GH := 88.0
const W_GSTEP := 146.0               # 마지막 그림 아래 14 px(목록 그림과 같은 틈: 선 끝 이름과 가로 눈금 글이 겹치지 않게)
const W_CMP_ROW_H := 46.0
const W_CMP_ROWS := 4
const W_FULL_REGION := Rect2(90, 230, 990, 810)
const SHORT_UPDATES := 50            # 짧은 실행(서버 training.SHORT_UPDATES와 같은 수): 비교 목록에서 뺌

var page := "list"                   # list | compare | watch | new | new_courses
var sources: Array = []
var pending: Array = []
var baselines: Array = []            # train_list의 기준선(코스마다): 비교
var focused := {}                    # 고른 실행 {source, name}(오른쪽 그래프·값). 이전 학습 줄은 바꾸지 않음(12-01)
var folds_open := {}                 # {PAST: 펼침?}
## (12-01) 이전 학습 줄(모든 묶음의 지난 실행을 한 줄로, 목록 맨 아래). 누름·Enter = 펼침/접힘만: 고른 실행·그래프는 그대로
const PAST := "past"
var _fold_has_focus := false          # 키 초점이 이전 학습 줄에 있음(다시 그린 뒤 그 줄로 되돌림)
var trends := {}                     # "원천:이름" -> {trend, t}
## (12-01) 추이에 겹쳐 보는 다른 학습("원천:이름", 많아야 3): 목록 줄에 올려 두고 C 또는 그 줄 오른쪽 누름으로 넣고 뺌.
## (12-02) 코스마다 한 벌: 코스 id -> [[열쇠, 색 번호], ...](넣은 차례). 훈련 목록은 고른 학습의 첫 코스, 관전은 보는 지도의 것을
## 보이고 바꾼다(관전 비교 목록 = 같은 벌). 색 번호 = 넣을 때 비어 있는 가장 작은 번호: 하나를 빼도 다른 학습의 색은 그대로이고
## 두 화면에서 같은 학습은 같은 색. 앱 설정(Prefs "trend_overlays")에 남는다
var overlay_sets := {}
var overlay_keys: Array:                 # 훈련 목록이 보는 벌(고른 학습의 첫 코스)의 열쇠들, 넣은 차례
	get:
		return ov_keys(_list_course())
const OVERLAY_MAX := 3
var _hover_row: Array = []           # 마우스가 올라간 실행 줄 [원천, 이름](C가 그 줄을 겹침; 올리기만으로는 아무것도 안 바뀜)
var details := {}                    # "원천:이름" -> {run, t}  (train_run: 자세히·체크포인트 파일·부모)
var ck_u := -1                       # 고른 지점(체크포인트 업데이트)
var _ck_user := false
var _side_key := ""                  # 오른쪽이 보이는 실행(바뀌면 그림이 새로 그려지고 지점이 기본으로)
var cond := "comp"
var base_name := "scan31b u475"
var busy := ""                       # 등록 중이면 그 드라이버 이름
var fetch := {}                      # 받는 중: {name, update, ratio, note}
var _fetch_fail_until := -1.0
var _ignore_reg := {}                # 그만둔 받기: 그 드라이버 등록이 와도 달리기로 넘어가지 않음
var _stop_armed := false
var compare_on := {}                 # "원천:이름" -> true
var compare_focus := ""
var opts: Dictionary = {}
var nw := {"name": "", "question": "", "courses": [], "recipe": "", "init": 0, "where": 0}
var cmd: Dictionary = {}
## (12-01) 실행 위치: 고를 때마다 새로 읽는 GPU 상태(train_gpus {wheres, mem, down}) + 띄우기 진행
var gpus: Dictionary = {}
var _gpus_asked := -100.0
var launch_state: Dictionary = {}          # {name, state, note, tail}
var launch_wait: WaitMark
var _launch_note: Label
var _cmd_on := false                      # 명령 원문은 '상세 정보'에서만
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
## (12-01) 목록 줄의 지난 값(실행마다): 다시 읽어 줄을 새로 지을 때 바뀐 숫자는 그 값에서 0.25 s에 굴러감(NumRoll)
var _row_prev := {}
var _list_words: MarginContainer
var _cond_row: ValueRow
var _watch_btn: Button
var _lower: VBoxContainer
var _vals := {}
var _empty_box: VBoxContainer
var _empty_rows := {}
var _empty_new: Button
var _empty_words: MarginContainer
var _last_read := 0.0
var _scene_cid := ""
# 오른쪽(고른 실행)
var _side: Control
var _ck_val: Label
var _ck_prev: Button
var _ck_next: Button
var _stat_vals: Array = []           # [Label] 상자 · 또 닿음 · 5 s 멈춤 · 최고 랩
var _stat_boxes: Array = []
var _none: Label
var graphs: TrendGraphs
var _more: Label
var more_on := false
var _side_words: MarginContainer
var _go_line: ColorRect
# 비교
var _cmp_rows := {}
var _cmp_list: VBoxContainer
var _cmp_scroll: ListScroll
var _cmp_graph: Control
var _cmp_vals := {}
var _anim_t0 := 0.0
# 새 훈련(명령만)
var _new_rows := {}
var _launch: Button
var _cmd_label: Label
var _cmd_name: Label
var _new_vals := {}
var _course_rows: VBoxContainer
var _course_scroll: ListScroll
var _edit: LineEdit
var _editing := ""
# 관전(M5-D + 12-01): 학습 차 전부(FleetView) + 따라가는 차(world.car_view) + 그 차의 계획(world.plan_view)
var world: Node3D
var fleet: FleetView
var fleet_style := "cars"             # (12-01) 기본은 입체만(바닥의 꼬리 띠가 겹쳐 지저분했다), trail = 꼬리도
## (12-01 관전 "왜 이렇게 버벅여") 학습 차 전부·따라가는 차·계획을 한 시계로: 묶음을 쓴 학습 쪽 시각(wt)으로 고르게 재생(지터 버퍼)
var _wclock := PlayClock.new()
var _fx_q: Array = []                 # 재생 시계가 지나면 그릴 접촉 고리 [[시각, x, y, 세게]]
var _upd_wait := false                # 묶음이 끊긴 동안 '갱신 중'을 보이는 중
var watch_cam := "follow"
var watch := {}                      # {source, name, course, rep(따라가는 차 번호)}
var fleet_last: Dictionary = {}
var _watch_alive := 0.0
var _watch_input: Control
var _w_vals := {}                    # 오른쪽 위: run · upd · car
var _w_speed: Label
## (12-02) 관전의 그래프 판(오른쪽): 목록의 그림(TrendGraphs) 그대로 + 비교 목록. G · '그래프'로 켜고 끔(설정 watch_trends에 기억).
## 12-01의 작은 선 넷(TrendStrip)은 뺐다(책임자: "그래프 이런 식으로 말고 이거 자체를 볼 수 있게. 비교할 수 있는 것도")
var _w_panel: Control
var _w_veil: TextureRect
var _w_graphs: TrendGraphs
var _w_cmp_head: Label
var _w_cmp_scroll: ListScroll
var _w_cmp_list: VBoxContainer
var _w_cmp_sig := ""                 # 비교 목록을 지은 것(코스 + 후보 + 켬): 같으면 다시 짓지 않음
var _w_now_u := 0                    # 학습 차 묶음의 update(그림의 세로선)
var _w_picking := false              # 키보드로 비교 목록에 들어감(Tab): ↑↓ 줄, Enter · Space · ←→ 켬/끔, Tab · Esc 나옴
var _w_ov_ask_t := -INF
var w_trend_wait: WaitMark           # 그래프 판: 보는 학습·겹친 학습의 추이를 받는 동안
var _w_trend_words: MarginContainer
var _trend_ask_t := -INF
var _w_lap: Label
var _w_best: Label
var _w_contact: Label
var _w_prev: Button
var _w_next: Button
var _follow := {}                    # 마지막으로 따라간 자리 {i, x, y}
var _contact_until := -1.0
var _was_contact := false
var _rep_boxes_key := ""
var _plan_on := false
# 기다림 표시
var list_wait: WaitMark              # 목록 처음 읽기 · 다시 읽기(제목 옆)
var trend_wait: WaitMark             # 고른 실행의 추이(그림 자리)
var go_wait: WaitMark                # 달려 보기: 받는 중 · 만드는 중('달려 보기' 낱말 자리)
var watch_wait: WaitMark             # 관전: 연결 중 · 계획 받는 중(오른쪽 아래)
var _group_waits := {}               # 묶음 id -> WaitMark(그 묶음 이름 옆 '읽는 중')
var _list_forced := false
var _rep_seen := false               # 이 관전에서 계획(rep)이 온 적이 있나(없으면 계획을 기다리지 않음)
var _go_key := ""                    # 달려 보기로 기다리는 드라이버('<실행> u<번호>')
var new_wait: WaitMark               # 새 훈련: 고를 것(구성·이어 받기·어디서)과 명령을 읽는 동안(제목 옆)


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


## 지금 쪽의 장면 구도: 관전 = 고른 시점, 그 밖은 바탕색이 덮음(조감)
func scene_camera() -> String:
	return watch_cam if page == "watch" else "overview"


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
	cond = String(Prefs.get_value("train_cond", "comp"))      # (12-01) 새 열쇠: 예전 "규칙 시험" 고름이 기본 차로 남지 않게
	if not CONDS.has(cond):
		cond = "comp"
	base_name = String(Prefs.get_value("train_baseline", "scan31b u475"))
	watch_cam = String(Prefs.get_value("train_view", "follow"))
	if not watch_cam in VIEWS:
		watch_cam = "follow"
	overlay_sets = load_overlays(Prefs.get_value("trend_overlays", {}))
	# 목록·비교: 장면 없이 바탕색(ink). 관전으로 가면 0.3 s에 사라짐
	_ink = ColorRect.new()
	_ink.color = Color(0.055, 0.059, 0.067)
	_ink.set_anchors_preset(Control.PRESET_FULL_RECT)
	_ink.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_ink.visible = false
	add_child(_ink)
	_veil = Kit.veil(self, 0.5)
	_band = Kit.band(self, true, 300.0, 0.9)
	_title = Kit.title(self, Copy.TRAIN_TITLE)
	_build_list()
	_build_compare()
	_build_watch()
	_build_new()
	_build_waits()
	_show("list")


func _build_waits() -> void:
	list_wait = WaitMark.make("train_list", Vector2.ZERO).beside(_title)
	list_wait.retry_pressed.connect(func(): reread(true))
	add_child(list_wait)
	trend_wait = WaitMark.make("train_trend", Vector2(SIDE_X, GRAPH_Y + 18))
	trend_wait.retry_pressed.connect(func():
		var k := _key()
		if k != "":
			trends.erase(k)
			_need(String(focused.source), String(focused.name)))
	_side.add_child(trend_wait)
	go_wait = WaitMark.make("train_go", Vector2.ZERO).attach(Kit.word_button(_side_words, Copy.TRAIN_TRY))
	go_wait.retry_pressed.connect(func():
		busy = ""
		fetch = {}
		_on_go())
	_side.add_child(go_wait)
	new_wait = WaitMark.make("train_new", Vector2.ZERO).beside(_title)
	new_wait.retry_pressed.connect(func():
		if opts.is_empty():
			SimLink.request("train_new", {})
		else:
			_request_command())
	_pages["new"].add_child(new_wait)
	watch_wait = WaitMark.make("train_watch", Vector2(1920 - Kit.TEXT_X, 1096), "right")
	watch_wait.retry_pressed.connect(func(): _send_watch())
	_pages["watch"].add_child(watch_wait)
	# 그래프 판: 첫 그림 이름 줄 오른쪽 끝(그림 자리)
	w_trend_wait = WaitMark.make("train_watch_trend", Vector2(W_PANEL_R, W_GRAPH_Y + 2), "right")
	w_trend_wait.retry_pressed.connect(func():
		for k in _w_missing():
			trends.erase(k)
		_watch_trend_refresh())
	_w_panel.add_child(w_trend_wait)


func _build_list() -> void:
	var pl := _page("list")
	_scroll = Kit.list_scroll(pl, Vector2(Kit.COL_X, LIST_TOP), Vector2(Kit.COL_W, LIST_BOTTOM - LIST_TOP))
	_list = VBoxContainer.new()
	_list.add_theme_constant_override("separation", 0)
	_list.custom_minimum_size = Vector2(Kit.COL_W, 0)
	_list.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_scroll.add_child(_list)
	# 목록 아래: 조건 · 주 버튼 관전 · 낱말
	_lower = Kit.column(pl, LIST_BOTTOM + 16, 0)
	_lower.name = "Lower"
	_cond_row = Kit.value_row("cond", Copy.TRAIN_EVAL)
	_cond_row.stepped.connect(func(_k, d): _cond_step(d))
	_lower.add_child(_cond_row)
	_lower.add_child(Kit.gap(18))
	_watch_btn = Kit.primary(Copy.TRAIN_WATCH)
	_watch_btn.name = "Watch"
	_watch_btn.pressed.connect(func(): _open_spectate())
	_lower.add_child(_watch_btn)
	_lower.add_child(Kit.gap(18))
	_list_words = Kit.words([Copy.TRAIN_REFRESH, Copy.TRAIN_NEW, Copy.BACK])
	_list_words.name = "Words"
	_lower.add_child(_list_words)
	Kit.word_button(_list_words, Copy.TRAIN_REFRESH).pressed.connect(func(): reread(true))
	Kit.word_button(_list_words, Copy.TRAIN_NEW).pressed.connect(func(): _open_new())
	Kit.word_button(_list_words, Copy.BACK).pressed.connect(func(): back_pressed.emit())
	# 오른쪽 위: 코스(원격이 닿지 않으면 + 읽음 시:분)
	_vals = Kit.top_right(pl, [[Copy.COURSE, "course"], [Copy.TRAIN_READ_AT, "read"]])
	(_vals.read.get_meta("box") as Control).visible = false
	_build_side(pl)
	# 비어 있음(08): 묶음마다 값 줄 하나(t4, 초점 없음) + 주 버튼 새 훈련 + 다시 읽기 · 뒤로
	_empty_box = Kit.column(pl, Kit.CONTENT_Y, 6)
	_empty_box.name = "Empty"
	_empty_box.visible = false
	_empty_new = Kit.primary(Copy.TRAIN_NEW)
	_empty_new.pressed.connect(func(): _open_new())
	_empty_words = Kit.words([Copy.TRAIN_REFRESH, Copy.BACK])
	Kit.word_button(_empty_words, Copy.TRAIN_REFRESH).pressed.connect(func(): reread(true))
	Kit.word_button(_empty_words, Copy.BACK).pressed.connect(func(): back_pressed.emit())


## 오른쪽(고른 실행): 지점 + 점수 넷 / 추이 그림 넷 / 낱말
func _build_side(pl: Control) -> void:
	_side = Control.new()
	_side.name = "Side"
	_side.set_anchors_preset(Control.PRESET_FULL_RECT)
	_side.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_side.visible = false
	pl.add_child(_side)
	var ckl := Kit.label(Copy.TRAIN_CKPT, &"Label22")
	ckl.position = Vector2(SIDE_X, STRIP_Y)
	_side.add_child(ckl)
	_ck_prev = _arrow("‹", Vector2(SIDE_X - 14, STRIP_Y + 16))
	_ck_prev.name = "CkPrev"
	_ck_prev.pressed.connect(func(): _step_ck(-1))
	_side.add_child(_ck_prev)
	_ck_val = Kit.label("—", &"Value30")
	_ck_val.name = "Ck"
	_ck_val.add_theme_font_override("font", Look.font(700, true))
	_ck_val.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_ck_val.position = Vector2(SIDE_X + 30, STRIP_Y + 28)
	_ck_val.size = Vector2(120, 40)
	_side.add_child(_ck_val)
	_ck_next = _arrow("›", Vector2(SIDE_X + 154, STRIP_Y + 16))
	_ck_next.name = "CkNext"
	_ck_next.pressed.connect(func(): _step_ck(1))
	_side.add_child(_ck_next)
	for i in 4:
		var box := Control.new()
		box.mouse_filter = Control.MOUSE_FILTER_IGNORE
		box.position = Vector2(STAT_X[i], STRIP_Y)
		box.size = Vector2(180, 80)
		var n := Kit.label([Copy.SIDE_BOX, Copy.SIDE_REHIT, Copy.SIDE_STALL, Copy.SIDE_BEST][i], &"Label22")
		box.add_child(n)
		var v := Kit.label("—", &"Value30")
		v.name = ["Box", "Rehit", "Stall", "Best"][i]
		v.add_theme_font_override("font", Look.font(700, true))
		v.position = Vector2(0, 28)
		box.add_child(v)
		_side.add_child(box)
		_stat_boxes.append(box)
		_stat_vals.append(v)
	_none = Kit.label(Copy.TRAIN_UNSCORED, &"Value30", T4)
	_none.name = "None"
	_none.position = Vector2(STAT_X[0], STRIP_Y + 28)
	_none.visible = false
	_side.add_child(_none)
	graphs = TrendGraphs.new()
	graphs.name = "Trends"
	graphs.position = Vector2(SIDE_X - TrendGraphs.PX0, GRAPH_Y)
	graphs.size = Vector2(1100, 4 * TrendGraphs.GSTEP + 20)
	graphs.picked.connect(func(u): _pick_ck(u))
	_side.add_child(graphs)
	_more = Kit.label("", &"Row26")
	_more.name = "More"
	_more.position = Vector2(SIDE_X, GRAPH_Y + 10)
	_more.size = Vector2(1000, 700)
	_more.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_more.vertical_alignment = VERTICAL_ALIGNMENT_TOP
	_more.visible = false
	_side.add_child(_more)
	_side_words = Kit.words([Copy.TRAIN_TRY, Copy.TRAIN_COMPARE, Copy.TRAIN_DETAILS, Copy.TRAIN_STOP])
	_side_words.name = "SideWords"
	_side_words.position = Vector2(SIDE_X - (Kit.TEXT_X - Kit.COL_X), SIDE_WORDS_Y)
	_side.add_child(_side_words)
	Kit.word_button(_side_words, Copy.TRAIN_TRY).pressed.connect(_on_go)
	Kit.word_button(_side_words, Copy.TRAIN_COMPARE).pressed.connect(func(): _open_compare(String(focused.get("source", "")),
		String(focused.get("name", ""))))
	Kit.word_button(_side_words, Copy.TRAIN_DETAILS).pressed.connect(func(): _toggle_more())
	Kit.word_button(_side_words, Copy.TRAIN_STOP).pressed.connect(_on_stop)
	Kit.word_button(_side_words, Copy.TRAIN_STOP).focus_exited.connect(func():
		_stop_armed = false
		Kit.word_button(_side_words, Copy.TRAIN_STOP).text = Copy.TRAIN_STOP)
	# 받는 중: '달려 보기' 낱말 아래 흰 선(받은 비율)
	_go_line = ColorRect.new()
	_go_line.color = Look.WHITE
	_go_line.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_go_line.visible = false
	_side.add_child(_go_line)


func _arrow(text: String, pos: Vector2) -> Button:
	var b := Button.new()
	b.text = text
	b.theme_type_variation = &"Arrow"
	b.position = pos
	b.custom_minimum_size = Vector2(44, 46)
	b.focus_mode = Control.FOCUS_NONE
	b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	return b


func _build_compare() -> void:
	var pc := _page("compare")
	var rc := Kit.column(pc, Kit.CONTENT_Y, 6)
	for kv in [["cond", Copy.CMP_EVAL], ["base", Copy.CMP_BASE]]:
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
	var w := Kit.words([Copy.BACK])
	wc.add_child(w)
	Kit.word_button(w, Copy.BACK).pressed.connect(func(): _back())
	_cmp_vals = Kit.top_right(pc, [[Copy.COURSE, "course"]])
	_cmp_graph = Control.new()
	_cmp_graph.name = "CompareGraph"
	_cmp_graph.position = Vector2.ZERO
	_cmp_graph.size = Vector2(1920, 1200)
	_cmp_graph.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_cmp_graph.draw.connect(_draw_compare)
	pc.add_child(_cmp_graph)


## 관전 HUD: 위·아래 막, 왼쪽 위 이번 랩 · 최고 랩 · 접촉, 오른쪽 위 실행 · update · 차 n / 전체, 가운데 아래 속도와 양옆 ‹ ›
func _build_watch() -> void:
	var pw := _page("watch")
	_watch_input = Control.new()
	_watch_input.name = "Input"
	_watch_input.set_anchors_preset(Control.PRESET_FULL_RECT)
	_watch_input.mouse_filter = Control.MOUSE_FILTER_STOP
	_watch_input.gui_input.connect(_watch_mouse)
	pw.add_child(_watch_input)
	Kit.band(pw, true, 300, 0.75)
	Kit.band(pw, false, 300, 0.75)
	var tl := HBoxContainer.new()
	tl.position = Vector2(96, 54)
	tl.add_theme_constant_override("separation", 0)
	tl.mouse_filter = Control.MOUSE_FILTER_IGNORE
	pw.add_child(tl)
	var a := Kit.stat(Copy.WATCH_CUR, &"Hud")
	var b := Kit.stat(Copy.GOAL_BEST, &"Hud")
	(a[0] as Control).custom_minimum_size.x = 234
	(b[0] as Control).custom_minimum_size.x = 234
	tl.add_child(a[0])
	tl.add_child(b[0])
	_w_lap = a[1]
	_w_best = b[1]
	_w_contact = Kit.label(Copy.WATCH_CONTACT, &"Hud", Look.FAINT)
	_w_contact.name = "Contact"
	_w_contact.add_theme_font_override("font", Look.font(700))
	_w_contact.size_flags_vertical = Control.SIZE_SHRINK_END
	tl.add_child(_w_contact)
	_w_vals = Kit.top_right(pw, [[Copy.WATCH_COURSE, "course"], [Copy.WATCH_RUN, "run"], [Copy.WATCH_UPDATE, "upd"],
		[Copy.WATCH_CAR, "car"]])
	var sp := HBoxContainer.new()
	sp.set_anchors_preset(Control.PRESET_CENTER_BOTTOM)
	sp.offset_left = -300
	sp.offset_right = 300
	sp.offset_top = -170
	sp.offset_bottom = -40
	sp.alignment = BoxContainer.ALIGNMENT_CENTER
	sp.add_theme_constant_override("separation", 14)
	sp.mouse_filter = Control.MOUSE_FILTER_IGNORE
	pw.add_child(sp)
	_w_speed = Kit.label("—", &"HudSpeed")
	_w_speed.name = "Speed"
	sp.add_child(_w_speed)
	var unit := Kit.label("m/s", &"HudName")
	unit.add_theme_font_size_override("font_size", 30)
	unit.vertical_alignment = VERTICAL_ALIGNMENT_BOTTOM
	unit.size_flags_vertical = Control.SIZE_SHRINK_END
	sp.add_child(unit)
	_w_prev = _big_arrow("‹", Vector2(960 - 420 - 60, 1200 - 160))
	_w_prev.name = "PrevCar"
	_w_prev.pressed.connect(func(): _step_rep(-1))
	pw.add_child(_w_prev)
	_w_next = _big_arrow("›", Vector2(960 + 420 - 60, 1200 - 160))
	_w_next.name = "NextCar"
	_w_next.pressed.connect(func(): _step_rep(1))
	pw.add_child(_w_next)
	_build_watch_panel(pw)
	_w_trend_words = Kit.words([Copy.WATCH_TRENDS])
	_w_trend_words.position = Vector2(Kit.COL_X, 1092)
	pw.add_child(_w_trend_words)
	var gw := Kit.word_button(_w_trend_words, Copy.WATCH_TRENDS)
	gw.focus_mode = Control.FOCUS_NONE         # 누른 뒤에도 ←→ ↑↓는 차 · 지도(초점을 가져가지 않음)
	gw.pressed.connect(func(): _toggle_trends())


## (12-02) 그래프 판: 오른쪽 막 + 목록과 같은 그림(TrendGraphs, 좁게) + 비교 목록(같은 코스의 학습, 누름 = 켬/끔)
func _build_watch_panel(pw: Control) -> void:
	_w_panel = Control.new()
	_w_panel.name = "GraphPanel"
	_w_panel.set_anchors_preset(Control.PRESET_FULL_RECT)
	_w_panel.mouse_filter = Control.MOUSE_FILTER_IGNORE
	pw.add_child(_w_panel)
	# 막: W_VEIL_X에서 0, 판 왼쪽(W_PANEL_X)에서 진하게, 오른쪽 끝까지(장면 위에서도 그림·글이 읽히게)
	var g := Gradient.new()
	var c := Look.VEIL
	var k := (W_PANEL_X - W_VEIL_X) / (1920.0 - W_VEIL_X)
	g.offsets = PackedFloat32Array([0.0, k, 1.0])
	g.colors = PackedColorArray([Color(c, 0.0), Color(c, 0.90), Color(c, 0.93)])
	var gt := GradientTexture2D.new()
	gt.gradient = g
	gt.width = 256
	gt.height = 8
	gt.fill_from = Vector2(0, 0)
	gt.fill_to = Vector2(1, 0)
	_w_veil = TextureRect.new()
	_w_veil.name = "Veil"
	_w_veil.texture = gt
	_w_veil.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_w_veil.stretch_mode = TextureRect.STRETCH_SCALE
	_w_veil.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_w_veil.position = Vector2(W_VEIL_X, 0)
	_w_veil.size = Vector2(1920.0 - W_VEIL_X, 1200)
	pw.add_child(_w_veil)
	pw.move_child(_w_veil, _watch_input.get_index() + 1)      # 장면 바로 위, 오른쪽 위 띠 · ‹ › · 기다림 글 밑(글이 흐려지지 않게)
	_w_graphs = TrendGraphs.new()
	_w_graphs.name = "Trends"
	_w_graphs.pickable = false
	_w_graphs.compact(W_GRAPH_W, W_GH, W_GSTEP)
	_w_graphs.position = Vector2(W_GRAPH_X - TrendGraphs.PX0, W_GRAPH_Y)
	_w_graphs.size = Vector2(W_PANEL_R - (W_GRAPH_X - TrendGraphs.PX0), _w_graphs.height())
	_w_panel.add_child(_w_graphs)
	var cy := W_GRAPH_Y + _w_graphs.height() + 30.0
	_w_cmp_head = Kit.label(Copy.WATCH_COMPARE, &"Label22")
	_w_cmp_head.name = "CompareHead"
	_w_cmp_head.position = Vector2(W_GRAPH_X, cy)
	_w_panel.add_child(_w_cmp_head)
	var rx := W_GRAPH_X - (Kit.TEXT_X - Kit.COL_X)        # 줄 글이 그림의 u1 선에서 시작
	_w_cmp_scroll = Kit.list_scroll(_w_panel, Vector2(rx, cy + 36.0), Vector2(W_PANEL_R + 22.0 - rx, W_CMP_ROWS * W_CMP_ROW_H))
	_w_cmp_scroll.name = "Compare"
	_w_cmp_list = VBoxContainer.new()
	_w_cmp_list.add_theme_constant_override("separation", 0)
	_w_cmp_list.custom_minimum_size = Vector2(_w_cmp_scroll.size.x, 0)
	_w_cmp_list.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_w_cmp_scroll.add_child(_w_cmp_list)


func _big_arrow(text: String, pos: Vector2) -> Button:
	var b := Button.new()
	b.text = text
	b.theme_type_variation = &"Arrow"
	b.add_theme_font_size_override("font_size", 72)
	b.position = pos
	b.size = Vector2(120, 120)
	b.custom_minimum_size = Vector2(120, 120)
	b.focus_mode = Control.FOCUS_NONE
	b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	return b


func _build_new() -> void:
	var pn := _page("new")
	var nc := Kit.column(pn, 270, 6)
	for kv in [["name", Copy.NEW_NAME], ["question", Copy.NEW_QUESTION], ["courses", Copy.NEW_COURSES],
		["recipe", Copy.NEW_RECIPE], ["init", Copy.NEW_INIT],
			["where", Copy.NEW_WHERE], ["mem", Copy.NEW_MEM]]:
		var r := Kit.value_row(String(kv[0]), String(kv[1]))
		r.custom_minimum_size.y = 80                 # 줄 8개(예상 메모리 줄, 12-01) + 학습 시작·상태·낱말이 한 화면에
		nc.add_child(r)
		_new_rows[kv[0]] = r
		r.stepped.connect(func(k, d): _new_step(k, d))
		if kv[0] in ["name", "question", "courses"]:
			r.click_acts = true
			r.pressed.connect(func(): _new_press(String(kv[0])))
		if kv[0] == "where":
			r.pressed.connect(func(): _ask_gpus(true))          # 줄을 누르면(Enter) GPU 상태를 새로
	nc.add_child(Kit.gap(18))
	_launch = Kit.primary(Copy.NEW_LAUNCH)
	_launch.disabled = true                     # 이름·질문·코스·구성과 닿는 실행 위치가 있을 때만(아래 _launch_ok)
	_launch.pressed.connect(_on_launch)
	nc.add_child(_launch)
	_launch_note = Kit.label("", &"Small", Look.DIM)
	_launch_note.autowrap_mode = TextServer.AUTOWRAP_ARBITRARY
	_launch_note.custom_minimum_size = Vector2(620, 0)
	nc.add_child(_launch_note)
	nc.add_child(Kit.gap(8))
	var nw_words := Kit.words([Copy.NEW_DETAILS, Copy.BACK])
	nc.add_child(nw_words)
	Kit.word_button(nw_words, Copy.NEW_DETAILS).pressed.connect(func():
		_cmd_on = not _cmd_on
		_cmd_name.visible = _cmd_on
		_cmd_label.visible = _cmd_on)
	Kit.word_button(nw_words, Copy.BACK).pressed.connect(func(): _back())
	launch_wait = WaitMark.make("train_launch", Vector2.ZERO).attach(_launch)
	launch_wait.retry_pressed.connect(_on_launch)
	pn.add_child(launch_wait)
	var cfilm := ColorRect.new()
	cfilm.color = Color(Look.VEIL, 0.72)
	cfilm.position = Vector2(740, 230)
	cfilm.size = Vector2(1140, 640)
	cfilm.mouse_filter = Control.MOUSE_FILTER_IGNORE
	pn.add_child(cfilm)
	_new_vals = Kit.top_right(pn, [[Copy.NEW_MODE, "mode"], [Copy.NEW_WORLD, "world"]])
	_cmd_name = Kit.label(Copy.NEW_COMMAND, &"Label22")
	_cmd_name.position = Vector2(780, 262)
	pn.add_child(_cmd_name)
	_cmd_label = Kit.label("", &"Small", Look.WHITE)
	_cmd_label.position = Vector2(780, 296)
	_cmd_label.size = Vector2(1060, 820)
	_cmd_label.autowrap_mode = TextServer.AUTOWRAP_ARBITRARY
	pn.add_child(_cmd_label)
	_cmd_name.visible = false                  # 명령 원문은 '상세 정보'에서만(12-01)
	_cmd_label.visible = false
	var pc := _page("new_courses")
	_course_scroll = Kit.list_scroll(pc, Vector2(Kit.COL_X, 250), Vector2(Kit.COL_W, 816))
	var cbw := Kit.column(pc, 1100, 0)
	var cb_words := Kit.words([Copy.BACK])
	cbw.add_child(cb_words)
	Kit.word_button(cb_words, Copy.BACK).pressed.connect(func(): _back())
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
	if p != "watch":
		_watch_stop()
	camera.emit(scene_camera())
	if p == "watch":
		_quiet_fx()
	match p:
		"list":
			_title.text = Copy.TRAIN_TITLE
		"compare":
			_title.text = Copy.TRAIN_COMPARE
		"new":
			_title.text = Copy.TRAIN_NEW
		"new_courses":
			_title.text = Copy.COURSE
	_title.visible = not _edit.visible and p != "watch"
	_veil.visible = p not in ["watch", "compare", "list"]
	_band.visible = p not in ["watch", "compare", "list"]
	# 목록·비교 = 바탕색(장면 없음). 관전으로 가고 올 때 0.3 s에 사라짐 / 나타남
	var inked := p in ["list", "compare"]
	if inked and not _ink.visible:
		_ink.visible = true
		_ink.modulate.a = 0.0 if prev == "watch" else 1.0
		if prev == "watch":
			create_tween().tween_property(_ink, "modulate:a", 1.0, 0.3)
	elif not inked and _ink.visible:
		if p == "watch":
			var tw := create_tween()
			tw.tween_property(_ink, "modulate:a", 0.0, 0.3)
			tw.tween_callback(func(): _ink.visible = page in ["list", "compare"])
		else:
			_ink.visible = false
	if p == "compare":
		_anim_t0 = App.elapsed_s()             # 들어올 때 선이 왼쪽에서 오른쪽으로 0.4 s에


func is_naming() -> bool:
	return _edit.visible


# ------------------------------------------------------------------ 열기·자료
func open() -> void:
	_build()
	_scene_cid = ""
	_show("list")
	_list_forced = true                  # 들어올 때: 제목 옆 '읽는 중'(0.3 s 넘을 때만)
	reread(false)
	_refresh_side()


## 목록을 다시 읽는다(원격은 서버가 30 s보다 자주 읽지 않음; force = '다시 읽기')
func reread(force: bool) -> void:
	_last_read = App.elapsed_s()
	if force or _list_forced:
		list_wait.begin(Copy.LOADING, ["train_list"])      # 30 s마다 조용히 다시 읽을 때는 표시 없음(4차 SPEC §5)
	_list_forced = false
	SimLink.request("train_list", {"force": force} if force else {})


func _on_data(kind: String, m: Dictionary) -> void:
	match kind:
		"train_list":
			list_wait.done()
			sources = m.get("sources", [])
			pending = m.get("pending", [])
			if m.has("baselines"):
				baselines = m.get("baselines", [])
			_rebuild()
			_prefetch()
			if page == "compare":
				_fill_compare()
			if page == "watch":
				_watch_trend_refresh()                # 비교 목록의 후보(새 학습 · 끝난 학습)
		"train_run":
			var r: Dictionary = m.get("run", {})
			var key := String(m.get("source", "")) + ":" + String(r.get("name", ""))
			details[key] = {"run": r, "t": App.elapsed_s()}
			if key == _key() or key == _parent_key():
				_refresh_side()
		"train_trend":
			var key2 := String(m.get("source", "")) + ":" + String(m.get("name", ""))
			if m.has("error"):
				# 추이를 못 읽음: 읽어 둔 그림은 그대로, 그림이 없으면 그 자리에 까닭 + 다시
				if key2 == _key() and _trend_empty(key2):
					trend_wait.fail(String(m.get("error", "")))
				if page == "watch" and _w_missing().has(key2):
					w_trend_wait.fail(String(m.get("error", "")))      # 그래프 판: 그 자리에 까닭 + 다시
				return
			var tr = m.get("trend")
			trends[key2] = {"trend": tr if tr is Dictionary else {}, "t": App.elapsed_s(), "got": true}
			if key2 == _key():
				trend_wait.done()
			if key2 == _key() or key2 == _parent_key() or overlay_keys.has(key2):
				_refresh_side()
			if page == "watch":
				_watch_trend_refresh()
		"train_registered":
			var dname := String(m.get("name", ""))
			busy = ""
			fetch = {}
			if _ignore_reg.has(dname):
				_ignore_reg.erase(dname)
				_paint_go()
				return
			# 받는 중 · 만드는 중이 나타났으면 0.6 s를 채운 뒤 달리기 준비로(4차 SPEC §1.1)
			var left := go_wait.done()
			var cs: Array = _sel_run().get("courses", [])
			var go := func():
				_paint_go()
				if visible:
					run_driver.emit(String(m.get("driver", "")), String(cs[0]) if not cs.is_empty() else "")
			if left > 0.0 and is_inside_tree():
				get_tree().create_timer(left).timeout.connect(go)
			else:
				go.call()
		"train_status":
			var st := String(m.get("state", ""))
			if st in ["download_failed", "unreachable"] and busy != "":
				_fetch_failed(String(m.get("error", "")))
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
		"train_gpus":
			gpus = m
			_new_refresh()
		"train_launch":
			_on_launch_msg(m)
		"train_command":
			new_wait.done()
			cmd = m
			_cmd_label.text = String(m.get("display", m.get("command", "")))
			_new_vals.mode.text = String(m.get("mode", "—")) if not (nw.courses as Array).is_empty() else "—"
			var w := String(m.get("world", "—"))
			_new_vals.world.text = w.get_file() if w.contains("/") else w
			_launch_sync()


## 서버 단계 메시지: 체크포인트 받기(download)의 받은 바이트(4차 설계 09)
func _on_stage(m: Dictionary) -> void:
	if String(m.get("job", "")) != "download" or fetch.is_empty():
		return
	var st := String(m.get("state", ""))
	if String(m.get("code", "")) == "job" and st == "end":
		if not bool(m.get("ok", true)):
			_fetch_failed(String(m.get("error", "")))
		return
	if m.get("ratio") != null:
		fetch["ratio"] = float(m.ratio)
	if String(m.get("note", "")) != "":
		fetch["note"] = String(m.note)
	# 받은 바이트(서버 글 '3.2 / 5.1 MB' 또는 '3.2 MB'): 아는 만큼만 값과 선으로
	var mb := mb_of(String(fetch.get("note", "")))
	if not mb.is_empty():
		go_wait.progress(float(mb[0]), float(mb[1]), "MB")
	_paint_go()


## '3.2 / 5.1 MB' -> [3.2, 5.1], '3.2 MB' -> [3.2, -1], 아니면 []
static func mb_of(note: String) -> Array:
	var t := note.strip_edges().trim_suffix("MB").strip_edges()
	var parts := t.split("/")
	if parts.size() == 2 and parts[0].strip_edges().is_valid_float() and parts[1].strip_edges().is_valid_float():
		return [float(parts[0].strip_edges()), float(parts[1].strip_edges())]
	if parts.size() == 1 and t.is_valid_float():
		return [float(t), -1.0]
	return []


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


## 실행의 채점(그 조건, 업데이트 순): [{u, box, stall, best, sessions, rehit, rehit_pairs}]. 숫자 업데이트만(기준선 줄은 뺌).
## 규칙 시험 = rules.tsv(상자 접촉 = Q2 세션당, 멈춘 세션 = 100 - 완전 자율 %, 최고 랩 = Q3 최고 랩 중앙값): 대회 차(comp) = car가
## 있는 줄, 기본 차(rules) = car가 빈 줄. 120 s 실차 방식 = scores.tsv의 최고 랩 + scores_extra.tsv의 가벼운 것 포함 상자 접촉·
## 5초 넘게 멈춘 세션(기본 차). 재접촉 = 그 지점의 1,024세션 합산 판: 기본 차는 <실행>.rehit/<u>.json, 대회 차는 "<차>:<u>" 열쇠의 판
## (12-01) 대회 차 판의 차 표시 차례(서버 training.RULES_TAG_ORDER): 시험 기본 추종기(MAP, _lowv)가 먼저
const RULES_TAG_ORDER := ["_lowv", "_track"]

static func scores_of(r: Dictionary, c: String) -> Array:
	var out: Array = []
	var rh: Dictionary = r.get("rehit", {}) if r.get("rehit") is Dictionary else {}
	if c == "rules" or c == "comp":
		# (12-01) 대회 차: 한 추종기로 잰 판만(섞지 않음). 시험 기본 추종기(MAP + 고친 저속 조향, 차 표시 끝 _lowv..)의 판이 하나라도
		# 있으면 그 판만, 없으면 계획 추종 판(_track)이 있으면 그 판만, 둘 다 없으면 대회 차 판 모두 (서버 training.RULES_TAG_ORDER와 같은 차례)
		var pick_tag := ""
		if c == "comp":
			for tag in RULES_TAG_ORDER:
				for x in r.get("rules_rows", []):
					var d0: Dictionary = x
					var u0 = d0.get("update")
					if (u0 is float or u0 is int) and d0.get("car") != null and String(d0.get("car")).contains(tag):
						pick_tag = tag
						break
				if pick_tag != "":
					break
		for x in r.get("rules_rows", []):
			var d: Dictionary = x
			var u = d.get("update")
			if not (u is float or u is int):
				continue
			var car := String(d.get("car", "")) if d.get("car") != null else ""
			if (c == "comp") != (car != ""):
				continue
			if pick_tag != "" and not car.contains(pick_tag):
				continue
			var a = d.get("autonomy_pct")
			out.append({"u": int(u), "box": d.get("q2_box_contacts"), "stall": (100.0 - float(a)) if a != null else null,
				"best": d.get("q3_best_lap_med_s"), "sessions": d.get("sessions"), "car": car})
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
		var k := (String(o.car) + ":" if String(o.get("car", "")) != "" else "") + str(int(o.u))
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
		return Copy.TIME_H % int(round(float(m) / 60.0))
	if m >= 60:
		return Copy.TIME_HM % [m / 60, m % 60] if m % 60 != 0 else Copy.TIME_H % (m / 60)
	return Copy.TIME_M % maxi(m, 1) if float(s) > 0.0 else Copy.TIME_0M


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
	return (String(names[0]) if names.size() == 1 else (Copy.COUNT_N % names.size())) if not names.is_empty() else "—"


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
	_detach_group_waits()
	_sync_group_waits()
	for c in _list.get_children():
		_list.remove_child(c)
		c.queue_free()
	_btns.clear()
	var any_run := false
	for s in sources:
		if not (s.get("runs", []) as Array).is_empty():
			any_run = true
	_empty_box.visible = not any_run and page == "list"
	_scroll.visible = any_run
	_scroll.bar.visible = any_run
	_lower.visible = any_run
	((_vals.course as Label).get_meta("box") as Control).get_parent().visible = any_run      # 비어 있음(08): 오른쪽 위 줄 없음
	_cond_row.set_value(cond_name(cond), _conds().size() > 1)
	if not any_run:
		_fill_empty()
		for k in _vals:
			(_vals[k] as Label).text = "—"
		_side.visible = false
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
	var past_by: Array = []                     # [[묶음, 지난 실행들]]: 목록 맨 아래 "이전 학습 n개" 한 줄(12-01 책임자)
	var n_past := 0
	for s in groups:
		var runs: Array = s.get("runs", [])
		var src := String(s.get("id", ""))
		var trial: Array = []                   # (12-01) 지난 실행(서버의 past; 옛 서버는 시험 실행 trial)
		var now: Array = []
		for r in runs:
			var ended := String(r.get("status", "")) != "running"
			if bool(r.get("past", r.get("trial", false))) or (ended and scores_of(r, cond).is_empty()):
				trial.append(r)
			else:
				now.append(r)
		# 묶음 이름: 위에 보일 실행이 있거나, 닿지 않음·읽는 중을 알려야 할 때만(지난 실행뿐인 묶음은 이전 학습 안에만)
		if not now.is_empty() or s.get("reachable") == false or _is_pending(s):
			_list.add_child(_group_row(s, first))
			first = false
		for r in now:
			var b := _row(src, r)
			_list.add_child(b)
			_btns.append(b)
		if not trial.is_empty():
			past_by.append([s, trial])
			n_past += trial.size()
	# 아직 목록에 없는 묶음을 읽는 중(처음 읽는 허브): 그 이름 + 읽는 중
	for pn in _orphan_pending():
		_list.add_child(_group_row({"id": pn, "name": pn}, false))
	var fold: Button = null
	if n_past > 0:
		fold = _fold_row(n_past)
		_list.add_child(fold)
		_btns.append(fold)
		if folds_open.get(PAST, false):
			for pair in past_by:                # 펼치면 묶음 이름 아래 그 묶음의 지난 실행
				var hd := _group_row(pair[0], false, true)
				_list.add_child(hd)
				for r in pair[1]:
					var b := _row(String((pair[0] as Dictionary).get("id", "")), r)
					_list.add_child(b)
					_btns.append(b)
	_drop_unplaced_waits()
	# 초점: 이전 학습 줄에 있었으면 그 줄, 아니면 고른 실행의 줄, 없으면 맨 위 실행(묶음 차례 = 도는 실행이 있는 묶음 먼저)
	var target: Button = fold if _fold_has_focus else null
	if target == null:
		for b in _btns:
			if _is_focused(b, keep):
				target = b
	if target == null and not _btns.is_empty():
		target = _btns[0]
	if target != null:
		if not bool(target.get_meta("fold", false)):
			_focus_row(target)
		else:
			_mark()
		if is_visible_in_tree() and page == "list":
			target.grab_focus()
	_mark()
	_keep_scroll(sv, target)
	# 원격 묶음 이름 옆: 닿지 않음 / 읽는 중. 닿지 않으면 다시 읽기를 낱말 맨 앞에
	var any_unreach := sources.any(func(x): return x.get("reachable") == false)
	Kit.word_button(_list_words, Copy.TRAIN_REFRESH).visible = any_unreach


## 묶음 이름 줄(22/500 t2): 왼쪽 이름(+ 닿지 않음 / 읽는 중, 22/600 흰색), 첫 묶음은 오른쪽에 네 목표의 이름
func _group_row(s: Dictionary, first: bool, past := false) -> Control:
	var c := Control.new()
	c.name = ("Past_" if past else "Group_") + String(s.get("id", ""))
	c.custom_minimum_size = Vector2(Kit.COL_W, 30 + (0 if first else 26))
	c.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var y := 0.0 if first else 26.0
	var nm := Kit.label(String(s.get("name", "")), &"Label22")
	nm.position = Vector2(Kit.TEXT_X - Kit.COL_X, y)
	c.add_child(nm)
	var fw: Font = nm.get_theme_font(&"font")
	var w := fw.get_string_size(nm.text, HORIZONTAL_ALIGNMENT_LEFT, -1, 22).x if fw != null else 40.0
	var gw: WaitMark = null if past else _group_waits.get(String(s.get("id", "")))
	if past:
		pass                                    # 이전 학습 안의 묶음 이름: 이름만(닿음·읽는 중은 위 묶음 줄에)
	elif s.get("reachable") == false and not _is_pending(s):
		var st := Kit.label(Copy.TRAIN_UNREACHABLE, &"HudName", Look.WHITE)
		st.name = "State"
		st.position = Vector2(Kit.TEXT_X - Kit.COL_X + w + 14, y)
		c.add_child(st)
	elif gw != null and gw.phase != "idle":
		gw.position = Vector2(Kit.TEXT_X - Kit.COL_X + w + 14, y - 1)     # 읽는 중(+ 움직이는 선): 0.3 s 넘을 때만
		c.add_child(gw)
	if first:
		for i in GOAL_HEAD.size():
			var l := Kit.label(String(GOAL_HEAD[i]), &"Label22")
			l.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
			l.position = Vector2(float(GOAL_RIGHT[i]) - 120, y)
			l.size = Vector2(120, 28)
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
	if bool(b.get_meta("fold", false)):
		return false                            # 이전 학습 줄은 고른 실행이 아님
	return String(b.get_meta("source")) == String(f.get("source", "")) and String(b.get_meta("name")) == String(f.get("name", ""))


func _focus_row(b: Button) -> void:
	if bool(b.get_meta("fold", false)):
		_on_fold_focus(String(b.get_meta("source")))
	else:
		_on_focus(String(b.get_meta("source")), String(b.get_meta("name")))


func _fold_row(n: int) -> Button:
	var src := PAST
	var b := Kit.word(Copy.TRAIN_OLDER_N % n, ROW_H)
	b.name = "Fold_" + src
	b.add_theme_font_size_override("font_size", 40)
	b.add_theme_color_override("font_color", Look.DIM)
	b.custom_minimum_size = Vector2(Kit.COL_W, ROW_H)
	b.size_flags_horizontal = Control.SIZE_FILL
	b.set_meta("name", "")
	b.set_meta("source", src)
	b.set_meta("fold", true)
	b.set_meta("cells", [])
	b.set_meta("cell_color", Look.DIM)
	b.focus_entered.connect(func(): _on_fold_focus(src))
	b.focus_exited.connect(func(): _paint_cells(b))
	b.pressed.connect(func(): toggle_fold(src))
	# 이 줄은 고르는 줄이 아니다: 초점이 와도 흰 띠(고른 실행의 표시) 대신 옅은 띠 + 밝은 글자
	b.add_theme_color_override("font_focus_color", Look.WHITE)
	b.add_theme_color_override("font_hover_color", Look.WHITE)
	b.ready.connect(func(): b.add_theme_stylebox_override("focus", b.get_theme_stylebox(&"hover")))
	return b


## 이전 학습 줄을 누름·Enter: 목록만 펼치거나 접는다. 고른 실행·오른쪽 그래프·겹친 선은 그대로(학습 선택이 아님)
func toggle_fold(src: String = PAST) -> void:
	folds_open[src] = not folds_open.get(src, false)
	_fold_has_focus = true
	_rebuild()


## 키·마우스 초점이 이전 학습 줄에 옴: 초점만 기억(고른 실행은 그대로)
func _on_fold_focus(_src: String) -> void:
	_fold_has_focus = true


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
	var b := Kit.word("", RUN_ROW_H)
	b.name = "Run_" + String(r.name)
	b.custom_minimum_size = Vector2(Kit.COL_W, RUN_ROW_H)
	b.size_flags_horizontal = Control.SIZE_FILL
	b.set_meta("name", String(r.name))
	b.set_meta("label", String(r.name))            # 흐름 단계의 "click": 이름(글은 자식 이름표로 그림)
	b.set_meta("source", src)
	# 끝난 실행·닿지 않는 원격의 줄은 t4
	var off := String(r.get("status", "")) != "running" or not _reachable(src)
	var col := T4 if off else Look.DIM
	var cells: Array = []
	var nm := Kit.label(String(r.name), &"Value28", T4 if off else Look.WHITE)
	nm.name = "Name"
	nm.add_theme_font_override("font", Look.font(700))
	nm.add_theme_font_size_override("font_size", 44)
	nm.clip_text = true
	nm.position = Vector2(Kit.TEXT_X - Kit.COL_X, 4)
	nm.size = Vector2(GOAL_RIGHT[0] - 84 - (Kit.TEXT_X - Kit.COL_X) - 8, 60)
	nm.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	nm.set_meta("base", T4 if off else Look.WHITE)
	b.add_child(nm)
	cells.append(nm)
	# 네 목표의 최신 값(그 조건). 점수가 없으면 칸 넷 대신 '채점 전' 한 칸(흐리게)
	var ls := latest(r, cond)
	var rkey := src + ":" + String(r.name)
	var prev: Dictionary = _row_prev.get(rkey, {})
	var now_vals := {}
	if ls.is_empty():
		var nc := _cell(Copy.TRAIN_UNSCORED, GOAL_RIGHT[3], T4)
		nc.name = "Goals"
		nc.add_theme_font_override("font", Look.font(500))
		nc.size = Vector2(300, 60)
		nc.position = Vector2(GOAL_RIGHT[3] - 300, 4)
		nc.set_meta("base", T4)
		b.add_child(nc)
		cells.append(nc)
	else:
		var nums := [ls.get("box"), float(ls.rehit) * 100.0 if (ls.get("rehit") is float or ls.get("rehit") is int) else null,
			ls.get("stall"), ls.get("best")]
		var fmts := ["%.2f", "%.0f %%", "%.0f %%", "%.2f"]
		var pg: Array = prev.get("goals", [null, null, null, null])
		now_vals["goals"] = nums
		for i in 4:
			var g := _cell("", GOAL_RIGHT[i], col)
			var fi: String = fmts[i]
			NumRoll.show(g, nums[i], func(x: float) -> String: return fi % x, "—", pg[i])
			g.name = ["Box", "Rehit", "Stall", "Best"][i]
			g.size = Vector2(100, 60)
			g.position = Vector2(float(GOAL_RIGHT[i]) - 100, 4)
			g.set_meta("base", col)
			b.add_child(g)
			cells.append(g)
	# 아랫줄: 도는 중 / 끝남 · update 지금 / 목표 · 남은 시간(도는 실행, 닿을 때만)
	var running := String(r.get("status", "")) == "running"
	var st_word := String(STATUS.get(String(r.get("status", "")), Copy.RUN_DONE))
	var u1 := int(r.get("update", 0))
	var n_up := int(r.get("updates", 0))
	var eta_on := running and _reachable(src) and r.get("eta_s") != null
	var e1 := float(r.get("eta_s")) if eta_on else 0.0
	var u0 := int(prev.get("u", u1))
	var e0 := float(prev.get("eta", e1)) if prev.get("eta") != null else e1
	now_vals["u"] = u1
	now_vals["eta"] = e1 if eta_on else null
	# 다시 읽어 update·남은 시간이 바뀌면 앞 값에서 굴러감(x: 0 -> 1)
	var sub_text := func(x: float) -> String:
		var parts: Array = [st_word]
		var u := roundi(lerpf(float(u0), float(u1), x))
		parts.append("u%d / %d" % [u, n_up] if n_up > 0 else "u%d" % u)
		if eta_on:
			parts.append(Copy.TRAIN_LEFT % fmt_eta(lerpf(e0, e1, x)))
		return "  ·  ".join(parts)
	var sub := Kit.label("", &"Label22", col)
	NumRoll.show(sub, 1.0, sub_text, "", 0.0 if (u0 != u1 or not is_equal_approx(e0, e1)) else null)
	sub.name = "Sub"
	sub.position = Vector2(Kit.TEXT_X - Kit.COL_X, 64)
	sub.size = Vector2(Kit.COL_W - (Kit.TEXT_X - Kit.COL_X) - 12, 32)
	sub.set_meta("base", col)
	b.add_child(sub)
	cells.append(sub)
	b.set_meta("cells", cells)
	b.set_meta("cell_color", col)
	_row_prev[rkey] = now_vals
	b.focus_entered.connect(func(): _on_focus(src, String(r.name)))
	b.focus_exited.connect(func(): _paint_cells(b))
	Kit.pickable(b, func(): _activate(src, String(r.name)), func(): _on_focus(src, String(r.name)))
	# ←/→ = 그 실행의 지점(체크포인트)을 옮김(위아래 = 실행)
	b.gui_input.connect(func(ev: InputEvent):
		if ev.is_action_pressed("ui_left") or ev.is_action_pressed("ui_right"):
			_on_focus(src, String(r.name))
			_step_ck(-1 if ev.is_action_pressed("ui_left") else 1)
			b.accept_event()
		elif ev is InputEventMouseButton and (ev as InputEventMouseButton).pressed \
				and (ev as InputEventMouseButton).button_index == MOUSE_BUTTON_RIGHT:
			toggle_overlay(src, String(r.name))   # 오른쪽 누름 = 이 학습의 추이를 겹침·뺌
			b.accept_event())
	b.mouse_entered.connect(func(): _hover_row = [src, String(r.name)])
	b.mouse_exited.connect(func(): if _hover_row == [src, String(r.name)]: _hover_row = [])
	return b


## (12-01) 다른 학습의 추이를 겹침·뺌(고른 학습 자신은 아님, 많아야 3: 넘으면 가장 먼저 넣은 것이 빠짐).
## (12-02) 고른 학습의 첫 코스의 벌에서(관전 비교 목록과 같은 벌)
func toggle_overlay(src: String, name: String) -> void:
	if src == "" or name == "":
		return
	var k := src + ":" + name
	if k == _key() and not ov_keys(_list_course()).has(k):
		return
	toggle_overlay_in(_list_course(), k)
	_refresh_side()


## 겹친 학습 벌(Prefs 값) 읽기: {코스: [[열쇠, 색 번호], ...]}. 모양이 다른 값은 버림, 색 번호는 0 ~ OVERLAY_MAX - 1
static func load_overlays(v: Variant) -> Dictionary:
	var out := {}
	if not (v is Dictionary):
		return out
	for cid in v:
		var lst: Array = []
		if not (v[cid] is Array):
			continue
		for e in v[cid]:
			if e is Array and (e as Array).size() >= 2 and String(e[0]).contains(":") and lst.size() < OVERLAY_MAX:
				var sl := clampi(int(e[1]), 0, OVERLAY_MAX - 1)
				if not lst.any(func(x): return String(x[0]) == String(e[0]) or int(x[1]) == sl):
					lst.append([String(e[0]), sl])
		if not lst.is_empty():
			out[String(cid)] = lst
	return out


## 그 코스의 벌: 겹친 학습 열쇠(넣은 차례)
func ov_keys(cid: String) -> Array:
	return (overlay_sets.get(cid, []) as Array).map(func(e): return String(e[0]))


## 그 코스 벌에서 그 학습의 색 번호(없으면 -1)
func ov_slot(cid: String, k: String) -> int:
	for e in overlay_sets.get(cid, []):
		if String(e[0]) == k:
			return int(e[1])
	return -1


static func ov_color(slot: int) -> Color:
	return TrendGraphs.OVERLAY_COLORS[posmod(slot, TrendGraphs.OVERLAY_COLORS.size())]


## 그 코스의 벌에서 넣음·뺌. 넣을 때 색 = 비어 있는 가장 작은 번호(가득하면 가장 먼저 넣은 것이 빠지고 그 번호를 씀).
## 추이가 없으면 물음(끝난 학습은 허브가 모아 둔 것). 앱 설정에 남김
func toggle_overlay_in(cid: String, k: String) -> void:
	var lst: Array = (overlay_sets.get(cid, []) as Array).duplicate()
	var i := -1
	for j in lst.size():
		if String(lst[j][0]) == k:
			i = j
	if i >= 0:
		lst.remove_at(i)
	else:
		while lst.size() >= OVERLAY_MAX:
			lst.pop_front()
		var used: Array = lst.map(func(e): return int(e[1]))
		var sl := 0
		while used.has(sl):
			sl += 1
		lst.append([k, sl])
		if not trends.has(k):
			var p := k.split(":", true, 1)
			trends[k] = {"trend": {}, "t": App.elapsed_s()}
			SimLink.request("train_trend", {"source": p[0], "name": p[1]})
	if lst.is_empty():
		overlay_sets.erase(cid)
	else:
		overlay_sets[cid] = lst
	Prefs.set_value("trend_overlays", overlay_sets)


## 훈련 목록이 쓰는 벌의 코스: 고른 학습의 첫 코스(코스를 모르면 "")
func _list_course() -> String:
	var cs: Array = _find(String(focused.get("source", "")), String(focused.get("name", ""))).get("courses", [])
	return String(cs[0]) if not cs.is_empty() else ""


## 그 학습이 그 코스를 달리나(코스를 모르면 참)
func _runs_on(k: String, cid: String) -> bool:
	if cid == "":
		return true
	var p := k.split(":", true, 1)
	if p.size() < 2:
		return false
	return (_find(p[0], p[1]).get("courses", []) as Array).has(cid)


## 그래프에 넘길 겹친 학습(그 코스의 벌): own(그림의 주인 학습)은 빼고, 추이를 받은 것만. same = 그 코스를 달리는 학습만(관전).
## 색 = 벌의 색 번호(선 끝 이름이 범례)
func overlays_for(cid: String, own: String, same: bool) -> Array:
	var out: Array = []
	for e in overlay_sets.get(cid, []):
		var k := String(e[0])
		var tr: Dictionary = trends.get(k, {}).get("trend", {})
		if k == own or tr.is_empty() or (same and not _runs_on(k, cid)):
			continue
		out.append({"name": k.substr(k.find(":") + 1), "trend": tr, "color": ov_color(int(e[1]))})
	return out


func _overlays() -> Array:
	return overlays_for(_list_course(), _key(), false)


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
		var base: Color = (l as Label).get_meta("base") if (l as Label).has_meta("base") else (b.get_meta("cell_color") as Color)
		(l as Label).add_theme_color_override("font_color", Look.INK if lit else base)


func _on_focus(src: String, name: String) -> void:
	_fold_has_focus = false
	focused = {"source": src, "name": name}
	_mark()
	var r := _find(src, name)
	_vals.course.text = _course_text(r)
	_set_top_last(src, r)
	_refresh_side()


## 두 번 누름·Enter = 관전(도는 실행이고 닿을 때)
func _activate(src: String, name: String) -> void:
	_on_focus(src, name)
	_open_spectate()


func _emit_scene(cid: String) -> void:
	if cid == "" or cid == _scene_cid:
		return
	_scene_cid = cid
	scene_course.emit(cid)


## 이 화면이 마지막으로 그려 달라고 한 코스(관전: 지금 지도). 없으면 ""
func scene_course_id() -> String:
	return _scene_cid


## 오른쪽 위 둘째 칸: 원격이 닿지 않을 때만 '읽음 시:분'(마지막으로 읽은 시각)
func _set_top_last(src: String, _r: Dictionary) -> void:
	var s := _source(src)
	var box := _vals.read.get_meta("box") as Control
	box.visible = s.get("reachable") == false and s.get("read_at") != null
	if box.visible:
		var t := Time.get_datetime_dict_from_unix_time(int(float(s.read_at)) + _tz_bias())
		_vals.read.text = "%02d:%02d" % [int(t.hour), int(t.minute)]


static func _tz_bias() -> int:
	return int(Time.get_time_zone_from_system().get("bias", 0)) * 60


func _fill_empty() -> void:
	for c in _empty_box.get_children():
		_empty_box.remove_child(c)
		if not (c in [_empty_new, _empty_words]):
			c.queue_free()
	_empty_rows.clear()
	var rows_src: Array = sources.duplicate()
	for pn in _orphan_pending():
		rows_src.append({"id": pn, "name": pn})
	for s in rows_src:
		var r := InfoRow.make(String(s.get("id", "")), String(s.get("name", "")))
		var txt := Copy.TRAIN_NO_RUNS
		var gw: WaitMark = _group_waits.get(String(s.get("id", "")))
		if gw != null and gw.phase != "idle":
			txt = ""                            # 값 자리에 '읽는 중' + 움직이는 선(0.3 s 넘을 때만)
			gw.position = Vector2(Kit.COL_W - 36, 32)
			gw.align = "right"
			r.add_child(gw)
		elif s.get("reachable") == false:
			txt = Copy.TRAIN_UNREACHABLE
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


## 묶음을 지금 읽는 중인가(서버 pending = 묶음 id, 옛 서버는 이름)
func _is_pending(s: Dictionary) -> bool:
	return String(s.get("id", "")) in pending or String(s.get("name", "")) in pending


## 읽는 중인데 아직 목록에 없는 묶음(처음 읽는 허브: 서버가 '허브'로 알림). 다 읽었어도 그 표시가 0.6 s를 채우는 동안은 둔다
func _orphan_pending() -> Array:
	var out: Array = []
	var ids: Array = pending.duplicate()
	for id in _group_waits:
		if (_group_waits[id] as WaitMark).phase == "hold" and not ids.has(id):
			ids.append(id)
	for p in ids:
		if not sources.any(func(x): return String(x.get("id", "")) == String(p) or String(x.get("name", "")) == String(p)):
			out.append(String(p))
	return out


## 목록을 새로 지을 때 묶음 기다림 표시를 옛 줄에서 떼어 둔다(줄과 함께 지워지지 않게)
func _detach_group_waits() -> void:
	for w in _group_waits.values():
		if (w as Node).get_parent() != null:
			(w as Node).get_parent().remove_child(w)


## 읽는 중에 들어온 묶음 = 기다림 시작, 빠진 묶음 = 끝(0.3 s 문턱 · 0.6 s 최소는 WaitMark가 센다). 원격이 오래 걸리면
## 서버가 닿지 않음으로 끝내므로 앱은 시간으로 끊지 않는다
func _sync_group_waits() -> void:
	var now_p := {}
	for s in sources:
		if _is_pending(s):
			now_p[String(s.get("id", ""))] = true
	for pn in _orphan_pending():
		now_p[pn] = true
	for id in now_p:
		var w: WaitMark = _group_waits.get(id)
		if w == null:
			w = WaitMark.make("train_group_" + String(id), Vector2.ZERO)
			_group_waits[id] = w
		if not w.is_waiting():
			w.begin(Copy.LOADING, [], -1.0, 0.0)
	for id in _group_waits.keys():
		if not now_p.has(id):
			(_group_waits[id] as WaitMark).done()


## 줄에 붙지 못한 묶음 표시(묶음이 목록에서 사라짐)는 지운다
func _drop_unplaced_waits() -> void:
	for id in _group_waits.keys():
		var w: WaitMark = _group_waits[id]
		if w.get_parent() == null:
			w.clear()
			_group_waits.erase(id)
			w.queue_free()


# ------------------------------------------------------------------ 고른 실행(오른쪽)
func _key() -> String:
	if bool(focused.get("fold", false)) or String(focused.get("name", "")) == "":
		return ""
	return String(focused.get("source", "")) + ":" + String(focused.get("name", ""))


func _parent_key() -> String:
	var p = _sel_run().get("parent")
	return String(focused.get("source", "")) + ":" + String(p.get("name", "")) if p is Dictionary else ""


## 고른 실행: 목록 값 + (있으면) 자세히(체크포인트 파일·구성·자리·질문)
func _sel_run() -> Dictionary:
	var k := _key()
	if k == "":
		return {}
	var r := _find(String(focused.source), String(focused.name)).duplicate()
	var d: Dictionary = details.get(k, {}).get("run", {})
	for f in ["checkpoint_files", "recipe", "gpu", "sec_per_update", "question", "envs"]:
		if d.has(f):
			r[f] = d[f]
	return r


func _cks() -> Array:
	var r := _sel_run()
	var out: Array = []
	if r.has("checkpoint_files"):
		for c in r.checkpoint_files:
			out.append(int(c.update))
	else:
		for u in r.get("checkpoints", []):
			out.append(int(u))
	out.sort()
	return out


## 기본 지점: 고른 조건의 가장 최근 채점 지점(줄의 점수와 같은 값), 채점이 없으면 가장 최근 지점
func _default_ck() -> int:
	var cks := _cks()
	var sc := scores_of(_sel_run(), cond)
	for i in range(sc.size() - 1, -1, -1):
		if cks.has(int(sc[i].u)):
			return int(sc[i].u)
	return int(cks[cks.size() - 1]) if not cks.is_empty() else -1


func _step_ck(d: int) -> void:
	var cks := _cks()
	if cks.is_empty():
		return
	var i := cks.find(ck_u)
	i = clampi((i if i >= 0 else cks.size() - 1) + d, 0, cks.size() - 1)
	ck_u = int(cks[i])
	_ck_user = true
	_refresh_side()


## 그래프를 누름 = 그 자리에서 가장 가까운 지점
func _pick_ck(u: int) -> void:
	if not _cks().has(u):
		return
	ck_u = u
	_ck_user = true
	_refresh_side()


func _score_at(u: int) -> Dictionary:
	for x in scores_of(_sel_run(), cond):
		if int(x.u) == u:
			return x
	return {}


## 추이·자세히를 서버에 물음(읽어 둔 것이 새것이면 묻지 않음)
func _need(src: String, name: String) -> void:
	if src == "" or name == "":
		return
	var k := src + ":" + name
	var t = trends.get(k)
	if t == null or App.elapsed_s() - float(t.t) > TREND_EVERY_S:
		if t == null:
			trends[k] = {"trend": {}, "t": App.elapsed_s()}       # 물었음(오는 동안 같은 것을 또 묻지 않게)
		else:
			t.t = App.elapsed_s()
		SimLink.request("train_trend", {"source": src, "name": name})
	_trend_wait_sync()
	var d = details.get(k)
	if d == null or App.elapsed_s() - float(d.t) > DETAIL_EVERY_S:
		if d == null:
			details[k] = {"run": {}, "t": App.elapsed_s()}
		else:
			d.t = App.elapsed_s()
		SimLink.request("train_run", {"source": src, "name": name})


## 목록이 오면 보이는 실행들의 추이를 미리(줄을 옮길 때 그림이 곧바로 바뀌게)
## 추이를 아직 못 받았나(물었지만 답이 없음 = 그림 자리 '읽는 중'). 읽어 둔 것을 다시 묻는 중이면 조용히
func _trend_empty(k: String) -> bool:
	var t = trends.get(k)
	return t == null or not bool((t as Dictionary).get("got", false))


## 그림 자리 기다림: 고른 실행의 추이를 처음 받는 동안만
func _trend_wait_sync() -> void:
	var k := _key()
	if k != "" and trends.has(k) and _trend_empty(k):
		if not trend_wait.is_waiting() and not trend_wait.failed():
			trend_wait.begin(Copy.LOADING, ["train_trend"])
	elif trend_wait.is_waiting():
		trend_wait.done()


func _prefetch() -> void:
	for b in _btns:
		if not is_instance_valid(b) or bool(b.get_meta("fold", false)):
			continue
		var k := String(b.get_meta("source")) + ":" + String(b.get_meta("name"))
		if not trends.has(k):
			trends[k] = {"trend": {}, "t": App.elapsed_s()}
			SimLink.request("train_trend", {"source": String(b.get_meta("source")), "name": String(b.get_meta("name"))})


func _refresh_side() -> void:
	var k := _key()
	_side.visible = k != "" and page == "list" and not _empty_box.visible
	_watch_btn.disabled = not _can_watch()
	if k == "":
		trend_wait.clear()
		return
	var r := _sel_run()
	var changed := k != _side_key
	if changed:
		_side_key = k
		if trend_wait.failed():
			trend_wait.clear()
		_trend_wait_sync()
		if go_wait.failed():
			go_wait.clear()                     # 다른 실행을 고름: 앞 실행의 실패 글을 치움
			busy = ""
		_ck_user = false
		more_on = false
		_stop_armed = false
		Kit.word_button(_side_words, Copy.TRAIN_STOP).text = Copy.TRAIN_STOP
		_need(String(focused.source), String(focused.name))
		var p = r.get("parent")
		if p is Dictionary and not _find(String(focused.source), String(p.get("name", ""))).is_empty():
			_need(String(focused.source), String(p.get("name", "")))
	var cks := _cks()
	if not _ck_user or not cks.has(ck_u):
		ck_u = _default_ck()
	# 지점 + 점수 넷
	_ck_val.text = ("u%d" % ck_u) if ck_u >= 0 else "—"
	_ck_prev.visible = cks.size() > 1
	_ck_next.visible = cks.size() > 1
	_ck_prev.disabled = cks.is_empty() or ck_u <= int(cks[0])
	_ck_next.disabled = cks.is_empty() or ck_u >= int(cks[cks.size() - 1])
	var sc := _score_at(ck_u) if ck_u >= 0 else {}
	for b in _stat_boxes:
		(b as Control).visible = not sc.is_empty()
	_none.visible = sc.is_empty()
	# (12-01) 지점·실행을 옮기면 점수가 0.25 s에 새 값으로 굴러감(끝은 채점 값 그대로)
	NumRoll.show(_stat_vals[0], sc.get("box"), func(x: float) -> String: return "%.2f" % x)
	NumRoll.show(_stat_vals[1], float(sc.rehit) * 100.0 if (sc.get("rehit") is float or sc.get("rehit") is int) else null,
		func(x: float) -> String: return "%.1f %%" % x)
	var few := sc.get("rehit") != null and float(sc.get("rehit_pairs", 0) if sc.get("rehit_pairs") != null else 0) < REHIT_FEW_PAIRS
	_stat_vals[1].add_theme_color_override("font_color", T4 if few else Look.WHITE)
	NumRoll.show(_stat_vals[2], sc.get("stall"), func(x: float) -> String: return "%.0f %%" % x)
	NumRoll.show(_stat_vals[3], sc.get("best"), func(x: float) -> String: return "%.2f s" % x)
	# 추이(부모 구간은 갈라진 지점까지)
	var own: Dictionary = trends.get(k, {}).get("trend", {})
	var par: Dictionary = {}
	var pu := 0
	var p2 = r.get("parent")
	if p2 is Dictionary:
		par = trends.get(String(focused.source) + ":" + String(p2.get("name", "")), {}).get("trend", {})
		pu = int(p2.get("update", 0))
	var dots: Array = []
	for x in scores_of(r, cond):
		dots.append({"u": int(x.u), "best": x.get("best")})
	graphs.x_end = _x_end()                        # 실행을 바꿔도 같은 update는 같은 자리
	for ok in overlay_keys:
		if ok != k:
			_ask_trend(ok)                         # 설정에서 온 겹친 학습(앱을 다시 켬)의 추이
	graphs.overlays = _overlays()
	graphs.set_run(own, par, pu, dots, cks, ck_u, int(r.get("update", 0)), int(r.get("updates", 0)), changed)
	graphs.visible = not more_on
	_more.visible = more_on
	trend_wait.set_muted(more_on)
	_more.text = _more_text(r)
	Kit.word_button(_side_words, Copy.TRAIN_STOP).visible = String(focused.source) == "local" and String(r.get("status", "")) == "running"
	_paint_go()


## 자세히(누르면 그림 자리에): 구성 · 자리 · 업데이트당 한 줄 + 질문(로그 첫 줄). 값이 없는 것은 뺀다
func _more_text(r: Dictionary) -> String:
	var facts: Array = []
	if String(r.get("recipe", "")) != "":
		facts.append(Copy.DETAIL_RECIPE + " " + String(r.recipe))
	facts.append(Copy.DETAIL_PLACE + " " + _place(String(focused.get("source", "")), r))
	if r.get("sec_per_update") != null:
		facts.append(Copy.DETAIL_PER_UPDATE + " " + _num(r.get("sec_per_update"), "%.0f s"))
	var q := String(r.get("question", "")).trim_prefix("질문:").strip_edges()
	return "  ·  ".join(facts) + (("\n\n" + Copy.DETAIL_QUESTION + "  " + q) if q != "" else "")


func _toggle_more() -> void:
	more_on = not more_on
	_refresh_side()


## 추이 그림의 가로축 끝: 목록의 실행들 가운데 가장 큰 목표 update(지금이 더 크면 그것). 실행마다 같은 눈금
func _x_end() -> int:
	var m := 0
	for s in sources:
		for r in s.get("runs", []):
			m = maxi(m, maxi(int(r.get("updates", 0)), int(r.get("update", 0))))
	return m


func _conds() -> Array:
	var out: Array = ["comp", "rules", "real"]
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
	Prefs.set_value("train_cond", cond)


## 조건을 바꾸면: 줄의 점수·접힘, 오른쪽 점수와 점, 지점(그 조건의 가장 최근 채점 지점)이 모두 따른다
func _cond_step(d: int) -> void:
	_cycle_cond(d)
	_ck_user = false
	_rebuild()
	_refresh_side()


## '달려 보기'를 쓸 수 있나: 이 PC 실행은 체크포인트가 있으면, 원격은 닿거나 이미 받아 둔 지점이면
func _can_run(u: int) -> bool:
	if u < 0:
		return false
	var src := String(focused.get("source", ""))
	if src == "local" or _reachable(src):
		return true
	return (_sel_run().get("downloaded", []) as Array).has(u)


## 관전할 수 있나: 고른 실행이 돌고 그 묶음이 닿을 때(학습 차는 도는 학습만 내보냄)
func _can_watch() -> bool:
	if _key() == "":
		return false
	var r := _find(String(focused.source), String(focused.name))
	return String(r.get("status", "")) == "running" and _reachable(String(focused.source))


## 달려 보기 낱말: 달려 보기 / 꺼짐(닿지 않고 받아 둔 것도 없음). 받는 중·만드는 중·실패는 그 자리의 기다림 표시(go_wait)
func _paint_go() -> void:
	var b := Kit.word_button(_side_words, Copy.TRAIN_TRY)
	if b == null:
		return
	_go_line.visible = false
	b.text = Copy.TRAIN_TRY
	b.disabled = (busy != "" and not go_wait.failed()) or not _can_run(ck_u)


func _on_go() -> void:
	var u := ck_u
	if not _can_run(u) or busy != "" or not fetch.is_empty():
		return
	var src := String(focused.get("source", ""))
	var name := String(focused.get("name", ""))
	busy = "%s u%d" % [name, u]
	_go_key = busy
	var remote := src != "local" and not (_sel_run().get("downloaded", []) as Array).has(u)
	if remote:
		fetch = {"name": busy, "update": u, "ratio": 0.0, "note": ""}
	# 원격 = 받는 중(받은 MB, 크기를 알면 / 전체), 이 PC = 드라이버로 만드는 중. 받기는 서버가 끝을 알리므로 시간으로 끊지 않음
	go_wait.begin(Copy.RECEIVING if remote else Copy.MAKING, ["train_register"], -1.0, 0.0 if remote else WaitMark.TIMEOUT_S)
	_paint_go()
	SimLink.request("train_register", {"source": src, "name": name, "update": u})


## 받기를 그만둠(Esc): 앱이 기다리지 않는다(서버는 받던 파일을 마저 받아 드라이버로 등록해 둘 수 있다)
func _fetch_cancel() -> void:
	if fetch.is_empty():
		return
	_ignore_reg[String(fetch.get("name", ""))] = true
	fetch = {}
	busy = ""
	go_wait.clear()
	_paint_go()


## 받지 못함·등록하지 못함: 그 자리에 까닭 한 줄 + 다시(4차 SPEC의 '받지 못함'이 까닭이 없을 때의 글)
func _fetch_failed(why: String = "") -> void:
	fetch = {}
	busy = ""
	go_wait.fail(why if why != "" else Copy.TRAIN_FETCH_FAIL)
	_paint_go()


## 멈춤(이 PC의 도는 실행): 한 번 더 눌러야 멈춘다(학습 프로세스를 끝냄)
func _on_stop() -> void:
	var b := Kit.word_button(_side_words, Copy.TRAIN_STOP)
	var name := String(focused.get("name", ""))
	if not _stop_armed:
		_stop_armed = true
		b.text = Copy.TRAIN_STOP_CONFIRM % name      # 확인: 실행 이름을 보이고 한 번 더 눌러야 멈춘다
		return
	_stop_armed = false
	b.text = Copy.TRAIN_STOP
	SimLink.request("train_stop", {"source": String(focused.get("source", "")), "name": name})


# ------------------------------------------------------------------ 비교(07)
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


func _open_compare(src: String, name: String) -> void:
	var r := _find(src, name)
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
	_cmp_rows.base.set_value(base_name if base_name != "" else Copy.NONE)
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
		r.set_value(Copy.ON if on else Copy.OFF, ok)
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
## 2.5px + 빈 점. 선 끝 이름표(x 1568~1824): 실행 이름만, 값 순서대로, 겹치면 30씩 밀어 냄. 기준도 같은 열에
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
	var specs := [["box", Copy.CMP_BOX, 168.0, 200.0, 440.0, true, "%.2f", "box"],
		["stall", Copy.CMP_STALL, 488.0, 520.0, 730.0, true, "%.0f %%", "stall"],
		["best", Copy.CMP_BEST, 778.0, 810.0, 1040.0, true, "%.2f s", "best"]]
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
			c.draw_string(f2, Vector2(1568, y + 8), String(lb[1]), HORIZONTAL_ALIGNMENT_LEFT, 256, 22, col2)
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
				Kit.word_button(_list_words, Copy.TRAIN_NEW).grab_focus()
		"compare":
			_cmp_rows.cond.grab_focus()
		"new":
			_new_rows.name.grab_focus()
		"new_courses":
			if _course_rows.get_child_count() > 0:
				(_course_rows.get_child(0) as Control).grab_focus()


func primary_button() -> Button:
	if page == "new":
		return _launch
	if page == "list":
		return _empty_new if _empty_box.visible else _watch_btn
	return null


func _back() -> void:
	if _edit.visible:
		_cancel_edit()
		return
	match page:
		"watch":
			_show("list")
			reread(false)
			_refresh_side()
			focus_default()
		"list":
			if not fetch.is_empty():
				_fetch_cancel()                 # 받는 중 Esc = 받기를 그만둠
				return
			back_pressed.emit()
		"compare":
			_show("list")
			_refresh_side()
			focus_default()
		"new":
			_show("list")
			reread(false)
			_refresh_side()
		"new_courses":
			_show("new")
			_new_refresh()
			_request_command()
			focus_default()
		_:
			back_pressed.emit()


func handle_cancel() -> bool:
	if page == "list" and not _edit.visible and fetch.is_empty():
		return false
	_back()
	return true


# ------------------------------------------------------------------ 새 훈련(명령만)
func _open_new() -> void:
	_show("new")
	_new_refresh()
	focus_default()
	new_wait.begin(Copy.LOADING, ["train_new", "train_command"])      # 고를 것 -> 명령까지(0.3 s 넘을 때만)
	SimLink.request("train_new", {})
	_ask_gpus(true)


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
	_new_rows.courses.set_value("—" if cs.is_empty() else (_course_name(String(cs[0])) if cs.size() == 1 else Copy.COUNT_N % cs.size()), false)
	var recs: Array = opts.get("recipes", [])
	if String(nw.recipe) == "" and not recs.is_empty():
		# (12-01) 기본 = 가장 최근에 쓴 구성(서버 recipe_default), 없으면 목록 끝
		var ids := recs.map(func(r): return String(r.id))
		var rd := String(opts.get("recipe_default", ""))
		nw.recipe = rd if rd in ids else String(recs[recs.size() - 1].id)
	_new_rows.recipe.set_value(String(nw.recipe) if String(nw.recipe) != "" else "—", recs.size() > 1)
	var inits: Array = opts.get("inits", [])
	_new_rows.init.set_value(String(inits[int(nw.init)].name) if int(nw.init) < inits.size() else Copy.NONE, inits.size() > 1)
	var ws: Array = _wheres()
	var w: Dictionary = ws[int(nw.where)] if int(nw.where) < ws.size() else {}
	_new_rows.where.set_value(where_text(w) if not w.is_empty() else (Copy.LOADING if gpus.is_empty() else Copy.NEW_NO_GPU), ws.size() > 1)
	var ex := expect_mem(gpus.get("mem", []), String(nw.recipe), int(w.get("envs", 0)))
	_new_rows.mem.set_value(Copy.NEW_MEM_NONE if ex.is_empty() else ((Copy.NEW_MEM_ROUGH % _gb(int(ex.mib))) if bool(ex.rough)
		else (Copy.NEW_MEM_MEASURED % [_gb(int(ex.mib)), String(ex.from)])), false)
	# 남은 메모리 < 예상: 그 GPU 줄을 붉게(고르는 건 막지 않음). 연결 안 된 줄은 흐리게
	var short := not ex.is_empty() and w.get("total_mib") != null and int(w.total_mib) - int(w.get("used_mib", 0)) < int(ex.mib)
	_new_rows.where.set_value_color(Tokens.C_DANGER if short else (Color(Look.WHITE, 0.35) if bool(w.get("down", false)) else null))
	_launch_sync()


## 실행 위치 목록: 읽은 GPU 전부 + 닿지 않은 경로(어느 칸에서 끊겼는지)
func _wheres() -> Array:
	var out: Array = (gpus.get("wheres", []) as Array).duplicate()
	for d in gpus.get("down", []):
		out.append({"id": "down:" + String(d.get("source", "")), "name": String(d.get("source", "")), "down": true,
			"at": String(d.get("at", ""))})
	return out


static func _gb(mib: int) -> String:
	return "%d" % roundi(float(mib) / 1024.0)


## "ACE GPU 0 · 사용 40 / 48 GB · p1m1" / "NEO · 연구실 PC 연결 안 됨" / "NEO 연결 안 됨"(그 서버 칸에서 끊김)
static func where_text(w: Dictionary) -> String:
	if bool(w.get("down", false)):
		var at := String(w.get("at", ""))
		if at == String(w.get("name", "")) or at == "":
			return Copy.NEW_DOWN % String(w.get("name", ""))
		return String(w.get("name", "")) + " · " + Copy.NEW_DOWN % at
	var s := String(w.get("name", ""))
	if w.get("total_mib") != null:
		s += " · " + Copy.NEW_GPU_USE % [_gb(int(w.get("used_mib", 0))), _gb(int(w.total_mib))]
	var us: Array = w.get("users", [])
	if not us.is_empty():
		s += " · " + ", ".join(us.map(func(u): return String(u)))
	return s


## 예상 메모리(서버 train_launch.expect_mem과 같은 규칙): 같은 구성·환경 수의 실측 최대, 없으면 어림. 없으면 {}
static func expect_mem(mem: Array, recipe: String, envs: int) -> Dictionary:
	var ok := func(m): return int(m.get("max_mib", 0)) > 0 and int(m.get("envs", 0)) > 0
	var same := mem.filter(func(m): return ok.call(m) and String(m.get("recipe", "")) == recipe and int(m.envs) == envs)
	if not same.is_empty():
		var best: Dictionary = same[0]
		for m in same:
			if int(m.max_mib) > int(best.max_mib):
				best = m
		return {"mib": int(best.max_mib), "from": String(best.get("name", "")), "rough": false}
	var pool := mem.filter(func(m): return ok.call(m) and String(m.get("recipe", "")) == recipe)
	if pool.is_empty():
		pool = mem.filter(func(m): return ok.call(m))
	if pool.is_empty() or envs <= 0:
		return {}
	var top: Dictionary = pool[0]
	for m in pool:
		if int(m.max_mib) > int(top.max_mib):
			top = m
	return {"mib": roundi(float(top.max_mib) * float(envs) / float(top.envs)), "from": String(top.get("name", "")), "rough": true}


## GPU 상태를 묻기(고를 때마다; 1 s 안에 다시 묻지 않음)
func _ask_gpus(force: bool = false) -> void:
	if not force and App.elapsed_s() - _gpus_asked < 1.0:
		return
	_gpus_asked = App.elapsed_s()
	SimLink.request("train_gpus", {})


## 학습 시작 단추: 명령에 빠진 값이 없고, 고른 실행 위치가 닿고, 띄우는 중이 아닐 때
func _launch_sync() -> void:
	if _launch == null:
		return
	var ws: Array = _wheres()
	var w: Dictionary = ws[int(nw.where)] if int(nw.where) < ws.size() else {}
	var busy := String(launch_state.get("state", "")) == "starting"
	_launch.disabled = busy or w.is_empty() or bool(w.get("down", false)) or not bool(cmd.get("launchable", false))


func _on_launch() -> void:
	if _launch.disabled:
		return
	var ws: Array = _wheres()
	if int(nw.where) >= ws.size():
		return
	var w: Dictionary = ws[int(nw.where)]
	var inits: Array = opts.get("inits", [])
	var init = inits[int(nw.init)] if int(nw.init) > 0 and int(nw.init) < inits.size() else null
	launch_state = {"name": nw.name, "state": "starting", "note": ""}
	_launch_note.text = ""
	launch_wait.begin(Copy.NEW_STARTING, ["train_launch"], -1.0, 0.0)
	SimLink.request("train_launch", {"name": nw.name, "question": nw.question, "courses": nw.courses, "recipe": nw.recipe,
		"init": init, "where": {"kind": w.get("kind", "local"), "source": w.get("source", "local"), "gpu": w.get("gpu", 0)}})
	_launch_sync()


## 띄우기 진행: 시작 중(첫 update 전) -> 시작됨(첫 update) | 실패(까닭 + 로그 끝 몇 줄)
func _on_launch_msg(m: Dictionary) -> void:
	launch_state = m
	var st := String(m.get("state", ""))
	if st == "started":
		launch_wait.done()
		_launch_note.text = "%s · %s · u%d" % [Copy.NEW_STARTED, String(m.get("name", "")), int(m.get("update", 1))]
		reread(true)
	elif st == "failed":
		launch_wait.fail(String(m.get("note", "")))
		_launch_note.text = "\n".join((m.get("tail", []) as Array).map(func(x): return String(x)))
	else:
		var tail: Array = m.get("tail", [])
		_launch_note.text = String(tail[tail.size() - 1]) if not tail.is_empty() else ""
	_launch_sync()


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
			var n: int = _wheres().size()
			if n > 0:
				nw.where = posmod(int(nw.where) + d, n)
			_ask_gpus()                                  # 고를 때마다 새로(12-01)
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
		r.set_value(Copy.NEW_INCLUDED if String(c.id) in nw.courses else "—")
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
	r.set_value(Copy.NEW_INCLUDED if cid in cs else "—")


func _request_command() -> void:
	if page not in ["new", "new_courses"]:
		return
	var inits: Array = opts.get("inits", [])
	var ws: Array = _wheres()
	var init = null
	if int(nw.init) > 0 and int(nw.init) < inits.size():
		init = inits[int(nw.init)]
	var where := {}
	if int(nw.where) < ws.size():
		var w: Dictionary = ws[int(nw.where)]
		where = {"kind": w.get("kind", "local"), "source": w.get("source", "local"), "gpu": w.get("gpu", 0)}
	if not new_wait.is_waiting():
		new_wait.begin(Copy.MAKING, ["train_command"])               # 명령 글을 만드는 중(0.3 s 넘을 때만)
	SimLink.request("train_command", {"name": nw.name, "question": nw.question, "courses": nw.courses, "recipe": nw.recipe,
		"init": init, "where": where})


func _handled() -> void:
	if is_inside_tree():
		get_viewport().set_input_as_handled()


func _unhandled_input(ev: InputEvent) -> void:
	if not visible:
		return
	if page == "watch":
		if ev.is_action_pressed("ui_left") or ev.is_action_pressed("ui_right"):
			_step_rep(-1 if ev.is_action_pressed("ui_left") else 1)
			_handled()
			return
		if ev.is_action_pressed("ui_up") or ev.is_action_pressed("ui_down"):
			# ↑↓: 여러 지도에서 학습하는 실행이면 지도(코스) 바꾸기, 한 지도면 시점(시점은 C·오른쪽 누름으로도)
			var d := -1 if ev.is_action_pressed("ui_up") else 1
			if (fleet_last.get("courses", []) as Array).size() > 1:
				_step_course(d)
			else:
				_step_view(d)
			_handled()
			return
		if ev.is_action_pressed("camera_next"):
			_step_view(1)
			_handled()
			return
		if ev is InputEventKey and (ev as InputEventKey).pressed and not (ev as InputEventKey).echo \
				and (ev as InputEventKey).keycode == KEY_G:
			_toggle_trends()
			_handled()
			return
		# (12-02) Tab = 그래프 판의 비교 목록으로(↑↓ 줄 · Enter · Space · ←→ 켬/끔 · Tab · Esc 나옴)
		if ev.is_action_pressed("ui_focus_next") and _w_panel.visible and not _w_picking:
			_w_picking_on()
			_handled()
			return
	if page == "list" and ev is InputEventKey and (ev as InputEventKey).pressed and not (ev as InputEventKey).echo \
			and (ev as InputEventKey).keycode == KEY_C:
		# C = 마우스가 올라간 실행 줄(없으면 초점 줄)의 추이를 겹침·뺌
		var tgt: Array = _hover_row
		if tgt.is_empty():
			var fo := get_viewport().gui_get_focus_owner()
			if fo != null and fo.has_meta("source") and fo.has_meta("name") and not bool(fo.get_meta("fold", false)):
				tgt = [String(fo.get_meta("source")), String(fo.get_meta("name"))]
		if not tgt.is_empty():
			toggle_overlay(String(tgt[0]), String(tgt[1]))
			_handled()
			return
	if ev.is_action_pressed("ui_cancel"):
		_back()
		_handled()


# ------------------------------------------------------------------ 관전(학습 차 전부, M5-D + 12-01)
func _open_spectate() -> void:
	if not _can_watch() or world == null:
		return
	var src := String(focused.source)
	var name := String(focused.name)
	_show("watch")
	_scene_cid = ""
	_watch_start(src, name)
	var cs: Array = _find(src, name).get("courses", [])
	if not cs.is_empty():
		_emit_scene(String(cs[0]))
	_w_vals.run.text = name
	_w_vals.course.text = "—"
	NumRoll.show(_w_vals.upd, null, Callable())      # 앞 관전의 값에서 굴러가지 않게
	_w_vals.car.text = "—"
	_w_speed.text = "—"
	_w_lap.text = "—"
	_w_best.text = "—"
	_rep_seen = false
	_w_now_u = 0
	_w_cmp_sig = ""
	_w_picking_off()
	_w_graphs.hover_u = -1
	_w_panel_show(bool(Gfx.get_value("watch_trends")))
	_need(src, name)
	_watch_trend_refresh(true)
	watch_wait.begin(Copy.CONNECTING, ["train_watch"], -1.0, 20.0)     # 학습 차의 첫 묶음이 올 때까지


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
	_wclock.reset()
	_fx_q.clear()
	_upd_wait = false
	fleet.clock = _wclock
	if world.car_view is Node3D:
		fleet.focus_node = world.car_view
	world.car_view.set("ext_clock", _wclock)     # 따라가는 차(진짜 모형)도 같은 시계
	_apply_fade()
	watch = {"source": src, "name": name, "course": "", "rep": -1}
	fleet_last = {}
	_follow = {}
	_rep_boxes_key = ""
	_plan_on = false
	_send_watch()


func _watch_stop() -> void:
	if watch.is_empty():
		return
	SimLink.request("train_unwatch", {})
	watch_wait.clear()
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
		world.car_view.set("ext_clock", null)    # 주행 화면은 차 그림의 자기 시계로
		world.car_view.set("ext_scale", 1.0)
		world.car_view.visible = true           # 지도를 바꾸는 사이 숨겼을 수 있음
		world.boxes_view.setup([])
	_wclock.reset()
	_fx_q.clear()
	_upd_wait = false
	watch = {}
	_scene_cid = ""
	_w_picking_off()
	w_trend_wait.clear()
	_set_full_region(false)                    # 다른 화면의 전체 시점은 원래 자리


func set_watch_camera(m: String) -> void:
	watch_cam = m if m in VIEWS else "follow"
	Prefs.set_value("train_view", watch_cam)
	if page == "watch":
		camera.emit(watch_cam)
		_quiet_fx()
	_apply_fade()


## 학습 차: 세 시점 모두 스트림의 차 전부를 같은 옅기로(12-01 책임자 "전체 차량 다 보이게")
func _apply_fade() -> void:
	if fleet == null:
		return
	fleet.set_view(1.0)


## 시점 바꾸기(↑/↓ · 시점 키 · 오른쪽 누름): 따라가기 → 위 → 전체
func _step_view(d: int) -> void:
	set_watch_camera(String(VIEWS[posmod(VIEWS.find(watch_cam) + d, VIEWS.size())]))


func _quiet_fx() -> void:
	if world != null and world.has_node("WorldEnvironment"):
		(world.get_node("WorldEnvironment") as WorldEnvironment).environment.glow_enabled = false


func set_fleet_style(st: String) -> void:
	fleet_style = st
	if fleet != null:
		fleet.set_style(st)


func _send_watch() -> void:
	_watch_alive = Time.get_ticks_msec() / 1000.0
	# live: 서버는 묶음을 쌓아 고르게 다시 내보내지 않고 받은 즉시 넘긴다(앱이 묶음 시각 wt로 고르게 재생, 끊긴 동안 '갱신 중')
	SimLink.request("train_watch", {"source": watch.get("source", "local"), "name": watch.get("name", ""),
		"rep": int(watch.get("rep", -1)), "course": String(watch.get("course", "")), "live": true})


## 따라갈 수 있는 차: 바탕 지도를 달리는 차(묶음의 flags bit2). 변형 지도의 차는 바탕 지도 위로 옮겨 그리기만 한다(계획·상자 좌표가
## 그 차의 지도의 것이라 따라가면 어긋남)
func _cands(m: Dictionary = {}) -> Array:
	var f: Dictionary = m if not m.is_empty() else fleet_last
	var idx: PackedInt32Array = f.get("idx", PackedInt32Array())
	var fl: PackedByteArray = f.get("flags", PackedByteArray())
	var out: Array = []
	for k in idx.size():
		if k < fl.size() and (fl[k] & 4) != 0:
			out.append(int(idx[k]))
	out.sort()
	return out


## (12-02) 관전의 그래프 판: 켜고 끔(G · '그래프'), 설정 파일에 기억(watch_trends). 끄면 장면과 위·아래 글만(가장 작은 화면)
func _toggle_trends() -> void:
	var on := not bool(Gfx.get_value("watch_trends"))
	Gfx.set_value("watch_trends", on)
	_w_panel_show(on)
	if on:
		_watch_trend_refresh()


func _w_panel_show(on: bool) -> void:
	_w_panel.visible = on
	_w_veil.visible = on
	if not on:
		_w_picking_off()
	_set_full_region(on and page == "watch")


## 판이 켜진 동안 전체 시점은 코스를 판 왼쪽에 맞춘다(차가 판 밑에 깔리지 않게). 끄거나 관전을 나가면 원래 자리
func _set_full_region(on: bool) -> void:
	var cam: Variant = world.get("cam") if world != null else null
	if cam is Object and "full_region" in cam:
		cam.set("full_region", W_FULL_REGION if on else Rect2())


## 관전 판이 따르는 코스: 보는 지도(아직 묶음이 없으면 그 학습의 첫 코스)
func watch_course() -> String:
	var cur := String(watch.get("course", ""))
	if cur != "":
		return cur
	var cs: Array = _find(String(watch.get("source", "")), String(watch.get("name", ""))).get("courses", [])
	return String(cs[0]) if not cs.is_empty() else ""


func _watch_key() -> String:
	return String(watch.get("source", "")) + ":" + String(watch.get("name", "")) if not watch.is_empty() else ""


## 추이를 아직 안 물었으면 물음(겹친 학습은 앱을 다시 켜면 설정에서 오므로 여기서 묻는다)
func _ask_trend(k: String) -> void:
	if k == "" or trends.has(k):
		return
	var p := k.split(":", true, 1)
	if p.size() < 2:
		return
	trends[k] = {"trend": {}, "t": App.elapsed_s()}
	SimLink.request("train_trend", {"source": p[0], "name": p[1]})


## 그래프 판이 기다리는 추이: 보는 학습 · 부모(목록에 있으면) · 그 코스의 겹친 학습 가운데 아직 받지 못한 것
func _w_missing() -> Array:
	var out: Array = []
	if watch.is_empty():
		return out
	var src := String(watch.get("source", ""))
	var ks: Array = [_watch_key()]
	var p = _find(src, String(watch.get("name", ""))).get("parent")
	if p is Dictionary and not _find(src, String(p.get("name", ""))).is_empty():
		ks.append(src + ":" + String(p.get("name", "")))
	var cid := watch_course()
	for k in ov_keys(cid):
		if k != _watch_key() and _runs_on(k, cid):
			ks.append(k)
	for k in ks:
		if _trend_empty(k):
			out.append(k)
	return out


## 보는 학습의 추이를 목록과 같은 그림으로(부모 구간 · 채점의 최고 랩 점 · 같은 가로축 u1 ~ 목록 끝) + 보는 지도의 겹친 학습 +
## 지금 update 세로선. 비교 목록도 그 지도의 것으로. 지도를 바꾸면 바로 그 지도의 것으로 바뀐다(앞 지도의 겹친 선은 남지 않음)
func _watch_trend_refresh(animate: bool = false) -> void:
	if _w_graphs == null or watch.is_empty():
		return
	var src := String(watch.get("source", ""))
	var name := String(watch.get("name", ""))
	var key := _watch_key()
	var r := _find(src, name)
	var par: Dictionary = {}
	var pu := 0
	var p2 = r.get("parent")
	if p2 is Dictionary:
		par = trends.get(src + ":" + String(p2.get("name", "")), {}).get("trend", {})
		pu = int(p2.get("update", 0))
		_need(src, String(p2.get("name", "")))
	var cid := watch_course()
	for k in ov_keys(cid):
		if k != key and _runs_on(k, cid):
			_ask_trend(k)
	var dots: Array = []
	for x in scores_of(r, cond):
		dots.append({"u": int(x.u), "best": x.get("best")})
	var now_u := maxi(int(r.get("update", 0)), _w_now_u)
	_w_graphs.x_end = _x_end()
	_w_graphs.overlays = overlays_for(cid, key, true)
	_w_graphs.set_run(trends.get(key, {}).get("trend", {}), par, pu, dots, [], now_u if now_u > 0 else -1, now_u,
		int(r.get("updates", 0)), animate)
	_w_fill_compare()
	_w_wait_sync()


## 그래프 판의 기다림: 기다리는 추이가 있으면 '불러오는 중'(0.3 s 넘을 때만), 다 오면 끝. 실패한 채면 그대로(까닭 + 다시)
func _w_wait_sync() -> void:
	if _w_missing().is_empty():
		if w_trend_wait.is_waiting():
			w_trend_wait.done()
		elif w_trend_wait.failed():
			w_trend_wait.clear()
	elif not w_trend_wait.is_waiting() and not w_trend_wait.failed():
		w_trend_wait.begin(Copy.LOADING, ["train_trend"])


## 관전 비교에 고를 수 있는 학습: 보는 지도(코스)를 달리는 학습. 보는 학습 자신과 시험 실행(이름 표시 · 50 update 아래)은 뺀다.
## 차례 = 켠 것(색 번호 차례) · 도는 것 · 나머지는 최근에 바뀐 것부터(목록에서 접힌 학습도: 12-02 IFAC 2026에서 p1m2 · p1m1 · p1n1이
## 맨 위 셋. 목록에 보이는 것을 먼저 두면 점수가 있는 옛 실행 10개가 그 앞에 섰다)
func watch_cands() -> Array:
	var cid := watch_course()
	var own := _watch_key()
	var out: Array = []
	for s in sources:
		var sid := String(s.get("id", ""))
		for r in s.get("runs", []):
			var k := sid + ":" + String(r.get("name", ""))
			if k == own:
				continue
			var on := ov_slot(cid, k) >= 0
			if not on:
				if cid != "" and not (r.get("courses", []) as Array).has(cid):
					continue
				if bool(r.get("trial", false)) or int(r.get("update", 0)) < SHORT_UPDATES:
					continue
			elif not _runs_on(k, cid):
				continue
			var tier := 2
			if on:
				tier = 0
			elif String(r.get("status", "")) == "running":
				tier = 1
			out.append({"key": k, "name": String(r.get("name", "")), "tier": tier, "slot": ov_slot(cid, k),
				"at": float(r.get("updated_at", 0.0)) if r.get("updated_at") != null else 0.0})
	out.sort_custom(func(a, b):
		if int(a.tier) != int(b.tier):
			return int(a.tier) < int(b.tier)
		if int(a.tier) == 0:
			return int(a.slot) < int(b.slot)
		return float(a.at) > float(b.at))
	return out


## 비교 목록(그래프 아래): 줄 = 색 선(켰을 때) · 학습 이름 · 켬 / 끔. 누름(Enter · Space · ←→) = 켬/끔 -- 목록 그래프의 겹치기와
## 같은 벌이라 훈련 목록으로 돌아가도 그대로. 코스 · 후보 · 켬이 같으면 줄을 다시 짓지 않는다(초점 · 굴림 유지)
func _w_fill_compare() -> void:
	var cid := watch_course()
	var cands := watch_cands()
	var sig := cid + "|" + ",".join(cands.map(func(e): return "%s/%d" % [String(e.key), int(e.slot)]))
	if sig == _w_cmp_sig:
		return
	var fo := get_viewport().gui_get_focus_owner() if is_inside_tree() else null
	var keep := String(fo.get_meta("key", "")) if fo != null and _w_cmp_list.is_ancestor_of(fo) else ""
	var course_changed := _w_cmp_sig.get_slice("|", 0) != cid
	_w_cmp_sig = sig
	for ch in _w_cmp_list.get_children():
		_w_cmp_list.remove_child(ch)
		ch.queue_free()
	for e in cands:
		_w_cmp_list.add_child(_w_cmp_row(e))
	_w_cmp_head.visible = not cands.is_empty()
	var rows := _w_cmp_list.get_children()
	for i in rows.size():
		var b := rows[i] as Button
		b.focus_neighbor_top = b.get_path_to(rows[maxi(i - 1, 0)])          # 끝에서 목록 밖으로 나가지 않음
		b.focus_neighbor_bottom = b.get_path_to(rows[mini(i + 1, rows.size() - 1)])
		b.focus_neighbor_left = b.get_path_to(b)
		b.focus_neighbor_right = b.get_path_to(b)
		b.focus_mode = Control.FOCUS_ALL if _w_picking else Control.FOCUS_NONE
		if _w_picking and String(b.get_meta("key")) == keep and b.is_inside_tree():
			b.grab_focus()                         # 다시 지은 목록에서도 그 줄
	if course_changed:
		_w_cmp_scroll.scroll_vertical = 0
	if _w_picking and rows.is_empty():
		_w_picking_off()


func _w_cmp_row(e: Dictionary) -> Button:
	var on := int(e.slot) >= 0
	var b := Button.new()
	b.name = "Cmp_" + String(e.name)
	b.theme_type_variation = &"Row"
	b.custom_minimum_size = Vector2(_w_cmp_scroll.size.x, W_CMP_ROW_H)
	b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	b.focus_mode = Control.FOCUS_NONE
	b.set_meta("key", String(e.key))
	b.set_meta("label", String(e.name))              # 흐름 단계의 "click": 이름
	b.set_meta("on", on)
	var sw := ColorRect.new()                        # 그 학습의 선 색(그래프의 선 끝 이름과 같은 색). 끄면 없음
	sw.name = "Swatch"
	sw.color = ov_color(int(e.slot)) if on else Color(0, 0, 0, 0)
	sw.mouse_filter = Control.MOUSE_FILTER_IGNORE
	sw.position = Vector2(Kit.TEXT_X - Kit.COL_X - 34.0, W_CMP_ROW_H * 0.5 - 2.0)
	sw.size = Vector2(24, 4)
	b.add_child(sw)
	var nm := Kit.label(String(e.name), &"Value28", Look.WHITE if on else Look.DIM)
	nm.name = "Name"
	nm.add_theme_font_size_override("font_size", 26)
	nm.position = Vector2(Kit.TEXT_X - Kit.COL_X, 0)
	nm.size = Vector2(b.custom_minimum_size.x - 200.0, W_CMP_ROW_H)
	nm.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	nm.clip_text = true
	b.add_child(nm)
	var v := Kit.label(Copy.ON if on else Copy.OFF, &"Value28", Look.WHITE if on else Look.FAINT)
	v.name = "Value"
	v.add_theme_font_size_override("font_size", 26)
	v.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	v.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	v.position = Vector2(b.custom_minimum_size.x - 22.0 - 120.0, 0)
	v.size = Vector2(120, W_CMP_ROW_H)
	b.add_child(v)
	var k := String(e.key)
	b.pressed.connect(func(): w_toggle_compare(k))
	b.gui_input.connect(func(ev: InputEvent):          # 키는 초점이 있는 줄에만 온다(Tab으로 들어왔을 때)
		if ev.is_action_pressed("ui_left") or ev.is_action_pressed("ui_right") or ev.is_action_pressed("ui_primary"):
			w_toggle_compare(k)
			b.accept_event()
		elif ev.is_action_pressed("ui_cancel") or ev.is_action_pressed("ui_focus_next") or ev.is_action_pressed("ui_focus_prev"):
			_w_picking_off()                          # Esc · Tab = 목록에서 나옴(←→ ↑↓는 다시 차 · 지도)
			b.accept_event())
	return b


## 비교 목록의 한 학습을 켬/끔(보는 지도의 벌)
func w_toggle_compare(k: String) -> void:
	if watch.is_empty() or k == _watch_key():
		return
	toggle_overlay_in(watch_course(), k)
	_watch_trend_refresh()


## 키보드로 비교 목록에 들어감(Tab): 줄이 초점을 받을 수 있게 하고 첫 줄(또는 켠 첫 줄)로
func _w_picking_on() -> void:
	var rows := _w_cmp_list.get_children()
	if rows.is_empty() or not _w_panel.visible:
		return
	_w_picking = true
	for b in rows:
		(b as Control).focus_mode = Control.FOCUS_ALL
	if (rows[0] as Control).is_inside_tree():
		(rows[0] as Control).grab_focus()


## 비교 목록에서 나옴: 줄은 다시 초점을 받지 않는다(마우스로 누른 뒤에도 ←→ ↑↓는 차 · 지도)
func _w_picking_off() -> void:
	_w_picking = false
	if _w_cmp_list == null:
		return
	for b in _w_cmp_list.get_children():
		if (b as Control).has_focus():
			(b as Control).release_focus()
		(b as Control).focus_mode = Control.FOCUS_NONE


## 학습 차 묶음의 update가 바뀌면 세로선을 바로 옮기고, 값은 다시 물음(허브가 모으는 대로; 10 s에 한 번까지).
## 겹친 학습 가운데 도는 것도 30 s에 한 번 다시 물음(그 선도 자람)
func _watch_trend_now(u: int) -> void:
	if _w_graphs == null:
		return
	var grew := u > _w_now_u
	_w_now_u = maxi(_w_now_u, u)
	if grew:
		var nu := maxi(int(_find(String(watch.get("source", "")), String(watch.get("name", ""))).get("update", 0)), _w_now_u)
		_w_graphs.sel_u = nu
		_w_graphs.now_u = maxi(_w_graphs.now_u, nu)
		_w_graphs.queue_redraw()
	var now := App.elapsed_s()
	if grew and now - _trend_ask_t > 10.0 and not watch.is_empty():
		_trend_ask_t = now
		var k := _watch_key()
		if trends.has(k):
			trends[k].t = -INF
		_need(String(watch.get("source", "")), String(watch.get("name", "")))
	if now - _w_ov_ask_t > TREND_EVERY_S and not watch.is_empty():
		_w_ov_ask_t = now
		var cid := watch_course()
		for k2 in ov_keys(cid):
			var p := String(k2).split(":", true, 1)
			if p.size() == 2 and String(_find(p[0], p[1]).get("status", "")) == "running" and bool(trends.get(k2, {}).get("got", false)):
				SimLink.request("train_trend", {"source": p[0], "name": p[1]})


func _on_fleet(m: Dictionary) -> void:
	if String(m.get("name", "")) != String(watch.get("name", "")):
		return
	# 묶음은 한 지도의 차만 싣는다(m.course). 지도를 바꾼 뒤에도 오는 앞 지도의 묶음(바꾸기 전에 보낸 것 · 빠르게 여러 번 바꾼 사이의
	# 것)은 버린다: 12-01 앞 지도의 차가 새 코스 위에 겹쳐 그려졌다
	var cur := String(watch.get("course", ""))
	if cur != "" and String(m.get("course", "")) != cur:
		return
	fleet_last = m
	var x = m.get("x")
	if not (x is PackedFloat32Array):
		fleet.clear()
		return
	if watch_wait.is_waiting() and String(watch_wait.word) in [Copy.CONNECTING, Copy.LOADING]:
		watch_wait.done()                     # 첫 묶음 · 바꾼 지도의 첫 묶음이 옴
	if cur == "":
		watch.course = String(m.get("course", ""))
		_emit_scene(String(watch.course))     # 그린 코스 = 차의 지도(서버가 고른 첫 지도)
		_watch_trend_refresh()                # 그래프 판의 비교도 그 지도의 것
	var idx: PackedInt32Array = m.get("idx", PackedInt32Array())
	var y: PackedFloat32Array = m.get("y")
	var yaw: PackedFloat32Array = m.get("yaw")
	var spd: PackedFloat32Array = m.get("spd", PackedFloat32Array())
	var fl: PackedByteArray = m.get("flags", PackedByteArray())
	var cands := _cands(m)
	if int(watch.get("rep", -1)) < 0 or not cands.has(int(watch.rep)):
		_pick_default(m, cands)
	var rep := int(watch.get("rep", -1))
	# 재생 시각 = 학습 쪽이 묶음을 쓴 시각(wt). 옛 서버(wt 없음)는 받은 때. 끊긴 뒤(PPO 갱신) 첫 묶음은 새 구간
	var t := float(m.wt) if m.get("wt") != null else Time.get_ticks_usec() / 1e6
	if _wclock.push(t):
		_fx_q.clear()
	if _upd_wait:
		_upd_wait = false
		if watch_wait.is_waiting() and String(watch_wait.word) == Copy.WATCH_UPDATING:
			watch_wait.done()
	world.car_view.set("ext_scale", STEP_S / maxf(_wclock.interval, 0.016))   # 결정 하나(시뮬 0.1 s) / 묶음 간격
	fleet.push_at(t, x, y, yaw, idx, rep)
	var k := -1
	for i in idx.size():
		if int(idx[i]) == rep:
			k = i
			break
	NumRoll.show(_w_vals.upd, int(m.get("update", 0)), func(x: float) -> String: return "u%d" % roundi(x))
	_watch_trend_now(int(m.get("update", 0)))
	_w_vals.car.text = ("%d / %d" % [cands.find(rep) + 1, cands.size()]) if k >= 0 else ("— / %d" % cands.size())
	_w_vals.course.text = watch_course_text(m)
	if k < 0:
		return
	# 따라가는 차: 진짜 모형(재생 시계로 보간). 판이 새로 시작해 크게 뛰었거나 차를 바꿨으면 바로 그 자리
	var contact := k < fl.size() and (fl[k] & 3) != 0
	var car := {"x": float(x[k]), "y": float(y[k]), "yaw": float(yaw[k]), "v": float(spd[k]) if k < spd.size() else 0.0,
		"steer": 0.0, "contact": contact}
	if _follow.is_empty() or int(_follow.i) != rep or absf(float(_follow.x) - car.x) + absf(float(_follow.y) - car.y) > SNAP_M:
		world.car_view.set_state(car)
	world.car_view.push(car, t, "running")
	world.car_view.visible = true             # 지도를 바꾸면 숨겼다(_step_course): 그 지도의 차가 자리를 정함
	_follow = {"i": rep, "x": car.x, "y": car.y}
	if world.car_view.get("ext_clock") == null:
		_w_speed.text = "%.1f" % absf(float(car.v))   # 같은 시계가 없으면 받은 값(있으면 화면 주기마다 보간 값, _process)
	# 접촉: 닿은 결정마다 표시를 1 s 켜고, 새로 닿으면 바닥에 고리 하나 -- 재생 시계가 그 묶음 시각을 지날 때(차가 거기 닿을 때)
	if contact:
		_fx_q.append([t, car.x, car.y, (fl[k] & 2) != 0, not _was_contact])
		if world.car_view.get("ext_clock") == null:
			_fire_fx(INF)                         # 같은 시계가 없으면 받은 때
	_was_contact = contact
	# 계획·상자: 학습이 그 차의 것을 내보낼 때만(묶음의 rep = 따라가는 차)
	var r = m.get("rep")
	if r is Dictionary:
		_rep_seen = true
	if r is Dictionary and int(r.i) == rep:
		if watch_wait.is_waiting() and String(watch_wait.word) == Copy.RECEIVING:
			watch_wait.done()                 # 바꾼 차의 계획이 옴
		world.plan_view.visible = true
		if world.plan_view.has_method("queue"):
			world.plan_view.queue(t, r.get("plan"))     # 따라가는 차가 그 시각에 닿으면 그림(같은 시계)
		else:
			world.plan_view.set_plan(r.get("plan"))
		_plan_on = true
		var key := str(int(r.i)) + ":" + str((r.get("boxes", []) as Array).size())
		if key != _rep_boxes_key:
			_rep_boxes_key = key
			world.boxes_view.setup(r.get("boxes", []))
			world.boxes_view.set_poses([], true)
	else:
		if _plan_on:
			world.plan_view.set_plan(null)
			_plan_on = false
		if _rep_boxes_key != "":
			_rep_boxes_key = ""
			world.boxes_view.setup([])


## 재생 시각 T까지 온 접촉: 표시를 1 s 켜고, 새로 닿았으면 바닥에 고리 하나
func _fire_fx(T: float) -> void:
	while not _fx_q.is_empty() and float(_fx_q[0][0]) <= T:
		var e: Array = _fx_q.pop_front()
		_contact_until = App.elapsed_s() + 1.0
		if bool(e[4]) and world != null:
			world.contact_fx(float(e[1]), float(e[2]), bool(e[3]))


## 처음 따라갈 차: 지금 가장 빠른 차(바탕 지도)
func _pick_default(m: Dictionary, cands: Array) -> void:
	if cands.is_empty():
		return
	var idx: PackedInt32Array = m.get("idx", PackedInt32Array())
	var spd: PackedFloat32Array = m.get("spd", PackedFloat32Array())
	var best := -1.0
	var pick := int(cands[0])
	for i in idx.size():
		if cands.has(int(idx[i])) and i < spd.size() and absf(spd[i]) > best:
			best = absf(spd[i])
			pick = int(idx[i])
	_set_rep(pick)


func _set_rep(i: int) -> void:
	if i == int(watch.get("rep", -1)):
		return
	var first := int(watch.get("rep", -1)) < 0
	watch.rep = i
	_follow = {}
	_was_contact = false
	if _plan_on and world != null:
		world.plan_view.set_plan(null)
		_plan_on = false
	_jump_to_rep()
	_send_watch()
	# 바꾼 차의 계획은 학습이 다음 갱신에서 보낸다(3~15 s): 이 실행이 계획을 보낸 적이 있을 때만 그동안 '받는 중'
	if not first and _rep_seen and not (watch_wait.is_waiting() and String(watch_wait.word) == Copy.CONNECTING):
		watch_wait.begin(Copy.RECEIVING, ["train_watch"], -1.0, 40.0)


## 바꾼 차를 곧바로 그 차의 마지막 자리로(학습이 갱신하는 동안은 묶음이 십여 초 끊긴다: 그동안에도 바꾼 차가 보이게)
func _jump_to_rep() -> void:
	var m := fleet_last
	var x = m.get("x")
	if world == null or not (x is PackedFloat32Array):
		return
	var idx: PackedInt32Array = m.get("idx", PackedInt32Array())
	var rep := int(watch.get("rep", -1))
	var k := Array(idx).find(rep)
	if k < 0 or k >= (x as PackedFloat32Array).size():
		return
	var y: PackedFloat32Array = m.get("y")
	var yaw: PackedFloat32Array = m.get("yaw")
	var spd: PackedFloat32Array = m.get("spd", PackedFloat32Array())
	var car := {"x": float(x[k]), "y": float(y[k]), "yaw": float(yaw[k]), "steer": 0.0}
	world.car_view.set_state(car)
	_follow = {"i": rep, "x": car.x, "y": car.y}
	if fleet != null:
		fleet.set_hide(rep)
	var cands := _cands()
	_w_vals.car.text = "%d / %d" % [cands.find(rep) + 1, cands.size()]
	_w_speed.text = "%.1f" % absf(float(spd[k])) if k < spd.size() else "—"


## 다음 / 앞 차(←/→ · ‹ ›). 그 코스의 끝을 넘으면 다음 코스(여러 코스 실행)
func _step_rep(d: int) -> void:
	var cands := _cands()
	if cands.is_empty():
		return
	var j := cands.find(int(watch.get("rep", -1)))
	var n := j + d if j >= 0 else 0
	var cs: Array = fleet_last.get("courses", [])
	if (n < 0 or n >= cands.size()) and cs.size() > 1:
		_step_course(1 if n >= cands.size() else -1)
		return
	_set_rep(int(cands[posmod(n, cands.size())]))


## 관전 오른쪽 위 '코스': 지금 보는 지도의 이름(여러 지도면 + 몇 번째 / 모두). 차 수는 옆 '차'의 분모(그 지도의 차)
static func watch_course_text(m: Dictionary) -> String:
	var cs: Array = m.get("courses", [])
	var cur := String(m.get("course", ""))
	for i in cs.size():
		if String(cs[i].get("id", "")) == cur:
			var nm := String(cs[i].get("name", cur))
			return nm if cs.size() < 2 else "%s  %d / %d" % [nm, i + 1, cs.size()]
	return "—"


## 다른 지도로(↑↓ · 끝 차를 넘음). 그 순간 앞 지도의 것을 모두 지운다: 차 전부, 따라가는 차(진짜 모형), 계획 · 상자, 기다리던 접촉
## 표시, 차 n / m. 지도 목록만 남겨 ↑↓는 계속 지도를 바꾼다. 그 지도의 첫 묶음이 올 때까지 '불러오는 중'(학습이 갱신 중이라 이미
## '업데이트 중'이면 그대로). 그 뒤에도 오는 앞 지도의 묶음은 _on_fleet이 버린다
func _step_course(d: int) -> void:
	var cs: Array = fleet_last.get("courses", [])
	if cs.size() < 2:
		return
	var ids := cs.map(func(c): return String(c.id))
	var j := ids.find(String(watch.get("course", "")))
	watch.course = String(ids[posmod(j + d, ids.size())])
	watch.rep = -1
	_follow = {}
	_was_contact = false
	_fx_q.clear()
	fleet_last = {"source": fleet_last.get("source", ""), "name": fleet_last.get("name", ""), "course": watch.course,
		"courses": cs}
	if fleet != null:
		fleet.clear()
	if world != null:
		world.car_view.visible = false
		world.plan_view.set_plan(null)
		_plan_on = false
		world.boxes_view.setup([])
		_rep_boxes_key = ""
	_w_vals.course.text = watch_course_text(fleet_last)
	_w_vals.car.text = "—"
	_w_speed.text = "—"
	if not _upd_wait:
		watch_wait.begin(Copy.LOADING, ["train_watch"], -1.0, 60.0)
	_emit_scene(String(watch.course))
	_send_watch()
	# (12-02) 그래프 판: 그 순간 그 지도의 비교(겹친 선 · 비교 목록)로. 앞 지도의 겹친 선은 남지 않고, 그 지도의 겹친 학습 추이를
	# 받는 동안 '불러오는 중'
	_watch_trend_refresh()


## 관전 화면의 마우스: 왼쪽 누름 = 그 자리의 차를 따라감(없으면 그대로), 오른쪽 누름 = 다음 시점
func _watch_mouse(ev: InputEvent) -> void:
	if page != "watch" or not (ev is InputEventMouseButton) or not (ev as InputEventMouseButton).pressed:
		return
	var mb := ev as InputEventMouseButton
	if _w_picking and mb.button_index in [MOUSE_BUTTON_LEFT, MOUSE_BUTTON_RIGHT]:
		_w_picking_off()                          # 장면을 누름 = 비교 목록에서 나옴
	match mb.button_index:
		MOUSE_BUTTON_LEFT:
			var i := car_at(mb.position)
			if i >= 0:
				_set_rep(i)
		MOUSE_BUTTON_RIGHT:
			_step_view(1)
		_:
			return
	_watch_input.accept_event()


## 화면 점(관전 입력 판의 자리) -> 그 바닥 자리에서 가장 가까운 따라갈 수 있는 차(PICK_M 안), 없으면 -1
func car_at(p: Vector2) -> int:
	if world == null or fleet_last.is_empty():
		return -1
	var cam: Camera3D = world.cam
	var vp := _watch_input.get_global_transform_with_canvas() * p
	var o := cam.project_ray_origin(vp)
	var dir := cam.project_ray_normal(vp)
	if absf(dir.y) < 1e-4:
		return -1
	var t := -o.y / dir.y
	if t <= 0.0:
		return -1
	var g := o + dir * t
	return nearest_car(Vector2(g.x, -g.z), PICK_M * (2.0 if watch_cam == "full" else 1.0))


## 따라갈 수 있는 차 가운데 n번째(0부터, 지금 따라가는 차는 건너뜀)의 화면 자리(자동 흐름의 '차를 누름'). 화면 밖이면 null
func car_screen(n: int) -> Variant:
	if world == null or fleet_last.is_empty():
		return null
	var idx: PackedInt32Array = fleet_last.get("idx", PackedInt32Array())
	var x: PackedFloat32Array = fleet_last.get("x", PackedFloat32Array())
	var y: PackedFloat32Array = fleet_last.get("y", PackedFloat32Array())
	var cam: Camera3D = world.cam
	var rect := get_viewport_rect().grow(-200.0)
	var seen := 0
	for c in _cands():
		if c == int(watch.get("rep", -1)):
			continue
		var i := Array(idx).find(c)
		if i < 0 or i >= x.size():
			continue
		var g := Geo.to_godot(x[i], y[i], 0.0)
		if cam.is_position_behind(g):
			continue
		var s := _watch_input.get_global_transform_with_canvas().affine_inverse() * cam.unproject_position(g)
		if not rect.has_point(s):
			continue
		if seen == n:
			return s
		seen += 1
	return null


func nearest_car(at: Vector2, reach: float) -> int:
	var idx: PackedInt32Array = fleet_last.get("idx", PackedInt32Array())
	var x: PackedFloat32Array = fleet_last.get("x", PackedFloat32Array())
	var y: PackedFloat32Array = fleet_last.get("y", PackedFloat32Array())
	var cands := _cands()
	var best := reach
	var pick := -1
	for i in mini(idx.size(), x.size()):
		if not cands.has(int(idx[i])):
			continue
		var d := Vector2(x[i], y[i]).distance_to(at)
		if d < best:
			best = d
			pick = int(idx[i])
	return pick


func _process(_dt: float) -> void:
	if not visible:
		return
	var now := App.elapsed_s()
	if page == "compare" and now - _anim_t0 < DRAW_IN_S + 0.05:
		_cmp_graph.queue_redraw()
	if _fetch_fail_until > 0.0 and now >= _fetch_fail_until:
		_fetch_fail_until = -1.0
		_paint_go()
	# 목록을 30 s마다 조용히 다시 읽는다(원격이 닿지 않은 뒤에도). 고른 실행의 추이도(도는 실행의 그림이 자람)
	if page == "list":
		# 다 읽은 묶음(처음 읽은 허브)의 자리 줄: 표시가 0.6 s를 채우고 사라지면 그 줄도 거둔다
		for id in _group_waits:
			var gw: WaitMark = _group_waits[id]
			if gw.phase == "idle" and gw.get_parent() != null and not sources.any(func(x): return String(x.get("id", "")) == String(id)):
				_rebuild()
				break
		if now - _last_read > REREAD_S:
			reread(false)
		var k := _key()
		if k != "" and now - float(trends.get(k, {}).get("t", -INF)) > TREND_EVERY_S:
			_need(String(focused.source), String(focused.name))
	if page != "watch" or watch.is_empty():
		return
	if Time.get_ticks_msec() / 1000.0 - _watch_alive > 2.0:
		_send_watch()                             # 살려 둠(서버는 8 s 끊기면 멈춤)
	if world != null and world.car_view.get("ext_clock") != null:
		_fire_fx(_wclock.sample())
		if not fleet_last.is_empty() and int(watch.get("rep", -1)) >= 0 and "speed" in world.car_view:
			_w_speed.text = "%.1f" % absf(float(world.car_view.speed))     # 따라가는 차의 보간 속도(화면 주기마다)
	# 묶음이 끊김(학습이 PPO 갱신 중: 수 초~30 s): 차는 마지막 자리에 서고 오른쪽 아래에 '갱신 중'
	if not _upd_wait and _wclock.rx_newest >= 0.0 and _wclock.starved_for() > maxf(1.2, 3.0 * _wclock.interval) \
			and not watch_wait.is_waiting():
		_upd_wait = true
		watch_wait.begin(Copy.WATCH_UPDATING, [], -1.0, 120.0)
	var lit := now < _contact_until
	_w_contact.add_theme_color_override("font_color", Look.WHITE if lit else Look.FAINT)
