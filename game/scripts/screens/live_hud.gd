## 주행 HUD(round3 03~07). 기본은 세 덩어리:
##   왼쪽 위  무충돌 연속(세션 최고 = 대회 점수) · 최고 랩 · 이번 랩
##   가운데 위 남은 시간 + 세션 줄(지나온 만큼 채움, 상자 치움 눈금)
##   가운데 아래 속도(m/s)
## 층 다섯(일시정지 → 표시, 또는 숫자 키 1~5; 고른 것은 Prefs에 남아 다음 실행에도 유지):
##   미니맵(오른쪽 위) · LiDAR(장면) · 드라이버 궤적(장면) · 조향·가감속(속도 양옆) · 바퀴 기록(점수 아래, 지금 연속 포함)
## 상자가 치워지면 가운데에 "상자 치움" 2 s. 일시정지: 전체 막 + HUD 38 % + 낱말 목록(계속·다시 달리기·표시·설정·나가기).
## (12-01 사용성) 마우스만으로: 오른쪽 누름 = 일시정지·계속(Esc와 같음), 마우스 뒤로 단추 = Esc. 일시정지 메뉴 줄은 마우스를
## 올리기만 하면 그대로(옅은 띠), 누르면 그 일. 표시 줄은 누르면 켜고 끔.
## 배치는 이 스크립트가 Kit으로 만든다(장면 파일은 뿌리 하나).
## 본선(M7-A, 세션 format head_to_head): 왼쪽 위가 간격(내 차 기준 경주 거리 차, + = 앞섬) + 두 차의 표
## (바퀴 n/M · 이번 랩 · 직전 · 최고). 속도·조향 게이지는 카메라가 따라가는 차(focus). 바퀴 기록 층은 두 차의 바퀴를 한 목록에.
## (4차 SPEC §1.3) 출발 직전: 알림 자리(top 290)에 숫자 3 · 2 · 1이 1 s씩(132/800, 고정폭 숫자), 0에서 숫자가 사라지고 start.
## 예선·본선 같음(본선은 한 시뮬이라 두 차가 같은 순간에 풀린다). Enter·Ⓐ·Space = 건너뛰고 바로 출발, Esc·Ⓑ = 멈춤 메뉴
## (계속 = 숫자를 3부터 다시). 일시정지 메뉴의 '설정'에서 끌 수 있다(Prefs countdown). 다시 달리기도 같은 숫자.
## (4차 SPEC §1.4) 세션 끝: 알림 자리에 '끝' 1.0 s(show_end) 뒤 결과 화면(main). 시간이 다 됐거나(남은 시간 0 · 본선 끝)
## '나가기'를 누른 뒤 서버가 결과를 셈·저장하는 동안 알림 자리 아래에 '저장 중'(WaitMark: 0.3 s 넘을 때만, 실패 = 까닭 + 다시).
extends Control

signal countdown_done
signal camera_cycle
signal layer_toggled(name: String, on: bool)
signal exit_pressed
signal bev_heading_changed(heading: String)

const LAYERS := [["minimap", Copy.LAYER_MINIMAP], ["lidar", Copy.LAYER_LIDAR], ["plan", Copy.LAYER_PLAN],
	["gauge", Copy.LAYER_GAUGE], ["laps", Copy.LAYER_LAPS]]
const SPEEDS := [0.5, 1.0, 2.0, 4.0, 0.0]
const STEER_LEFT := 0.412        # 서보 창(실차 실측): 왼쪽 +0.412, 오른쪽 −0.254 rad
const STEER_RIGHT := -0.254
const ACC_RANGE := 6.0

var session: Dictionary = {}
var track: Dictionary = {}
var _state: Dictionary = {}
## 값 시계(12-01): 받은 상태 사이를 화면 주기마다 이어 그린다(시간은 1/1000 s로 흐름, 속도·간격·게이지는 보간,
## 정해지는 값은 시계가 지난 상태의 서버 값 그대로). LiveValues 참고
var vals := LiveValues.new()
var _speed_i := 1
var _laps: Array = []
var layers := {"minimap": false, "lidar": false, "plan": true, "gauge": false, "laps": false}
const LAYER_DEFAULTS := {"minimap": false, "lidar": false, "plan": true, "gauge": false, "laps": false}
var stage_text := ""
var input_enabled := true      # 다시 보기에서는 끔(재생 조작은 다시 보기 화면이 받는다)
var _notice_until := -1.0
var _pause_mode := ""          # "" | "menu" | "layers" | "settings"
var _count_left := -1.0        # 출발 숫자 남은 초(< 0 = 세지 않음)
var _count: Label
var _settings_screen: Control
var _settings_rows := {}

var _hud: Control
var _streak: Label
var _best: Label
var _lap: Label
var _time: Label
var _bar: Control
var _tick_label: Label
var _speed: Label
var _unit: Label
var _notice: Label
var _banner: Label
var _laps_box: VBoxContainer
var _now_streak: Label
var _lap_rows: GridContainer
var _gauge_l: Control
var _gauge_r: Control
var _minimap: Minimap
var _dim: ColorRect
var _menu: Control
var _menu_items: Array = []
var _rate: Label
var _last_rt := 0.0
var _layers_screen: Control
var _layer_rows := {}
var _top_left: Control
var _race_box: VBoxContainer          # (M7-A 본선) 왼쪽 위: 간격 + 두 차 표
var _race_gap: Label
var _race_cells := []                 # [[바퀴, 이번 랩, 직전, 최고] 내 차, [...] 상대]
var _race_names := []
var _race_laps_box: VBoxContainer
var _race_lap_rows: GridContainer
var race := false                     # 이 세션이 본선인가
var end_wait: WaitMark                # 결과를 기다림('저장 중', 알림 자리 아래)
var focus := 0                        # 속도·게이지가 읽는 차(카메라가 따라가는 차)
const RACE_NAMES := [Copy.HUD_ME, Copy.HUD_OPP]
var minimap: Minimap:
	get:
		return _minimap


var _built := false


func _ready() -> void:
	_build()


## 부품 만들기(시험이 트리 밖에서 불러도 되게 한 번만)
func _build() -> void:
	if _built:
		return
	_built = true
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	# 드라이버 궤적은 기본으로 켬(11-29 책임자: "planner 출력은 지우지 말지"). 설정 판 2: 판 1 파일에 "꺼짐"으로 남은 궤적은
	# 이번 한 번 켬으로 옮긴다. 그 뒤 사람이 끄면 그 선택은 유지된다
	var saved: Dictionary = (Prefs.get_value("layers", {}) as Dictionary).duplicate()
	if int(Prefs.get_value("layers_version", 1)) < 2:
		saved["plan"] = true
		Prefs.set_value("layers", saved)
		Prefs.set_value("layers_version", 2)
	for k in layers:
		layers[k] = bool(saved.get(k, LAYER_DEFAULTS.get(k, false)))
	bev_heading = String(Prefs.get_value("bev_heading", "map"))
	_hud = Control.new()
	_hud.set_anchors_preset(Control.PRESET_FULL_RECT)
	_hud.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_hud)
	Kit.band(_hud, true, 300, 0.75)
	Kit.band(_hud, false, 300, 0.75)
	# 왼쪽 위: 점수 둘 + 이번 랩
	_top_left = VBoxContainer.new()
	_top_left.position = Vector2(96, 54)
	_top_left.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_hud.add_child(_top_left)
	var h := HBoxContainer.new()
	h.add_theme_constant_override("separation", 0)
	h.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_top_left.add_child(h)
	var a := Kit.stat(Copy.HUD_STREAK, &"Hud")
	var b := Kit.stat(Copy.HUD_BEST, &"Hud")
	var c := Kit.stat(Copy.HUD_CUR, &"Hud")
	(a[0] as Control).custom_minimum_size.x = 160
	(b[0] as Control).custom_minimum_size.x = 234
	for x in [a, b, c]:
		h.add_child(x[0])
	_streak = a[1]
	_best = b[1]
	_lap = c[1]
	# 바퀴 기록 층: 점수 아래에 이어 붙음
	_laps_box = VBoxContainer.new()
	_laps_box.add_theme_constant_override("separation", 2)
	_laps_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_top_left.add_child(Kit.gap(22))
	_top_left.add_child(_laps_box)
	var nh := HBoxContainer.new()
	nh.add_theme_constant_override("separation", 16)
	nh.add_child(Kit.label(Copy.HUD_NOW_STREAK, &"HudName"))
	_now_streak = Kit.label("0", &"HudSmall")
	nh.add_child(_now_streak)
	_laps_box.add_child(nh)
	_lap_rows = GridContainer.new()
	_lap_rows.columns = 3
	_lap_rows.add_theme_constant_override("h_separation", 40)
	_lap_rows.add_theme_constant_override("v_separation", 2)
	_lap_rows.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_laps_box.add_child(_lap_rows)
	_build_race()
	# 가운데 위: 남은 시간 + 세션 줄
	var top := VBoxContainer.new()
	top.set_anchors_preset(Control.PRESET_CENTER_TOP)
	top.offset_left = -240
	top.offset_right = 240
	top.offset_top = 54
	top.alignment = BoxContainer.ALIGNMENT_BEGIN
	top.add_theme_constant_override("separation", -6)
	top.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_hud.add_child(top)
	var tl := Kit.label(Copy.HUD_TIME_LEFT, &"HudName")
	tl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	top.add_child(tl)
	_time = Kit.label("—", &"HudTime")
	_time.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	top.add_child(_time)
	_bar = Control.new()
	_bar.custom_minimum_size = Vector2(480, 26)
	_bar.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_bar.draw.connect(_draw_bar)
	top.add_child(_bar)
	_tick_label = Kit.label(Copy.HUD_REMOVE, &"HudName")
	_tick_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_tick_label.custom_minimum_size = Vector2(160, 0)
	_tick_label.position = Vector2(0, 0)
	_bar.add_child(_tick_label)
	# 가운데 아래: 속도
	var sp := HBoxContainer.new()
	sp.set_anchors_preset(Control.PRESET_CENTER_BOTTOM)
	sp.offset_left = -300
	sp.offset_right = 300
	sp.offset_top = -170
	sp.offset_bottom = -40
	sp.alignment = BoxContainer.ALIGNMENT_CENTER
	sp.add_theme_constant_override("separation", 14)
	sp.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_hud.add_child(sp)
	_speed = Kit.label("0.0", &"HudSpeed")
	sp.add_child(_speed)
	_unit = Kit.label("m/s", &"HudName")
	_unit.add_theme_font_size_override("font_size", 30)
	_unit.vertical_alignment = VERTICAL_ALIGNMENT_BOTTOM
	_unit.size_flags_vertical = Control.SIZE_SHRINK_END
	sp.add_child(_unit)
	# 조향·가감속 층: 속도 양옆
	_gauge_l = _gauge(Copy.HUD_STEER, -1)
	_gauge_r = _gauge(Copy.HUD_ACCEL, 1)
	# 미니맵 층: 오른쪽 위
	_minimap = Minimap.new()
	_minimap.set_anchors_preset(Control.PRESET_TOP_RIGHT)
	_minimap.offset_left = -500
	_minimap.offset_right = -96
	_minimap.offset_top = 52
	_minimap.offset_bottom = 212
	_minimap.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_hud.add_child(_minimap)
	# 알림(상자 치움) · 준비 중
	_notice = Kit.label("", &"Notice")
	_notice.set_anchors_preset(Control.PRESET_CENTER_TOP)
	_notice.offset_left = -400
	_notice.offset_right = 400
	_notice.offset_top = 320
	_notice.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_notice.visible = false
	add_child(_notice)
	# 출발 숫자(4차 SPEC §1.3): 알림 자리, 132/800 고정폭 숫자
	_count = Kit.label("", &"Score")
	_count.set_anchors_preset(Control.PRESET_CENTER_TOP)
	_count.offset_left = -300
	_count.offset_right = 300
	_count.offset_top = 290
	_count.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_count.visible = false
	add_child(_count)
	end_wait = WaitMark.make("end", Vector2(960, 412), "center")
	end_wait.retry_pressed.connect(func(): SimLink.command("end"))
	add_child(end_wait)
	_banner = Kit.label("", &"Notice")
	_banner.set_anchors_preset(Control.PRESET_CENTER)
	_banner.offset_left = -500
	_banner.offset_right = 500
	_banner.offset_top = -50
	_banner.offset_bottom = 50
	_banner.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_banner.visible = false
	add_child(_banner)
	# 일시정지 막 + 메뉴
	_dim = ColorRect.new()
	_dim.color = Color(0.035, 0.039, 0.047, 0.58)
	_dim.set_anchors_preset(Control.PRESET_FULL_RECT)
	_dim.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_dim.visible = false
	add_child(_dim)
	_menu = Control.new()
	_menu.set_anchors_preset(Control.PRESET_FULL_RECT)
	_menu.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_menu.visible = false
	add_child(_menu)
	var mc := Kit.column(_menu, 286, 0)
	for it in [["resume", Copy.PAUSE_RESUME], ["restart", Copy.PAUSE_RETRY], ["layers", Copy.PAUSE_LAYERS],
		["settings", Copy.PAUSE_SETTINGS], ["exit", Copy.PAUSE_EXIT]]:
		var wb := Kit.word(it[1])
		wb.set_meta("id", it[0])
		wb.pressed.connect(func(): _menu_pick(String(it[0])))
		mc.add_child(wb)
		_menu_items.append(wb)
	Kit.fit_words(_menu_items)
	# 배속 한 줄(일시정지 화면에서만): 실시간 대비 시뮬 진행. 멈춘 동안 서버는 0을 보내므로 마지막으로 달릴 때 값
	var rh := HBoxContainer.new()
	rh.add_theme_constant_override("separation", 16)
	rh.mouse_filter = Control.MOUSE_FILTER_IGNORE
	mc.add_child(Kit.gap(42))
	var rm := MarginContainer.new()
	rm.add_theme_constant_override("margin_left", int(Kit.TEXT_X - Kit.COL_X))
	rm.add_child(rh)
	mc.add_child(rm)
	rh.add_child(Kit.label(Copy.HUD_SPEED_X, &"Label22"))
	_rate = Kit.label("—", &"Value28")
	rh.add_child(_rate)
	_layers_screen = Control.new()
	_layers_screen.set_anchors_preset(Control.PRESET_FULL_RECT)
	_layers_screen.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_layers_screen.visible = false
	add_child(_layers_screen)
	Kit.veil(_layers_screen, 0.50)
	Kit.title(_layers_screen, Copy.PAUSE_LAYERS)
	var lc := Kit.column(_layers_screen, Kit.CONTENT_Y, 6)
	for kv in LAYERS:
		var r := Kit.value_row(kv[0], kv[1])
		r.click_acts = true                       # 켜고 끄는 줄: 누르면 바로
		r.stepped.connect(func(k, _d): set_layer(k, not bool(layers[k])))
		r.pressed.connect(func(): set_layer(String(kv[0]), not bool(layers[kv[0]])))
		lc.add_child(r)
		_layer_rows[kv[0]] = r
	# BEV 방위(11-29): 지도 고정(기본) / 차 기준(차가 늘 위를 보고 세상이 돎). 값은 Prefs에 남는다
	var br := Kit.value_row("bev_heading", Copy.LAYER_BEV)
	br.click_acts = true
	br.stepped.connect(func(_k, _d): set_bev_heading("car" if bev_heading == "map" else "map"))
	br.pressed.connect(func(): set_bev_heading("car" if bev_heading == "map" else "map"))
	lc.add_child(br)
	_layer_rows["bev_heading"] = br
	lc.add_child(Kit.gap(30))
	var lw := Kit.words([Copy.BACK])
	lc.add_child(lw)
	Kit.word_button(lw, Copy.BACK).pressed.connect(func(): _show_pause("menu"))
	# 설정(4차 SPEC §1.3): 출발 숫자 켬 / 끔(Prefs countdown, 기본 켬)
	_settings_screen = Control.new()
	_settings_screen.set_anchors_preset(Control.PRESET_FULL_RECT)
	_settings_screen.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_settings_screen.visible = false
	add_child(_settings_screen)
	Kit.veil(_settings_screen, 0.50)
	Kit.title(_settings_screen, Copy.PAUSE_SETTINGS)
	var sc := Kit.column(_settings_screen, Kit.CONTENT_Y, 6)
	var cr := Kit.value_row("countdown", Copy.HUD_COUNTDOWN)
	cr.click_acts = true
	cr.stepped.connect(func(_k, _d): set_countdown_enabled(not countdown_enabled()))
	cr.pressed.connect(func(): set_countdown_enabled(not countdown_enabled()))
	sc.add_child(cr)
	_settings_rows["countdown"] = cr
	sc.add_child(Kit.gap(30))
	var sw := Kit.words([Copy.BACK])
	sc.add_child(sw)
	Kit.word_button(sw, Copy.BACK).pressed.connect(func(): _show_pause("menu"))
	_apply_layers()


## 본선 덩어리(왼쪽 위): 간격(크게) + 두 차 표(이름표 위 값). 장면 글자 문법은 예선 덩어리와 같다(HudName · Hud · HudSmall)
func _build_race() -> void:
	_race_box = VBoxContainer.new()
	_race_box.position = Vector2(96, 54)
	_race_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_race_box.add_theme_constant_override("separation", 0)
	_race_box.visible = false
	_hud.add_child(_race_box)
	var g := Kit.stat(Copy.HUD_GAP, &"Hud")
	_race_box.add_child(g[0])
	_race_gap = g[1]
	_race_box.add_child(Kit.gap(14))
	var grid := GridContainer.new()
	grid.columns = 5
	grid.add_theme_constant_override("h_separation", 34)
	grid.add_theme_constant_override("v_separation", 0)
	grid.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_race_box.add_child(grid)
	for h in ["", Copy.HUD_H2H_LAPS, Copy.HUD_H2H_CUR, Copy.HUD_H2H_LAST, Copy.HUD_H2H_BEST]:
		grid.add_child(Kit.label(h, &"HudName"))
	_race_cells = []
	_race_names = []
	for i in 2:
		var nm := Kit.label(RACE_NAMES[i], &"HudName")
		nm.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
		nm.size_flags_vertical = Control.SIZE_FILL
		grid.add_child(nm)
		_race_names.append(nm)
		var row := []
		for k in 4:
			var v := Kit.label("—", &"HudSmall")
			v.custom_minimum_size.x = 96.0 if k == 0 else 110.0
			grid.add_child(v)
			row.append(v)
		_race_cells.append(row)
	# 바퀴 기록 층(본선): 두 차의 바퀴를 한 목록에(최근 8개)
	_race_laps_box = VBoxContainer.new()
	_race_laps_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_race_box.add_child(Kit.gap(22))
	_race_box.add_child(_race_laps_box)
	_race_lap_rows = GridContainer.new()
	_race_lap_rows.columns = 4
	_race_lap_rows.add_theme_constant_override("h_separation", 34)
	_race_lap_rows.add_theme_constant_override("v_separation", 2)
	_race_lap_rows.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_race_laps_box.add_child(_race_lap_rows)


func _gauge(name: String, side: int) -> Control:
	var g := Control.new()
	g.set_anchors_preset(Control.PRESET_CENTER_BOTTOM)
	g.offset_left = -490 if side < 0 else 190
	g.offset_right = g.offset_left + 300
	g.offset_top = -120
	g.offset_bottom = -70
	g.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var l := Kit.label(name, &"HudName")
	l.position = Vector2(0, -6)
	g.add_child(l)
	g.set_meta("kind", "steer" if side < 0 else "acc")
	g.draw.connect(func(): _draw_gauge(g))
	_hud.add_child(g)
	return g


# ------------------------------------------------------------------ 세션·코스
func bind_session(s: Dictionary) -> void:
	_build()
	session = s
	race = String(s.get("format", "")) == "head_to_head"
	focus = 0
	vals.reset()
	_minimap.has_car_b = false
	_laps.clear()
	_minimap.contacts = []
	_rebuild_laps()
	_apply_layers()
	show_banner("")
	_show_pause("")
	end_wait.clear()


## 결과를 기다림: 시간이 다 됐거나 '나가기'(서버가 결과를 셈·저장하는 동안). 주행 화면에서만
func begin_end_wait() -> void:
	_build()
	if input_enabled and not end_wait.is_waiting():
		end_wait.begin(Copy.SAVING)


func bind_track(t: Dictionary) -> void:
	track = t
	_minimap.set_course(t.get("outline", []), t.get("bounds", []))
	_minimap.gates = []
	_minimap.boxes = t.get("boxes", [])


func show_banner(text: String) -> void:
	stage_text = text
	_banner.visible = text != ""
	_banner.text = text


func set_camera_label(_mode: String) -> void:
	pass


# ------------------------------------------------------------------ 상태·사건
func on_state(st: Dictionary) -> void:
	_state = st
	vals.push(st)
	if String(st.get("status", "")) == "running" and float(st.get("rt", 0.0)) > 0.0:
		_last_rt = float(st.get("rt", 0.0))
	var cars: Array = st.get("cars", [])
	if cars.size() > 0:
		_minimap.has_car = true                   # 자리는 화면 주기마다 보간(_show_values)
	if cars.size() > 1:
		_minimap.has_car_b = true
	_minimap.boxes_on = bool(st.get("boxes_on", false))
	var alive: Array = st.get("alive", [])
	if not alive.is_empty():
		var shown: Array = []
		var all: Array = session.get("boxes", [])
		for i in mini(all.size(), alive.size()):
			if bool(alive[i]):
				shown.append(all[i])
		_minimap.boxes = shown
	var tl = st.get("t_left")
	if String(st.get("status", "")) == "running" and tl != null and float(tl) <= 0.0:
		begin_end_wait()
	var paused := String(st.get("status", "")) == "paused" and input_enabled     # 다시 보기의 멈춤은 다시 보기 화면이 맡음
	if paused and _pause_mode == "":
		_show_pause("menu")
	elif not paused and _pause_mode != "" and String(st.get("status", "")) == "running":
		_show_pause("")


func on_event(ev: Dictionary) -> void:
	match String(ev.get("type", "")):
		"lap":
			_laps.append(ev)
			_rebuild_laps()
		"contact":
			if bool(ev.get("counted", true)):
				_minimap.contacts.append({"x": ev.get("x", 0.0), "y": ev.get("y", 0.0), "hard": ev.get("hard", false)})
				_minimap.queue_redraw()
		"boxes_removed":
			_notice.text = Copy.HUD_REMOVE
			_notice.visible = true
			_notice_until = App.elapsed_s() + 2.0
		"race_end":
			begin_end_wait()
			var w = ev.get("winner")
			_notice.text = Copy.HUD_DRAW if w == null else Copy.HUD_WINNER % RACE_NAMES[int(w)]
			_notice.visible = true
			_notice_until = App.elapsed_s() + 3.0


func _rebuild_laps() -> void:
	if race:
		_rebuild_race_laps()
		return
	for c in _lap_rows.get_children():
		c.queue_free()
	var best := INF
	for e in _laps:
		best = minf(best, float(e.time))
	for e in _laps.slice(-8):
		var bestrow := absf(float(e.time) - best) < 1e-6
		var col := Look.WHITE if bestrow else Look.DIM
		_lap_rows.add_child(Kit.label(str(int(e.lap)), &"HudSmall", Look.DIM))
		_lap_rows.add_child(Kit.label(Fmt.lap(e.time), &"HudSmall", col))
		_lap_rows.add_child(Kit.label("" if bool(e.clean) else Copy.HUD_CONTACTS_N % int(e.contacts), &"HudName"))


## 본선 바퀴 기록 층: 차 · 바퀴 · 시간 · 접촉(최근 8개, 그 차의 최고만 흰색)
func _rebuild_race_laps() -> void:
	for c in _race_lap_rows.get_children():
		c.queue_free()
	var best := [INF, INF]
	for e in _laps:
		var i := clampi(int(e.get("car", 0)), 0, 1)
		best[i] = minf(best[i], float(e.time))
	for e in _laps.slice(-8):
		var i := clampi(int(e.get("car", 0)), 0, 1)
		var bestrow := absf(float(e.time) - float(best[i])) < 1e-6
		_race_lap_rows.add_child(Kit.label(RACE_NAMES[i], &"HudName"))
		_race_lap_rows.add_child(Kit.label(str(int(e.lap)), &"HudSmall", Look.DIM))
		_race_lap_rows.add_child(Kit.label(Fmt.lap(e.time), &"HudSmall", Look.WHITE if bestrow else Look.DIM))
		_race_lap_rows.add_child(Kit.label("" if bool(e.clean) else Copy.HUD_CONTACTS_N % int(e.contacts), &"HudName"))


# ------------------------------------------------------------------ 출발 숫자(4차 SPEC §1.3)
## (12-01) 설정 화면과 같은 값(~/.config/tenth/settings.json, Gfx): 멈춤 메뉴에서 바꿔도 설정 화면에 보인다
func countdown_enabled() -> bool:
	return bool(Gfx.get_value("countdown"))


func set_countdown_enabled(on: bool) -> void:
	Gfx.set_value("countdown", on)
	_apply_layers()


## 출발 숫자를 시작한다(꺼져 있으면 곧바로 출발)
func begin_countdown() -> void:
	_build()
	if not countdown_enabled():
		_go_now()
		return
	_count_left = 3.0
	_count.text = "3"
	_count.visible = true


func counting() -> bool:
	return _count_left > 0.0


func _go_now() -> void:
	_count_left = -1.0
	_count.visible = false
	SimLink.command("start")
	countdown_done.emit()


## 세션 끝(4차 SPEC §1.4): 알림 자리에 '끝'
func show_end(seconds: float = 1.0) -> void:
	_count_left = -1.0
	_count.visible = false
	_notice.text = Copy.HUD_END
	_notice.visible = true
	_notice_until = App.elapsed_s() + seconds


func _process(dt: float) -> void:
	if _count_left > 0.0 and _pause_mode == "":
		_count_left -= dt
		if _count_left <= 0.0:
			_go_now()
		else:
			_count.text = str(int(ceil(_count_left)))
	if _notice_until > 0.0 and App.elapsed_s() >= _notice_until:
		_notice_until = -1.0
		_notice.visible = false
	vals.advance(dt)
	_show_values()


## 값(화면 주기마다, 12-01): 시계(vals)가 가리키는 시각의 값. 시간(남은 시간·이번 랩)은 1/1000 s까지 매 주기 흐르고,
## 속도·간격·게이지·미니맵 자리는 받은 상태 사이를 보간, 정해지는 값(최고 랩·연속·바퀴)은 시계가 지난 상태의 서버 값 그대로
func _show_values() -> void:
	_time.text = Fmt.clock(vals.time_left())
	_bar.queue_redraw()
	var st := vals.state()
	var cars: Array = st.get("cars", [])
	if cars.is_empty():
		return
	var f := mini(focus, cars.size() - 1)
	if race:
		_race_values(st, cars)
	var c: Dictionary = vals.car_state(f)
	_streak.text = str(int(c.get("best_streak", 0)))
	_now_streak.text = str(int(c.get("clean_streak", 0)))
	_best.text = Fmt.lap(c.get("best_lap"))
	_lap.text = Fmt.lap(vals.lap_time(f))
	# 실제 속력(차체 앞방향 성분이 아님: 옆으로 미끄러지는 차가 0 근처로 보이지 않게). 옛 기록은 v, vy로 계산(LiveValues)
	var spd = vals.car_value(f, "speed")
	_speed.text = "%.1f" % float(spd) if spd != null else "0.0"
	if layers.gauge:
		_gauge_l.queue_redraw()
		_gauge_r.queue_redraw()
	if _minimap.visible:
		for i in mini(2, cars.size()):
			var x = vals.car_value(i, "x")
			if x == null:
				continue
			var p := Vector3(float(x), float(vals.car_value(i, "y")), float(vals.car_value(i, "yaw")))
			if i == 0:
				_minimap.car = p
			else:
				_minimap.car_b = p
		_minimap.queue_redraw()


## 본선 표 숫자(화면 주기마다): 간격 = 서버의 race.gap_m(내 차 경주 거리 − 상대, 보간), 바퀴 = 채운 바퀴 / 목표,
## 이번 랩 = 시계 시각의 랩 시간, 직전·최고 = 서버 값 그대로
func _race_values(st: Dictionary, cars: Array) -> void:
	var rc: Dictionary = st.get("race", {})
	var g = vals.race_value("gap_m")
	_race_gap.text = "—" if g == null else (Fmt.signed(float(g), 1) + " m")
	var target := int(rc.get("laps_target", (cars[0] as Dictionary).get("of", session.get("laps_target", 0))))
	for i in mini(2, cars.size()):
		var c: Dictionary = vals.car_state(i)
		var row: Array = _race_cells[i]
		(row[0] as Label).text = "%d/%d" % [int(c.get("lap", 0)), target] if target > 0 else str(int(c.get("lap", 0)))
		(row[1] as Label).text = Fmt.lap(vals.lap_time(i))
		(row[2] as Label).text = Fmt.lap(c.get("last_lap"))
		(row[3] as Label).text = Fmt.lap(c.get("best_lap"))
		(_race_names[i] as Label).add_theme_color_override("font_color", Look.WHITE if i == focus else Look.HUD_LABEL)


func _draw_bar() -> void:
	var w := _bar.size.x
	var y := 8.0
	var dur := float(_state.get("duration_s", session.get("duration_s", 0.0)))
	var tl = vals.time_left()
	var frac := 0.0
	if dur > 0.0 and tl != null:
		frac = clampf(1.0 - float(tl) / dur, 0.0, 1.0)
	_bar.draw_line(Vector2(0, y), Vector2(w, y), Color(Look.WHITE, 0.3), 3.0)
	_bar.draw_line(Vector2(0, y), Vector2(w * frac, y), Look.WHITE, 3.0)
	var ticks: Array = session.get("remove_ticks", [])
	_tick_label.visible = false
	for i in ticks.size():
		var f := clampf(float(ticks[i]) / maxf(dur, 1e-6), 0.0, 1.0)
		_bar.draw_line(Vector2(w * f, y - 9), Vector2(w * f, y + 9), Look.WHITE, 3.0)
		if i == 0:
			_tick_label.visible = true
			_tick_label.position = Vector2(w * f - 80, y + 14)


func _draw_gauge(g: Control) -> void:
	var cars: Array = vals.state().get("cars", [])
	if cars.is_empty():
		return
	var fi := mini(focus, cars.size() - 1)
	var c := {}                                   # 이 시각의 보간 값
	for k in ["steer", "cmd_steer", "ax"]:
		var v = vals.car_value(fi, k)
		c[k] = float(v) if v != null else 0.0
	var w := g.size.x
	var y := g.size.y - 8
	g.draw_line(Vector2(0, y), Vector2(w, y), Color(Look.WHITE, 0.3), 4.0)
	if String(g.get_meta("kind")) == "steer":
		# 서보 창 그대로: 왼쪽 끝 = +0.412, 오른쪽 끝 = −0.254 rad, 0은 가운데가 아님
		var to_x := func(v: float) -> float: return w * (STEER_LEFT - clampf(v, STEER_RIGHT, STEER_LEFT)) / (STEER_LEFT - STEER_RIGHT)
		var x0: float = to_x.call(0.0)
		var x1: float = to_x.call(float(c.get("steer", 0.0)))
		g.draw_line(Vector2(minf(x0, x1), y), Vector2(maxf(x0, x1), y), Look.WHITE, 8.0)
		var xc: float = to_x.call(float(c.get("cmd_steer", 0.0)))
		g.draw_line(Vector2(xc, y - 10), Vector2(xc, y + 10), Look.WHITE, 3.0)
	else:
		var to_x2 := func(v: float) -> float: return w * 0.5 + w * 0.5 * clampf(v / ACC_RANGE, -1.0, 1.0)
		var x0b: float = to_x2.call(0.0)
		var x1b: float = to_x2.call(float(c.get("ax", 0.0)))
		g.draw_line(Vector2(minf(x0b, x1b), y), Vector2(maxf(x0b, x1b), y), Look.WHITE, 8.0)
		g.draw_line(Vector2(x0b, y - 10), Vector2(x0b, y + 10), Look.WHITE, 3.0)


# ------------------------------------------------------------------ 층
func set_layer(name: String, on: bool) -> void:
	layers[name] = on
	var saved: Dictionary = (Prefs.get_value("layers", {}) as Dictionary).duplicate()
	saved[name] = on
	Prefs.set_value("layers", saved)
	_apply_layers()
	if name in ["lidar", "plan"]:
		layer_toggled.emit(name, on)


## 시험·캡처용: 층을 한꺼번에(저장하지 않음)
func set_layers_temp(d: Dictionary) -> void:
	for k in d:
		layers[k] = bool(d[k])
		if k in ["lidar", "plan"]:
			layer_toggled.emit(k, bool(d[k]))
	_apply_layers()


var bev_heading := "map"


func set_bev_heading(h: String) -> void:
	bev_heading = h
	Prefs.set_value("bev_heading", h)
	bev_heading_changed.emit(h)
	_apply_layers()


func _apply_layers() -> void:
	_minimap.visible = bool(layers.minimap)
	_laps_box.visible = bool(layers.laps)
	if _race_box != null:
		_race_box.visible = race and _pause_mode != "layers"
		_race_laps_box.visible = bool(layers.laps)
		_top_left.visible = not race and _pause_mode != "layers"
	_gauge_l.visible = bool(layers.gauge)
	_gauge_r.visible = bool(layers.gauge)
	if _settings_rows.has("countdown"):
		(_settings_rows["countdown"] as ValueRow).set_value(Copy.ON if countdown_enabled() else Copy.OFF)
	for k in _layer_rows:
		if k == "bev_heading":
			(_layer_rows[k] as ValueRow).set_value(Copy.BEV_MAP if bev_heading == "map" else Copy.BEV_CAR)
			continue
		(_layer_rows[k] as ValueRow).set_value(Copy.ON if bool(layers[k]) else Copy.OFF)


func emit_scene_layers() -> void:
	for k in ["lidar", "plan"]:
		layer_toggled.emit(k, bool(layers[k]))


# ------------------------------------------------------------------ 일시정지
func _show_pause(mode: String) -> void:
	_pause_mode = mode
	_dim.visible = mode == "menu"
	_menu.visible = mode == "menu"
	_layers_screen.visible = mode == "layers"
	_settings_screen.visible = mode == "settings"
	_hud.modulate.a = 0.38 if mode == "menu" else 1.0
	if _count != null:
		_count.visible = mode == "" and _count_left > 0.0
	if _rate != null:
		_rate.text = ("%.2f×" % _last_rt) if _last_rt > 0.0 else "—"
	if mode != "":
		_notice.visible = false
		_notice_until = -1.0
	_top_left.visible = not (mode in ["layers", "settings"]) and not race
	if _race_box != null:
		_race_box.visible = not (mode in ["layers", "settings"]) and race
	if mode == "menu":
		_menu_items[0].grab_focus()
	elif mode == "layers":
		(_layer_rows["minimap"] as Control).grab_focus()
	elif mode == "settings":
		(_settings_rows["countdown"] as Control).grab_focus()


func _menu_pick(id: String) -> void:
	match id:
		"resume":
			toggle_pause()
		"restart":
			restart()
		"layers":
			_show_pause("layers")
		"settings":
			_show_pause("settings")
		"exit":
			_count_left = -1.0
			_show_pause("")
			exit_pressed.emit()


func pause_mode() -> String:
	return _pause_mode


func toggle_pause() -> void:
	var s := String(_state.get("status", ""))
	if _count_left > 0.0:
		# 출발 숫자 중: 멈춤 메뉴 <-> 숫자를 3부터 다시(서버는 아직 ready)
		if _pause_mode == "":
			_show_pause("menu")
		else:
			_show_pause("")
			_count_left = 3.0
			_count.text = "3"
			_count.visible = true
		return
	if s == "running":
		SimLink.command("pause")
	elif s in ["paused", "ready"]:
		_show_pause("")
		SimLink.command("resume")


func restart() -> void:
	_laps.clear()
	_minimap.has_car_b = false
	_rebuild_laps()
	_minimap.contacts = []
	_count_left = -1.0
	_show_pause("")
	SimLink.command("reset")
	begin_countdown()


func end_session() -> void:
	SimLink.command("end")


func cycle_speed(d: int) -> void:
	_speed_i = clampi(_speed_i + d, 0, SPEEDS.size() - 1)
	SimLink.command_with("speed", {"x": SPEEDS[_speed_i]})


func _unhandled_input(ev: InputEvent) -> void:
	if not visible or not input_enabled:
		return
	# 마우스 오른쪽 누름 = Esc와 같음(달리는 중 = 일시정지, 메뉴 = 계속, 표시 = 메뉴로)
	var rclick: bool = ev is InputEventMouseButton and (ev as InputEventMouseButton).pressed and \
		(ev as InputEventMouseButton).button_index == MOUSE_BUTTON_RIGHT
	if _pause_mode in ["layers", "settings"]:
		if ev.is_action_pressed("ui_cancel") or rclick:
			_show_pause("menu")
			get_viewport().set_input_as_handled()
		return
	if _pause_mode == "menu":
		if ev.is_action_pressed("ui_cancel") or ev.is_action_pressed("race_toggle") or rclick:
			toggle_pause()
			get_viewport().set_input_as_handled()
		return
	if _count_left > 0.0 and (ev.is_action_pressed("ui_accept") or ev.is_action_pressed("race_toggle")
			or ev.is_action_pressed("ui_go")):
		_go_now()                          # Enter·Ⓐ·Space: 남은 숫자를 건너뛰고 바로 출발
		get_viewport().set_input_as_handled()
		return
	if ev.is_action_pressed("race_toggle") or ev.is_action_pressed("race_end") or ev.is_action_pressed("ui_cancel") or rclick:
		toggle_pause()
	elif ev.is_action_pressed("race_reset"):
		restart()
	elif ev.is_action_pressed("camera_next"):
		camera_cycle.emit()
	elif ev.is_action_pressed("speed_up"):
		cycle_speed(1)
	elif ev.is_action_pressed("speed_down"):
		cycle_speed(-1)
	else:
		for i in LAYERS.size():
			if ev.is_action_pressed("layer_%d" % (i + 1)):
				set_layer(LAYERS[i][0], not bool(layers[LAYERS[i][0]]))
				return
