## 준비 표시(4차 SPEC §1): 왼쪽 기둥의 단계 줄 + 화면 위 가운데의 준비 시계. 값은 PrepModel(서버 단계 메시지)에서만.
## - 단계 줄: 끝난 줄(이름 t2, 값 흰색) · 지금 줄(띠 + 안쪽 3px 흰 테, 이름 흰색) · 남은 줄(이름·값 t4). 높이 92(6줄 넘으면 72).
## - 준비 시계: 주행 HUD의 남은 시간과 같은 자리·크기(이름 '준비', 값 지난 시간 m:ss.sss, 아래 선). 선의 칸·채움은 PrepModel.
## - 아래 낱말: 준비 중 '그만' 하나. 실패: 실패한 줄이 띠로 남고 값이 사유, 줄이 열려 까닭·파일, 주 버튼 '다시', 낱말 '뒤로'.
## 초점: 준비 중에는 아무 데도 가지 않는다(지난번 시간의 2배가 지나면 '그만'). 실패하면 '다시'.
## 다른 기다림(SPEC §1.5 bag 가져오기)도 이 부품: job_name = 받을 일, clock_name = 시계 이름(기본 '준비').
class_name PrepView
extends Control

signal cancel_pressed
signal retry_pressed
signal back_pressed

const ROW_H := 92.0
const ROW_H_S := 72.0
const FADE_S := 0.2
const DETAIL_H := 92.0

var model := PrepModel.new()
var job_name := "session"
var clock_name := Copy.PREP_CLOCK
var _clock_label: Label
var t_start := 0.0               # '출발'을 누른 앱 시각
var overdue := false
var _clock: VBoxContainer
var _time: Label
var _line: Control
var _line_label: Label
var _col: VBoxContainer
var _rows_box: VBoxContainer
var _retry: Button
var _words_wait: MarginContainer
var _words_fail: MarginContainer
var _stop: Button
var _back: Button
var _row_nodes := {}             # 줄 이름 -> Panel
var _sig := ""
var _built := false
var _clock_frozen := -1.0


func _ready() -> void:
	_build()


func _build() -> void:
	if _built:
		return
	_built = true
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	position = Vector2.ZERO
	size = Vector2(1920, 1200)                  # 앱 화면은 늘 1920×1200(content scale). 숨긴 채 만들어져 닻이 폭 0으로 남지 않게
	# 위 막(film-t, 주행 HUD와 같음): 카메라가 홀 안으로 내려오면 천장 조명 위에 시계가 놓인다
	Kit.band(self, true, 300, 0.75)
	# 준비 시계: live_hud의 남은 시간 덩어리와 같은 자리(가운데 위 x 720~1200, top 54, 줄 사이 −6)
	_clock = VBoxContainer.new()
	_clock.position = Vector2(720, 54)
	_clock.size = Vector2(480, 0)
	_clock.add_theme_constant_override("separation", -6)
	_clock.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_clock)
	var nm := Kit.label(clock_name, &"HudName")
	nm.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_clock.add_child(nm)
	_clock_label = nm
	_time = Kit.label("0:00.000", &"HudTime")
	_time.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_clock.add_child(_time)
	_line = Control.new()
	_line.custom_minimum_size = Vector2(480, 26)
	_line.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_line.draw.connect(_draw_line)
	_clock.add_child(_line)
	_line_label = Kit.label("", &"HudName")
	_line_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	_line_label.custom_minimum_size = Vector2(320, 0)
	_line.add_child(_line_label)
	# 왼쪽 기둥
	_col = Kit.column(self, Kit.CONTENT_Y, 0)
	_rows_box = VBoxContainer.new()
	_rows_box.add_theme_constant_override("separation", 6)
	_rows_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_col.add_child(_rows_box)
	_col.add_child(Kit.gap(30))
	_retry = Kit.primary(Copy.PREP_RETRY)
	_retry.pressed.connect(func(): retry_pressed.emit())
	_col.add_child(_retry)
	var g2 := Kit.gap(30)
	g2.name = "GapFail"
	_col.add_child(g2)
	_words_wait = Kit.words([Copy.PREP_CANCEL])
	_col.add_child(_words_wait)
	_stop = Kit.word_button(_words_wait, Copy.PREP_CANCEL)
	_stop.pressed.connect(func(): cancel_pressed.emit())
	_words_fail = Kit.words([Copy.BACK])
	_col.add_child(_words_fail)
	_back = Kit.word_button(_words_fail, Copy.BACK)
	_back.pressed.connect(func(): back_pressed.emit())
	visible = false


# ------------------------------------------------------------------ 시작·끝
## '출발'을 누른 순간: 값을 비우고 기다린다(아직 보이지 않음 — 0.3 s 문턱은 부르는 쪽이 정한다)
func begin(now: float) -> void:
	_build()
	model = PrepModel.new()
	model.job_name = job_name
	_clock_label.text = clock_name
	t_start = now
	overdue = false
	_clock_frozen = -1.0
	_sig = ""
	refresh(now)


## 보이기(0.2 s에 나타남)
func appear() -> void:
	_build()
	visible = true
	modulate.a = 0.0
	create_tween().tween_property(self, "modulate:a", 1.0, FADE_S)


func hide_now() -> void:
	visible = false
	modulate.a = 1.0


func on_stage(m: Dictionary, now: float) -> bool:
	var took := model.on_msg(m, now)
	if took:
		if model.phase == "failed" and _clock_frozen < 0.0:
			_clock_frozen = now - t_start
		refresh(now)
	return took


## 일 밖의 실패(연결 끊김 = 서버 응답 없음, 서버 오류 한 줄)
func fail_outside(text: String, noreply: bool, now: float) -> void:
	model.fail_outside(text, "_noreply" if noreply else "")
	if _clock_frozen < 0.0:
		_clock_frozen = now - t_start
	refresh(now)


func failed() -> bool:
	return model.phase == "failed"


func primary_button() -> Button:
	return _retry


## 초점 자리: 실패 = 다시, 오래 걸림 = 그만, 그 밖 = 없음(null)
func focus_target() -> Control:
	if failed():
		return _retry
	if overdue:
		return _stop
	return null


# ------------------------------------------------------------------ 그리기
func refresh(now: float) -> void:
	var el := (_clock_frozen if _clock_frozen >= 0.0 else now - t_start)
	_time.text = Fmt.clock(el)          # (12-01) 1/1000 s까지 화면 주기마다 흐름(주행 HUD의 남은 시간과 같은 꼴)
	if not overdue and model.phase == "wait" and model.overdue(el):
		overdue = true
		if visible and _stop.is_visible_in_tree():
			_stop.grab_focus()
	var fail := failed()
	_retry.visible = fail
	_col.get_node("GapFail").visible = fail
	_words_wait.visible = not fail
	_words_fail.visible = fail
	_sync_rows()
	_line.queue_redraw()
	var lbl := String(model.cur.get("stage", "")) if model.phase != "ok" else ""
	if fail and String(model.failed.get("stage", "")) != "":
		lbl = String(model.failed.stage)
	_line_label.text = lbl


func _sync_rows() -> void:
	var sig := JSON.stringify([model.rows, model.phase, model.error, model.failed])
	if sig == _sig:
		return
	_sig = sig
	var keep := {}
	var many := model.rows.size() > 6
	var i := 0
	for r in model.rows:
		var name := String(r.row)
		keep[name] = true
		var p: Panel = _row_nodes.get(name)
		if p == null:
			p = _make_row(name)
			_rows_box.add_child(p)
			_row_nodes[name] = p
		_rows_box.move_child(p, i)
		i += 1
		var fail_here: bool = failed() and String(model.failed.get("row", "")) == name
		var st := "cur" if fail_here else String(r.state)
		if failed() and not fail_here and st == "cur":
			st = "done"
		var val := model.fail_word() if fail_here else String(r.value)
		_style_row(p, st, val, many, fail_here)
	# 실패한 단계에 줄(대상)이 없으면(구성 확인 등) 서버의 단계 이름으로 줄 하나
	if failed() and String(model.failed.get("row", "")) == "":
		var nm := String(model.failed.get("stage", Copy.PREP_CLOCK))
		if nm == "":
			nm = Copy.PREP_CLOCK
		keep["_fail"] = true
		var pf: Panel = _row_nodes.get("_fail")
		if pf == null:
			pf = _make_row("_fail")
			_rows_box.add_child(pf)
			_row_nodes["_fail"] = pf
		(pf.get_node("H/Name") as Label).text = nm
		_rows_box.move_child(pf, _rows_box.get_child_count() - 1)
		_style_row(pf, "cur", model.fail_word(), many, true)
	for k in _row_nodes.keys():
		if not keep.has(k):
			(_row_nodes[k] as Node).queue_free()
			_row_nodes.erase(k)


func _make_row(name: String) -> Panel:
	var p := Panel.new()
	p.mouse_filter = Control.MOUSE_FILTER_IGNORE
	p.custom_minimum_size = Vector2(Kit.COL_W, ROW_H)
	var h := HBoxContainer.new()
	h.name = "H"
	h.mouse_filter = Control.MOUSE_FILTER_IGNORE
	h.set_anchors_preset(Control.PRESET_TOP_WIDE)
	h.offset_left = 36
	h.offset_right = -36
	h.offset_bottom = ROW_H
	p.add_child(h)
	var n := Kit.label(name, &"RowName")
	n.name = "Name"
	n.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	n.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	h.add_child(n)
	var v := Kit.label("", &"RowValue")
	v.name = "Value"
	v.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	v.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	h.add_child(v)
	var d := HBoxContainer.new()
	d.name = "Detail"
	d.mouse_filter = Control.MOUSE_FILTER_IGNORE
	d.add_theme_constant_override("separation", 44)
	d.set_anchors_preset(Control.PRESET_TOP_WIDE)
	d.offset_left = 36
	d.offset_right = -36
	d.offset_top = ROW_H - 16
	d.offset_bottom = ROW_H - 16 + DETAIL_H - 22
	d.visible = false
	p.add_child(d)
	return p


func _style_row(p: Panel, st: String, value: String, small: bool, open: bool) -> void:
	var h0 := ROW_H_S if small else ROW_H
	var h := p.get_node("H") as HBoxContainer
	h.offset_bottom = h0
	var n := h.get_node("Name") as Label
	var v := h.get_node("Value") as Label
	v.text = value
	var faint := Color(Look.WHITE, 0.30)
	match st:
		"cur":
			p.add_theme_stylebox_override("panel", Look.box(Color(Look.WHITE, 0.16), Look.WHITE, 36, 12, 3))
			n.add_theme_color_override("font_color", Look.WHITE)
			v.add_theme_color_override("font_color", Look.WHITE)
		"done":
			p.add_theme_stylebox_override("panel", StyleBoxEmpty.new())
			n.add_theme_color_override("font_color", Look.DIM)
			v.add_theme_color_override("font_color", Look.WHITE)
		_:
			p.add_theme_stylebox_override("panel", StyleBoxEmpty.new())
			n.add_theme_color_override("font_color", faint)
			v.add_theme_color_override("font_color", faint)
	var d := p.get_node("Detail") as HBoxContainer
	for c in d.get_children():
		c.queue_free()
	d.visible = open
	if open:
		d.offset_top = h0 - 16
		var why := model.error if model.error != "" else String(model.failed.get("stage", ""))
		var file := model.fail_file()
		d.add_child(_pair(Copy.PREP_WHY, why, true))
		if file != "":
			d.add_child(_pair(Copy.PREP_FILE, file, false))
	p.custom_minimum_size = Vector2(Kit.COL_W, h0 + (DETAIL_H if open else 0.0))


func _pair(name: String, value: String, grow: bool) -> VBoxContainer:
	var v := VBoxContainer.new()
	v.mouse_filter = Control.MOUSE_FILTER_IGNORE
	v.add_theme_constant_override("separation", 4)
	v.add_child(Kit.label(name, &"Label22"))
	var l := Kit.label(value.replace("\n", " "), &"Value28")
	if grow:                                  # 까닭: 남는 폭, 넘치면 말줄임(28/700 한 줄)
		l.clip_text = true
		l.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
		l.custom_minimum_size.x = 120
		v.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	v.add_child(l)
	return v


func _draw_line() -> void:
	var w := _line.size.x
	var y := 8.0
	var now := App.elapsed_s()
	_line.draw_line(Vector2(0, y), Vector2(w, y), Color(Look.WHITE, 0.30), 4.0)
	var f := model.fill(now if _clock_frozen < 0.0 else t_start + _clock_frozen)
	if f > 0.0:
		_line.draw_line(Vector2(0, y), Vector2(w * f, y), Look.WHITE, 4.0)
	var last := -100.0
	for t in model.ticks():
		var x := w * t
		if x - last < 24.0 or w - x < 24.0:
			continue
		_line.draw_line(Vector2(x, y - 9), Vector2(x, y + 9), Look.WHITE, 4.0)
		last = x
	var cx := w * model.cell_center()
	var lw := _line_label.get_theme_font(&"font").get_string_size(_line_label.text, HORIZONTAL_ALIGNMENT_LEFT, -1,
		_line_label.get_theme_font_size(&"font_size")).x if _line_label.text != "" else 0.0
	cx = clampf(cx, lw * 0.5, w - lw * 0.5)
	_line_label.position = Vector2(cx - _line_label.custom_minimum_size.x * 0.5, y + 14)


func _process(_dt: float) -> void:
	if visible:
		refresh(App.elapsed_s())
