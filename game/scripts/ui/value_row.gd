## 값 줄: 이름표 + ‹ 값 ›. 모양은 테마 형 "Row".
## 조작(12-01 사용성):
## - 마우스를 올리기만 하면 아무것도 바뀌지 않는다(옅은 띠만).
## - 줄을 한 번 누르면 그 줄을 고른다(초점 + "값 바꾸는 중": 값 자리가 흰 바탕으로 바뀜). 고른 줄에서만 휠·끌기로 값이 바뀐다.
##   고르지 않은 줄 위의 휠은 목록을 굴린다(ListScroll). 고름은 줄 밖을 누르거나 Esc로 풀린다.
## - ‹ › 화살표는 바로 누를 수 있다(한 칸 바꾸고 그 줄을 고른다).
## - 키보드: 위아래로 줄을 옮기고(초점) 좌우로 값을 바꾼다. Enter는 고름을 켜고 끈다(누를 일이 있는 줄은 pressed).
## - click_acts: 누르면 바로 그 일을 하는 줄(글 입력 줄, 켜고 끄는 줄). 한 번 누름 = pressed.
class_name ValueRow
extends Button

signal stepped(key: String, delta: int)
## 자유 입력: 초점이 있을 때 숫자를 치면 값 자리에 그대로 보이고, Enter로 확정(Esc 취소). 받는 쪽이 없으면 무시.
signal typed(key: String, text: String)

var key := ""
var can_change := true
## 누르면 바로 pressed(글 입력·켜고 끄기 줄). 아니면 누름 = 고르기
var click_acts := false
## 눌러 고른 상태(휠·끌기로 값이 바뀜)
var armed := false
var _typing := ""
var _shown := ""
var _detail: Array = []          # 펼친 줄(초점일 때만): [[이름표, 값], ...] — 차고의 범위·출처(SPEC §3, 11·12)
var _detail_box: HBoxContainer
var _drag_from := -1.0
var _drag_acc := 0.0
const H_ROW := 92.0
const H_DETAIL := 70.0
const DRAG_STEP_PX := 28.0


func setup(p_key: String, name_text: String) -> void:
	key = p_key
	(get_node("H/Name") as Label).text = name_text


func set_value(text: String, p_can_change: bool = true) -> void:
	can_change = p_can_change
	_shown = text
	if _typing == "":
		(get_node("H/Value") as Label).text = text
	if not can_change and armed:
		armed = false
	_fit()
	_arrows()


## 값 글이 줄 너비를 넘으면 글 크기를 줄여 맞춘다(넘치면 줄이 넓어져 이름표·화살표가 밀렸다 -- 새 저장소의
## "scan31b u475 · 체크포인트 없음"). 줄일 자리: 줄 너비 - 좌우 여백 - 화살표 둘 - 사이 셋 - 고른 줄의 흰 바탕 여백 - 이름표.
## 바깥에서 넣은 글 크기(예: 훈련 화면의 28)는 그대로 두고 그 크기에서 줄인다.
const FIT_MIN_PX := 22
func _fit() -> void:
	var val := get_node("H/Value") as Label
	var nm := get_node("H/Name") as Label
	if val.has_meta("fit_px"):                 # 지난번 맞춤으로 넣은 크기는 거둠
		if val.has_theme_font_size_override("font_size") and val.get_theme_font_size("font_size") == int(val.get_meta("fit_px")):
			val.remove_theme_font_size_override("font_size")
		val.remove_meta("fit_px")
	var name_w := nm.get_theme_font("font", nm.theme_type_variation).get_string_size(nm.text, HORIZONTAL_ALIGNMENT_LEFT, -1, _px(nm)).x
	var room := maxf(size.x, custom_minimum_size.x) - 36.0 - 22.0 - 2.0 * 56.0 - 3.0 * 12.0 - 28.0 - name_w
	var font := val.get_theme_font("font", val.theme_type_variation)
	var fs0 := _px(val)
	var fs := fs0
	while fs > FIT_MIN_PX and font.get_string_size(val.text, HORIZONTAL_ALIGNMENT_LEFT, -1, fs).x > room:
		fs -= 1
	if fs != fs0:
		val.add_theme_font_size_override("font_size", fs)
		val.set_meta("fit_px", fs)


## 글 크기: 바깥에서 넣은 크기, 없으면 테마에서 그 형(theme_type_variation)의 크기
static func _px(l: Label) -> int:
	if l.has_theme_font_size_override("font_size"):
		return l.get_theme_font_size("font_size")
	return l.get_theme_font_size("font_size", l.theme_type_variation if l.theme_type_variation != &"" else &"Label")


## 펼친 줄: 초점이 있을 때 값 줄 아래에 이름표(22) + 값(28) 짝들을 한 줄로(항목 사이 56). 빈 배열이면 펼치지 않음.
func set_detail(pairs: Array) -> void:
	_detail = pairs
	if _detail_box == null:
		_detail_box = HBoxContainer.new()
		_detail_box.name = "Detail"
		_detail_box.mouse_filter = Control.MOUSE_FILTER_IGNORE
		_detail_box.add_theme_constant_override("separation", 56)
		_detail_box.set_anchors_preset(Control.PRESET_BOTTOM_WIDE)
		_detail_box.offset_left = 36
		_detail_box.offset_top = -H_DETAIL - 10
		_detail_box.offset_bottom = -14
		add_child(_detail_box)
	for c in _detail_box.get_children():
		c.queue_free()
	for p in pairs:
		var v := VBoxContainer.new()
		v.mouse_filter = Control.MOUSE_FILTER_IGNORE
		v.add_theme_constant_override("separation", -2)
		v.add_child(Kit.label(String(p[0]), &"Label22"))
		v.add_child(Kit.label(String(p[1]), &"Value28"))
		_detail_box.add_child(v)
	_arrows()


func value_text() -> String:
	return (get_node("H/Value") as Label).text


func _ready() -> void:
	var prev := get_node("H/Prev") as Button
	var nxt := get_node("H/Next") as Button
	prev.pressed.connect(func(): _arrow_step(-1))
	nxt.pressed.connect(func(): _arrow_step(1))
	for a in [prev, nxt]:
		(a as Button).mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	focus_entered.connect(_arrows)
	focus_exited.connect(func():
		armed = false
		_drag_from = -1.0
		_arrows())
	mouse_entered.connect(_arrows)
	mouse_exited.connect(_arrows)
	set_process_input(false)
	_arrows()


## 값 줄을 고름(초점 + 값 바꾸는 중). 바꿀 수 없는 줄은 초점만(펼친 줄을 보려고)
func arm(on: bool = true) -> void:
	if on and not has_focus() and is_inside_tree() and focus_mode != Control.FOCUS_NONE:
		grab_focus()
	armed = on and can_change and not click_acts
	_arrows()


func _arrows() -> void:
	set_process_input(armed)
	var hov := is_hovered()
	var lit := armed or has_focus()
	(get_node("H/Prev") as Control).modulate.a = (1.0 if (lit or hov) else 0.35) if can_change else 0.0
	(get_node("H/Next") as Control).modulate.a = (1.0 if (lit or hov) else 0.35) if can_change else 0.0
	(get_node("H/Prev") as Control).mouse_filter = Control.MOUSE_FILTER_STOP if can_change else Control.MOUSE_FILTER_IGNORE
	(get_node("H/Next") as Control).mouse_filter = Control.MOUSE_FILTER_STOP if can_change else Control.MOUSE_FILTER_IGNORE
	(get_node("H/Name") as Label).add_theme_color_override("font_color", Look.WHITE if (has_focus() or hov) else Look.DIM)
	# 값 바꾸는 중: 값 자리에 흰 바탕(글은 먹색) -- 고른 줄이 어느 것인지 한눈에
	var val := get_node("H/Value") as Label
	if armed:
		var sb := StyleBoxFlat.new()
		sb.bg_color = Look.WHITE
		sb.set_corner_radius_all(8)
		sb.content_margin_left = 14
		sb.content_margin_right = 14
		val.add_theme_stylebox_override("normal", sb)
		val.add_theme_color_override("font_color", Look.INK)
	else:
		val.remove_theme_stylebox_override("normal")
		if val.has_meta("keep_color"):
			val.add_theme_color_override("font_color", val.get_meta("keep_color"))
		else:
			val.remove_theme_color_override("font_color")
	var open := has_focus() and not _detail.is_empty()
	if _detail_box != null:
		_detail_box.visible = open
		custom_minimum_size.y = H_ROW + H_DETAIL if open else H_ROW
		(get_node("H") as Control).offset_bottom = -H_DETAIL if open else 0.0


## 값 자리 글 색을 바깥에서 정할 때(예: 레이스 준비의 "센서 다름" 흐린 글): 고름이 풀리면 이 색으로 돌아온다
func set_value_color(c: Variant) -> void:
	var val := get_node("H/Value") as Label
	if c == null:
		val.remove_meta("keep_color")
		if not armed:
			val.remove_theme_color_override("font_color")
	else:
		val.set_meta("keep_color", c)
		if not armed:
			val.add_theme_color_override("font_color", c)


func _step(d: int) -> void:
	if can_change:
		stepped.emit(key, d)


func _arrow_step(d: int) -> void:
	if not can_change:
		return
	if click_acts:
		if has_focus() == false and is_inside_tree():
			grab_focus()
		_step(d)
		return
	arm(true)
	_step(d)


## 고른 줄 밖을 누르면(어느 단추든, 빈 곳이든) 고름이 풀린다. 빈 곳을 눌렀으면 초점도 놓는다(흰 띠가 남지 않게)
func _input(ev: InputEvent) -> void:
	if not armed or (is_inside_tree() and not is_visible_in_tree()):
		return
	if ev is InputEventMouseButton and (ev as InputEventMouseButton).pressed:
		var mb := ev as InputEventMouseButton
		if mb.button_index in [MOUSE_BUTTON_WHEEL_UP, MOUSE_BUTTON_WHEEL_DOWN, MOUSE_BUTTON_WHEEL_LEFT, MOUSE_BUTTON_WHEEL_RIGHT]:
			return
		if get_global_rect().has_point(mb.position):
			return
		armed = false
		if is_inside_tree():
			var hov := get_viewport().gui_get_hovered_control()
			if hov == null or (hov.focus_mode == Control.FOCUS_NONE and not (hov is BaseButton)):
				release_focus()
		_arrows()


func _gui_input(ev: InputEvent) -> void:
	if ev is InputEventKey and (ev as InputEventKey).pressed and typed.get_connections().size() > 0:
		var k := ev as InputEventKey
		var ch := char(k.unicode) if k.unicode > 0 else ""
		if ch != "" and "0123456789. x×-–".contains(ch) and not (ch == " " and _typing == ""):
			_typing += ch
			(get_node("H/Value") as Label).text = _typing
			accept_event()
			return
		if _typing != "":
			if k.keycode in [KEY_ENTER, KEY_KP_ENTER]:
				var t := _typing
				_typing = ""
				(get_node("H/Value") as Label).text = _shown
				typed.emit(key, t)
				accept_event()
				return
			if k.keycode == KEY_BACKSPACE:
				_typing = _typing.substr(0, _typing.length() - 1)
				(get_node("H/Value") as Label).text = _typing if _typing != "" else _shown
				accept_event()
				return
			if k.keycode == KEY_ESCAPE:
				_typing = ""
				(get_node("H/Value") as Label).text = _shown
				accept_event()
				return
	if ev.is_action_pressed("ui_cancel") and armed:
		arm(false)                       # Esc = 고름만 풂(한 번 더 Esc가 뒤로)
		accept_event()
		return
	if ev.is_action_pressed("ui_left"):
		_step(-1)
		accept_event()
		return
	if ev.is_action_pressed("ui_right"):
		_step(1)
		accept_event()
		return
	if ev.is_action_pressed("ui_accept") and not click_acts and pressed.get_connections().size() == 0:
		arm(not armed)                   # Enter = 고름 켜고 끄기(누를 일이 없는 줄)
		accept_event()
		return
	if ev is InputEventMouseButton:
		var mb := ev as InputEventMouseButton
		if mb.button_index in [MOUSE_BUTTON_WHEEL_UP, MOUSE_BUTTON_WHEEL_DOWN]:
			if armed and mb.pressed:
				_step(-1 if mb.button_index == MOUSE_BUTTON_WHEEL_UP else 1)
				accept_event()
			elif armed:
				accept_event()
			return                       # 고르지 않은 줄: 받지 않음 -> 목록이 굴러감
		if mb.button_index == MOUSE_BUTTON_LEFT and not click_acts:
			if mb.pressed:
				if mb.double_click and pressed.get_connections().size() > 0:
					pressed.emit()        # 두 번 누름 = 그 줄의 일(경로 입력 등)
				else:
					var was := armed
					arm(true)
					_drag_from = mb.position.x if was else -1.0     # 이미 고른 줄에서만 끌기로 값
					_drag_acc = 0.0
			else:
				_drag_from = -1.0
			accept_event()
			return
	if ev is InputEventMouseMotion and _drag_from >= 0.0 and armed:
		var mm := ev as InputEventMouseMotion
		if (mm.button_mask & MOUSE_BUTTON_MASK_LEFT) == 0:
			_drag_from = -1.0
			return
		_drag_acc += mm.relative.x
		while absf(_drag_acc) >= DRAG_STEP_PX:
			var d := 1 if _drag_acc > 0.0 else -1
			_drag_acc -= DRAG_STEP_PX * d
			_step(d)
		accept_event()
