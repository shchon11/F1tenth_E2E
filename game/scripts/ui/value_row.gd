## 값 줄: 이름표 + ◀ 값 ▶. 위아래로 줄을 옮기고(초점), 좌우 키·화살표·휠로 값을 바꾼다. 모양은 테마 형 "Row".
class_name ValueRow
extends Button

signal stepped(key: String, delta: int)
## 자유 입력: 초점이 있을 때 숫자를 치면 값 자리에 그대로 보이고, Enter로 확정(Esc 취소). 받는 쪽이 없으면 무시.
signal typed(key: String, text: String)

var key := ""
var can_change := true
var _typing := ""
var _shown := ""
var _detail: Array = []          # 펼친 줄(초점일 때만): [[이름표, 값], ...] — 차고의 범위·출처(SPEC §3, 11·12)
var _detail_box: HBoxContainer
const H_ROW := 92.0
const H_DETAIL := 70.0


func setup(p_key: String, name_text: String) -> void:
	key = p_key
	(get_node("H/Name") as Label).text = name_text


func set_value(text: String, p_can_change: bool = true) -> void:
	can_change = p_can_change
	_shown = text
	if _typing == "":
		(get_node("H/Value") as Label).text = text
	_arrows()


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
	(get_node("H/Prev") as Button).pressed.connect(func(): _step(-1))
	(get_node("H/Next") as Button).pressed.connect(func(): _step(1))
	focus_entered.connect(_arrows)
	focus_exited.connect(_arrows)
	mouse_entered.connect(func():
		if not disabled:
			grab_focus()
		_arrows())
	mouse_exited.connect(_arrows)
	_arrows()


func _arrows() -> void:
	var on := can_change and (has_focus() or is_hovered())
	(get_node("H/Prev") as Control).modulate.a = 1.0 if on else 0.0
	(get_node("H/Next") as Control).modulate.a = 1.0 if on else 0.0
	(get_node("H/Name") as Label).add_theme_color_override("font_color", Look.WHITE if has_focus() else Look.DIM)
	var open := has_focus() and not _detail.is_empty()
	if _detail_box != null:
		_detail_box.visible = open
		custom_minimum_size.y = H_ROW + H_DETAIL if open else H_ROW
		(get_node("H") as Control).offset_bottom = -H_DETAIL if open else 0.0


func _step(d: int) -> void:
	if can_change:
		stepped.emit(key, d)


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
	if ev.is_action_pressed("ui_left"):
		_step(-1)
		accept_event()
	elif ev.is_action_pressed("ui_right"):
		_step(1)
		accept_event()
	elif ev is InputEventMouseButton and (ev as InputEventMouseButton).pressed:
		var mb := ev as InputEventMouseButton
		if mb.button_index == MOUSE_BUTTON_WHEEL_UP:
			_step(-1)
			accept_event()
		elif mb.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			_step(1)
			accept_event()
